//! Cross-Process POSIX `/dev/shm` Lock-Free SPSC Ring Buffer (`ferricage-shm`).
//!
//! Designed for real inter-process L1/L2 telemetry streaming between an external
//! NVIDIA Aerial `cuPHY`/`cuMAC` E3 agent process and the `QuellDU` real-time scheduler
//! without sockets, pipes, serialization, or kernel copies on the hot path.
//!
//! Layout inside the `mmap`-ed POSIX shared memory region:
//! - Bytes `0..64`:   `ShmRingHeader` (cache-line aligned, magic `b"FCAGE3SH"`, atomic `write_idx`)
//! - Bytes `64..128`: `ShmConsumerLine` (separate cache line for atomic `read_idx` to prevent false sharing)
//! - Bytes `128..`:   `capacity` contiguous 64-byte `SlotTelemetry` entries (`capacity` is a power of 2).

use std::ffi::CString;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use ferricage_dapp_sdk::SlotTelemetry;
use thiserror::Error;

pub const SHM_MAGIC: [u8; 8] = *b"FCAGE3SH";
pub const SHM_VERSION: u32 = 2;

#[derive(Debug, Error)]
pub enum ShmError {
    #[error("ring capacity {0} must be a non-zero power of two")]
    InvalidCapacity(usize),
    #[error("shared memory name must not contain NUL bytes")]
    InvalidName,
    #[error("OS error during {op}: {err}")]
    Os { op: &'static str, err: std::io::Error },
    #[error("invalid shared memory header magic or version")]
    BadHeader,
}

#[repr(C, align(64))]
struct ShmProducerLine {
    magic: [u8; 8],
    version: u32,
    capacity: u32,
    write_idx: AtomicU64,
    dropped_frames: AtomicU64,
    _pad: [u8; 32],
}

#[repr(C, align(64))]
struct ShmConsumerLine {
    read_idx: AtomicU64,
    _pad: [u8; 56],
}

const _: () = assert!(core::mem::size_of::<ShmProducerLine>() == 64);
const _: () = assert!(core::mem::size_of::<ShmConsumerLine>() == 64);

const DATA_OFFSET: usize = 128;

/// Cross-process lock-free SPSC ring buffer backed by POSIX `shm_open` + `mmap`.
pub struct ShmTelemetryRing {
    name: CString,
    ptr: NonNull<u8>,
    byte_len: usize,
    capacity: usize,
    mask: usize,
    unlink_on_drop: bool,
}

// SAFETY: The underlying mmap region uses atomic Acquire/Release synchronization
// on separate producer/consumer cache lines (`write_idx` vs `read_idx`).
unsafe impl Send for ShmTelemetryRing {}

impl ShmTelemetryRing {
    /// Create and initialize a new POSIX `/dev/shm` telemetry ring buffer.
    pub fn create(shm_name: &str, capacity: usize) -> Result<Self, ShmError> {
        if capacity == 0 || !capacity.is_power_of_two() || capacity > (u32::MAX as usize) {
            return Err(ShmError::InvalidCapacity(capacity));
        }
        let cname = CString::new(shm_name).map_err(|_| ShmError::InvalidName)?;
        let byte_len = DATA_OFFSET + capacity * core::mem::size_of::<SlotTelemetry>();

        // SAFETY: `cname` is a valid NUL-terminated POSIX shm name; error codes are checked immediately.
        let fd = unsafe {
            let _ = libc::shm_unlink(cname.as_ptr());
            libc::shm_open(
                cname.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                0o600,
            )
        };
        if fd < 0 {
            return Err(ShmError::Os {
                op: "shm_open(create)",
                err: std::io::Error::last_os_error(),
            });
        }

        // SAFETY: `fd` is a valid open file descriptor; closed on error or after mmap.
        let trunc_rc = unsafe { libc::ftruncate(fd, byte_len as libc::off_t) };
        if trunc_rc != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: Closing valid fd on error path.
            unsafe {
                libc::close(fd);
                libc::shm_unlink(cname.as_ptr());
            }
            return Err(ShmError::Os {
                op: "ftruncate",
                err,
            });
        }

        let ptr = Self::mmap_fd(fd, byte_len)?;
        // SAFETY: `ptr` points to `byte_len` zero-initialized writable bytes (>= 128 B, page-aligned).
        unsafe {
            let prod = &mut *(ptr.as_ptr() as *mut ShmProducerLine);
            prod.magic = SHM_MAGIC;
            prod.version = SHM_VERSION;
            prod.capacity = capacity as u32;
            prod.write_idx.store(0, Ordering::Relaxed);
            prod.dropped_frames.store(0, Ordering::Relaxed);
            let cons = &mut *(ptr.as_ptr().add(64) as *mut ShmConsumerLine);
            cons.read_idx.store(0, Ordering::Release);
        }

        Ok(Self {
            name: cname,
            ptr,
            byte_len,
            capacity,
            mask: capacity - 1,
            unlink_on_drop: true,
        })
    }

    /// Attach to an existing POSIX `/dev/shm` telemetry ring buffer created by another process.
    pub fn open(shm_name: &str) -> Result<Self, ShmError> {
        let cname = CString::new(shm_name).map_err(|_| ShmError::InvalidName)?;
        // SAFETY: `cname` is a valid NUL-terminated POSIX shm name.
        let fd = unsafe { libc::shm_open(cname.as_ptr(), libc::O_RDWR, 0) };
        if fd < 0 {
            return Err(ShmError::Os {
                op: "shm_open(open)",
                err: std::io::Error::last_os_error(),
            });
        }

        // Map the header first to read capacity safely.
        // SAFETY: `fd` is a valid open descriptor; fstat populates `st`.
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        // SAFETY: `fd` is valid and `st` is properly aligned.
        if unsafe { libc::fstat(fd, &mut st) } != 0 {
            let err = std::io::Error::last_os_error();
            // SAFETY: Closing valid fd on error path.
            unsafe { libc::close(fd) };
            return Err(ShmError::Os { op: "fstat", err });
        }
        let byte_len = st.st_size as usize;
        if byte_len < DATA_OFFSET {
            // SAFETY: Closing valid fd on error path.
            unsafe { libc::close(fd) };
            return Err(ShmError::BadHeader);
        }

        let ptr = Self::mmap_fd(fd, byte_len)?;
        // SAFETY: `ptr` is page-aligned and at least `DATA_OFFSET` bytes long.
        let (magic, version, capacity) = unsafe {
            let prod = &*(ptr.as_ptr() as *const ShmProducerLine);
            (prod.magic, prod.version, prod.capacity as usize)
        };
        if magic != SHM_MAGIC
            || version != SHM_VERSION
            || capacity == 0
            || !capacity.is_power_of_two()
            || byte_len < DATA_OFFSET + capacity * core::mem::size_of::<SlotTelemetry>()
        {
            // SAFETY: Unmapping valid region before returning error.
            unsafe { libc::munmap(ptr.as_ptr() as *mut libc::c_void, byte_len) };
            return Err(ShmError::BadHeader);
        }

        Ok(Self {
            name: cname,
            ptr,
            byte_len,
            capacity,
            mask: capacity - 1,
            unlink_on_drop: false,
        })
    }

    fn mmap_fd(fd: libc::c_int, byte_len: usize) -> Result<NonNull<u8>, ShmError> {
        // SAFETY: `fd` is a valid open file descriptor sized to `byte_len`.
        let raw = unsafe {
            let m = libc::mmap(
                core::ptr::null_mut(),
                byte_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            m
        };
        if raw == libc::MAP_FAILED {
            return Err(ShmError::Os {
                op: "mmap",
                err: std::io::Error::last_os_error(),
            });
        }
        NonNull::new(raw as *mut u8).ok_or_else(|| ShmError::Os {
            op: "mmap",
            err: std::io::Error::other("mmap returned null"),
        })
    }

    #[inline(always)]
    fn prod(&self) -> &ShmProducerLine {
        // SAFETY: Bytes 0..64 of `self.ptr` are initialized as `ShmProducerLine`.
        unsafe { &*(self.ptr.as_ptr() as *const ShmProducerLine) }
    }

    #[inline(always)]
    fn cons(&self) -> &ShmConsumerLine {
        // SAFETY: Bytes 64..128 of `self.ptr` are initialized as `ShmConsumerLine`.
        unsafe { &*(self.ptr.as_ptr().add(64) as *const ShmConsumerLine) }
    }

    #[inline(always)]
    fn slot_ptr(&self, idx: usize) -> *mut SlotTelemetry {
        let offset = DATA_OFFSET + (idx & self.mask) * core::mem::size_of::<SlotTelemetry>();
        // SAFETY: `idx & self.mask < self.capacity`, so `offset + 64 <= self.byte_len`.
        unsafe { self.ptr.as_ptr().add(offset) as *mut SlotTelemetry }
    }

    /// Ring capacity in number of 64-byte `SlotTelemetry` entries.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Wait-free, zero-allocation push of a 64-byte `SlotTelemetry` entry.
    /// Returns `false` if the ring is full (incrementing `dropped_frames`).
    #[inline]
    pub fn try_push(&self, item: &SlotTelemetry) -> bool {
        let w = self.prod().write_idx.load(Ordering::Relaxed);
        let r = self.cons().read_idx.load(Ordering::Acquire);
        if w.wrapping_sub(r) >= self.capacity as u64 {
            self.prod().dropped_frames.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // SAFETY: Single producer owns slot `w & mask` until `write_idx` is published with Release.
        unsafe {
            core::ptr::write(self.slot_ptr(w as usize), *item);
        }
        self.prod()
            .write_idx
            .store(w.wrapping_add(1), Ordering::Release);
        true
    }

    /// Wait-free, zero-allocation pop of a 64-byte `SlotTelemetry` entry.
    #[inline]
    pub fn try_pop(&self) -> Option<SlotTelemetry> {
        let r = self.cons().read_idx.load(Ordering::Relaxed);
        let w = self.prod().write_idx.load(Ordering::Acquire);
        if r == w {
            return None;
        }
        // SAFETY: Producer published slot `r & mask` with Release before advancing `write_idx`.
        let item = unsafe { core::ptr::read(self.slot_ptr(r as usize)) };
        self.cons()
            .read_idx
            .store(r.wrapping_add(1), Ordering::Release);
        Some(item)
    }

    /// Total frames dropped due to ring saturation.
    #[inline]
    pub fn dropped_frames(&self) -> u64 {
        self.prod().dropped_frames.load(Ordering::Relaxed)
    }
}

impl Drop for ShmTelemetryRing {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.byte_len` came directly from `libc::mmap`.
        unsafe {
            libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.byte_len);
            if self.unlink_on_drop {
                libc::shm_unlink(self.name.as_ptr());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cross_process_posix_shm_ring_10k_frames() {
        let shm_name = format!("/ferricage_shm_test_{}", std::process::id());
        let ring = ShmTelemetryRing::create(&shm_name, 1024).expect("create shm");

        // Fork an independent OS child process to act as an external L1 Aerial E3 producer.
        // SAFETY: Forking a single-threaded unit test process; child only writes to mmap and calls `_exit`.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0, "fork failed");

        if pid == 0 {
            let prod = ShmTelemetryRing::open(&shm_name).expect("child open shm");
            for slot in 0u64..10_000 {
                let frame = SlotTelemetry {
                    slot_id: slot,
                    ue_id: (slot % 8) as u32,
                    cqi: ((slot % 15) + 1) as u8,
                    sinr_db: 12.5,
                    ..Default::default()
                };
                while !prod.try_push(&frame) {
                    std::hint::spin_loop();
                }
            }
            // SAFETY: Immediate child termination without flushing parent stdio buffers.
            unsafe { libc::_exit(0) };
        }

        // Parent (QuellDU process) ingests all 10,000 frames zero-copy from /dev/shm.
        let mut count = 0u64;
        while count < 10_000 {
            if let Some(frame) = ring.try_pop() {
                assert_eq!(frame.slot_id, count);
                assert_eq!(frame.ue_id, (count % 8) as u32);
                count += 1;
            } else {
                std::hint::spin_loop();
            }
        }

        let mut status: libc::c_int = 0;
        // SAFETY: Waiting for valid child PID.
        unsafe { libc::waitpid(pid, &mut status, 0) };
        assert_eq!(status, 0);
        assert_eq!(count, 10_000);
    }
}
