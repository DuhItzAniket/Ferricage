//! Linux Real-Time OS Hardening, Thread `getrusage` Telemetry, Paced TTI Clock, and Cache Thrasher.
//!
//! Provides production-grade systems instrumentation for 6G DU evaluation:
//! - Best-effort `mlockall(MCL_CURRENT | MCL_FUTURE)` page pinning.
//! - Best-effort `SCHED_FIFO` real-time scheduling class and `sched_setaffinity` core pinning.
//! - Per-thread `getrusage(RUSAGE_THREAD)` accounting of involuntary context switches (`ru_nivcsw`)
//!   and minor/major page faults (`ru_minflt`, `ru_majflt`).
//! - Pre-allocated L1/L2/L3 cache-eviction buffer for honest cold-cache paced-TTI benchmarking.

use std::time::{Duration, Instant};

/// Result of attempting OS real-time hardening prior to entering the hot loop.
#[derive(Debug, Clone, Copy, Default)]
pub struct RtHardeningStatus {
    pub mlockall_ok: bool,
    pub sched_fifo_ok: bool,
    pub pinned_core: Option<usize>,
}

/// Per-thread OS kernel scheduler and paging counters from `getrusage(RUSAGE_THREAD)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ThreadRusage {
    /// Voluntary context switches.
    pub nvcsw: i64,
    /// Involuntary context switches (OS preemption).
    pub nivcsw: i64,
    /// Minor page faults (soft page reclaims without disk I/O).
    pub minflt: i64,
    /// Major page faults (hard faults requiring disk/swap I/O).
    pub majflt: i64,
}

impl ThreadRusage {
    /// Capture current thread's `RUSAGE_THREAD` counters.
    #[cfg(target_os = "linux")]
    pub fn snapshot() -> Self {
        let mut usage: libc::rusage = {
            // SAFETY: `libc::rusage` is a C POD struct where all-zero is a valid initial state.
            unsafe { core::mem::zeroed() }
        };
        // SAFETY: `RUSAGE_THREAD` writes into our stack-allocated `usage` struct.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) };
        if rc == 0 {
            Self {
                nvcsw: usage.ru_nvcsw as i64,
                nivcsw: usage.ru_nivcsw as i64,
                minflt: usage.ru_minflt as i64,
                majflt: usage.ru_majflt as i64,
            }
        } else {
            Self::default()
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn snapshot() -> Self {
        Self::default()
    }

    /// Compute delta `self - earlier`.
    pub fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            nvcsw: self.nvcsw.saturating_sub(earlier.nvcsw),
            nivcsw: self.nivcsw.saturating_sub(earlier.nivcsw),
            minflt: self.minflt.saturating_sub(earlier.minflt),
            majflt: self.majflt.saturating_sub(earlier.majflt),
        }
    }
}

/// Pin the current OS thread to a specific Linux CPU core (best-effort, no-op on non-Linux).
#[cfg(target_os = "linux")]
pub fn pin_current_thread_to_core(core_id: usize) -> bool {
    // SAFETY: `cpu_set_t` is POD; `CPU_ZERO`/`CPU_SET`/`sched_setaffinity(0, ...)` target the calling thread.
    unsafe {
        let mut cpuset: libc::cpu_set_t = core::mem::zeroed();
        libc::CPU_ZERO(&mut cpuset);
        libc::CPU_SET(core_id, &mut cpuset);
        libc::sched_setaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &cpuset) == 0
    }
}

#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread_to_core(_core_id: usize) -> bool {
    false
}

/// Apply Linux real-time hardening (`mlockall`, `SCHED_FIFO`, core affinity) with graceful fallback
/// when running in an unprivileged container or VM without `CAP_SYS_NICE` / `CAP_IPC_LOCK`.
pub fn apply_rt_hardening(
    lock_memory: bool,
    sched_fifo_prio: Option<i32>,
    pin_core: Option<usize>,
) -> RtHardeningStatus {
    let mut status = RtHardeningStatus::default();

    if let Some(core_id) = pin_core {
        if pin_current_thread_to_core(core_id) {
            status.pinned_core = Some(core_id);
        }
    }

    #[cfg(target_os = "linux")]
    {
        if lock_memory {
            // SAFETY: Standard POSIX `mlockall` with valid flags; failure is handled gracefully.
            let rc = unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) };
            status.mlockall_ok = rc == 0;
        }
        if let Some(prio) = sched_fifo_prio {
            let param = libc::sched_param {
                sched_priority: prio.clamp(1, 99),
            };
            // SAFETY: `sched_setscheduler(0, SCHED_FIFO, &param)` targets the calling thread with valid `sched_param`.
            let rc = unsafe { libc::sched_setscheduler(0, libc::SCHED_FIFO, &param) };
            status.sched_fifo_ok = rc == 0;
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (lock_memory, sched_fifo_prio);
    }

    status
}

/// Hybrid monotonic sleep + short busy-wait spin for microsecond-accurate TTI pacing.
#[inline]
pub fn pace_until(deadline: Instant) {
    loop {
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        let remaining = deadline.duration_since(now);
        if remaining > Duration::from_micros(60) {
            std::thread::sleep(remaining - Duration::from_micros(40));
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Pre-allocated L1/L2/L3 cache-eviction buffer run between paced TTIs to simulate concurrent
/// PHY DSP / LDPC memory traffic and prevent hot-cache benchmark artifacts.
pub struct CacheThrasher {
    buf: Vec<u64>,
    stride_words: usize,
    cursor: usize,
}

impl CacheThrasher {
    /// Pre-allocate a cache-eviction buffer of `size_kb` KiB (0 disables thrashing).
    pub fn new(size_kb: usize) -> Self {
        let words = (size_kb * 1024) / core::mem::size_of::<u64>();
        let mut buf = vec![0xA5A5_5A5A_u64; words];
        // Pre-fault pages during init so thrashing never triggers minor page faults on the hot path.
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = i as u64;
        }
        Self {
            buf,
            stride_words: 8, // 64-byte cache line stride
            cursor: 0,
        }
    }

    /// Touch every cache line in the pre-allocated buffer (zero heap allocations).
    #[inline]
    pub fn thrash(&mut self) -> u64 {
        if self.buf.is_empty() {
            return 0;
        }
        let len = self.buf.len();
        let mut acc: u64 = 0;
        let mut idx = self.cursor % len;
        let steps = (len / self.stride_words).max(1);
        for _ in 0..steps {
            let val = self.buf[idx].wrapping_add(1);
            self.buf[idx] = val;
            acc ^= val;
            idx += self.stride_words;
            if idx >= len {
                idx -= len;
            }
        }
        self.cursor = idx;
        core::hint::black_box(acc)
    }
}
