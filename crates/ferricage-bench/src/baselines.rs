//! The same Rust policy without a sandbox, and in a separate process over shared memory.
//! These are the comparisons that say what WebAssembly costs and what it competes with.

use std::hint::{black_box, spin_loop};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use anyhow::{ensure, Result};
use ferricage_dapp_sdk::mlp::infer_link_adaptation;
use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};
use hdrhistogram::Histogram;

use crate::{histogram, WARMUP};

pub fn native_in_process(telemetry: &[SlotTelemetry]) -> Result<Histogram<u64>> {
    let mut h = histogram()?;
    for (i, t) in telemetry.iter().enumerate() {
        let t0 = Instant::now();
        black_box(infer_link_adaptation(black_box(t)));
        let ns = t0.elapsed().as_nanos() as u64;
        if i >= WARMUP {
            h.saturating_record(ns.max(1));
        }
    }
    Ok(h)
}

/// How the two processes wait for each other.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Wait {
    /// Both sides poll. Fast, and keeps a whole core busy for the child.
    Spin,
    /// Both sides sleep in the kernel between messages.
    Futex,
}

/// System calls the child may make once it has set up.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Jail {
    None,
    /// Linux strict mode: read, write, exit, sigreturn.
    Strict,
    /// A filter that allows futex and exit only.
    FutexOnly,
}

#[repr(C, align(64))]
struct Line(AtomicU32);

#[repr(C)]
struct Shared {
    request: Line,
    response: Line,
    telemetry: SlotTelemetry,
    action: LinkAdaptationAction,
}

const STOP: u32 = u32::MAX;

fn wait_for(word: &AtomicU32, old: u32, wait: Wait) -> u32 {
    loop {
        let now = word.load(Ordering::Acquire);
        if now != old {
            return now;
        }
        match wait {
            Wait::Spin => spin_loop(),
            // SAFETY: `word` is a valid aligned u32 in shared memory; a null timeout means "wait".
            Wait::Futex => unsafe {
                libc::syscall(libc::SYS_futex, word.as_ptr(), libc::FUTEX_WAIT, old, std::ptr::null::<u8>());
            },
        }
    }
}

fn publish(word: &AtomicU32, value: u32, wait: Wait) {
    word.store(value, Ordering::Release);
    if wait == Wait::Futex {
        // SAFETY: `word` is a valid aligned u32 in shared memory.
        unsafe { libc::syscall(libc::SYS_futex, word.as_ptr(), libc::FUTEX_WAKE, 1) };
    }
}

fn enter_jail(jail: Jail) -> bool {
    let stmt = |code: u32, k: u32| libc::sock_filter { code: code as u16, jt: 0, jf: 0, k };
    let jump = |k: u32, jt: u8| libc::sock_filter { code: (libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K) as u16, jt, jf: 0, k };
    // Offset 0 of `seccomp_data` is the system call number.
    let mut filter = [
        stmt(libc::BPF_LD | libc::BPF_W | libc::BPF_ABS, 0),
        jump(libc::SYS_futex as u32, 3),
        jump(libc::SYS_exit as u32, 2),
        jump(libc::SYS_exit_group as u32, 1),
        stmt(libc::BPF_RET | libc::BPF_K, libc::SECCOMP_RET_KILL_PROCESS),
        stmt(libc::BPF_RET | libc::BPF_K, libc::SECCOMP_RET_ALLOW),
    ];
    let program = libc::sock_fprog { len: filter.len() as u16, filter: filter.as_mut_ptr() };
    // SAFETY: Plain prctl calls; `program` and `filter` outlive them.
    unsafe {
        match jail {
            Jail::None => true,
            Jail::Strict => libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_STRICT as libc::c_ulong) == 0,
            Jail::FutexOnly => {
                libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0
                    && libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_FILTER as libc::c_ulong, &program) == 0
            }
        }
    }
}

/// Round trip to a child process. The child is pinned to `child_core` if given.
pub fn native_other_process(
    telemetry: &[SlotTelemetry],
    wait: Wait,
    jail: Jail,
    child_core: Option<usize>,
) -> Result<Histogram<u64>> {
    ensure!(!(wait == Wait::Futex && jail == Jail::Strict), "strict mode forbids futex");
    let mut h = histogram()?;
    // SAFETY: The anonymous shared mapping is page-aligned, zeroed and larger than `Shared`, and
    // all-zero is valid for it. Parent and child use `telemetry` and `action` in turns, ordered
    // by the acquire/release pairs on `request` and `response`. The child allocates nothing and
    // leaves through the raw exit system call, which both jails allow.
    unsafe {
        let len = 4096;
        ensure!(std::mem::size_of::<Shared>() <= len);
        let map = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        ensure!(map != libc::MAP_FAILED, "mmap failed");
        let s = map as *mut Shared;
        let pid = libc::fork();
        ensure!(pid >= 0, "fork failed");
        if pid == 0 {
            if let Some(core) = child_core {
                quell_du::pin_current_thread_to_core(core);
            }
            if !enter_jail(jail) {
                libc::syscall(libc::SYS_exit, 3);
            }
            let mut seen = 0;
            loop {
                seen = wait_for(&(*s).request.0, seen, wait);
                if seen == STOP {
                    libc::syscall(libc::SYS_exit, 0);
                }
                let t = std::ptr::read_volatile(&raw const (*s).telemetry);
                std::ptr::write_volatile(&raw mut (*s).action, infer_link_adaptation(&t));
                publish(&(*s).response.0, seen, wait);
            }
        }

        // A child that died in its jail would leave the parent waiting for ever, so give it a
        // moment to fail before the first message.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let mut status = 0;
        ensure!(libc::waitpid(pid, &mut status, libc::WNOHANG) == 0, "child died during set-up: {status}");

        for (i, t) in telemetry.iter().enumerate() {
            let n = i as u32 + 1;
            let t0 = Instant::now();
            std::ptr::write_volatile(&raw mut (*s).telemetry, *t);
            publish(&(*s).request.0, n, wait);
            wait_for(&(*s).response.0, n - 1, wait);
            black_box(std::ptr::read_volatile(&raw const (*s).action));
            let ns = t0.elapsed().as_nanos() as u64;
            if i >= WARMUP {
                h.saturating_record(ns.max(1));
            }
        }
        publish(&(*s).request.0, STOP, wait);
        libc::waitpid(pid, &mut status, 0);
        libc::munmap(map, len);
        ensure!(libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0, "child status {status}");
    }
    Ok(h)
}
