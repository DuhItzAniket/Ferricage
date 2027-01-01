//! The wall clock that stops guests.
//!
//! A background thread advances the engine's epoch. Compiled guest code compares the epoch with
//! its deadline at function entries and loop back-edges. A guest inside a host function is not
//! interrupted there, which is why host functions charge fuel and check the time themselves.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use wasmtime::Engine;

/// Advances an engine's epoch at a fixed rate until dropped.
pub struct EpochTicker {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl EpochTicker {
    /// Start the clock. Two ticks are never closer together than the interval. If this thread
    /// wakes up late, the missed ticks are lost, not delivered in a burst: a burst would use up
    /// the whole budget of a healthy call that has only just begun.
    pub fn start(engine: Engine, tick_interval_us: u64) -> std::io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let interval = Duration::from_micros(tick_interval_us.max(10));

        let handle = thread::Builder::new().name("marrow-epoch".into()).spawn(move || {
            become_housekeeping_thread();
            let mut next = Instant::now() + interval;
            while !stop_clone.load(Ordering::Relaxed) {
                let now = Instant::now();
                if now < next {
                    thread::sleep(next - now);
                    continue;
                }
                engine.increment_epoch();
                next = now + interval;
            }
        })?;

        Ok(Self { stop, handle: Some(handle) })
    }
}

impl Drop for EpochTicker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Ask Linux for precise sleeps, and undo any core pinning inherited from the thread that
/// created this one. Without the second step a pool created by a pinned real-time thread would
/// run its clock and its recycler on the real-time core.
#[cfg(target_os = "linux")]
pub(crate) fn become_housekeeping_thread() {
    // SAFETY: Both calls only affect the calling thread. `cpu_set_t` is plain data for which
    // all-ones is valid; the kernel intersects it with the CPUs this process may use.
    unsafe {
        libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong);
        let mut all: libc::cpu_set_t = core::mem::zeroed();
        core::ptr::write_bytes(&mut all as *mut libc::cpu_set_t as *mut u8, 0xFF, core::mem::size_of_val(&all));
        libc::sched_setaffinity(0, core::mem::size_of_val(&all), &all);
    }
}

/// CPU time used by the calling thread so far. It stands still while the thread is paused.
#[cfg(target_os = "linux")]
pub(crate) fn thread_cpu_time() -> Option<Duration> {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid timespec for the kernel to fill in.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    (rc == 0).then(|| Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32))
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn thread_cpu_time() -> Option<Duration> {
    None
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn become_housekeeping_thread() {}
