//! Background epoch-interruption ticker for wall-clock microsecond preemption.
//!
//! Complements deterministic Wasmtime instruction-fuel metering with an independent
//! hardware-clock watchdog so runaway dApps or stalled hostcalls are hard-capped.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use wasmtime::Engine;

/// RAII handle that increments `wasmtime::Engine`'s epoch counter at a fixed microsecond interval.
pub struct EpochTicker {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl EpochTicker {
    /// Start a lightweight epoch-ticker thread firing every `tick_interval_us` microseconds.
    pub fn start(engine: Engine, tick_interval_us: u64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let interval = Duration::from_micros(tick_interval_us.max(10));

        let handle = thread::Builder::new()
            .name("marrow-epoch-watchdog".into())
            .spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    thread::sleep(interval);
                    engine.increment_epoch();
                }
            })
            .expect("failed to spawn marrow-epoch-watchdog thread");

        Self {
            stop,
            handle: Some(handle),
        }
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
