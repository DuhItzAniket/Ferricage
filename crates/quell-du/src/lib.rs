//! QuellDU — Real-Time 6G Distributed Unit Scheduler and Fault-Containment Watchdog.

pub mod rt_sys;
pub mod scheduler;
pub mod telemetry;

pub use rt_sys::{
    apply_rt_hardening, pace_until, pin_current_thread_to_core, CacheThrasher, RtHardeningStatus,
    ThreadRusage,
};
pub use scheduler::{run_quell_pipeline, CallResult, QuellConfig, QuellReport, SlotClock};
pub use telemetry::{generate_synthetic_telemetry, load_binary_trace};
