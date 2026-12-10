//! QuellDU — Real-Time 6G Distributed Unit Scheduler and Fault-Containment Watchdog.

pub mod scheduler;
pub mod telemetry;

pub use scheduler::{run_quell_pipeline, QuellConfig, QuellReport, SlotMetric};
pub use telemetry::{generate_synthetic_telemetry, load_binary_trace};
