//! MarrowWasm — Deterministic Wasmtime AOT Execution Engine for 6G O-RAN dApps.

pub mod config;
pub mod engine;
pub mod epoch;
pub mod pool;
pub mod wasi_nn_hook;

pub use config::MarrowConfig;
pub use engine::{MarrowEngine, MarrowError};
pub use epoch::EpochTicker;
pub use pool::{InstancePool, InvocationOutcome, TrapEvent, TrapKind};
pub use wasi_nn_hook::register_wasi_nn_hostcall;
