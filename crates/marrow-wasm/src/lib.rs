//! MarrowWasm — Deterministic Wasmtime AOT Execution Engine for 6G O-RAN dApps.

pub mod config;
pub mod engine;
pub mod epoch;
pub mod pool;

pub use config::MarrowConfig;
pub use engine::{MarrowEngine, MarrowError};
pub use epoch::EpochTicker;
pub use pool::{InstancePool, InvocationOutcome, TrapEvent, TrapKind};
