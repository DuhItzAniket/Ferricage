//! MarrowWasm — Deterministic Wasmtime 51 AOT Execution Engine for 6G O-RAN dApps.

pub mod component_host;
pub mod config;
pub mod engine;
pub mod epoch;
pub mod pool;
pub mod simd_verify;
pub mod wasi_nn_hook;

pub use component_host::ComponentHost;
pub use config::MarrowConfig;
pub use engine::{MarrowEngine, MarrowError};
pub use epoch::EpochTicker;
pub use pool::{
    AttackVector, InstancePool, InvocationOutcome, StagedGeneration, SwapOutcome, TrapEvent,
    TrapKind,
};
pub use simd_verify::{verify_wasm_simd128, SimdVerificationReport};
pub use wasi_nn_hook::{
    register_wasi_nn_hostcall, WASI_NN_ERR_BAD_LEN, WASI_NN_ERR_BOUNDS, WASI_NN_ERR_NO_MEM,
    WASI_NN_OK,
};
