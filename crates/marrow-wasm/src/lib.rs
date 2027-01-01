//! MarrowWasm: a Wasmtime pool for running untrusted radio control apps with bounded time,
//! bounded memory, host-checked answers and per-tenant recovery.

pub mod component_host;
pub mod config;
pub mod engine;
pub mod epoch;
pub mod pool;
pub mod simd_verify;
pub mod validate;
pub mod wasi_nn_hook;

pub use component_host::ComponentHost;
pub use config::MarrowConfig;
pub use engine::{MarrowEngine, MarrowError};
pub use epoch::EpochTicker;
pub use pool::{
    InstancePool, InvocationOutcome, Recovery, StagedGeneration, TenantStatus, TrapEvent, TrapKind,
};
pub use simd_verify::{verify_wasm_simd128, SimdVerificationReport};
pub use validate::{validate_output, OutputError, OutputLimits};
pub use wasi_nn_hook::{
    register_wasi_nn_hostcall, INFER_TENSOR_FUEL, WASI_NN_ERR_BAD_LEN, WASI_NN_ERR_BOUNDS,
    WASI_NN_ERR_NO_MEM, WASI_NN_OK,
};
