//! Wasmtime 51 AOT engine wrapper with pooling allocator, fuel metering, and `.cwasm` serialization.

use std::path::Path;
use thiserror::Error;
use wasmtime::{Config, Engine, InstanceAllocationStrategy, Module, OptLevel, PoolingAllocationConfig};

use crate::config::MarrowConfig;
use crate::epoch::EpochTicker;
use crate::validate::OutputError;

#[derive(Debug, Error)]
pub enum MarrowError {
    #[error("wasmtime engine/compilation error: {0}")]
    Wasmtime(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("missing required guest export `{0}`")]
    MissingExport(&'static str),
    #[error("pool slot index {index} out of bounds (pool size {pool_size})")]
    InvalidPoolSlot { index: usize, pool_size: usize },
    #[error("invalid linear memory offset in guest mailbox")]
    InvalidMemoryOffset,
    #[error("expected {expected} modules, one per tenant, got {got}")]
    WrongModuleCount { expected: usize, got: usize },
    #[error("host refused the guest's answer: {0:?}")]
    InvalidOutput(OutputError),
}

/// Core Wasmtime 51 engine configured for deterministic, low-jitter 6G DU execution.
pub struct MarrowEngine {
    engine: Engine,
    config: MarrowConfig,
    /// Owned by the engine so that epoch interruption can never be enabled without a clock.
    _ticker: Option<EpochTicker>,
}

impl MarrowEngine {
    /// Construct a new `MarrowEngine` with fuel metering, SIMD128, and optional pooling allocator.
    pub fn new(config: MarrowConfig) -> Result<Self, MarrowError> {
        let mut wt_cfg = Config::new();
        wt_cfg.consume_fuel(config.enable_fuel_metering);
        wt_cfg.epoch_interruption(config.enable_epoch_interruption);
        wt_cfg.wasm_simd(true);
        wt_cfg.wasm_bulk_memory(true);
        wt_cfg.cranelift_opt_level(OptLevel::Speed);
        wt_cfg.parallel_compilation(true);
        wt_cfg.max_wasm_stack(64 * 1024);

        if config.use_pooling_allocator {
            let mut pool_cfg = PoolingAllocationConfig::default();
            // Per tenant: the active instance, its spares, one staged bank, one retiring bank,
            // and one faulted instance waiting for teardown.
            let slots = (config.pool_size.max(1) * (config.spares_per_tenant + 4) + 32) as u32;
            pool_cfg.total_core_instances(slots);
            pool_cfg.total_memories(slots);
            pool_cfg.total_tables(slots);
            pool_cfg.max_memories_per_module(1);
            pool_cfg.max_tables_per_module(1);
            pool_cfg.max_memory_size(config.max_memory_bytes.max(256 * 1024));
            wt_cfg.allocation_strategy(InstanceAllocationStrategy::Pooling(pool_cfg));
        }

        let engine = Engine::new(&wt_cfg).map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
        let _ticker = if config.enable_epoch_interruption {
            Some(EpochTicker::start(engine.clone(), config.epoch_tick_us)?)
        } else {
            None
        };
        Ok(Self { engine, config, _ticker })
    }

    /// Reference to the underlying `wasmtime::Engine`.
    #[inline]
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Reference to the `MarrowConfig`.
    #[inline]
    pub fn config(&self) -> &MarrowConfig {
        &self.config
    }

    /// Ahead-of-Time (AOT) compile a `.wasm` binary to a native `.cwasm` artifact on disk.
    pub fn precompile_to_cwasm(
        &self,
        wasm_path: impl AsRef<Path>,
        cwasm_path: impl AsRef<Path>,
    ) -> Result<usize, MarrowError> {
        let wasm_bytes = std::fs::read(wasm_path)?;
        let serialized = self
            .engine
            .precompile_module(&wasm_bytes)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
        let len = serialized.len();
        std::fs::write(cwasm_path, &serialized)?;
        Ok(len)
    }

    /// Load a pre-compiled AOT `.cwasm` module from disk.
    ///
    /// # Safety
    /// The `.cwasm` file must have been produced by a trusted `MarrowEngine` with matching
    /// Wasmtime version and target architecture.
    pub unsafe fn load_cwasm(&self, cwasm_path: impl AsRef<Path>) -> Result<Module, MarrowError> {
        // SAFETY: Caller guarantees the `.cwasm` artifact was produced by a matching trusted engine.
        unsafe { Module::deserialize_file(&self.engine, cwasm_path) }
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))
    }

    /// Compile a `.wasm` file directly in memory (Cranelift).
    pub fn load_wasm_file(&self, wasm_path: impl AsRef<Path>) -> Result<Module, MarrowError> {
        Module::from_file(&self.engine, wasm_path)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))
    }

    /// Compile raw `.wasm` bytes in memory.
    pub fn load_wasm_bytes(&self, wasm_bytes: &[u8]) -> Result<Module, MarrowError> {
        Module::new(&self.engine, wasm_bytes)
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))
    }
}
