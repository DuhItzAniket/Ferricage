//! Configuration parameters for the MarrowWasm real-time sandbox engine.

/// Configuration for `MarrowEngine` and `InstancePool`.
#[derive(Debug, Clone)]
pub struct MarrowConfig {
    /// Number of active pre-instantiated Wasm dApp instances in the object pool.
    pub pool_size: usize,

    /// Number of pre-warmed hot-standby spare instances for zero-alloc `< 300 ns` fault swaps.
    pub spare_pool_size: usize,

    /// Enable deterministic Wasmtime instruction-fuel metering.
    pub enable_fuel_metering: bool,

    /// Deterministic Wasm instruction-fuel budget per TTI invocation.
    pub fuel_budget: u64,

    /// Hard per-instance linear memory cap in bytes (default: 256 KiB = 4 Wasm pages).
    pub max_memory_bytes: usize,

    /// Enable Wasmtime's pre-allocated pooling allocator for deterministic memory layout.
    pub use_pooling_allocator: bool,

    /// Enable Wasmtime epoch interruption in addition to (or instead of) fuel metering.
    pub enable_epoch_interruption: bool,

    /// Number of epoch ticks allowed per TTI invocation when epoch interruption is enabled.
    pub epoch_deadline_ticks: u64,
}

impl Default for MarrowConfig {
    fn default() -> Self {
        Self {
            pool_size: 16,
            spare_pool_size: 8,
            enable_fuel_metering: true,
            fuel_budget: 250_000,
            max_memory_bytes: 256 * 1024, // 256 KiB (4 Wasm 64KiB pages)
            use_pooling_allocator: true,
            enable_epoch_interruption: false,
            epoch_deadline_ticks: 4,
        }
    }
}
