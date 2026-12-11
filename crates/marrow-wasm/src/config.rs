//! Configuration parameters for the MarrowWasm real-time sandbox engine.

/// Configuration for `MarrowEngine` and `InstancePool`.
#[derive(Debug, Clone)]
pub struct MarrowConfig {
    /// Number of pre-instantiated Wasm dApp instances in the object pool.
    /// Typically sized to >= max concurrent UEs / tenants per DU cell.
    pub pool_size: usize,

    /// Enable deterministic Wasmtime instruction-fuel metering.
    pub enable_fuel_metering: bool,

    /// Deterministic Wasm instruction-fuel budget per TTI invocation.
    /// Normal INT8 MLP inference consumes ~3,000–8,000 fuel units;
    /// capping at e.g. 50,000 preempts infinite loops in a few microseconds.
    pub fuel_budget: u64,

    /// Hard per-instance linear memory cap in bytes (default: 256 KiB = 4 Wasm pages).
    /// Prevents rogue `memory.grow` exhaustion attacks.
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
            enable_fuel_metering: true,
            fuel_budget: 50_000,
            max_memory_bytes: 256 * 1024, // 256 KiB (4 Wasm 64KiB pages)
            use_pooling_allocator: true,
            enable_epoch_interruption: false,
            epoch_deadline_ticks: 4, // 4 * 50 us = 200 us hard wall-clock cap
        }
    }
}
