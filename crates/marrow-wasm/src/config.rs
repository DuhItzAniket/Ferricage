//! Sandbox limits. The defaults are the safe ones: fuel, wall clock, memory and output checks
//! are all on without any configuration.

use crate::validate::OutputLimits;

/// Configuration for `MarrowEngine` and `InstancePool`.
#[derive(Debug, Clone)]
pub struct MarrowConfig {
    /// Number of tenants, each with its own instance and its own module.
    pub pool_size: usize,

    /// Warm spare instances kept **per tenant**, built only from that tenant's module.
    pub spares_per_tenant: usize,

    /// Count guest instructions and stop the guest when `fuel_budget` is used up.
    pub enable_fuel_metering: bool,

    /// Fuel per call. Host functions also charge fuel for the work they do.
    pub fuel_budget: u64,

    /// Hard linear-memory cap per instance in bytes.
    pub max_memory_bytes: usize,

    /// Use Wasmtime's pooling allocator.
    pub use_pooling_allocator: bool,

    /// Interrupt guests on the wall clock. Needed because fuel does not measure time:
    /// one unit of fuel can be a cheap addition or a slow square root.
    pub enable_epoch_interruption: bool,

    /// Interval of the epoch clock in microseconds.
    pub epoch_tick_us: u64,

    /// Ticks a call may last. A guest is never stopped before `(ticks - 1) * epoch_tick_us`,
    /// 100 us by default. The upper end is not exact: each tick is late by the wake-up delay of
    /// the clock thread, so on a busy machine a stop can take several hundred microseconds.
    ///
    /// The clock cannot tell a slow guest from a real-time thread that the operating system
    /// paused. On a machine without a reserved core, a healthy guest is stopped now and then.
    pub epoch_deadline_ticks: u64,

    /// What a guest's answer may contain. Checked in the host after every call.
    pub output_limits: OutputLimits,

    /// Faults after which a tenant is evicted and only gets the host fallback.
    pub max_strikes: u32,

    /// Healthy calls that forgive one strike.
    pub strike_decay_calls: u32,
}

impl MarrowConfig {
    /// Wall-clock budget of one call in microseconds.
    pub fn wall_budget_us(&self) -> u64 {
        self.epoch_tick_us * self.epoch_deadline_ticks
    }
}

impl Default for MarrowConfig {
    fn default() -> Self {
        Self {
            pool_size: 16,
            spares_per_tenant: 2,
            enable_fuel_metering: true,
            fuel_budget: 250_000,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
            enable_epoch_interruption: true,
            epoch_tick_us: 50,
            epoch_deadline_ticks: 3,
            output_limits: OutputLimits::default(),
            max_strikes: 8,
            strike_decay_calls: 1_000,
        }
    }
}
