//! Pre-instantiated Wasmtime instance object pool for zero-allocation hot-path execution.
//!
//! All `Store`, `Instance`, `Memory`, and `TypedFunc` handles are allocated once during
//! DU initialization. Per-TTI invocations perform zero heap allocations and copy `SlotTelemetry`
//! and `LinkAdaptationAction` directly into/out of Wasm linear memory.

use std::time::Instant;

use ferricage_dapp_sdk::{LinkAdaptationAction, SlotTelemetry};
use wasmtime::{Memory, Module, Store, StoreLimits, StoreLimitsBuilder, Trap, TypedFunc};

use crate::engine::{MarrowEngine, MarrowError};

/// Per-store host state enforcing strict linear-memory bounds.
pub struct HostState {
    pub limits: StoreLimits,
    pub tenant_id: usize,
}

/// Classification of sandbox traps caught on the real-time path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapKind {
    /// Deterministic fuel exhaustion (e.g., rogue infinite loop).
    OutOfFuel,
    /// Out-of-bounds linear memory read/write.
    MemoryOutOfBounds,
    /// Guest executed `unreachable` (panic or denied `memory.grow`).
    Unreachable,
    /// Epoch deadline exceeded.
    EpochDeadline,
    /// Other Wasmtime trap.
    Other,
}

/// Successful per-TTI invocation result (stack-allocated, zero heap allocations).
#[derive(Debug, Clone, Copy)]
pub struct InvocationOutcome {
    pub action: LinkAdaptationAction,
    pub fuel_consumed: u64,
}

/// Trap event returned when a sandboxed dApp misbehaves.
#[derive(Debug, Clone, Copy)]
pub struct TrapEvent {
    pub slot_idx: usize,
    pub kind: TrapKind,
    pub fuel_consumed: u64,
}

type MarshaledFn = TypedFunc<(u64, u32, u32, u32, f32, f32, f32, f32, f32, u32, u32), u32>;

/// Single pre-instantiated Wasm dApp instance bound to a dedicated `Store`.
struct PooledInstance {
    store: Store<HostState>,
    memory: Memory,
    infer_fn: TypedFunc<(), i32>,
    infer_beam_fn: Option<TypedFunc<(), i32>>,
    infer_marshaled_fn: Option<MarshaledFn>,
    telemetry_ptr: usize,
    action_ptr: usize,
    fault_count: u64,
}

impl PooledInstance {
    fn instantiate(
        engine: &MarrowEngine,
        module: &Module,
        tenant_id: usize,
    ) -> Result<Self, MarrowError> {
        let limits = StoreLimitsBuilder::new()
            .memory_size(engine.config().max_memory_bytes)
            .instances(1)
            .tables(1)
            .build();

        let mut store = Store::new(engine.engine(), HostState { limits, tenant_id });
        store.limiter(|state| &mut state.limits);
        // Grant initial fuel & epoch ticks for querying mailbox pointers during startup.
        if engine.config().enable_fuel_metering {
            store
                .set_fuel(10_000)
                .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
        }
        if engine.config().enable_epoch_interruption {
            store.set_epoch_deadline(100);
        }

        let instance = wasmtime::Instance::new(&mut store, module, &[])
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or(MarrowError::MissingExport("memory"))?;

        let tel_ptr_fn = instance
            .get_typed_func::<(), u32>(&mut store, "ferricage_telemetry_ptr")
            .map_err(|_| MarrowError::MissingExport("ferricage_telemetry_ptr"))?;
        let act_ptr_fn = instance
            .get_typed_func::<(), u32>(&mut store, "ferricage_action_ptr")
            .map_err(|_| MarrowError::MissingExport("ferricage_action_ptr"))?;

        let telemetry_ptr = tel_ptr_fn
            .call(&mut store, ())
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))? as usize;
        let action_ptr = act_ptr_fn
            .call(&mut store, ())
            .map_err(|e| MarrowError::Wasmtime(e.to_string()))? as usize;

        // Validate that both mailbox regions fit inside initial linear memory.
        let mem_len = memory.data_size(&store);
        if telemetry_ptr + 64 > mem_len || action_ptr + 32 > mem_len {
            return Err(MarrowError::InvalidMemoryOffset);
        }

        let infer_fn = instance
            .get_typed_func::<(), i32>(&mut store, "infer_slot")
            .map_err(|_| MarrowError::MissingExport("infer_slot"))?;
        let infer_beam_fn = instance
            .get_typed_func::<(), i32>(&mut store, "infer_beam_slot")
            .ok();
        let infer_marshaled_fn = instance
            .get_typed_func::<(u64, u32, u32, u32, f32, f32, f32, f32, f32, u32, u32), u32>(
                &mut store,
                "infer_slot_marshaled",
            )
            .ok();

        Ok(Self {
            store,
            memory,
            infer_fn,
            infer_beam_fn,
            infer_marshaled_fn,
            telemetry_ptr,
            action_ptr,
            fault_count: 0,
        })
    }
}

/// Pre-allocated pool of Wasmtime instances for deterministic zero-allocation TTI execution.
pub struct InstancePool {
    engine: MarrowEngine,
    module: Module,
    instances: Vec<PooledInstance>,
    fuel_metering: bool,
    fuel_budget: u64,
    epoch_interruption: bool,
    epoch_deadline_ticks: u64,
}

impl InstancePool {
    /// Pre-allocate `config.pool_size` Wasmtime instances ahead of the real-time loop.
    pub fn new(engine: MarrowEngine, module: Module) -> Result<Self, MarrowError> {
        let pool_size = engine.config().pool_size;
        let fuel_metering = engine.config().enable_fuel_metering;
        let fuel_budget = engine.config().fuel_budget;
        let epoch_interruption = engine.config().enable_epoch_interruption;
        let epoch_deadline_ticks = engine.config().epoch_deadline_ticks;
        let mut instances = Vec::with_capacity(pool_size);
        for tenant_id in 0..pool_size {
            instances.push(PooledInstance::instantiate(&engine, &module, tenant_id)?);
        }
        Ok(Self {
            engine,
            module,
            instances,
            fuel_metering,
            fuel_budget,
            epoch_interruption,
            epoch_deadline_ticks,
        })
    }

    /// Touch all pre-allocated Wasm linear-memory pages and warm CPU instruction caches
    /// before entering the real-time TTI measurement window.
    pub fn warmup(&mut self, iterations_per_slot: usize) {
        let sample = SlotTelemetry::default();
        for slot_idx in 0..self.instances.len() {
            for _ in 0..iterations_per_slot {
                let _ = self.invoke_slot(slot_idx, &sample);
            }
        }
    }

    /// Number of pre-allocated sandbox instances in the pool.
    #[inline]
    pub fn pool_size(&self) -> usize {
        self.instances.len()
    }

    /// Configured fuel budget per TTI invocation.
    #[inline]
    pub fn fuel_budget(&self) -> u64 {
        self.fuel_budget
    }

    /// Total linear memory bytes currently mapped across all pooled instances.
    pub fn total_linear_memory_bytes(&self) -> usize {
        self.instances
            .iter()
            .map(|inst| inst.memory.data_size(&inst.store))
            .sum()
    }

    /// Total faults observed on a given pool slot.
    #[inline]
    pub fn slot_fault_count(&self, slot_idx: usize) -> u64 {
        self.instances.get(slot_idx).map_or(0, |i| i.fault_count)
    }

    /// Zero-allocation hot-path invocation of a sandboxed AI dApp for a single UE slot.
    ///
    /// Writes `SlotTelemetry` directly into Wasm linear memory, executes `infer_slot()`
    /// under strict fuel metering (and/or epoch deadline), and reads
    /// `LinkAdaptationAction` back out.
    #[inline]
    pub fn invoke_slot(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let inst = &mut self.instances[slot_idx];

        // Reset deterministic fuel budget and/or epoch deadline for this TTI (O(1), zero heap allocs).
        if self.fuel_metering {
            let _ = inst.store.set_fuel(self.fuel_budget);
        }
        if self.epoch_interruption {
            inst.store.set_epoch_deadline(self.epoch_deadline_ticks);
        }

        // Zero-copy write of 64-byte SlotTelemetry into pre-resolved guest mailbox.
        let mem_mut = inst.memory.data_mut(&mut inst.store);
        let t_ptr = inst.telemetry_ptr;
        mem_mut[t_ptr..t_ptr + 64].copy_from_slice(telemetry.as_bytes());

        // Execute sandboxed INT8 MLP policy.
        match inst.infer_fn.call(&mut inst.store, ()) {
            Ok(_rc) => {
                let fuel_consumed = if self.fuel_metering {
                    let remaining = inst.store.get_fuel().unwrap_or(0);
                    self.fuel_budget.saturating_sub(remaining)
                } else {
                    0
                };

                // Zero-copy read of 32-byte LinkAdaptationAction from guest mailbox.
                let mut action_bytes = [0u8; 32];
                let mem = inst.memory.data(&inst.store);
                let a_ptr = inst.action_ptr;
                action_bytes.copy_from_slice(&mem[a_ptr..a_ptr + 32]);

                Ok(InvocationOutcome {
                    action: LinkAdaptationAction::from_bytes(&action_bytes),
                    fuel_consumed,
                })
            }
            Err(err) => {
                inst.fault_count += 1;
                let fuel_consumed = if self.fuel_metering {
                    let remaining = inst.store.get_fuel().unwrap_or(0);
                    self.fuel_budget.saturating_sub(remaining)
                } else {
                    0
                };

                let kind = if let Some(trap) = err.downcast_ref::<Trap>() {
                    match trap {
                        Trap::OutOfFuel => TrapKind::OutOfFuel,
                        Trap::MemoryOutOfBounds => TrapKind::MemoryOutOfBounds,
                        Trap::UnreachableCodeReached => TrapKind::Unreachable,
                        Trap::Interrupt => TrapKind::EpochDeadline,
                        _ => TrapKind::Other,
                    }
                } else {
                    TrapKind::Other
                };

                Err(TrapEvent {
                    slot_idx,
                    kind,
                    fuel_consumed,
                })
            }
        }
    }

    /// Zero-allocation hot-path invocation of the secondary mmWave 64-beam predictive tracker dApp.
    #[inline]
    pub fn invoke_beam_slot(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let inst = &mut self.instances[slot_idx];
        let beam_fn = match inst.infer_beam_fn {
            Some(ref f) => f.clone(),
            None => {
                return Err(TrapEvent {
                    slot_idx,
                    kind: TrapKind::Other,
                    fuel_consumed: 0,
                });
            }
        };

        if self.fuel_metering {
            let _ = inst.store.set_fuel(self.fuel_budget);
        }
        if self.epoch_interruption {
            inst.store.set_epoch_deadline(self.epoch_deadline_ticks);
        }

        let mem_mut = inst.memory.data_mut(&mut inst.store);
        let t_ptr = inst.telemetry_ptr;
        mem_mut[t_ptr..t_ptr + 64].copy_from_slice(telemetry.as_bytes());

        match beam_fn.call(&mut inst.store, ()) {
            Ok(_rc) => {
                let fuel_consumed = if self.fuel_metering {
                    let remaining = inst.store.get_fuel().unwrap_or(0);
                    self.fuel_budget.saturating_sub(remaining)
                } else {
                    0
                };
                let mut action_bytes = [0u8; 32];
                let mem = inst.memory.data(&inst.store);
                let a_ptr = inst.action_ptr;
                action_bytes.copy_from_slice(&mem[a_ptr..a_ptr + 32]);
                Ok(InvocationOutcome {
                    action: LinkAdaptationAction::from_bytes(&action_bytes),
                    fuel_consumed,
                })
            }
            Err(_) => Err(TrapEvent {
                slot_idx,
                kind: TrapKind::Other,
                fuel_consumed: 0,
            }),
        }
    }

    /// Scalar-marshaled invocation (WASI-P2 / Component-Model style ABI ablation).
    #[inline]
    pub fn invoke_slot_marshaled(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<u32, TrapEvent> {
        let inst = &mut self.instances[slot_idx];
        let func = match inst.infer_marshaled_fn {
            Some(ref f) => f.clone(),
            None => {
                return Err(TrapEvent {
                    slot_idx,
                    kind: TrapKind::Other,
                    fuel_consumed: 0,
                });
            }
        };
        if self.fuel_metering {
            let _ = inst.store.set_fuel(self.fuel_budget);
        }
        func.call(
            &mut inst.store,
            (
                telemetry.slot_id,
                telemetry.ue_id,
                telemetry.cqi as u32,
                telemetry.harq_ack as u32,
                telemetry.sinr_db,
                telemetry.sinr_avg_db,
                telemetry.doppler_hz,
                telemetry.bler_ewma,
                telemetry.prb_utilization,
                telemetry.prev_mcs as u32,
                telemetry.prev_beam_idx as u32,
            ),
        )
        .map_err(|_| TrapEvent {
            slot_idx,
            kind: TrapKind::Other,
            fuel_consumed: 0,
        })
    }

    /// Isolate and cleanly re-instantiate a trapped dApp slot from the pre-compiled AOT module.
    ///
    /// Returns the exact fault-recovery duration in nanoseconds.
    pub fn recover_instance(&mut self, slot_idx: usize) -> Result<u64, MarrowError> {
        if slot_idx >= self.instances.len() {
            return Err(MarrowError::InvalidPoolSlot {
                index: slot_idx,
                pool_size: self.instances.len(),
            });
        }
        let prev_faults = self.instances[slot_idx].fault_count;
        let t0 = Instant::now();
        let mut fresh = PooledInstance::instantiate(&self.engine, &self.module, slot_idx)?;
        fresh.fault_count = prev_faults;
        self.instances[slot_idx] = fresh;
        Ok(t0.elapsed().as_nanos() as u64)
    }
}
