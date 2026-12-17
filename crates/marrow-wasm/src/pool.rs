//! Pre-instantiated Wasmtime 51 instance pool with Standby Hot-Spares, Off-Core Async Recycling,
//! and Zero-Drop RCU Generation Hot-Swap (`pool.rs`).
//!
//! All `Store`, `Instance`, `Memory`, and `TypedFunc` handles are pre-allocated ahead of the
//! real-time TTI loop. On the hot path:
//! - Healthy invocations perform **0 heap allocations** and copy `SlotTelemetry`/`LinkAdaptationAction`
//!   directly across the pre-resolved guest `SharedMailbox`.
//! - Fault containment (`swap_faulted_with_spare`) performs **0 heap allocations** on the RT thread:
//!   it pops a pre-warmed standby `PooledInstance` from a lock-free `rtrb` ring buffer (~150 ns)
//!   and dispatches the poisoned `Store` to an off-core `marrow-recycler` thread to drop and replenish.
//! - Live model updates (`poll_generation_swap`) swap entire double-buffered instance banks in
//!   **< 100 ns** with **0 dropped slots** and **0 RT heap allocations**.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ferricage_dapp_sdk::{LinkAdaptationAction, ModelScale, SlotTelemetry};
use rtrb::{Consumer, Producer, RingBuffer};
use wasmtime::{Engine, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, Trap, TypedFunc};

use crate::config::MarrowConfig;
use crate::engine::{MarrowEngine, MarrowError};
use crate::wasi_nn_hook::register_wasi_nn_hostcall;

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
    /// Wasm call stack overflow (infinite recursion attack).
    StackOverflow,
    /// Epoch deadline exceeded.
    EpochDeadline,
    /// Other Wasmtime trap.
    Other,
}

/// Named adversarial attack entrypoints exported by standalone `dapp_rogue.wasm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttackVector {
    /// `attack_infloop`: tight spin-loop caught deterministically by fuel metering.
    InfiniteLoop,
    /// `attack_oob_write`: out-of-bounds write to `0xFFFF_FFF0` caught by Wasm guard pages.
    OobWrite,
    /// `attack_oom_grow`: unbounded `memory.grow(64)` blocked by `StoreLimits`.
    OomGrow,
    /// `attack_stack_overflow`: deep recursion caught by Wasmtime stack guard.
    StackOverflow,
    /// `attack_hostcall_spoof`: forged linear-memory pointers passed to `ferricage_wasi_nn::infer_tensor`.
    HostcallSpoof,
}

impl AttackVector {
    pub const ALL: [AttackVector; 5] = [
        AttackVector::InfiniteLoop,
        AttackVector::OobWrite,
        AttackVector::OomGrow,
        AttackVector::StackOverflow,
        AttackVector::HostcallSpoof,
    ];

    pub fn export_name(self) -> &'static str {
        match self {
            AttackVector::InfiniteLoop => "attack_infloop",
            AttackVector::OobWrite => "attack_oob_write",
            AttackVector::OomGrow => "attack_oom_grow",
            AttackVector::StackOverflow => "attack_stack_overflow",
            AttackVector::HostcallSpoof => "attack_hostcall_spoof",
        }
    }

    pub fn index(self) -> usize {
        match self {
            AttackVector::InfiniteLoop => 0,
            AttackVector::OobWrite => 1,
            AttackVector::OomGrow => 2,
            AttackVector::StackOverflow => 3,
            AttackVector::HostcallSpoof => 4,
        }
    }
}

/// Successful per-TTI invocation result (stack-allocated, zero heap allocations).
#[derive(Debug, Clone, Copy)]
pub struct InvocationOutcome {
    pub action: LinkAdaptationAction,
    pub fuel_consumed: u64,
    pub return_code: i32,
}

/// Trap event returned when a sandboxed dApp misbehaves.
#[derive(Debug, Clone, Copy)]
pub struct TrapEvent {
    pub slot_idx: usize,
    pub kind: TrapKind,
    pub fuel_consumed: u64,
}

/// Telemetry returned by `swap_faulted_with_spare`.
#[derive(Debug, Clone, Copy)]
pub struct SwapOutcome {
    pub swap_ns: u64,
    /// `true` if served from the pre-warmed lock-free spare ring (0 RT heap allocations);
    /// `false` if the spare ring was temporarily drained and fell back to inline instantiation.
    pub from_spare_pool: bool,
}

/// Control-plane pre-warmed generation bank ready for zero-drop RCU atomic swap.
pub struct StagedGeneration {
    generation: u64,
    instances: Vec<PooledInstance>,
    module: Module,
}

enum RetireJob {
    Recycle {
        slot_idx: usize,
        poisoned: Box<PooledInstance>,
    },
    RetireBank {
        old_instances: Vec<PooledInstance>,
        new_module: Module,
    },
    Shutdown,
}

/// Single pre-instantiated Wasm dApp instance bound to a dedicated `Store`.
pub(crate) struct PooledInstance {
    store: Store<HostState>,
    memory: Memory,
    infer_fn: TypedFunc<(), i32>,
    infer_medium_fn: Option<TypedFunc<(), i32>>,
    infer_large_fn: Option<TypedFunc<(), i32>>,
    infer_wasi_nn_fn: Option<TypedFunc<(), i32>>,
    infer_beam_fn: Option<TypedFunc<(), i32>>,
    attack_fns: [Option<TypedFunc<(), i32>>; 5],
    telemetry_ptr: usize,
    action_ptr: usize,
    fault_count: u64,
}

impl PooledInstance {
    fn instantiate_raw(
        wt_engine: &Engine,
        config: &MarrowConfig,
        module: &Module,
        tenant_id: usize,
    ) -> Result<Self, MarrowError> {
        let limits = StoreLimitsBuilder::new()
            .memory_size(config.max_memory_bytes)
            .instances(1)
            .tables(1)
            .build();

        let mut store = Store::new(wt_engine, HostState { limits, tenant_id });
        store.limiter(|state| &mut state.limits);

        if config.enable_fuel_metering {
            store
                .set_fuel(10_000)
                .map_err(|e| MarrowError::Wasmtime(e.to_string()))?;
        }
        if config.enable_epoch_interruption {
            store.set_epoch_deadline(100);
        }

        let mut linker: Linker<HostState> = Linker::new(wt_engine);
        register_wasi_nn_hostcall(&mut linker)?;

        let instance = linker
            .instantiate(&mut store, module)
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

        let mem_len = memory.data_size(&store);
        if telemetry_ptr + 64 > mem_len || action_ptr + 32 > mem_len {
            return Err(MarrowError::InvalidMemoryOffset);
        }

        let infer_fn = instance
            .get_typed_func::<(), i32>(&mut store, "infer_slot")
            .map_err(|_| MarrowError::MissingExport("infer_slot"))?;
        let infer_medium_fn = instance
            .get_typed_func::<(), i32>(&mut store, "infer_slot_medium")
            .ok();
        let infer_large_fn = instance
            .get_typed_func::<(), i32>(&mut store, "infer_slot_large")
            .ok();
        let infer_wasi_nn_fn = instance
            .get_typed_func::<(), i32>(&mut store, "infer_slot_wasi_nn")
            .ok();
        let infer_beam_fn = instance
            .get_typed_func::<(), i32>(&mut store, "infer_beam_slot")
            .ok();

        let attack_fns = [
            instance.get_typed_func::<(), i32>(&mut store, "attack_infloop").ok(),
            instance.get_typed_func::<(), i32>(&mut store, "attack_oob_write").ok(),
            instance.get_typed_func::<(), i32>(&mut store, "attack_oom_grow").ok(),
            instance.get_typed_func::<(), i32>(&mut store, "attack_stack_overflow").ok(),
            instance.get_typed_func::<(), i32>(&mut store, "attack_hostcall_spoof").ok(),
        ];

        Ok(Self {
            store,
            memory,
            infer_fn,
            infer_medium_fn,
            infer_large_fn,
            infer_wasi_nn_fn,
            infer_beam_fn,
            attack_fns,
            telemetry_ptr,
            action_ptr,
            fault_count: 0,
        })
    }
}

fn classify_trap(err: &wasmtime::Error) -> TrapKind {
    if let Some(trap) = err.downcast_ref::<Trap>() {
        match trap {
            Trap::OutOfFuel => TrapKind::OutOfFuel,
            Trap::MemoryOutOfBounds => TrapKind::MemoryOutOfBounds,
            Trap::UnreachableCodeReached => TrapKind::Unreachable,
            Trap::StackOverflow => TrapKind::StackOverflow,
            Trap::Interrupt => TrapKind::EpochDeadline,
            _ => TrapKind::Other,
        }
    } else {
        TrapKind::Other
    }
}

/// Pre-allocated pool of Wasmtime 51 instances with standby hot-spares, off-core async recycler,
/// and zero-drop RCU generation hot-swap.
pub struct InstancePool {
    engine: MarrowEngine,
    module: Module,
    instances: Vec<PooledInstance>,
    /// Pre-warmed standby instances produced by the off-core recycler thread (popped on RT path).
    spare_rx: Consumer<Box<PooledInstance>>,
    /// Lock-free channel sending poisoned instances / retired banks to the off-core recycler thread.
    retire_tx: Producer<RetireJob>,
    /// Lock-free RCU channel for zero-drop control-plane generation swaps.
    rcu_tx: Producer<StagedGeneration>,
    rcu_rx: Consumer<StagedGeneration>,
    /// Background recycler thread handle and stop flag.
    recycler_stop: Arc<AtomicBool>,
    recycler_handle: Option<JoinHandle<()>>,
    /// Active generation counter (starts at 1).
    active_generation: u64,
    /// Counters for telemetry.
    spare_swap_hits: u64,
    spare_swap_misses: u64,
    /// Cached config fields for zero-indirection hot path.
    fuel_metering: bool,
    fuel_budget: u64,
    epoch_interruption: bool,
    epoch_deadline_ticks: u64,
}

impl InstancePool {
    /// Pre-allocate `config.pool_size` active instances and `config.spare_pool_size` hot standby
    /// instances, and spawn the off-core `marrow-recycler` thread.
    pub fn new(engine: MarrowEngine, module: Module) -> Result<Self, MarrowError> {
        Self::build_pool(engine, module, None, 0)
    }

    /// Pre-allocate a heterogeneous multi-tenant pool where `rogue_slot` runs an independent
    /// untrusted module (e.g., `dapp_rogue.wasm`) while all other slots run `benign_module`
    /// (e.g., `dapp_link_adapt.wasm`), with hot standby spares pre-warmed for the rogue tenant
    /// so repeated multi-vector fault storms exercise zero-alloc O(1) spare swaps.
    pub fn new_with_rogue_slot(
        engine: MarrowEngine,
        benign_module: Module,
        rogue_module: Module,
        rogue_slot: usize,
    ) -> Result<Self, MarrowError> {
        Self::build_pool(engine, benign_module, Some(rogue_module), rogue_slot)
    }

    fn build_pool(
        engine: MarrowEngine,
        benign_module: Module,
        rogue_module: Option<Module>,
        rogue_slot: usize,
    ) -> Result<Self, MarrowError> {
        let cfg = engine.config().clone();
        let pool_size = cfg.pool_size.max(1);
        let spare_count = cfg.spare_pool_size.max(2);
        let rogue_idx = rogue_slot % pool_size;

        let mut instances = Vec::with_capacity(pool_size);
        for tenant_id in 0..pool_size {
            let slot_mod = match (&rogue_module, tenant_id == rogue_idx) {
                (Some(rm), true) => rm,
                _ => &benign_module,
            };
            instances.push(PooledInstance::instantiate_raw(
                engine.engine(),
                &cfg,
                slot_mod,
                tenant_id,
            )?);
        }

        let spare_module = rogue_module.clone().unwrap_or_else(|| benign_module.clone());
        let spare_cap = (spare_count * 2).max(16);
        let (mut spare_tx, spare_rx) = RingBuffer::<Box<PooledInstance>>::new(spare_cap);
        for s in 0..spare_count {
            let spare = Box::new(PooledInstance::instantiate_raw(
                engine.engine(),
                &cfg,
                &spare_module,
                10_000 + s,
            )?);
            let _ = spare_tx.push(spare);
        }

        let retire_cap = (spare_count * 2 + 16).max(32);
        let (retire_tx, mut retire_rx) = RingBuffer::<RetireJob>::new(retire_cap);
        let (rcu_tx, rcu_rx) = RingBuffer::<StagedGeneration>::new(8);

        let recycler_stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&recycler_stop);
        let wt_engine = engine.engine().clone();
        let mut active_module = spare_module;
        let recycler_cfg = cfg.clone();

        let recycler_handle = thread::Builder::new()
            .name("marrow-recycler".to_string())
            .spawn(move || {
                while !stop_clone.load(Ordering::Relaxed) {
                    let mut did_work = false;
                    while let Ok(job) = retire_rx.pop() {
                        did_work = true;
                        match job {
                            RetireJob::Recycle { slot_idx, poisoned } => {
                                // Drop the poisoned Store/Memory completely off the RT core first
                                // so its pooling-allocator slot is reclaimed before instantiating.
                                drop(poisoned);
                                if let Ok(fresh) = PooledInstance::instantiate_raw(
                                    &wt_engine,
                                    &recycler_cfg,
                                    &active_module,
                                    slot_idx,
                                ) {
                                    let _ = spare_tx.push(Box::new(fresh));
                                }
                            }
                            RetireJob::RetireBank {
                                old_instances,
                                new_module,
                            } => {
                                drop(old_instances);
                                active_module = new_module;
                                // Top up spare ring up to `spare_count` if slots are available.
                                while spare_tx.slots() > spare_cap.saturating_sub(spare_count) {
                                    if let Ok(fresh) = PooledInstance::instantiate_raw(
                                        &wt_engine,
                                        &recycler_cfg,
                                        &active_module,
                                        20_000,
                                    ) {
                                        if spare_tx.push(Box::new(fresh)).is_err() {
                                            break;
                                        }
                                    } else {
                                        break;
                                    }
                                }
                            }
                            RetireJob::Shutdown => return,
                        }
                    }
                    if !did_work {
                        thread::park_timeout(std::time::Duration::from_millis(2));
                    }
                }
            })
            .map_err(|e| MarrowError::Wasmtime(format!("failed to spawn recycler thread: {e}")))?;

        Ok(Self {
            engine,
            module: benign_module,
            instances,
            spare_rx,
            retire_tx,
            rcu_tx,
            rcu_rx,
            recycler_stop,
            recycler_handle: Some(recycler_handle),
            active_generation: 1,
            spare_swap_hits: 0,
            spare_swap_misses: 0,
            fuel_metering: cfg.enable_fuel_metering,
            fuel_budget: cfg.fuel_budget,
            epoch_interruption: cfg.enable_epoch_interruption,
            epoch_deadline_ticks: cfg.epoch_deadline_ticks,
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

    /// Mount an independent untrusted `.wasm` module (e.g., `dapp_rogue.wasm` or
    /// `dapp_beam_tracker.wasm`) into a specific tenant slot without disturbing adjacent slots.
    pub fn mount_module_at(
        &mut self,
        slot_idx: usize,
        module: &Module,
    ) -> Result<(), MarrowError> {
        if slot_idx >= self.instances.len() {
            return Err(MarrowError::InvalidPoolSlot {
                index: slot_idx,
                pool_size: self.instances.len(),
            });
        }
        let fresh = PooledInstance::instantiate_raw(
            self.engine.engine(),
            self.engine.config(),
            module,
            slot_idx,
        )?;
        self.instances[slot_idx] = fresh;
        Ok(())
    }

    /// Number of active sandbox instances in the pool.
    #[inline]
    pub fn pool_size(&self) -> usize {
        self.instances.len()
    }

    /// Current active RCU generation counter.
    #[inline]
    pub fn active_generation(&self) -> u64 {
        self.active_generation
    }

    /// Number of faults recovered via the O(1) zero-alloc standby spare pool.
    #[inline]
    pub fn spare_swap_hits(&self) -> u64 {
        self.spare_swap_hits
    }

    /// Number of faults that fell back to synchronous instantiation because spares were drained.
    #[inline]
    pub fn spare_swap_misses(&self) -> u64 {
        self.spare_swap_misses
    }

    /// Number of pre-warmed standby spares currently ready in the lock-free ring.
    #[inline]
    pub fn available_spares(&self) -> usize {
        self.spare_rx.slots()
    }

    /// Configured fuel budget per TTI invocation.
    #[inline]
    pub fn fuel_budget(&self) -> u64 {
        self.fuel_budget
    }

    /// Reference to the underlying `MarrowEngine`.
    #[inline]
    pub fn engine(&self) -> &MarrowEngine {
        &self.engine
    }

    /// Total linear memory bytes currently mapped across all active pooled instances.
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

    /// Helper executing a chosen `TypedFunc<(), i32>` with fuel/epoch bounds and zero-copy mailbox I/O.
    #[inline]
    fn execute_mailbox_fn(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
        func: TypedFunc<(), i32>,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let inst = &mut self.instances[slot_idx];

        if self.fuel_metering {
            let _ = inst.store.set_fuel(self.fuel_budget);
        }
        if self.epoch_interruption {
            inst.store.set_epoch_deadline(self.epoch_deadline_ticks);
        }

        let mem_mut = inst.memory.data_mut(&mut inst.store);
        let t_ptr = inst.telemetry_ptr;
        mem_mut[t_ptr..t_ptr + 64].copy_from_slice(telemetry.as_bytes());

        match func.call(&mut inst.store, ()) {
            Ok(rc) => {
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
                    return_code: rc,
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
                Err(TrapEvent {
                    slot_idx,
                    kind: classify_trap(&err),
                    fuel_consumed,
                })
            }
        }
    }

    /// Zero-allocation hot-path invocation of the default (`Tiny`) link-adaptation policy.
    #[inline]
    pub fn invoke_slot(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let func = self.instances[slot_idx].infer_fn.clone();
        self.execute_mailbox_fn(slot_idx, telemetry, func)
    }

    /// Zero-allocation hot-path invocation selecting Tiny (848 MACs), Medium (8,000 MACs),
    /// or Large (28,288 MACs) explicit SIMD128 guest policy tiers.
    #[inline]
    pub fn invoke_slot_scaled(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
        scale: ModelScale,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let inst = &self.instances[slot_idx];
        let func = match scale {
            ModelScale::Tiny => Some(inst.infer_fn.clone()),
            ModelScale::Medium => inst.infer_medium_fn.clone(),
            ModelScale::Large => inst.infer_large_fn.clone(),
        };
        match func {
            Some(f) => self.execute_mailbox_fn(slot_idx, telemetry, f),
            None => Err(TrapEvent {
                slot_idx,
                kind: TrapKind::Other,
                fuel_consumed: 0,
            }),
        }
    }

    /// Zero-allocation invocation of `infer_slot_wasi_nn()`, which delegates Large-tier
    /// 28,288-MAC inference to the bounded host-side `ferricage_wasi_nn::infer_tensor` engine.
    #[inline]
    pub fn invoke_wasi_nn_slot(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let func = match self.instances[slot_idx].infer_wasi_nn_fn.clone() {
            Some(f) => f,
            None => {
                return Err(TrapEvent {
                    slot_idx,
                    kind: TrapKind::Other,
                    fuel_consumed: 0,
                });
            }
        };
        self.execute_mailbox_fn(slot_idx, telemetry, func)
    }

    /// Zero-allocation invocation of the mmWave 64-beam tracker entrypoint (`infer_beam_slot` or `infer_slot`).
    #[inline]
    pub fn invoke_beam_slot(
        &mut self,
        slot_idx: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let func = self.instances[slot_idx]
            .infer_beam_fn
            .clone()
            .unwrap_or_else(|| self.instances[slot_idx].infer_fn.clone());
        self.execute_mailbox_fn(slot_idx, telemetry, func)
    }

    /// Invoke a named adversarial attack exported by a mounted `dapp_rogue.wasm` module.
    #[inline]
    pub fn invoke_named_attack(
        &mut self,
        slot_idx: usize,
        attack: AttackVector,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let func = match self.instances[slot_idx].attack_fns[attack.index()].clone() {
            Some(f) => f,
            None => {
                return Err(TrapEvent {
                    slot_idx,
                    kind: TrapKind::Other,
                    fuel_consumed: 0,
                });
            }
        };
        self.execute_mailbox_fn(slot_idx, telemetry, func)
    }

    /// **v2.0 Zero-Allocation Sub-Microsecond Fault Recovery:**
    ///
    /// Atomically pops a pre-warmed standby `PooledInstance` from the lock-free `rtrb` ring,
    /// swaps it into `slot_idx` in O(1) time (~150 ns, **0 RT heap allocations**), and pushes
    /// the poisoned `Store` to the off-core `marrow-recycler` thread for asynchronous teardown
    /// and replenishment.
    #[inline]
    pub fn swap_faulted_with_spare(&mut self, slot_idx: usize) -> Result<SwapOutcome, MarrowError> {
        if slot_idx >= self.instances.len() {
            return Err(MarrowError::InvalidPoolSlot {
                index: slot_idx,
                pool_size: self.instances.len(),
            });
        }

        let t0 = Instant::now();
        if let Ok(mut boxed_fresh) = self.spare_rx.pop() {
            let prev_faults = self.instances[slot_idx].fault_count;
            boxed_fresh.fault_count = prev_faults;

            // Swap the contents in-place inside the pre-allocated Box (ZERO heap allocation!).
            core::mem::swap(&mut self.instances[slot_idx], boxed_fresh.as_mut());
            // `boxed_fresh` now holds the poisoned instance; ship it off-core (zero syscalls on RT thread!).
            let _ = self.retire_tx.push(RetireJob::Recycle {
                slot_idx,
                poisoned: boxed_fresh,
            });
            self.spare_swap_hits += 1;
            return Ok(SwapOutcome {
                swap_ns: t0.elapsed().as_nanos() as u64,
                from_spare_pool: true,
            });
        }

        // Graceful fallback if a sustained fault storm temporarily drains all standby spares.
        self.spare_swap_misses += 1;
        let prev_faults = self.instances[slot_idx].fault_count;
        let mut fresh = PooledInstance::instantiate_raw(
            self.engine.engine(),
            self.engine.config(),
            &self.module,
            slot_idx,
        )?;
        fresh.fault_count = prev_faults;
        self.instances[slot_idx] = fresh;
        Ok(SwapOutcome {
            swap_ns: t0.elapsed().as_nanos() as u64,
            from_spare_pool: false,
        })
    }

    /// Legacy v1.x synchronous inline re-instantiation (retained for direct ablation against
    /// `swap_faulted_with_spare`).
    pub fn recover_instance(&mut self, slot_idx: usize) -> Result<u64, MarrowError> {
        if slot_idx >= self.instances.len() {
            return Err(MarrowError::InvalidPoolSlot {
                index: slot_idx,
                pool_size: self.instances.len(),
            });
        }
        let prev_faults = self.instances[slot_idx].fault_count;
        let t0 = Instant::now();
        let mut fresh = PooledInstance::instantiate_raw(
            self.engine.engine(),
            self.engine.config(),
            &self.module,
            slot_idx,
        )?;
        fresh.fault_count = prev_faults;
        self.instances[slot_idx] = fresh;
        Ok(t0.elapsed().as_nanos() as u64)
    }

    /// Control-plane operation: pre-instantiate a full replacement bank for a new dApp generation.
    pub fn prepare_generation_bank(
        &self,
        new_module: &Module,
        generation: u64,
    ) -> Result<StagedGeneration, MarrowError> {
        let pool_size = self.instances.len();
        let mut bank = Vec::with_capacity(pool_size);
        for tenant_id in 0..pool_size {
            bank.push(PooledInstance::instantiate_raw(
                self.engine.engine(),
                self.engine.config(),
                new_module,
                tenant_id,
            )?);
        }
        Ok(StagedGeneration {
            generation,
            instances: bank,
            module: new_module.clone(),
        })
    }

    /// Control-plane operation: publish a pre-warmed generation bank to the RT thread via lock-free RCU ring.
    pub fn commit_generation_bank(&mut self, bank: StagedGeneration) -> Result<(), MarrowError> {
        self.rcu_tx
            .push(bank)
            .map_err(|_| MarrowError::Wasmtime("RCU generation staging ring is full".to_string()))
    }

    /// **RT Hot-Path Zero-Drop Live RCU Swap:**
    ///
    /// Performs a single lock-free `rtrb::Consumer::pop()`. If a new generation is staged,
    /// performs an O(1) `Vec` pointer swap (**0 RT heap allocations**, **< 100 ns**) and retires
    /// the previous generation bank to the off-core `marrow-recycler` thread.
    #[inline]
    pub fn poll_generation_swap(&mut self) -> Option<(u64, u64)> {
        let mut staged = self.rcu_rx.pop().ok()?;
        let t0 = Instant::now();
        core::mem::swap(&mut self.instances, &mut staged.instances);
        self.module = staged.module.clone();
        self.active_generation = staged.generation;
        let swap_ns = t0.elapsed().as_nanos() as u64;

        // Ship old generation bank off-core for destruction so Drop never runs on the RT thread.
        let _ = self.retire_tx.push(RetireJob::RetireBank {
            old_instances: staged.instances,
            new_module: staged.module,
        });
        if let Some(ref h) = self.recycler_handle {
            h.thread().unpark();
        }

        Some((self.active_generation, swap_ns))
    }
}

impl Drop for InstancePool {
    fn drop(&mut self) {
        self.recycler_stop.store(true, Ordering::SeqCst);
        let _ = self.retire_tx.push(RetireJob::Shutdown);
        if let Some(handle) = self.recycler_handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}
