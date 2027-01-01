//! The tenant pool: one instance per tenant, spares built only from that tenant's own module,
//! a strike count with eviction, and off-thread teardown and replenishment.
//!
//! The thread that calls `invoke_*` and `recover_tenant` is called the real-time thread. On it,
//! this module allocates nothing and never instantiates a guest. (Wasmtime itself allocates a
//! little when it reports a trap.) Every `Ok` outcome has passed the host's output checks.
//!
//! Life of a tenant:
//!
//! ```text
//! Ready --fault or refused answer--> Faulted --recover_tenant--> Ready          (spare was there)
//!                                                           \--> AwaitingSpare  (none left yet)
//!                                                           \--> Evicted        (too many strikes)
//! ```
//!
//! While a tenant is not `Ready` its calls return at once and the caller uses the host fallback.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ferricage_dapp_sdk::{LinkAdaptationAction, ModelScale, SlotTelemetry};
use rtrb::{Consumer, Producer, RingBuffer};
use wasmtime::{Engine, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, Trap, TypedFunc};

use crate::config::MarrowConfig;
use crate::engine::{MarrowEngine, MarrowError};
use crate::epoch::{become_housekeeping_thread, thread_cpu_time};
use crate::validate::{validate_output, OutputError};
use crate::wasi_nn_hook::register_wasi_nn_hostcall;

/// Host-side state of one instance.
pub struct HostState {
    pub limits: StoreLimits,
    pub tenant_id: usize,
    /// When the current call must be over. Host functions refuse to start after this.
    pub deadline: Option<Instant>,
    /// Pointers this instance passed to host functions that the host refused.
    pub hostcall_rejections: u64,
}

/// Why a call produced no usable answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapKind {
    OutOfFuel,
    MemoryOutOfBounds,
    /// `unreachable`: a guest panic, or a guest that gave up after a refused `memory.grow`.
    Unreachable,
    StackOverflow,
    /// The wall-clock budget ran out.
    EpochDeadline,
    /// The wall-clock budget ran out, but the operating system had paused this thread for at
    /// least as long since `begin_slot`. The guest is replaced and gets no strike.
    HostPaused,
    /// Another Wasmtime trap.
    Other,
    /// The guest returned, but the host refused its answer.
    InvalidOutput(OutputError),
    /// The tenant's module has no such entry point. Not counted as a fault.
    MissingExport,
    /// The tenant is waiting for a spare. The guest did not run.
    AwaitingSpare,
    /// The tenant was evicted. The guest did not run.
    Evicted,
}

impl TrapKind {
    /// `true` if the guest misbehaved, `false` if it was never run.
    pub fn is_fault(self) -> bool {
        !matches!(self, Self::MissingExport | Self::AwaitingSpare | Self::Evicted)
    }
}

/// A successful call. `action` has passed the host's checks.
#[derive(Debug, Clone, Copy)]
pub struct InvocationOutcome {
    pub action: LinkAdaptationAction,
    pub fuel_consumed: u64,
}

/// A call without a usable answer. The caller must use the host fallback.
#[derive(Debug, Clone, Copy)]
pub struct TrapEvent {
    pub tenant: usize,
    pub kind: TrapKind,
    pub fuel_consumed: u64,
}

/// What `recover_tenant` did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recovery {
    /// A warm spare of the same module took over.
    Replaced { swap_ns: u64 },
    /// No spare is ready; calls return the fallback until the recycler delivers one.
    AwaitingSpare,
    /// The tenant reached the strike limit.
    Evicted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TenantStatus {
    Ready,
    Faulted,
    AwaitingSpare,
    Evicted,
}

/// Real-time bookkeeping of one tenant.
struct Tenant {
    status: TenantStatus,
    strikes: u32,
    healthy_streak: u32,
    total_faults: u64,
    /// Spares carry the version they were built from; a spare of an older version is not used.
    version: u64,
    spares: Consumer<Box<PooledInstance>>,
}

/// A full set of new instances, prepared off the real-time thread, one module per tenant.
pub struct StagedGeneration {
    generation: u64,
    version: u64,
    instances: Vec<Option<Box<PooledInstance>>>,
    modules: Vec<Module>,
}

/// Work for the recycler thread.
enum RetireJob {
    Drop(Box<PooledInstance>),
    Evict { tenant: usize, instance: Option<Box<PooledInstance>> },
    SetModule { tenant: usize, module: Module, version: u64, old: Option<Box<PooledInstance>> },
    SetBank { modules: Vec<Module>, version: u64, old: Vec<Option<Box<PooledInstance>>> },
}

type Entry = TypedFunc<(), i32>;

pub(crate) struct PooledInstance {
    store: Store<HostState>,
    memory: Memory,
    version: u64,
    infer: Entry,
    infer_medium: Option<Entry>,
    infer_large: Option<Entry>,
    infer_hostcall: Option<Entry>,
    infer_beam: Option<Entry>,
    telemetry_ptr: usize,
    action_ptr: usize,
}

impl PooledInstance {
    /// Runs guest code (a start function and two getters), so it is fuelled and time-limited too.
    fn instantiate(
        engine: &Engine,
        config: &MarrowConfig,
        module: &Module,
        tenant_id: usize,
        version: u64,
    ) -> Result<Box<Self>, MarrowError> {
        let wasm = |e: wasmtime::Error| MarrowError::Wasmtime(e.to_string());
        let limits = StoreLimitsBuilder::new()
            .memory_size(config.max_memory_bytes)
            .instances(1)
            .tables(1)
            .build();
        let mut store = Store::new(
            engine,
            HostState { limits, tenant_id, deadline: None, hostcall_rejections: 0 },
        );
        store.limiter(|state| &mut state.limits);
        if config.enable_fuel_metering {
            store.set_fuel(10_000).map_err(wasm)?;
        }
        if config.enable_epoch_interruption {
            store.set_epoch_deadline(100);
        }

        let mut linker: Linker<HostState> = Linker::new(engine);
        register_wasi_nn_hostcall(&mut linker)?;
        let instance = linker.instantiate(&mut store, module).map_err(wasm)?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or(MarrowError::MissingExport("memory"))?;

        let mut offset = |name: &'static str| -> Result<usize, MarrowError> {
            let f = instance
                .get_typed_func::<(), u32>(&mut store, name)
                .map_err(|_| MarrowError::MissingExport(name))?;
            Ok(f.call(&mut store, ()).map_err(wasm)? as usize)
        };
        let telemetry_ptr = offset("ferricage_telemetry_ptr")?;
        let action_ptr = offset("ferricage_action_ptr")?;
        // Guest memory never shrinks, so checking once is enough.
        let mem_len = memory.data_size(&store);
        if telemetry_ptr + 64 > mem_len || action_ptr + 32 > mem_len {
            return Err(MarrowError::InvalidMemoryOffset);
        }

        let mut entry = |name: &str| instance.get_typed_func::<(), i32>(&mut store, name).ok();
        let infer = entry("infer_slot").ok_or(MarrowError::MissingExport("infer_slot"))?;
        let infer_medium = entry("infer_slot_medium");
        let infer_large = entry("infer_slot_large");
        let infer_hostcall = entry("infer_slot_wasi_nn");
        let infer_beam = entry("infer_beam_slot");
        Ok(Box::new(Self {
            store,
            memory,
            version,
            infer,
            infer_medium,
            infer_large,
            infer_hostcall,
            infer_beam,
            telemetry_ptr,
            action_ptr,
        }))
    }
}

fn classify_trap(err: &wasmtime::Error) -> TrapKind {
    match err.downcast_ref::<Trap>() {
        Some(Trap::OutOfFuel) => TrapKind::OutOfFuel,
        Some(Trap::MemoryOutOfBounds) => TrapKind::MemoryOutOfBounds,
        Some(Trap::UnreachableCodeReached) => TrapKind::Unreachable,
        Some(Trap::StackOverflow) => TrapKind::StackOverflow,
        Some(Trap::Interrupt) => TrapKind::EpochDeadline,
        _ => TrapKind::Other,
    }
}

/// The pool. See the module documentation.
pub struct InstancePool {
    engine: MarrowEngine,
    instances: Vec<Option<Box<PooledInstance>>>,
    tenants: Vec<Tenant>,
    retire_tx: Producer<RetireJob>,
    staged_tx: Producer<StagedGeneration>,
    staged_rx: Consumer<StagedGeneration>,
    recycler_stop: Arc<AtomicBool>,
    recycler_handle: Option<JoinHandle<()>>,
    respawn_failures: Arc<AtomicU64>,
    active_generation: u64,
    last_version: u64,
    hostcall_rejections: u64,
    wall_budget: Option<Duration>,
    /// A pause this long explains a wall-clock stop by itself.
    excusing_pause: Duration,
    /// Wall time and thread CPU time at `begin_slot`.
    slot_begin: Option<(Instant, Duration)>,
}

impl InstancePool {
    /// A pool in which every tenant runs the same module.
    pub fn new(engine: MarrowEngine, module: Module) -> Result<Self, MarrowError> {
        let n = engine.config().pool_size.max(1);
        Self::with_modules(engine, vec![module; n])
    }

    /// A pool with one module per tenant. `modules.len()` must equal `pool_size`.
    pub fn with_modules(engine: MarrowEngine, modules: Vec<Module>) -> Result<Self, MarrowError> {
        let cfg = engine.config().clone();
        let n = cfg.pool_size.max(1);
        if modules.len() != n {
            return Err(MarrowError::WrongModuleCount { expected: n, got: modules.len() });
        }
        let version = 1;

        let mut instances = Vec::with_capacity(n);
        let mut tenants = Vec::with_capacity(n);
        let mut spare_txs = Vec::with_capacity(n);
        for (id, module) in modules.iter().enumerate() {
            let build = || PooledInstance::instantiate(engine.engine(), &cfg, module, id, version);
            instances.push(Some(build()?));
            let (mut tx, rx) = RingBuffer::new(cfg.spares_per_tenant.max(1));
            for _ in 0..cfg.spares_per_tenant.max(1) {
                let _ = tx.push(build()?);
            }
            spare_txs.push(tx);
            tenants.push(Tenant {
                status: TenantStatus::Ready,
                strikes: 0,
                healthy_streak: 0,
                total_faults: 0,
                version,
                spares: rx,
            });
        }

        // Large enough for every instance that can exist at once, so the real-time thread
        // never finds it full and never has to tear a store down itself.
        let (retire_tx, retire_rx) = RingBuffer::new(n * (cfg.spares_per_tenant + 4) + 32);
        let (staged_tx, staged_rx) = RingBuffer::new(1);
        let recycler_stop = Arc::new(AtomicBool::new(false));
        let respawn_failures = Arc::new(AtomicU64::new(0));
        let recycler = Recycler {
            engine: engine.engine().clone(),
            cfg: cfg.clone(),
            spare_txs,
            plan: modules.into_iter().map(|m| Some((m, version))).collect(),
            retire_rx,
            stop: Arc::clone(&recycler_stop),
            failures: Arc::clone(&respawn_failures),
        };
        let recycler_handle = thread::Builder::new()
            .name("marrow-recycler".to_string())
            .spawn(move || recycler.run())?;

        Ok(Self {
            engine,
            instances,
            tenants,
            retire_tx,
            staged_tx,
            staged_rx,
            recycler_stop,
            recycler_handle: Some(recycler_handle),
            respawn_failures,
            active_generation: 1,
            last_version: version,
            hostcall_rejections: 0,
            wall_budget: cfg
                .enable_epoch_interruption
                .then(|| Duration::from_micros(cfg.wall_budget_us())),
            excusing_pause: Duration::from_micros(cfg.epoch_tick_us * cfg.epoch_deadline_ticks.saturating_sub(1)),
            slot_begin: None,
        })
    }

    /// Real-time thread, at the start of each slot and after any waiting: note the time, so that
    /// a guest is not blamed for a pause of this thread. Without this call every wall-clock stop
    /// counts as the guest's fault. It costs one system call.
    ///
    /// Pauses by a hypervisor are invisible to the operating system and are still blamed on the
    /// guest. A guest that overruns in the same slot as a real pause is wrongly excused.
    #[inline]
    pub fn begin_slot(&mut self) {
        self.slot_begin = thread_cpu_time().map(|cpu| (Instant::now(), cpu));
    }

    fn was_paused(&self) -> bool {
        let (Some((wall, cpu)), Some(cpu_now)) = (self.slot_begin, thread_cpu_time()) else {
            return false;
        };
        wall.elapsed().saturating_sub(cpu_now.saturating_sub(cpu)) >= self.excusing_pause
    }

    /// Touch memory and warm caches before measuring. Strikes earned here count.
    pub fn warmup(&mut self, calls_per_tenant: usize) {
        for tenant in 0..self.instances.len() {
            for _ in 0..calls_per_tenant {
                let _ = self.invoke_slot(tenant, &SlotTelemetry::default());
            }
        }
    }

    /// Control plane: give one tenant a new module. Clears its strikes and any eviction.
    pub fn mount_module_at(&mut self, tenant: usize, module: &Module) -> Result<(), MarrowError> {
        self.check_index(tenant)?;
        self.last_version += 1;
        let version = self.last_version;
        let fresh =
            PooledInstance::instantiate(self.engine.engine(), self.engine.config(), module, tenant, version)?;
        let old = self.instances[tenant].replace(fresh);
        self.reset_tenant(tenant, version);
        self.retire(RetireJob::SetModule { tenant, module: module.clone(), version, old });
        Ok(())
    }

    fn reset_tenant(&mut self, tenant: usize, version: u64) {
        let t = &mut self.tenants[tenant];
        t.status = TenantStatus::Ready;
        t.strikes = 0;
        t.healthy_streak = 0;
        t.version = version;
    }

    fn check_index(&self, index: usize) -> Result<(), MarrowError> {
        let pool_size = self.instances.len();
        if index < pool_size {
            Ok(())
        } else {
            Err(MarrowError::InvalidPoolSlot { index, pool_size })
        }
    }

    #[inline]
    fn retire(&mut self, job: RetireJob) {
        // Cannot be full, see `with_modules`. If it ever were, the store would be dropped here.
        let pushed = self.retire_tx.push(job).is_ok();
        debug_assert!(pushed, "retire ring is sized for every instance");
    }

    #[inline]
    pub fn pool_size(&self) -> usize {
        self.instances.len()
    }

    #[inline]
    pub fn active_generation(&self) -> u64 {
        self.active_generation
    }

    pub fn tenant_status(&self, tenant: usize) -> TenantStatus {
        self.tenants[tenant].status
    }

    pub fn tenant_strikes(&self, tenant: usize) -> u32 {
        self.tenants[tenant].strikes
    }

    pub fn tenant_faults(&self, tenant: usize) -> u64 {
        self.tenants[tenant].total_faults
    }

    pub fn evicted_tenants(&self) -> usize {
        self.tenants.iter().filter(|t| t.status == TenantStatus::Evicted).count()
    }

    /// Spares ready for this tenant.
    pub fn available_spares(&self, tenant: usize) -> usize {
        self.tenants[tenant].spares.slots()
    }

    /// Times the recycler could not build a spare.
    pub fn respawn_failures(&self) -> u64 {
        self.respawn_failures.load(Ordering::Relaxed)
    }

    /// Guest pointers refused by host functions.
    pub fn hostcall_rejections(&self) -> u64 {
        self.hostcall_rejections
    }

    #[inline]
    pub fn fuel_budget(&self) -> u64 {
        self.engine.config().fuel_budget
    }

    #[inline]
    pub fn engine(&self) -> &MarrowEngine {
        &self.engine
    }

    /// Guest linear memory of the active instances. Excludes spares and the runtime itself.
    pub fn total_linear_memory_bytes(&self) -> usize {
        self.instances.iter().flatten().map(|i| i.memory.data_size(&i.store)).sum()
    }

    #[inline]
    fn call(
        &mut self,
        tenant: usize,
        telemetry: &SlotTelemetry,
        pick: impl FnOnce(&PooledInstance) -> Option<Entry>,
    ) -> Result<InvocationOutcome, TrapEvent> {
        let refuse = |kind| TrapEvent { tenant, kind, fuel_consumed: 0 };
        match self.tenants[tenant].status {
            TenantStatus::Ready => {}
            TenantStatus::Evicted => return Err(refuse(TrapKind::Evicted)),
            // A faulted instance is never run again, even if the caller forgot to recover it.
            TenantStatus::Faulted => match self.recover_tenant(tenant) {
                Recovery::Replaced { .. } => {}
                Recovery::AwaitingSpare => return Err(refuse(TrapKind::AwaitingSpare)),
                Recovery::Evicted => return Err(refuse(TrapKind::Evicted)),
            },
            TenantStatus::AwaitingSpare => {
                if !self.install_spare(tenant) {
                    return Err(refuse(TrapKind::AwaitingSpare));
                }
            }
        }
        let Some(inst) = self.instances[tenant].as_deref_mut() else {
            return Err(refuse(TrapKind::AwaitingSpare));
        };
        let Some(func) = pick(inst) else {
            return Err(refuse(TrapKind::MissingExport));
        };

        let cfg = self.engine.config();
        if cfg.enable_fuel_metering {
            let _ = inst.store.set_fuel(cfg.fuel_budget);
        }
        if let Some(budget) = self.wall_budget {
            inst.store.set_epoch_deadline(cfg.epoch_deadline_ticks);
            inst.store.data_mut().deadline = Some(Instant::now() + budget);
        }

        let t_ptr = inst.telemetry_ptr;
        inst.memory.data_mut(&mut inst.store)[t_ptr..t_ptr + 64].copy_from_slice(telemetry.as_bytes());

        let called = func.call(&mut inst.store, ());
        let fuel_consumed = if cfg.enable_fuel_metering {
            cfg.fuel_budget.saturating_sub(inst.store.get_fuel().unwrap_or(0))
        } else {
            0
        };
        self.hostcall_rejections += std::mem::take(&mut inst.store.data_mut().hostcall_rejections);

        let result = match called {
            Ok(return_code) => {
                let mut bytes = [0u8; 32];
                let a_ptr = inst.action_ptr;
                bytes.copy_from_slice(&inst.memory.data(&inst.store)[a_ptr..a_ptr + 32]);
                let answer = LinkAdaptationAction::from_bytes(&bytes);
                validate_output(return_code, &answer, telemetry, &cfg.output_limits)
                    .map_err(TrapKind::InvalidOutput)
            }
            Err(err) => Err(classify_trap(&err)),
        };
        let result = match result {
            Err(TrapKind::EpochDeadline) if self.was_paused() => Err(TrapKind::HostPaused),
            other => other,
        };

        let decay = self.engine.config().strike_decay_calls;
        let t = &mut self.tenants[tenant];
        match result {
            Ok(action) => {
                if t.strikes > 0 {
                    t.healthy_streak += 1;
                    if t.healthy_streak >= decay {
                        t.healthy_streak = 0;
                        t.strikes -= 1;
                    }
                }
                Ok(InvocationOutcome { action, fuel_consumed })
            }
            Err(kind) => {
                t.status = TenantStatus::Faulted;
                if kind != TrapKind::HostPaused {
                    t.strikes += 1;
                    t.healthy_streak = 0;
                    t.total_faults += 1;
                }
                Err(TrapEvent { tenant, kind, fuel_consumed })
            }
        }
    }

    /// Run a tenant's `infer_slot`.
    #[inline]
    pub fn invoke_slot(
        &mut self,
        tenant: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        self.call(tenant, telemetry, |i| Some(i.infer.clone()))
    }

    /// Run the real policy (`Tiny`) or one of the two larger synthetic loads.
    #[inline]
    pub fn invoke_slot_scaled(
        &mut self,
        tenant: usize,
        telemetry: &SlotTelemetry,
        scale: ModelScale,
    ) -> Result<InvocationOutcome, TrapEvent> {
        self.call(tenant, telemetry, |i| match scale {
            ModelScale::Tiny => Some(i.infer.clone()),
            ModelScale::Medium => i.infer_medium.clone(),
            ModelScale::Large => i.infer_large.clone(),
        })
    }

    /// Run `infer_slot_wasi_nn`, which does its work inside a host function.
    #[inline]
    pub fn invoke_wasi_nn_slot(
        &mut self,
        tenant: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        self.call(tenant, telemetry, |i| i.infer_hostcall.clone())
    }

    /// Run `infer_beam_slot`, or `infer_slot` if the module has no separate beam entry point.
    #[inline]
    pub fn invoke_beam_slot(
        &mut self,
        tenant: usize,
        telemetry: &SlotTelemetry,
    ) -> Result<InvocationOutcome, TrapEvent> {
        self.call(tenant, telemetry, |i| Some(i.infer_beam.clone().unwrap_or_else(|| i.infer.clone())))
    }

    /// Replace a faulted instance with a warm spare of the same module, or evict the tenant.
    /// Does nothing for a tenant that is not faulted.
    #[inline]
    pub fn recover_tenant(&mut self, tenant: usize) -> Recovery {
        match self.tenants[tenant].status {
            TenantStatus::Ready => return Recovery::Replaced { swap_ns: 0 },
            TenantStatus::Evicted => return Recovery::Evicted,
            TenantStatus::Faulted | TenantStatus::AwaitingSpare => {}
        }
        let t0 = Instant::now();
        let poisoned = self.instances[tenant].take();
        if self.tenants[tenant].strikes >= self.engine.config().max_strikes {
            self.tenants[tenant].status = TenantStatus::Evicted;
            self.retire(RetireJob::Evict { tenant, instance: poisoned });
            return Recovery::Evicted;
        }
        if let Some(p) = poisoned {
            self.retire(RetireJob::Drop(p));
        }
        if self.install_spare(tenant) {
            Recovery::Replaced { swap_ns: t0.elapsed().as_nanos() as u64 }
        } else {
            Recovery::AwaitingSpare
        }
    }

    /// Take the next spare of the tenant's current module. Spares of an older module are discarded.
    #[inline]
    fn install_spare(&mut self, tenant: usize) -> bool {
        while let Ok(spare) = self.tenants[tenant].spares.pop() {
            if spare.version == self.tenants[tenant].version {
                debug_assert_eq!(spare.store.data().tenant_id, tenant);
                self.instances[tenant] = Some(spare);
                self.tenants[tenant].status = TenantStatus::Ready;
                return true;
            }
            self.retire(RetireJob::Drop(spare));
        }
        self.tenants[tenant].status = TenantStatus::AwaitingSpare;
        false
    }

    /// Control plane: build instances of `modules[i]` for every tenant `i`, off the slot path.
    pub fn prepare_generation(
        &mut self,
        modules: Vec<Module>,
        generation: u64,
    ) -> Result<StagedGeneration, MarrowError> {
        let n = self.instances.len();
        if modules.len() != n {
            return Err(MarrowError::WrongModuleCount { expected: n, got: modules.len() });
        }
        self.last_version += 1;
        let version = self.last_version;
        let (engine, cfg) = (self.engine.engine(), self.engine.config());
        let instances = modules
            .iter()
            .enumerate()
            .map(|(id, m)| PooledInstance::instantiate(engine, cfg, m, id, version).map(Some))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(StagedGeneration { generation, version, instances, modules })
    }

    /// Control plane: queue a prepared generation. Only one may wait at a time.
    pub fn commit_generation(&mut self, staged: StagedGeneration) -> Result<(), MarrowError> {
        self.staged_tx
            .push(staged)
            .map_err(|_| MarrowError::Wasmtime("a generation is already waiting".to_string()))
    }

    /// Real-time thread, between slots: switch to the queued generation if there is one.
    /// Returns the new generation number and the time the whole switch took.
    #[inline]
    pub fn poll_generation_swap(&mut self) -> Option<(u64, u64)> {
        if self.staged_rx.is_empty() {
            return None;
        }
        let t0 = Instant::now();
        let staged = self.staged_rx.pop().ok()?;
        let old = std::mem::replace(&mut self.instances, staged.instances);
        for tenant in 0..self.tenants.len() {
            self.reset_tenant(tenant, staged.version);
        }
        self.active_generation = staged.generation;
        self.retire(RetireJob::SetBank { modules: staged.modules, version: staged.version, old });
        Some((self.active_generation, t0.elapsed().as_nanos() as u64))
    }
}

impl Drop for InstancePool {
    fn drop(&mut self) {
        self.recycler_stop.store(true, Ordering::Release);
        if let Some(handle) = self.recycler_handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

/// Background thread that tears old instances down and keeps every tenant's spares topped up.
struct Recycler {
    engine: Engine,
    cfg: MarrowConfig,
    spare_txs: Vec<Producer<Box<PooledInstance>>>,
    /// The module each tenant's spares are built from; `None` once evicted.
    plan: Vec<Option<(Module, u64)>>,
    retire_rx: Consumer<RetireJob>,
    stop: Arc<AtomicBool>,
    failures: Arc<AtomicU64>,
}

impl Recycler {
    /// The real-time thread does not wake this thread, because waking costs it a system call.
    /// A tenant that has used all its spares therefore waits up to about this long.
    const POLL: Duration = Duration::from_micros(500);

    fn run(mut self) {
        become_housekeeping_thread();
        while !self.stop.load(Ordering::Acquire) {
            while let Ok(job) = self.retire_rx.pop() {
                match job {
                    RetireJob::Drop(instance) => drop(instance),
                    RetireJob::Evict { tenant, instance } => {
                        drop(instance);
                        self.plan[tenant] = None;
                    }
                    RetireJob::SetModule { tenant, module, version, old } => {
                        drop(old);
                        self.plan[tenant] = Some((module, version));
                    }
                    RetireJob::SetBank { modules, version, old } => {
                        drop(old);
                        self.plan = modules.into_iter().map(|m| Some((m, version))).collect();
                    }
                }
            }
            self.top_up();
            thread::park_timeout(Self::POLL);
        }
    }

    fn top_up(&mut self) {
        for (tenant, tx) in self.spare_txs.iter_mut().enumerate() {
            let Some((module, version)) = &self.plan[tenant] else { continue };
            while !tx.is_full() && !self.stop.load(Ordering::Relaxed) {
                match PooledInstance::instantiate(&self.engine, &self.cfg, module, tenant, *version) {
                    Ok(spare) => {
                        let _ = tx.push(spare);
                    }
                    Err(_) => {
                        self.failures.fetch_add(1, Ordering::Relaxed);
                        break; // try again on the next round
                    }
                }
            }
        }
    }
}
