//! What the real-time thread allocates, measured with a counting global allocator.
//!
//! 1. 10,000 healthy calls: no allocation and no free.
//! 2. Replacing a faulted tenant and switching generations: no allocation and no free.
//! 3. The trap itself: Wasmtime allocates a little when it reports one. The test prints how
//!    much and does not claim zero.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use ferricage_dapp_sdk::{LinkAdaptationAction, ModelScale, SlotTelemetry, STATUS_VALID};
use marrow_wasm::{
    verify_wasm_simd128, InstancePool, MarrowConfig, MarrowEngine, Recovery, TrapKind,
};
use rtrb::RingBuffer;

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static RT_THREAD_ID: AtomicUsize = AtomicUsize::new(0);
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static FREE_COUNT: AtomicU64 = AtomicU64::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

#[inline]
fn current_thread_raw_id() -> usize {
    // SAFETY: `pthread_self()` is a lock-free read of the current thread descriptor.
    #[cfg(unix)]
    unsafe {
        libc::pthread_self() as usize
    }
    #[cfg(not(unix))]
    {
        1
    }
}

fn arm_rt_alloc_counter() {
    RT_THREAD_ID.store(current_thread_raw_id(), Ordering::SeqCst);
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    FREE_COUNT.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);
}

/// (allocations, frees) since arming.
fn disarm_rt_alloc_counter() -> (u64, u64) {
    ARMED.store(false, Ordering::SeqCst);
    (ALLOC_COUNT.load(Ordering::SeqCst), FREE_COUNT.load(Ordering::SeqCst))
}

// SAFETY: Delegates directly to `std::alloc::System` while counting allocations strictly on the armed RT thread.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed)
            && current_thread_raw_id() == RT_THREAD_ID.load(Ordering::Relaxed)
        {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Valid layout passed by Rust allocator contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ARMED.load(Ordering::Relaxed)
            && current_thread_raw_id() == RT_THREAD_ID.load(Ordering::Relaxed)
        {
            FREE_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Valid pointer and layout previously returned by `System.alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Limits for tests that are not about time: 100 ms per call, so that a paused test machine
/// does not look like a slow guest.
fn patient() -> MarrowConfig {
    MarrowConfig { epoch_deadline_ticks: 2_000, ..Default::default() }
}

fn guest_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/wasm-guests")
        .join(name)
}

#[test]
fn prove_simd128_opcodes_and_3tier_and_wasi_nn_inference() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let link_wasm = guest_path("dapp_link_adapt.wasm");
    assert!(link_wasm.exists(), "Run ./scripts/build_guests.sh first");

    let bytes = std::fs::read(&link_wasm).expect("read dapp_link_adapt.wasm");
    let report = verify_wasm_simd128(&link_wasm).expect("parse wasm opcodes");
    assert!(
        report.total_simd_ops > 0,
        "Expected real Wasm SIMD128 opcodes in dapp_link_adapt.wasm, got {report:?}"
    );
    assert!(
        report.i32x4_dot_i16x8_ops > 0,
        "Expected explicit i32x4.dot_i16x8_s instructions, got {report:?}"
    );

    let cfg = MarrowConfig {
        pool_size: 2,
        spares_per_tenant: 2,
        fuel_budget: 500_000,
        ..patient()
    };
    let engine = MarrowEngine::new(cfg).expect("engine");
    let module = engine.load_wasm_bytes(&bytes).expect("load module");
    let mut pool = InstancePool::new(engine, module).expect("pool");

    let sample = SlotTelemetry {
        slot_id: 77,
        ue_id: 0,
        cqi: 12,
        harq_ack: 1,
        sinr_db: 18.5,
        sinr_avg_db: 17.0,
        bler_ewma: 0.02,
        ..Default::default()
    };

    for (scale, expected_ops) in [
        (ModelScale::Tiny, 848u32),
        (ModelScale::Medium, 8_000u32),
        (ModelScale::Large, 28_288u32),
    ] {
        let out = pool
            .invoke_slot_scaled(0, &sample, scale)
            .expect("scaled inference");
        assert_eq!(out.action.status_flags & STATUS_VALID, STATUS_VALID);
        assert_eq!(out.action.inference_ops, expected_ops);
        assert!(out.action.mcs_index <= 27);
    }

    // Verify genuine host-side WASI-NN inference over zero-copy guest slices.
    let nn_out = pool
        .invoke_wasi_nn_slot(0, &sample)
        .expect("real wasi-nn hostcall");
    assert_eq!(nn_out.action.inference_ops, 28_288);
    assert!(nn_out.action.mcs_index <= 27);
}

fn pool_of(names: &[&str], cfg: MarrowConfig) -> InstancePool {
    let engine = MarrowEngine::new(MarrowConfig { pool_size: names.len(), ..cfg }).expect("engine");
    let modules = names
        .iter()
        .map(|n| engine.load_wasm_file(guest_path(n)).expect("Run ./scripts/build_guests.sh first"))
        .collect();
    InstancePool::with_modules(engine, modules).expect("pool")
}

#[test]
fn healthy_calls_allocate_and_free_nothing() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = pool_of(&["dapp_link_adapt.wasm"; 4], patient());
    pool.warmup(16);
    let (mut ingress_tx, mut ingress_rx) = RingBuffer::<SlotTelemetry>::new(64);
    let (mut egress_tx, mut egress_rx) = RingBuffer::<LinkAdaptationAction>::new(64);

    arm_rt_alloc_counter();
    for slot in 0u64..10_000 {
        let sample = SlotTelemetry {
            slot_id: slot,
            ue_id: (slot % 4) as u32,
            cqi: ((slot % 15) + 1) as u8,
            sinr_db: -2.0 + (slot % 25) as f32,
            sinr_avg_db: 10.0,
            ..Default::default()
        };
        ingress_tx.push(sample).expect("ring push");
        let item = ingress_rx.pop().expect("ring pop");
        let outcome = pool.invoke_slot(item.ue_id as usize, &item).expect("healthy call");
        egress_tx.push(outcome.action).expect("egress push");
        egress_rx.pop().expect("egress pop");
    }
    assert_eq!(disarm_rt_alloc_counter(), (0, 0));
}

#[test]
fn recovery_allocates_and_frees_nothing_but_the_trap_does() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // The first four attacks of the hostile guest trap in Wasmtime.
    for (n, expected) in [
        (1, TrapKind::OutOfFuel),
        (2, TrapKind::MemoryOutOfBounds),
        (3, TrapKind::Unreachable),
        (4, TrapKind::StackOverflow),
    ] {
        let mut pool = pool_of(&["dapp_rogue.wasm"], patient());
        pool.warmup(16);
        let attack = SlotTelemetry { slot_id: 200 * n, ..Default::default() };
        arm_rt_alloc_counter();
        let trap = pool.invoke_slot(0, &attack);
        let in_trap = disarm_rt_alloc_counter();
        assert_eq!(trap.expect_err("must trap").kind, expected);

        arm_rt_alloc_counter();
        let recovery = pool.recover_tenant(0);
        let in_recovery = disarm_rt_alloc_counter();
        assert!(matches!(recovery, Recovery::Replaced { .. }));
        assert_eq!(in_recovery, (0, 0));
        println!("{expected:?}: Wasmtime made {} allocations and {} frees while trapping", in_trap.0, in_trap.1);
    }
}

#[test]
fn a_generation_swap_allocates_and_frees_nothing() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = pool_of(&["dapp_link_adapt.wasm"; 4], patient());
    let beam = pool.engine().load_wasm_file(guest_path("dapp_beam_tracker.wasm")).expect("module");
    let staged = pool.prepare_generation(vec![beam; 4], 2).expect("prepare");
    pool.commit_generation(staged).expect("commit");
    let sample = SlotTelemetry { slot_id: 1, prev_beam_idx: 22, ..Default::default() };
    for slot in 0u64..2_000 {
        if slot == 500 {
            arm_rt_alloc_counter();
            let swapped = pool.poll_generation_swap();
            assert_eq!(disarm_rt_alloc_counter(), (0, 0));
            assert_eq!(swapped.expect("a generation was waiting").0, 2);
        }
        pool.invoke_slot((slot % 4) as usize, &sample).expect("every call is answered");
    }
    assert_eq!(pool.active_generation(), 2);
}

#[test]
fn the_wall_clock_alone_stops_an_infinite_loop() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = MarrowConfig { enable_fuel_metering: false, ..patient() };
    let mut pool = pool_of(&["dapp_rogue.wasm"], cfg);
    assert_eq!(pool.invoke_slot(0, &SlotTelemetry::default()).expect("healthy").fuel_consumed, 0);
    let attack = SlotTelemetry { slot_id: 200, ..Default::default() };
    assert_eq!(pool.invoke_slot(0, &attack).unwrap_err().kind, TrapKind::EpochDeadline);
}

#[test]
fn prove_heterogeneous_beam_dapp_and_live_wasm_kpis() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let link_wasm = guest_path("dapp_link_adapt.wasm");
    let beam_wasm = guest_path("dapp_beam_tracker.wasm");
    let cfg = MarrowConfig {
        pool_size: 4,
        spares_per_tenant: 2,
        enable_fuel_metering: true,
        fuel_budget: 250_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        ..patient()
    };
    let engine = MarrowEngine::new(cfg).expect("engine init");
    let link_mod = engine.load_wasm_file(&link_wasm).expect("load link wasm");
    let beam_mod = engine.load_wasm_file(&beam_wasm).expect("load beam wasm");
    let mut pool = InstancePool::new(engine, link_mod).expect("pool init");
    // Mount standalone mmWave beam-tracker binary onto tenants 2 and 3.
    pool.mount_module_at(2, &beam_mod).expect("mount beam 2");
    pool.mount_module_at(3, &beam_mod).expect("mount beam 3");

    for slot in 0u64..1000 {
        let la_tel = SlotTelemetry {
            slot_id: slot,
            ue_id: (slot % 2) as u32,
            cqi: 12,
            sinr_db: 18.0,
            sinr_avg_db: 17.5,
            harq_ack: 1,
            bler_ewma: 0.02,
            ..Default::default()
        };
        let la_out = pool
            .invoke_slot(la_tel.ue_id as usize, &la_tel)
            .expect("link adaptation dApp");
        assert!(la_out.action.mcs_index <= 27);

        let beam_tel = SlotTelemetry {
            slot_id: slot,
            ue_id: 2 + (slot % 2) as u32,
            cqi: 10,
            sinr_db: 14.0,
            sinr_avg_db: 15.5,
            prev_beam_idx: (slot % 64) as u8,
            ..Default::default()
        };
        let beam_out = pool
            .invoke_beam_slot(beam_tel.ue_id as usize, &beam_tel)
            .expect("mmWave beam tracker dApp");
        assert!(beam_out.action.beam_index < 64);
        assert!(beam_out.fuel_consumed > 0 && beam_out.fuel_consumed < 5_000);
    }
}
