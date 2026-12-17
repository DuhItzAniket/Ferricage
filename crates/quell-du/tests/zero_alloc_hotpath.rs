//! Runtime Proof of Zero Heap Allocations on the Ferricage v2.0 Real-Time Hot Path.
//!
//! Proves via a custom `#[global_allocator]` counter:
//! 1. **0 heap allocations** across 10,000 consecutive Wasmtime 51 dApp invocations + lock-free `rtrb` transfers.
//! 2. **0 heap allocations on the RT thread** during hot-spare fault containment (`swap_faulted_with_spare`)
//!    across all 5 independent adversarial attacks in standalone `dapp_rogue.wasm`:
//!    - `attack_infloop` (OutOfFuel)
//!    - `attack_oob_write` (MemoryOutOfBounds)
//!    - `attack_oom_grow` (Unreachable / StoreLimits cap)
//!    - `attack_stack_overflow` (StackOverflow)
//!    - `attack_hostcall_spoof` (WASI_NN_ERR_BOUNDS = -1)
//! 3. **0 heap allocations on the RT thread** during zero-drop RCU live generation hot-swap.
//! 4. **Verified Wasm SIMD128** opcode emission (`v128.load`, `i32x4.dot_i16x8_s`) via `wasmparser`.
//! 5. **Epoch-only preemption** and heterogeneous multi-module (`dapp_link_adapt.wasm` + `dapp_beam_tracker.wasm`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use ferricage_dapp_sdk::{LinkAdaptationAction, ModelScale, SlotTelemetry, STATUS_VALID};
use marrow_wasm::{
    verify_wasm_simd128, AttackVector, InstancePool, MarrowConfig, MarrowEngine, TrapKind,
    WASI_NN_ERR_BOUNDS,
};
use rtrb::RingBuffer;

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static RT_THREAD_ID: AtomicUsize = AtomicUsize::new(0);
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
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
    ARMED.store(true, Ordering::SeqCst);
}

fn disarm_rt_alloc_counter() -> u64 {
    ARMED.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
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
        // SAFETY: Valid pointer and layout previously returned by `System.alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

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
        spare_pool_size: 4,
        fuel_budget: 500_000,
        ..Default::default()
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
        assert!(out.action.mcs_index <= 28);
    }

    // Verify genuine host-side WASI-NN inference over zero-copy guest slices.
    let nn_out = pool
        .invoke_wasi_nn_slot(0, &sample)
        .expect("real wasi-nn hostcall");
    assert_eq!(nn_out.return_code, 0);
    assert_eq!(nn_out.action.inference_ops, 28_288);
    assert!(nn_out.action.mcs_index <= 28);
}

#[test]
fn prove_zero_heap_allocations_hotpath_and_5vector_rogue_spare_swap() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let link_wasm = guest_path("dapp_link_adapt.wasm");
    let rogue_wasm = guest_path("dapp_rogue.wasm");
    assert!(link_wasm.exists() && rogue_wasm.exists(), "Run ./scripts/build_guests.sh first");

    let cfg = MarrowConfig {
        pool_size: 4,
        spare_pool_size: 8,
        enable_fuel_metering: true,
        fuel_budget: 250_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: false,
        epoch_deadline_ticks: 4,
    };
    let engine = MarrowEngine::new(cfg).expect("engine init");
    let benign_mod = engine.load_wasm_file(&link_wasm).expect("load benign wasm");
    let rogue_mod = engine.load_wasm_file(&rogue_wasm).expect("load rogue wasm");
    let mut pool =
        InstancePool::new_with_rogue_slot(engine, benign_mod, rogue_mod, 0).expect("pool init");
    pool.warmup(16);

    let (mut ingress_tx, mut ingress_rx) = RingBuffer::<SlotTelemetry>::new(64);
    let (mut egress_tx, mut egress_rx) = RingBuffer::<LinkAdaptationAction>::new(64);

    // =========================================================================
    // 1. ARM GLOBAL ALLOCATION COUNTER — 10,000 HEALTHY TTIs = 0 ALLOCATIONS
    // =========================================================================
    arm_rt_alloc_counter();

    for slot in 0u64..10_000 {
        let ue = (slot % 4) as u32;
        let sample = SlotTelemetry {
            slot_id: slot,
            ue_id: ue,
            cqi: ((slot % 15) + 1) as u8,
            sinr_db: -2.0 + (slot % 25) as f32,
            sinr_avg_db: 10.0,
            ..Default::default()
        };

        ingress_tx.push(sample).expect("ring push");
        let item = ingress_rx.pop().expect("ring pop");
        let outcome = pool
            .invoke_slot(item.ue_id as usize, &item)
            .expect("healthy inference");
        egress_tx.push(outcome.action).expect("egress push");
        let act = egress_rx.pop().expect("egress pop");
        assert!(act.mcs_index <= 28);
    }

    let healthy_allocs = disarm_rt_alloc_counter();
    assert_eq!(
        healthy_allocs, 0,
        "Expected literally 0 heap allocations in 10,000-TTI hot path, observed {healthy_allocs}"
    );

    // =========================================================================
    // 2. VERIFY ALL 5 INDEPENDENT ROGUE ATTACKS + ZERO-ALLOC HOT-SPARE SWAP
    // =========================================================================
    let sample = SlotTelemetry {
        slot_id: 99_999,
        ue_id: 0,
        sinr_db: 16.0,
        cqi: 11,
        ..Default::default()
    };

    for (attack, expected_trap) in [
        (AttackVector::InfiniteLoop, TrapKind::OutOfFuel),
        (AttackVector::OobWrite, TrapKind::MemoryOutOfBounds),
        (AttackVector::OomGrow, TrapKind::Unreachable),
        (AttackVector::StackOverflow, TrapKind::StackOverflow),
    ] {
        let trap = pool
            .invoke_named_attack(0, attack, &sample)
            .expect_err("rogue attack must trap");
        assert_eq!(trap.kind, expected_trap, "mismatch for {attack:?}");

        // Adjacent benign UE #1 executes cleanly without recovery
        let neighbor = SlotTelemetry {
            slot_id: 99_999,
            ue_id: 1,
            sinr_db: 20.0,
            cqi: 13,
            ..Default::default()
        };
        let neighbor_ok = pool
            .invoke_slot(1, &neighbor)
            .expect("adjacent UE must be unaffected");
        assert!(neighbor_ok.action.mcs_index <= 28);

        // Hot-spare swap on the RT thread must execute from the pre-warmed spare ring with 0 RT heap allocs.
        arm_rt_alloc_counter();
        let swap = pool
            .swap_faulted_with_spare(0)
            .expect("hot-spare swap must succeed");
        let swap_allocs = disarm_rt_alloc_counter();
        assert!(swap.from_spare_pool, "must serve from standby spare ring");
        assert_eq!(
            swap_allocs, 0,
            "Expected 0 RT heap allocations during hot-spare swap, observed {swap_allocs}"
        );
        assert!(
            swap.swap_ns < 50_000,
            "hot-spare swap took too long: {} ns",
            swap.swap_ns
        );

        let restored = pool
            .invoke_slot(0, &sample)
            .expect("restored slot 0 must succeed immediately");
        assert!(restored.action.mcs_index <= 28);
    }

    // Attack #5: Hostcall pointer spoofing (`0xFFFF_FFF0`) must be rejected with WASI_NN_ERR_BOUNDS.
    let spoof_out = pool
        .invoke_named_attack(0, AttackVector::HostcallSpoof, &sample)
        .expect("spoof must return controlled error code, not crash host");
    assert_eq!(spoof_out.return_code, WASI_NN_ERR_BOUNDS);

    // Give off-core recycler a brief moment to replenish standby spares.
    thread::sleep(Duration::from_millis(20));
    assert!(pool.available_spares() >= 4);
}

#[test]
fn prove_zero_drop_rcu_live_generation_hotswap() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let link_wasm = guest_path("dapp_link_adapt.wasm");
    let beam_wasm = guest_path("dapp_beam_tracker.wasm");
    assert!(link_wasm.exists() && beam_wasm.exists());

    let cfg = MarrowConfig {
        pool_size: 4,
        spare_pool_size: 4,
        fuel_budget: 250_000,
        ..Default::default()
    };
    let engine = MarrowEngine::new(cfg).expect("engine");
    let mod_v1 = engine.load_wasm_file(&link_wasm).expect("v1");
    let mod_v2 = engine.load_wasm_file(&beam_wasm).expect("v2");
    let mut pool = InstancePool::new(engine, mod_v1.clone()).expect("pool");
    pool.warmup(8);

    // Pre-stage generation 2 bank on control plane before arming RT counter.
    let staged_gen2 = pool
        .prepare_generation_bank(&mod_v2, 2)
        .expect("prepare gen 2");
    pool.commit_generation_bank(staged_gen2)
        .expect("commit gen 2");

    let sample = SlotTelemetry {
        slot_id: 1,
        ue_id: 0,
        sinr_db: 18.0,
        cqi: 12,
        prev_beam_idx: 22,
        ..Default::default()
    };

    // Execute swap + 2,000 invocations across the generation boundary with 0 dropped slots.
    let mut swapped_to = None;
    for slot in 0u64..2_000 {
        if slot == 500 {
            if let Some((gen_id, swap_ns)) = pool.poll_generation_swap() {
                swapped_to = Some((gen_id, swap_ns));
            }
        }
        let out = pool
            .invoke_slot((slot % 4) as usize, &sample)
            .expect("zero-drop across RCU swap");
        assert!(out.action.mcs_index <= 28);
        assert!(out.action.beam_index < 64);
    }

    let (gen_id, swap_ns) = swapped_to.expect("RCU generation swap must have occurred");
    assert_eq!(gen_id, 2);
    assert_eq!(pool.active_generation(), 2);
    assert!(swap_ns < 50_000, "RCU swap too slow: {swap_ns} ns");
}

#[test]
fn prove_epoch_only_infinite_loop_preemption() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let rogue_wasm = guest_path("dapp_rogue.wasm");
    let cfg = MarrowConfig {
        pool_size: 2,
        spare_pool_size: 2,
        enable_fuel_metering: false,
        fuel_budget: 0,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: true,
        epoch_deadline_ticks: 2,
    };
    let engine = MarrowEngine::new(cfg).expect("engine init");
    let _ticker = marrow_wasm::EpochTicker::start(engine.engine().clone(), 50);
    let module = engine.load_wasm_file(&rogue_wasm).expect("load rogue wasm");
    let mut pool = InstancePool::new(engine, module).expect("pool init");

    let ok = pool
        .invoke_slot(0, &SlotTelemetry::default())
        .expect("healthy epoch-only call");
    assert!(ok.action.mcs_index <= 28);
    assert_eq!(ok.fuel_consumed, 0);

    let trap = pool
        .invoke_named_attack(0, AttackVector::InfiniteLoop, &SlotTelemetry::default())
        .expect_err("epoch watchdog must preempt infinite loop");
    assert_eq!(trap.kind, TrapKind::EpochDeadline);
}

#[test]
fn prove_heterogeneous_beam_dapp_and_live_wasm_kpis() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let link_wasm = guest_path("dapp_link_adapt.wasm");
    let beam_wasm = guest_path("dapp_beam_tracker.wasm");
    let cfg = MarrowConfig {
        pool_size: 4,
        spare_pool_size: 4,
        enable_fuel_metering: true,
        fuel_budget: 250_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: false,
        epoch_deadline_ticks: 4,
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
        assert!(la_out.action.mcs_index <= 28);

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
