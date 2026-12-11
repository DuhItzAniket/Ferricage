//! Runtime Proof of Zero Heap Allocations on the Ferricage Real-Time Hot Path.
//!
//! Wraps the system global allocator with an atomic counter armed immediately before
//! the per-TTI scheduling loop and disarmed immediately after, asserting literally
//! ZERO heap allocations across 10,000 consecutive Wasmtime dApp invocations and
//! lock-free `rtrb` ring-buffer transfers. Also verifies fault containment across
//! all three rogue fault classes (InfiniteLoop, OutOfBoundsPanic, MemoryExhaustion).

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use ferricage_dapp_sdk::{FaultMode, LinkAdaptationAction, SlotTelemetry};
use marrow_wasm::{InstancePool, MarrowConfig, MarrowEngine, TrapKind};
use rtrb::RingBuffer;

struct CountingAllocator;

static ARMED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn wasm_guest_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .join("../../target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm")
}

#[test]
fn prove_zero_heap_allocations_across_10k_ttis_and_fault_containment() {
    let _guard = TEST_SERIAL.lock().unwrap();
    let wasm_path = wasm_guest_path();
    assert!(
        wasm_path.exists(),
        "Build guest first: cargo build -p ferricage-dapp-sdk --target wasm32-unknown-unknown --release"
    );

    let cfg = MarrowConfig {
        pool_size: 4,
        enable_fuel_metering: true,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: false,
        epoch_deadline_ticks: 4,
    };
    let engine = MarrowEngine::new(cfg).expect("engine init");
    let module = engine.load_wasm_file(&wasm_path).expect("load wasm");
    let mut pool = InstancePool::new(engine, module).expect("pool init");
    pool.warmup(16);

    let (mut ingress_tx, mut ingress_rx) = RingBuffer::<SlotTelemetry>::new(64);
    let (mut egress_tx, mut egress_rx) = RingBuffer::<LinkAdaptationAction>::new(64);

    // =========================================================================
    // ARM GLOBAL ALLOCATION COUNTER — HOT PATH MUST PERFORM 0 ALLOCATIONS
    // =========================================================================
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);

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

    ARMED.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "Expected literally 0 heap allocations in 10,000-TTI hot path, observed {allocs}"
    );

    // =========================================================================
    // VERIFY ALL 3 FAULT-INJECTION CLASSES & CLEAN RECOVERY
    // =========================================================================
    for (fault_mode, expected_trap) in [
        (FaultMode::InfiniteLoop, TrapKind::OutOfFuel),
        (FaultMode::OutOfBoundsPanic, TrapKind::MemoryOutOfBounds),
        (FaultMode::MemoryExhaustion, TrapKind::Unreachable),
    ] {
        let rogue = SlotTelemetry {
            slot_id: 99_999,
            ue_id: 0,
            fault_mode: fault_mode as u8,
            ..Default::default()
        };
        let trap = pool
            .invoke_slot(0, &rogue)
            .expect_err("rogue dApp must trap");
        assert_eq!(trap.kind, expected_trap);

        // Adjacent UE #1 continues unaffected without recovery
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

        // Recover isolated rogue slot #0 and confirm healthy inference on next slot
        let rec_ns = pool.recover_instance(0).expect("recover slot 0");
        assert!(rec_ns > 0);
        let restored = pool
            .invoke_slot(0, &SlotTelemetry::default())
            .expect("restored slot 0 must succeed");
        assert!(restored.action.mcs_index <= 28);
    }
}

#[test]
fn prove_epoch_only_infinite_loop_preemption() {
    let _guard = TEST_SERIAL.lock().unwrap();
    let wasm_path = wasm_guest_path();
    let cfg = MarrowConfig {
        pool_size: 2,
        enable_fuel_metering: false,
        fuel_budget: 0,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: true,
        epoch_deadline_ticks: 2, // 2 * 50 us = ~100 us wall-clock cap
    };
    let engine = MarrowEngine::new(cfg).expect("engine init");
    let _ticker = marrow_wasm::EpochTicker::start(engine.engine().clone(), 50);
    let module = engine.load_wasm_file(&wasm_path).expect("load wasm");
    let mut pool = InstancePool::new(engine, module).expect("pool init");

    // Healthy call succeeds without fuel metering
    let ok = pool
        .invoke_slot(0, &SlotTelemetry::default())
        .expect("healthy epoch-only call");
    assert!(ok.action.mcs_index <= 28);
    assert_eq!(ok.fuel_consumed, 0);

    // Infinite loop is preempted cleanly by EpochTicker
    let rogue = SlotTelemetry {
        slot_id: 1,
        ue_id: 0,
        fault_mode: FaultMode::InfiniteLoop as u8,
        ..Default::default()
    };
    let trap = pool
        .invoke_slot(0, &rogue)
        .expect_err("epoch watchdog must preempt infinite loop");
    assert_eq!(trap.kind, TrapKind::EpochDeadline);
}
