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
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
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
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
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

#[test]
fn prove_heterogeneous_beam_dapp_and_live_wasm_kpis() {
    let _guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let wasm_path = wasm_guest_path();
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

    // 1. Verify heterogeneous co-execution: UE #0/#1 run Link Adaptation, UE #2/#3 run mmWave 64-Beam Tracker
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

    // 2. Live Wasm binary wireless KPI check against 3GPP CDL-C trace (if present)
    let trace_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../sionna_env/traces/cdl_c_trace.bin");
    if trace_path.exists() {
        let (_hdr, records) = quell_du::load_binary_trace(&trace_path).expect("load trace");
        let held_out = &records[records.len().saturating_sub(20_000)..];
        const MCS_SINR_REQ: [f32; 29] = [
            -6.5, -5.0, -3.5, -2.0, -0.5, 1.0, 2.3, 3.6, 4.8, 6.0,
             7.0,  8.0,  9.2, 10.4, 11.6, 12.8, 14.0, 15.2, 16.4, 17.6,
            18.6, 19.6, 20.8, 22.0, 23.2, 24.4, 25.4, 26.4, 27.5,
        ];
        let mut bler_sum = 0.0f64;
        let mut gp_sum = 0.0f64;
        for rec in held_out {
            let out = pool.invoke_slot(0, rec).expect("live wasm inference");
            let mcs = out.action.mcs_index as usize;
            let eff_sinr = rec.sinr_db - 0.0025 * rec.doppler_hz;
            let z = 1.65 * (eff_sinr - MCS_SINR_REQ[mcs]) + 2.1972246;
            let bler = (1.0 / (1.0 + z.clamp(-30.0, 30.0).exp())) as f64;
            bler_sum += bler;
            gp_sum += (out.action.spectral_efficiency as f64) * (1.0 - bler);
        }
        let avg_bler = bler_sum / held_out.len() as f64;
        let avg_gp = gp_sum / held_out.len() as f64;
        assert!(avg_bler < 0.05, "Live Wasm BLER too high: {avg_bler:.4}");
        assert!(avg_gp > 2.00, "Live Wasm Goodput too low: {avg_gp:.4}");
    }
}
