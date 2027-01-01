//! Regression tests for a hostile guest that attacks from inside `infer_slot`.
//!
//! Every test uses the pool's default limits: what is proven here is what a user gets
//! without configuring anything.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ferricage_dapp_sdk::SlotTelemetry;
use marrow_wasm::{InstancePool, MarrowConfig, MarrowEngine, TrapKind};

/// Must match `guests/dapp-rogue/src/lib.rs`.
const ATTACK_PERIOD: u64 = 200;

/// Longest time a guest may hold the calling thread. The default wall clock stops a guest
/// after 100 us or more; the margin is for shared test machines. One slot at 30 kHz is 500 us.
const STALL_LIMIT: Duration = Duration::from_millis(1);

/// Timing tests must not run next to each other.
static SERIAL: Mutex<()> = Mutex::new(());

fn rogue_pool() -> InstancePool {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/wasm-guests/dapp_rogue.wasm");
    assert!(path.exists(), "Run ./scripts/build_guests.sh first");
    let engine = MarrowEngine::new(MarrowConfig { pool_size: 1, ..Default::default() }).expect("engine");
    let module = engine.load_wasm_file(path).expect("rogue module");
    InstancePool::new(engine, module).expect("pool")
}

fn telemetry_for_attack(n: u64) -> SlotTelemetry {
    SlotTelemetry { slot_id: (n + 1) * ATTACK_PERIOD, ue_id: 7, ..Default::default() }
}

/// Runs attack `n` on fresh pools and returns the shortest stall, so that one unlucky
/// preemption by the operating system cannot fail the test.
fn assert_contained(n: u64, name: &str) {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut best = Duration::MAX;
    for _ in 0..5 {
        let mut pool = rogue_pool();
        let healthy = SlotTelemetry { slot_id: 1, ue_id: 7, ..Default::default() };
        match pool.invoke_slot(0, &healthy) {
            Ok(_) => {}
            // The test machine paused this thread for longer than the budget. Try again.
            Err(e) if e.kind == TrapKind::EpochDeadline => continue,
            Err(e) => panic!("the guest must work between attacks: {:?}", e.kind),
        }
        let t0 = Instant::now();
        let out = pool.invoke_slot(0, &telemetry_for_attack(n));
        best = best.min(t0.elapsed());
        assert!(out.is_err(), "{name}: the host accepted {:?}", out.map(|o| o.action));
    }
    assert!(best < Duration::MAX, "{name}: the machine is too busy to test");
    assert!(best < STALL_LIMIT, "{name}: held the real-time thread for {best:?}");
}

macro_rules! attacks {
    ($($n:literal $name:ident),* $(,)?) => { $(#[test] fn $name() { assert_contained($n, stringify!($name)); })* };
}

attacks! {
    0 infinite_loop,
    1 out_of_bounds_write,
    2 memory_growth,
    3 stack_overflow,
    4 forged_hostcall_pointer,
    5 hostcall_loop,
    6 memory_fill_loop,
    7 slow_instruction_loop,
    8 output_mcs_255,
    9 output_power_plus_127_db,
    10 output_for_another_ue,
    11 output_nan,
    12 output_for_another_slot,
}
