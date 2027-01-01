//! Tenants must not inherit each other's code, a repeat offender must be evicted, and dropped
//! slots must be counted rather than assumed to be zero.

use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use ferricage_dapp_sdk::{ModelScale, SlotTelemetry};
use marrow_wasm::{
    InstancePool, MarrowConfig, MarrowEngine, MarrowError, OutputError, OutputLimits, Recovery,
    TenantStatus, TrapKind,
};
use quell_du::{generate_synthetic_telemetry, run_quell_pipeline, QuellConfig};
use wasmtime::Module;

static SERIAL: Mutex<()> = Mutex::new(());

fn load(engine: &MarrowEngine, name: &str) -> Module {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/wasm-guests").join(name);
    assert!(path.exists(), "Run ./scripts/build_guests.sh first");
    engine.load_wasm_file(path).expect("module")
}

/// Limits for tests that are not about time: 100 ms per call, so that a paused test machine
/// does not look like a slow guest.
fn patient() -> MarrowConfig {
    MarrowConfig { epoch_deadline_ticks: 2_000, ..Default::default() }
}

/// Tenant 0 is hostile, all others run the normal policy.
fn mixed_pool(cfg: MarrowConfig) -> InstancePool {
    let engine = MarrowEngine::new(cfg).expect("engine");
    let mut modules = vec![load(&engine, "dapp_link_adapt.wasm"); engine.config().pool_size];
    modules[0] = load(&engine, "dapp_rogue.wasm");
    InstancePool::with_modules(engine, modules).expect("pool")
}

/// The hostile guest loops forever on slot 200. Any other guest answers it normally.
fn slot(slot_id: u64, ue_id: u32) -> SlotTelemetry {
    SlotTelemetry { slot_id, ue_id, ..Default::default() }
}

fn wait_for_spare(pool: &InstancePool, tenant: usize) {
    let t0 = Instant::now();
    while pool.available_spares(tenant) == 0 {
        assert!(t0.elapsed() < Duration::from_secs(5), "no spare arrived");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_faulted_healthy_tenant_gets_its_own_module_back() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // A limit of MCS 0 makes the host refuse the normal policy, which faults that tenant.
    let mut pool = mixed_pool(MarrowConfig {
        pool_size: 2,
        output_limits: OutputLimits { max_mcs: 0, ..Default::default() },
        max_strikes: 1_000,
        ..patient()
    });
    for _ in 0..20 {
        let e = pool.invoke_slot(1, &slot(200, 1)).expect_err("refused by the limit");
        // The old pool handed this tenant a hostile spare, which would answer `OutOfFuel` here.
        assert!(matches!(e.kind, TrapKind::InvalidOutput(OutputError::McsOutOfRange(_))), "{:?}", e.kind);
        wait_for_spare(&pool, 1);
        assert!(matches!(pool.recover_tenant(1), Recovery::Replaced { .. }));
    }
}

#[test]
fn a_repeat_offender_is_evicted_and_neighbours_keep_running() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = mixed_pool(MarrowConfig { pool_size: 3, max_strikes: 3, ..patient() });
    for strike in 1..=3 {
        assert!(pool.invoke_slot(0, &slot(200, 0)).is_err());
        assert!(pool.invoke_slot(1, &slot(200, 1)).is_ok());
        let r = pool.recover_tenant(0);
        assert_eq!(r == Recovery::Evicted, strike == 3, "strike {strike}: {r:?}");
        if strike < 3 {
            wait_for_spare(&pool, 0);
        }
    }
    assert_eq!(pool.tenant_status(0), TenantStatus::Evicted);
    assert_eq!(pool.evicted_tenants(), 1);
    // Evicted means not run at all, even on harmless input.
    let e = pool.invoke_slot(0, &slot(1, 0)).unwrap_err();
    assert_eq!((e.kind, e.fuel_consumed), (TrapKind::Evicted, 0));
    assert!(pool.invoke_slot(2, &slot(1, 2)).is_ok());
    // The operator can install a new version.
    let fixed = load(pool.engine(), "dapp_link_adapt.wasm");
    pool.mount_module_at(0, &fixed).expect("mount");
    assert!(pool.invoke_slot(0, &slot(200, 0)).is_ok());
    assert_eq!(pool.tenant_strikes(0), 0);
}

#[test]
fn healthy_calls_forgive_strikes() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = mixed_pool(MarrowConfig { pool_size: 1, strike_decay_calls: 10, ..patient() });
    assert!(pool.invoke_slot(0, &slot(200, 0)).is_err());
    assert_eq!(pool.tenant_strikes(0), 1);
    for i in 1..=10 {
        assert!(pool.invoke_slot(0, &slot(i, 0)).is_ok());
    }
    assert_eq!((pool.tenant_strikes(0), pool.tenant_faults(0)), (0, 1));
}

#[test]
fn a_poisoned_instance_never_runs_again_even_if_the_caller_forgets_to_recover() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = mixed_pool(MarrowConfig { pool_size: 1, ..patient() });
    let before = pool.available_spares(0);
    assert!(pool.invoke_slot(0, &slot(200, 0)).is_err());
    assert_eq!(pool.tenant_status(0), TenantStatus::Faulted);
    assert!(pool.invoke_slot(0, &slot(1, 0)).is_ok(), "a spare answers");
    assert!(pool.available_spares(0) < before || before == 0);
}

#[test]
fn without_spares_the_tenant_waits_instead_of_stalling_the_slot() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool =
        mixed_pool(MarrowConfig { pool_size: 2, spares_per_tenant: 1, max_strikes: 1_000, ..patient() });
    let mut waited = 0;
    for _ in 0..200 {
        match pool.invoke_slot(0, &slot(200, 0)).unwrap_err().kind {
            TrapKind::AwaitingSpare => waited += 1,
            _ => {
                pool.recover_tenant(0);
            }
        }
    }
    assert!(waited > 0, "200 faults in a row must outrun one spare");
    assert!(pool.invoke_slot(1, &slot(200, 1)).is_ok());
    wait_for_spare(&pool, 0);
    assert!(pool.invoke_slot(0, &slot(1, 0)).is_ok(), "the tenant comes back by itself");
    assert_eq!(pool.respawn_failures(), 0);
}

#[test]
fn spares_of_an_old_version_are_not_used() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Generation 1 is hostile; generation 2 is the normal policy, which the limit of MCS 0
    // faults on every call. Its first replacements race with the queued hostile spares.
    let mut pool = mixed_pool(MarrowConfig {
        pool_size: 1,
        spares_per_tenant: 4,
        output_limits: OutputLimits { max_mcs: 0, ..Default::default() },
        max_strikes: 1_000,
        ..patient()
    });
    assert_eq!(pool.available_spares(0), 4);
    let modules = vec![load(pool.engine(), "dapp_link_adapt.wasm")];
    let staged = pool.prepare_generation(modules, 2).expect("prepare");
    pool.commit_generation(staged).expect("commit");
    assert_eq!(pool.poll_generation_swap().expect("swap").0, 2);
    let mut ran = 0;
    while ran < 20 {
        match pool.invoke_slot(0, &slot(200, 0)).unwrap_err().kind {
            TrapKind::AwaitingSpare => thread::sleep(Duration::from_micros(200)),
            TrapKind::InvalidOutput(_) => ran += 1,
            other => panic!("old code ran: {other:?}"),
        }
        pool.recover_tenant(0);
    }
    assert!(matches!(
        pool.prepare_generation(Vec::new(), 3).map(|_| ()),
        Err(MarrowError::WrongModuleCount { expected: 1, got: 0 })
    ));
}

#[test]
fn either_time_limit_alone_stops_the_hostcall_loop() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let hostcall_loop = slot(200 * 6, 0);
    for (fuel, epoch, expected) in
        [(true, false, TrapKind::OutOfFuel), (false, true, TrapKind::EpochDeadline)]
    {
        let mut best = Duration::MAX;
        for _ in 0..5 {
            let mut pool = mixed_pool(MarrowConfig {
                pool_size: 1,
                enable_fuel_metering: fuel,
                enable_epoch_interruption: epoch,
                ..Default::default()
            });
            let t0 = Instant::now();
            assert_eq!(pool.invoke_slot(0, &hostcall_loop).unwrap_err().kind, expected);
            best = best.min(t0.elapsed());
        }
        assert!(best < Duration::from_millis(1), "fuel={fuel} epoch={epoch}: {best:?}");
    }
}

/// A paused host thread must not cost a healthy tenant its place. Sleeping after `begin_slot`
/// looks to the pool exactly like being paused: wall time passes, CPU time does not.
#[test]
fn a_pause_of_the_host_is_not_a_strike_but_an_overrun_is() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = mixed_pool(MarrowConfig { pool_size: 1, ..Default::default() });
    let overrun = slot(200 * 8, 0);
    pool.begin_slot();
    thread::sleep(Duration::from_millis(1));
    assert_eq!(pool.invoke_slot(0, &overrun).unwrap_err().kind, TrapKind::HostPaused);
    assert_eq!(pool.tenant_strikes(0), 0);

    // Without a pause it is a strike. Retry in case the test machine really pauses us.
    for _ in 0..20 {
        wait_for_spare(&pool, 0);
        pool.begin_slot();
        if pool.invoke_slot(0, &overrun).unwrap_err().kind == TrapKind::EpochDeadline {
            assert_eq!(pool.tenant_strikes(0), 1);
            return;
        }
        assert_eq!(pool.tenant_strikes(0), 0);
    }
    panic!("never ran without a pause");
}

/// The slot clock must report drops when there are drops. Eight tenants each running the large
/// synthetic load cannot finish within a 20 us slot on any machine.
#[test]
fn an_overloaded_loop_reports_dropped_and_late_slots() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let engine = MarrowEngine::new(MarrowConfig { pool_size: 8, ..patient() }).expect("engine");
    let module = load(&engine, "dapp_link_adapt.wasm");
    let pool = InstancePool::new(engine, module).expect("pool");
    let cfg = QuellConfig { tti_us: 20, paced_tti: true, model_scale: ModelScale::Large, ..Default::default() };
    let r = run_quell_pipeline(pool, generate_synthetic_telemetry(300, 8, 20), &cfg).expect("run");
    let clock = r.slot_clock.expect("paced runs have a clock");
    assert_eq!(clock.slots, 300);
    assert!(clock.dropped_slots > 0 && clock.late_actions > 0, "{clock:?}");
    assert_eq!(r.accepted + r.faults + r.not_run + clock.dropped_slots * 8, r.calls);
}

#[test]
fn a_run_without_a_clock_does_not_claim_zero_drops() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = mixed_pool(MarrowConfig { pool_size: 2, ..patient() });
    let r = run_quell_pipeline(pool, generate_synthetic_telemetry(10_000, 2, 500), &QuellConfig::default())
        .expect("run");
    assert!(r.slot_clock.is_none());
    // 10,000 slots hold 49 attacks; the default limit of 8 strikes ends them early.
    assert_eq!((r.faults, r.evicted_tenants), (8, 1));
    assert!(r.not_run > 0);
    assert_eq!(r.accepted + r.faults + r.not_run, r.calls);
}
