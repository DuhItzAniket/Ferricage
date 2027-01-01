//! The component-model guest next to the bare one, two schedulers on two cores, and a paced run.

use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use hdrhistogram::Histogram;
use marrow_wasm::{ComponentHost, InstancePool, MarrowConfig, MarrowEngine};
use quell_du::{generate_synthetic_telemetry, run_quell_pipeline, QuellConfig};

fn guest_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/wasm-guests")
        .join(name)
}

/// Limits for tests that are not about time: 100 ms per call, so that a paused test machine
/// does not look like a slow guest.
fn patient() -> MarrowConfig {
    MarrowConfig { epoch_deadline_ticks: 2_000, ..Default::default() }
}

#[test]
fn ablation_wit_component_vs_zero_copy_and_multicell_and_paced_tti() {
    let link_wasm = guest_path("dapp_link_adapt.wasm");
    let comp_wasm = guest_path("dapp_component.wasm");
    assert!(
        link_wasm.exists() && comp_wasm.exists(),
        "Run ./scripts/build_guests.sh first"
    );

    // 1. Real WASI-P2 WIT Component Model (`wasm32-wasip2`) vs. Bare Zero-Copy SharedMailbox (20,000 TTIs each)
    let n = 20_000usize;
    let telemetry = generate_synthetic_telemetry(n, 1, 500);

    let cfg = MarrowConfig {
        pool_size: 1,
        spares_per_tenant: 2,
        enable_fuel_metering: true,
        fuel_budget: 250_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
                    ..patient()
    };
    let engine = MarrowEngine::new(cfg).expect("engine");
    let module = engine.load_wasm_file(&link_wasm).expect("link wasm");
    let mut pool = InstancePool::new(engine, module).expect("pool");
    pool.warmup(100);

    let mut comp_host =
        ComponentHost::from_file(&comp_wasm, &patient()).expect("instantiate dapp_component.wasm");
    for t in telemetry.iter().take(100) {
        let _ = comp_host.invoke_slot(t).expect("component warmup");
    }

    let mut hist_zc = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    for t in &telemetry {
        let t0 = Instant::now();
        let out = pool.invoke_slot(0, t).expect("zero-copy invoke");
        assert!(out.action.mcs_index <= 27);
        let _ = hist_zc.record((t0.elapsed().as_nanos() as u64).max(1));
    }

    let mut hist_wit = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    for t in &telemetry {
        let t0 = Instant::now();
        let act = comp_host.invoke_slot(t).expect("component invoke");
        assert!(act.mcs_index <= 27);
        let _ = hist_wit.record((t0.elapsed().as_nanos() as u64).max(1));
    }

    println!(
        "[ABI Ablation 20k TTIs] Bare Zero-Copy Mailbox    : P50={:.3} us | P99={:.3} us | P99.9={:.3} us",
        hist_zc.value_at_quantile(0.50) as f64 / 1000.0,
        hist_zc.value_at_quantile(0.99) as f64 / 1000.0,
        hist_zc.value_at_quantile(0.999) as f64 / 1000.0,
    );
    println!(
        "[ABI Ablation 20k TTIs] WASI-P2 WIT Component ABI : P50={:.3} us | P99={:.3} us | P99.9={:.3} us",
        hist_wit.value_at_quantile(0.50) as f64 / 1000.0,
        hist_wit.value_at_quantile(0.99) as f64 / 1000.0,
        hist_wit.value_at_quantile(0.999) as f64 / 1000.0,
    );

    // 2. Multi-Cell Parallel Sharding (2 DU cells on cores 0 & 1, 50,000 TTIs each = 100,000 TTIs)
    let t_mc0 = Instant::now();
    let handles: Vec<_> = (0..2usize)
        .map(|cell_id| {
            let wp = link_wasm.clone();
            thread::spawn(move || {
                let c = MarrowConfig {
                    pool_size: 4,
                    spares_per_tenant: 2,
                    enable_fuel_metering: true,
                    fuel_budget: 250_000,
                    max_memory_bytes: 256 * 1024,
                    use_pooling_allocator: true,
                    ..patient()
                };
                let eng = MarrowEngine::new(c).expect("cell engine");
                let m = eng.load_wasm_file(&wp).expect("cell wasm");
                let p = InstancePool::new(eng, m).expect("cell pool");
                let stream = generate_synthetic_telemetry(12_500, 4, 500);
                let qcfg = QuellConfig {
                    pin_rt_core: Some(cell_id),
                    ..Default::default()
                };
                run_quell_pipeline(p, stream, &qcfg).expect("cell run")
            })
        })
        .collect();

    let mut total_invoc = 0u64;
    for h in handles {
        let rep = h.join().expect("cell thread");
        total_invoc += rep.calls;
        assert!(rep.slot_clock.is_none(), "no clock, so no claim about drops");
    }
    let mc_secs = t_mc0.elapsed().as_secs_f64();
    println!(
        "[Multi-Cell 2x Parallel Sharding] {} TTIs in {:.2} ms -> {:.0} TTIs/sec aggregate throughput",
        total_invoc,
        mc_secs * 1000.0,
        total_invoc as f64 / mc_secs
    );
    assert_eq!(total_invoc, 100_000);

    // 3. Paced Cold-Cache TTI Verification (200 slots x 500 us + 512 KiB cache thrash)
    let paced_eng = MarrowEngine::new(MarrowConfig {
        pool_size: 2,
        spares_per_tenant: 2,
        ..patient()
    })
    .expect("paced engine");
    let paced_mod = paced_eng.load_wasm_file(&link_wasm).expect("paced wasm");
    let paced_pool = InstancePool::new(paced_eng, paced_mod).expect("paced pool");
    let paced_stream = generate_synthetic_telemetry(100, 2, 500);
    let paced_rep = run_quell_pipeline(
        paced_pool,
        paced_stream,
        &QuellConfig {
            tti_us: 500,
            paced_tti: true,
            cache_thrash_kb: 512,
            ..Default::default()
        },
    )
    .expect("paced run");
    let clock = paced_rep.slot_clock.expect("paced runs have a clock");
    assert_eq!(clock.slots, 100);
    println!("[Paced] {} dropped slots, {} late actions", clock.dropped_slots, clock.late_actions);
    assert!(paced_rep.wall_time_ms >= 40.0, "paced TTI should take ~50 ms");
}
