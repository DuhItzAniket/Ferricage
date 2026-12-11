//! Systems Ablations:
//! 1. Zero-Copy SharedMailbox ABI vs. Scalar-Marshaled (WASI-P2 style) ABI across 50,000 TTIs.
//! 2. Multi-Cell Parallel Sharding (2 concurrent DU cells pinned to cores 0 & 1 = 100,000 TTIs).
//! 3. WASI-NN GPU-Offload Hostcall Registration Verification.

use std::path::PathBuf;
use std::thread;
use std::time::Instant;

use hdrhistogram::Histogram;
use marrow_wasm::{register_wasi_nn_hostcall, InstancePool, MarrowConfig, MarrowEngine};
use quell_du::{generate_synthetic_telemetry, run_quell_pipeline, QuellConfig};

fn wasm_guest_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm")
}

#[test]
fn ablation_zero_copy_vs_marshaled_abi_and_multicell_and_wasinn() {
    let wasm_path = wasm_guest_path();
    assert!(wasm_path.exists(), "Build Wasm guest first");

    // 1. Verify WASI-NN hostcall linker registration
    {
        let engine = MarrowEngine::new(MarrowConfig::default()).expect("engine");
        let mut linker = wasmtime::Linker::new(engine.engine());
        register_wasi_nn_hostcall(&mut linker).expect("wasi-nn hostcall register");
    }

    // 2. ABI Ablation: Zero-Copy SharedMailbox vs. Scalar-Marshaled ABI (50,000 TTIs each)
    let n = 50_000usize;
    let telemetry = generate_synthetic_telemetry(n, 1, 500);
    let cfg = MarrowConfig {
        pool_size: 1,
        enable_fuel_metering: true,
        fuel_budget: 50_000,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: false,
        epoch_deadline_ticks: 4,
    };
    let engine = MarrowEngine::new(cfg).expect("engine");
    let module = engine.load_wasm_file(&wasm_path).expect("wasm");
    let mut pool = InstancePool::new(engine, module).expect("pool");
    pool.warmup(100);

    let mut hist_zc = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    for t in &telemetry {
        let t0 = Instant::now();
        let out = pool.invoke_slot(0, t).expect("zero-copy invoke");
        assert!(out.action.mcs_index <= 28);
        let _ = hist_zc.record(t0.elapsed().as_nanos() as u64);
    }

    let mut hist_ms = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3).unwrap();
    for t in &telemetry {
        let t0 = Instant::now();
        let packed = pool.invoke_slot_marshaled(0, t).expect("marshaled invoke");
        let mcs = ((packed >> 16) & 0xFF) as u8;
        assert!(mcs <= 28);
        let _ = hist_ms.record(t0.elapsed().as_nanos() as u64);
    }

    println!(
        "[ABI Ablation 50k TTIs] Zero-Copy Mailbox : P50={:.3} us | P99={:.3} us | P99.9={:.3} us",
        hist_zc.value_at_quantile(0.50) as f64 / 1000.0,
        hist_zc.value_at_quantile(0.99) as f64 / 1000.0,
        hist_zc.value_at_quantile(0.999) as f64 / 1000.0,
    );
    println!(
        "[ABI Ablation 50k TTIs] Scalar-Marshaled  : P50={:.3} us | P99={:.3} us | P99.9={:.3} us",
        hist_ms.value_at_quantile(0.50) as f64 / 1000.0,
        hist_ms.value_at_quantile(0.99) as f64 / 1000.0,
        hist_ms.value_at_quantile(0.999) as f64 / 1000.0,
    );

    // 3. Multi-Cell Parallel Sharding (2 DU cells on cores 0 & 1, 50,000 TTIs each = 100,000 TTIs)
    let t_mc0 = Instant::now();
    let handles: Vec<_> = (0..2usize)
        .map(|cell_id| {
            let wp = wasm_path.clone();
            thread::spawn(move || {
                let c = MarrowConfig {
                    pool_size: 4,
                    enable_fuel_metering: true,
                    fuel_budget: 50_000,
                    max_memory_bytes: 256 * 1024,
                    use_pooling_allocator: true,
                    enable_epoch_interruption: false,
                    epoch_deadline_ticks: 4,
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
        total_invoc += rep.total_invocations;
        assert_eq!(rep.dropped_adjacent_slots, 0);
    }
    let mc_secs = t_mc0.elapsed().as_secs_f64();
    println!(
        "[Multi-Cell 2x Parallel Sharding] {} TTIs in {:.2} ms -> {:.0} TTIs/sec aggregate throughput",
        total_invoc,
        mc_secs * 1000.0,
        total_invoc as f64 / mc_secs
    );
    assert_eq!(total_invoc, 100_000);
}
