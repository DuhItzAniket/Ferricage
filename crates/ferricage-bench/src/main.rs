//! Ferricage Benchmark Runner (`ferricage-bench`).
//!
//! Benchmarks:
//! 1. Native Rust in-process baseline (upper bound on speed, zero fault isolation).
//! 2. MarrowWasm AOT + QuellDU across multi-UE stress loads (e.g., 1, 10, 50 UEs).
//! 3. Rogue-dApp fault-injection stress test (InfiniteLoop, OOB Panic, MemoryExhaustion)
//!    reporting P50, P99, P99.9, P99.99 tail latency, jitter, linear-memory footprint,
//!    and isolated fault-recovery time.

use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use ferricage_dapp_sdk::mlp::infer_link_adaptation;
use hdrhistogram::Histogram;
use marrow_wasm::{InstancePool, MarrowConfig, MarrowEngine};
use quell_du::{generate_synthetic_telemetry, run_quell_pipeline, QuellConfig};

#[derive(Parser, Debug)]
#[command(name = "ferricage-bench", about = "Ferricage Multi-UE & Fault-Isolation Benchmark Suite")]
struct Args {
    /// Path to compiled Wasm guest module (.wasm).
    #[arg(
        long,
        default_value = "target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm"
    )]
    wasm: PathBuf,

    /// Number of TTI slots per benchmark scenario.
    #[arg(long, default_value_t = 10_000)]
    slots: usize,

    /// Comma-separated UE tenant counts for multi-UE scaling sweep.
    #[arg(long, default_value = "1,10,50")]
    ue_counts: String,

    /// Wasmtime fuel budget per TTI invocation.
    #[arg(long, default_value_t = 50_000)]
    fuel_budget: u64,
}

fn bench_native_baseline(slots: usize) -> Result<()> {
    let telemetry = generate_synthetic_telemetry(slots, 1, 500);
    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;

    let wall_start = Instant::now();
    for t in &telemetry {
        let t0 = Instant::now();
        let action = infer_link_adaptation(t);
        black_box(action);
        let _ = hist.record(t0.elapsed().as_nanos() as u64);
    }
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1_000.0;

    println!("==================================================================");
    println!(" Baseline 1: Native Rust In-Process (Zero Isolation, {slots} slots)");
    println!("==================================================================");
    println!(" Wall-clock duration : {:.2} ms", wall_ms);
    println!(
        " Latency (us)        : P50={:.3} | P99={:.3} | P99.9={:.3} | P99.99={:.3} | Max={:.3} | Jitter={:.3}",
        hist.value_at_quantile(0.50) as f64 / 1_000.0,
        hist.value_at_quantile(0.99) as f64 / 1_000.0,
        hist.value_at_quantile(0.999) as f64 / 1_000.0,
        hist.value_at_quantile(0.9999) as f64 / 1_000.0,
        hist.max() as f64 / 1_000.0,
        hist.stdev() / 1_000.0,
    );
    println!("==================================================================\n");
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();

    println!("Ferricage Benchmark Suite — 6G Sub-Millisecond Wasm dApp Evaluation");
    println!("Guest module: {}\n", args.wasm.display());

    // 1. Native Rust in-process baseline
    bench_native_baseline(args.slots)?;

    // 2. Multi-UE scaling sweep with AOT precompilation
    let cwasm_path = std::env::temp_dir().join("ferricage_bench_dapp.cwasm");
    let ue_counts: Vec<usize> = args
        .ue_counts
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();

    for &ues in &ue_counts {
        let cfg = MarrowConfig {
            pool_size: ues,
            fuel_budget: args.fuel_budget,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
            enable_epoch_interruption: false,
        };
        let engine = MarrowEngine::new(cfg)?;
        let aot_t0 = Instant::now();
        let cwasm_bytes = engine.precompile_to_cwasm(&args.wasm, &cwasm_path)?;
        let aot_ms = aot_t0.elapsed().as_secs_f64() * 1_000.0;

        let load_t0 = Instant::now();
        // SAFETY: `.cwasm` was just compiled by this exact `MarrowEngine`.
        let module = unsafe { engine.load_cwasm(&cwasm_path)? };
        let pool = InstancePool::new(engine, module)?;
        let cold_start_us = load_t0.elapsed().as_secs_f64() * 1_000_000.0;

        println!(
            "[Multi-UE={ues}] AOT compile={aot_ms:.2} ms ({} KiB .cwasm) | Pool cold-start={cold_start_us:.1} us ({:.1} us/dApp)",
            cwasm_bytes / 1024,
            cold_start_us / (ues.max(1) as f64)
        );

        let slots_per_run = (args.slots / ues.max(1)).max(200);
        let telemetry = generate_synthetic_telemetry(slots_per_run, ues, 500);
        let qcfg = QuellConfig {
            tti_us: 500,
            dapp_deadline_us: 200,
            inject_faults: false,
            fault_interval: 1000,
            rogue_ue_id: 0,
            ring_capacity: 4096,
        };
        let report = run_quell_pipeline(pool, telemetry, &qcfg)?;
        report.print_summary(&format!("MarrowWasm AOT ({ues} concurrent UEs, {slots_per_run} slots/UE)"));
        println!();
    }

    // 3. Fault-Injection Stress Test (8 UEs, 10,000 slots, rogue UE #0 faults every 500 slots)
    {
        let ues = 8;
        let cfg = MarrowConfig {
            pool_size: ues,
            fuel_budget: args.fuel_budget,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
            enable_epoch_interruption: false,
        };
        let engine = MarrowEngine::new(cfg)?;
        let _ = engine.precompile_to_cwasm(&args.wasm, &cwasm_path)?;
        // SAFETY: `.cwasm` was just compiled by this exact `MarrowEngine`.
        let module = unsafe { engine.load_cwasm(&cwasm_path)? };
        let pool = InstancePool::new(engine, module)?;

        let telemetry = generate_synthetic_telemetry(args.slots, ues, 500);
        let qcfg = QuellConfig {
            tti_us: 500,
            dapp_deadline_us: 200,
            inject_faults: true,
            fault_interval: 500,
            rogue_ue_id: 0,
            ring_capacity: 4096,
        };
        let report = run_quell_pipeline(pool, telemetry, &qcfg)?;
        report.print_summary("Fault-Isolation Stress Test (8 UEs, Rogue UE #0 Faults Every 500 Slots)");
    }

    Ok(())
}
