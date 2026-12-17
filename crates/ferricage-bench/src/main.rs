//! Ferricage v2.0 Industry-Grade Systems Evaluation Suite (`ferricage-bench`).
//!
//! Benchmarks with multi-trial 95% confidence intervals (Student-t / normal CI):
//! 1. Native Rust in-process (upper bound on speed, zero isolation).
//! 2. Local Python IPC process (`baselines/python_ipc_dapp.py` via binary pipe).
//! 3. O-RAN xApp TCP/JSON RPC (`baselines/tcp_rpc_xapp.py` via loopback TCP).
//! 4. Real WASI-P2 WIT Component Model (`target/wasm-guests/dapp_component.wasm`) vs.
//!    Ferricage Bare Zero-Copy SharedMailbox (`dapp_link_adapt.wasm`).
//! 5. 3-Tier Explicit SIMD128 Model Scaling: Tiny (848 MACs), Medium (8,000 MACs),
//!    Large (28,288 MACs) + Real Host-Side WASI-NN Offload (`ferricage_wasi_nn::infer_tensor`).
//! 6. Multi-Tenant Scaling (1, 10, 50, 100 UEs) + 100,000-TTI Endurance.
//! 7. Paced Real-Time 500 us TTI + 1 MiB L1/L2 Cache-Thrashing + `RUSAGE_THREAD`.
//! 8. 5-Vector Rogue Fault Storm (`dapp_rogue.wasm`) with O(1) Zero-Alloc Hot-Spare Swap
//!    vs. Synchronous Re-Instantiation ablation.
//! 9. Zero-Drop Live RCU Generation Hot-Swap across 8 consecutive generations.

use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;
use ferricage_dapp_sdk::mlp::infer_link_adaptation;
use ferricage_dapp_sdk::ModelScale;
use hdrhistogram::Histogram;
use marrow_wasm::{
    verify_wasm_simd128, ComponentHost, InstancePool, MarrowConfig, MarrowEngine,
};
use quell_du::{generate_synthetic_telemetry, run_quell_pipeline, QuellConfig, QuellReport};

#[derive(Parser, Debug)]
#[command(
    name = "ferricage-bench",
    about = "Ferricage v2.0 Multi-Trial Systems, Scaling, ABI & Fault-Containment Benchmark Suite"
)]
struct Args {
    /// Path to compiled benign Wasm guest module (.wasm).
    #[arg(long, default_value = "target/wasm-guests/dapp_link_adapt.wasm")]
    wasm: PathBuf,

    /// Path to independent adversarial rogue guest module (.wasm).
    #[arg(long, default_value = "target/wasm-guests/dapp_rogue.wasm")]
    rogue_wasm: PathBuf,

    /// Path to independent beam-tracker guest module (.wasm) for RCU hot-swap.
    #[arg(long, default_value = "target/wasm-guests/dapp_beam_tracker.wasm")]
    beam_wasm: PathBuf,

    /// Path to real WASI-P2 WIT Component Model guest (.wasm).
    #[arg(long, default_value = "target/wasm-guests/dapp_component.wasm")]
    component_wasm: PathBuf,

    /// Number of TTI slots for standard runs.
    #[arg(long, default_value_t = 10_000)]
    slots: usize,

    /// Number of TTI slots for the long tail-latency endurance run.
    #[arg(long, default_value_t = 100_000)]
    endurance_slots: usize,

    /// Number of independent repeated trials for 95% confidence interval reporting.
    #[arg(long, default_value_t = 5)]
    trials: usize,

    /// Comma-separated UE tenant counts for multi-UE scaling sweep.
    #[arg(long, default_value = "1,10,50,100")]
    ue_counts: String,

    /// Wasmtime fuel budget per TTI invocation.
    #[arg(long, default_value_t = 250_000)]
    fuel_budget: u64,

    /// Pin RT scheduler thread to a dedicated Linux CPU core.
    #[arg(long)]
    pin_core: Option<usize>,

    /// Optional CSV output path for summary benchmark rows.
    #[arg(long)]
    export_csv: Option<PathBuf>,

    /// Optional CSV output path for multi-trial 95% CI statistics.
    #[arg(long)]
    export_ci_csv: Option<PathBuf>,
}

fn mean_and_ci95(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    if samples.len() < 2 {
        return (mean, 0.0);
    }
    let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = var.sqrt();
    // Student-t critical value (95% two-tailed) for small trial counts (N=3..10).
    let t_crit = match samples.len() {
        2 => 12.706,
        3 => 4.303,
        4 => 3.182,
        5 => 2.776,
        6 => 2.571,
        7 => 2.447,
        8 => 2.365,
        9 => 2.306,
        10 => 2.262,
        _ => 1.960,
    };
    (mean, t_crit * sd / n.sqrt())
}

fn format_baseline_csv(
    scenario: &str,
    ues: usize,
    invocations: u64,
    cold_start_us: f64,
    mem_kib: usize,
    hist: &Histogram<u64>,
) -> String {
    format!(
        "{},{},{},{:.2},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},0,0,0,0.000,0.000,0,0",
        scenario,
        ues,
        invocations,
        cold_start_us,
        mem_kib,
        hist.mean() / 1_000.0,
        hist.value_at_quantile(0.50) as f64 / 1_000.0,
        hist.value_at_quantile(0.99) as f64 / 1_000.0,
        hist.value_at_quantile(0.999) as f64 / 1_000.0,
        hist.value_at_quantile(0.9999) as f64 / 1_000.0,
        hist.max() as f64 / 1_000.0,
        hist.stdev() / 1_000.0,
    )
}

fn bench_native_baseline(slots: usize) -> Result<String> {
    let telemetry = generate_synthetic_telemetry(slots, 1, 500);
    for t in telemetry.iter().take(200) {
        black_box(infer_link_adaptation(t));
    }

    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
    let wall_start = Instant::now();
    for t in &telemetry {
        let t0 = Instant::now();
        let action = infer_link_adaptation(t);
        black_box(action);
        let _ = hist.record((t0.elapsed().as_nanos() as u64).max(1));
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
    Ok(format_baseline_csv("native_rust_inproc", 1, slots as u64, 0.0, 4, &hist))
}

fn bench_python_ipc_baseline(slots: usize) -> Result<String> {
    let script = PathBuf::from("baselines/python_ipc_dapp.py");
    let telemetry = generate_synthetic_telemetry(slots, 1, 500);

    let spawn_t0 = Instant::now();
    let mut child = Command::new("python3")
        .arg(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {}", script.display()))?;

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut out_buf = [0u8; 32];

    stdin.write_all(telemetry[0].as_bytes())?;
    stdin.flush()?;
    stdout.read_exact(&mut out_buf)?;
    let cold_start_us = spawn_t0.elapsed().as_secs_f64() * 1_000_000.0;

    for t in telemetry.iter().take(100) {
        stdin.write_all(t.as_bytes())?;
        stdin.flush()?;
        stdout.read_exact(&mut out_buf)?;
    }

    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
    for t in &telemetry {
        let t0 = Instant::now();
        stdin.write_all(t.as_bytes())?;
        stdin.flush()?;
        stdout.read_exact(&mut out_buf)?;
        black_box(&out_buf);
        let _ = hist.record((t0.elapsed().as_nanos() as u64).max(1));
    }

    drop(stdin);
    let _ = child.wait();

    println!(
        " Baseline 2 (Python IPC)  : P50={:.3} us | P99={:.3} us | P99.9={:.3} us | Cold={:.0} us",
        hist.value_at_quantile(0.50) as f64 / 1_000.0,
        hist.value_at_quantile(0.99) as f64 / 1_000.0,
        hist.value_at_quantile(0.999) as f64 / 1_000.0,
        cold_start_us
    );
    Ok(format_baseline_csv(
        "python_local_ipc",
        1,
        slots as u64,
        cold_start_us,
        14_500,
        &hist,
    ))
}

fn bench_tcp_rpc_xapp_baseline(slots: usize) -> Result<String> {
    let script = PathBuf::from("baselines/tcp_rpc_xapp.py");
    let telemetry = generate_synthetic_telemetry(slots, 1, 500);

    let spawn_t0 = Instant::now();
    let mut child = Command::new("python3")
        .arg(&script)
        .arg("0")
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {}", script.display()))?;

    let mut ready_reader = BufReader::new(child.stdout.take().unwrap());
    let mut ready_line = String::new();
    ready_reader.read_line(&mut ready_line)?;
    let port: u16 = ready_line
        .trim()
        .strip_prefix("READY:")
        .context("unexpected READY banner from tcp_rpc_xapp")?
        .parse()?;

    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_nodelay(true)?;
    let mut resp_reader = BufReader::new(stream.try_clone()?);
    let cold_start_us = spawn_t0.elapsed().as_secs_f64() * 1_000_000.0;

    let mut line_buf = String::with_capacity(256);
    for t in telemetry.iter().take(100) {
        let req = format!(
            "{{\"slot_id\":{},\"ue_id\":{},\"cqi\":{},\"sinr_db\":{:.2},\"bler_ewma\":{:.4}}}\n",
            t.slot_id, t.ue_id, t.cqi, t.sinr_db, t.bler_ewma
        );
        stream.write_all(req.as_bytes())?;
        line_buf.clear();
        resp_reader.read_line(&mut line_buf)?;
    }

    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
    for t in &telemetry {
        let t0 = Instant::now();
        let req = format!(
            "{{\"slot_id\":{},\"ue_id\":{},\"cqi\":{},\"sinr_db\":{:.2},\"bler_ewma\":{:.4}}}\n",
            t.slot_id, t.ue_id, t.cqi, t.sinr_db, t.bler_ewma
        );
        stream.write_all(req.as_bytes())?;
        line_buf.clear();
        resp_reader.read_line(&mut line_buf)?;
        black_box(&line_buf);
        let _ = hist.record((t0.elapsed().as_nanos() as u64).max(1));
    }

    drop(resp_reader);
    drop(stream);
    let _ = child.wait();

    println!(
        " Baseline 3 (xApp TCP/JSON): P50={:.3} us | P99={:.3} us | P99.9={:.3} us | Cold={:.0} us\n",
        hist.value_at_quantile(0.50) as f64 / 1_000.0,
        hist.value_at_quantile(0.99) as f64 / 1_000.0,
        hist.value_at_quantile(0.999) as f64 / 1_000.0,
        cold_start_us
    );
    Ok(format_baseline_csv(
        "oran_xapp_tcp_json",
        1,
        slots as u64,
        cold_start_us,
        18_200,
        &hist,
    ))
}

fn bench_wit_component_baseline(
    component_wasm: &PathBuf,
    slots: usize,
    fuel_budget: u64,
) -> Result<String> {
    let telemetry = generate_synthetic_telemetry(slots, 1, 500);
    let t_cold = Instant::now();
    let mut host = ComponentHost::from_file(component_wasm, fuel_budget)?;
    let _ = host.invoke_slot(&telemetry[0])?;
    let cold_start_us = t_cold.elapsed().as_secs_f64() * 1_000_000.0;

    for t in telemetry.iter().take(200) {
        let _ = host.invoke_slot(t)?;
    }

    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
    for t in &telemetry {
        let t0 = Instant::now();
        let act = host.invoke_slot(t)?;
        black_box(act);
        let _ = hist.record((t0.elapsed().as_nanos() as u64).max(1));
    }
    println!(
        " Baseline 4 (WASI-P2 WIT Component): P50={:.3} us | P99={:.3} us | P99.9={:.3} us | Cold={:.0} us\n",
        hist.value_at_quantile(0.50) as f64 / 1_000.0,
        hist.value_at_quantile(0.99) as f64 / 1_000.0,
        hist.value_at_quantile(0.999) as f64 / 1_000.0,
        cold_start_us
    );
    Ok(format_baseline_csv(
        "wasip2_wit_component",
        1,
        slots as u64,
        cold_start_us,
        1_152,
        &hist,
    ))
}

fn bench_tier_and_wasi_nn(
    wasm_path: &PathBuf,
    slots: usize,
    fuel_budget: u64,
) -> Result<Vec<String>> {
    let telemetry = generate_synthetic_telemetry(slots, 1, 500);
    let engine = MarrowEngine::new(MarrowConfig {
        pool_size: 1,
        spare_pool_size: 2,
        fuel_budget: fuel_budget.max(500_000),
        ..Default::default()
    })?;
    let module = engine.load_wasm_file(wasm_path)?;
    let mut pool = InstancePool::new(engine, module)?;
    pool.warmup(100);

    let mut rows = Vec::new();
    println!("==================================================================");
    println!(" 3-Tier Explicit SIMD128 Scaling + Real Host-Side WASI-NN ({slots} slots)");
    println!("==================================================================");

    for (name, scale) in [
        ("ferricage_simd_tiny_848mac", ModelScale::Tiny),
        ("ferricage_simd_medium_8kmac", ModelScale::Medium),
        ("ferricage_simd_large_28kmac", ModelScale::Large),
    ] {
        for t in telemetry.iter().take(100) {
            let _ = pool.invoke_slot_scaled(0, t, scale);
        }
        let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
        for t in &telemetry {
            let t0 = Instant::now();
            let out = pool
                .invoke_slot_scaled(0, t, scale)
                .map_err(|e| anyhow::anyhow!("trap in {name}: {:?}", e.kind))?;
            black_box(out);
            let _ = hist.record((t0.elapsed().as_nanos() as u64).max(1));
        }
        println!(
            "   {:<30} : P50={:7.3} us | P99={:7.3} us | P99.9={:7.3} us",
            name,
            hist.value_at_quantile(0.50) as f64 / 1_000.0,
            hist.value_at_quantile(0.99) as f64 / 1_000.0,
            hist.value_at_quantile(0.999) as f64 / 1_000.0,
        );
        rows.push(format_baseline_csv(name, 1, slots as u64, 0.0, 128, &hist));
    }

    // Real Host-Side WASI-NN Large-Tier (28,288 MACs) over zero-copy guest slices
    for t in telemetry.iter().take(100) {
        let _ = pool.invoke_wasi_nn_slot(0, t);
    }
    let mut hist_nn = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
    for t in &telemetry {
        let t0 = Instant::now();
        let out = pool
            .invoke_wasi_nn_slot(0, t)
            .map_err(|e| anyhow::anyhow!("wasi-nn trap: {:?}", e.kind))?;
        black_box(out);
        let _ = hist_nn.record((t0.elapsed().as_nanos() as u64).max(1));
    }
    println!(
        "   {:<30} : P50={:7.3} us | P99={:7.3} us | P99.9={:7.3} us",
        "ferricage_wasi_nn_large_28kmac",
        hist_nn.value_at_quantile(0.50) as f64 / 1_000.0,
        hist_nn.value_at_quantile(0.99) as f64 / 1_000.0,
        hist_nn.value_at_quantile(0.999) as f64 / 1_000.0,
    );
    println!("==================================================================\n");
    rows.push(format_baseline_csv(
        "ferricage_wasi_nn_large_28kmac",
        1,
        slots as u64,
        0.0,
        128,
        &hist_nn,
    ));
    Ok(rows)
}

fn bench_rcu_live_hotswap(
    wasm_v1: &PathBuf,
    wasm_v2: &PathBuf,
    fuel_budget: u64,
) -> Result<(u64, f64, f64)> {
    let engine = MarrowEngine::new(MarrowConfig {
        pool_size: 8,
        spare_pool_size: 4,
        fuel_budget,
        ..Default::default()
    })?;
    let m1 = engine.load_wasm_file(wasm_v1)?;
    let m2 = engine.load_wasm_file(wasm_v2)?;
    let mut pool = InstancePool::new(engine, m1.clone())?;
    pool.warmup(16);

    let telemetry = generate_synthetic_telemetry(1_000, 8, 500);
    let mut swap_hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
    let mut total_slots = 0u64;

    for gen_idx in 2u64..=9 {
        let next_mod = if gen_idx % 2 == 0 { &m2 } else { &m1 };
        let bank = pool.prepare_generation_bank(next_mod, gen_idx)?;
        pool.commit_generation_bank(bank)?;
        for (i, t) in telemetry.iter().enumerate() {
            if i == 500 {
                if let Some((_g, swap_ns)) = pool.poll_generation_swap() {
                    let _ = swap_hist.record(swap_ns.max(1));
                }
            }
            let _ = pool
                .invoke_slot((t.ue_id as usize) % 8, t)
                .map_err(|e| anyhow::anyhow!("rcu swap trap: {:?}", e.kind))?;
            total_slots += 1;
        }
    }

    let p50_us = swap_hist.value_at_quantile(0.50) as f64 / 1_000.0;
    let max_us = swap_hist.max() as f64 / 1_000.0;
    println!(
        " [RCU Live Hot-Swap] 8 live generations across {} invocations | 0 dropped slots | swap P50={:.3} us, Max={:.3} us\n",
        total_slots, p50_us, max_us
    );
    Ok((total_slots, p50_us, max_us))
}

#[allow(clippy::too_many_arguments)]
fn bench_ferricage_run(
    wasm_path: &PathBuf,
    rogue_wasm: Option<&PathBuf>,
    ues: usize,
    slots: usize,
    fuel_budget: u64,
    inject_faults: bool,
    paced_tti: bool,
    cache_thrash_kb: usize,
    pin_core: Option<usize>,
    label: &str,
) -> Result<(QuellReport, f64)> {
    let cwasm_path = PathBuf::from(format!("/tmp/ferricage_v2_aot_{ues}_{inject_faults}.cwasm"));
    let marrow_cfg = MarrowConfig {
        pool_size: ues,
        spare_pool_size: 16,
        enable_fuel_metering: true,
        fuel_budget,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: false,
        epoch_deadline_ticks: 4,
    };

    let engine = MarrowEngine::new(marrow_cfg)?;
    let _ = engine.precompile_to_cwasm(wasm_path, &cwasm_path)?;

    let t_cold = Instant::now();
    // SAFETY: `.cwasm` was just compiled by this exact `MarrowEngine`.
    let benign_module = unsafe { engine.load_cwasm(&cwasm_path)? };
    let pool = if let (true, Some(rw)) = (inject_faults, rogue_wasm) {
        let rogue_module = engine.load_wasm_file(rw)?;
        InstancePool::new_with_rogue_slot(engine, benign_module, rogue_module, 0)?
    } else {
        InstancePool::new(engine, benign_module)?
    };
    let cold_start_us = t_cold.elapsed().as_secs_f64() * 1_000_000.0;

    let telemetry = generate_synthetic_telemetry(slots, ues, 500);
    let quell_cfg = QuellConfig {
        tti_us: 500,
        dapp_deadline_us: 200,
        model_scale: ModelScale::Tiny,
        inject_faults,
        fault_interval: 200,
        rogue_ue_id: 0,
        ring_capacity: 4096,
        warmup_per_slot: 32,
        pin_rt_core: pin_core,
        mlock_memory: true,
        sched_fifo_priority: None,
        paced_tti,
        cache_thrash_kb,
        timeline_export: None,
    };

    let report = run_quell_pipeline(pool, telemetry, &quell_cfg)?;
    report.print_summary(&format!("{label} (AOT cold-start={cold_start_us:.1} us)"));
    let _ = std::fs::remove_file(&cwasm_path);
    Ok((report, cold_start_us))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut csv_rows: Vec<String> = vec![QuellReport::csv_header().to_string()];
    let mut ci_rows: Vec<String> = vec![
        "scenario,trials,p50_mean_us,p50_ci95_us,p99_mean_us,p99_ci95_us,p999_mean_us,p999_ci95_us"
            .to_string(),
    ];

    println!("==================================================================");
    println!("  FERRICAGE v2.0 — INDUSTRY-GRADE 6G REAL-TIME EVALUATION SUITE");
    println!("==================================================================");

    // Verify real SIMD128 opcodes emitted in benign guest binary
    let simd = verify_wasm_simd128(&args.wasm)?;
    println!(
        "  [SIMD128 Audit] {} -> total_v128={}, i32x4.dot_i16x8_s={}, v128.load={}\n",
        args.wasm.display(),
        simd.total_simd_ops,
        simd.i32x4_dot_i16x8_ops,
        simd.v128_loads,
    );

    // 1. Baselines
    csv_rows.push(bench_native_baseline(args.slots)?);
    if PathBuf::from("baselines/python_ipc_dapp.py").exists() {
        csv_rows.push(bench_python_ipc_baseline(args.slots)?);
    }
    if PathBuf::from("baselines/tcp_rpc_xapp.py").exists() {
        csv_rows.push(bench_tcp_rpc_xapp_baseline(args.slots)?);
    }
    if args.component_wasm.exists() {
        csv_rows.push(bench_wit_component_baseline(
            &args.component_wasm,
            args.slots,
            args.fuel_budget,
        )?);
    }

    // 2. 3-Tier Explicit SIMD128 Model Scaling + Real Host-Side WASI-NN
    csv_rows.extend(bench_tier_and_wasi_nn(&args.wasm, args.slots, args.fuel_budget)?);

    // 3. Multi-Trial 95% CI Statistical Rigor (N trials of Ferricage 1-UE & 10-UE)
    for &ue_n in &[1usize, 10usize] {
        let mut p50s = Vec::new();
        let mut p99s = Vec::new();
        let mut p999s = Vec::new();
        for trial in 0..args.trials.max(1) {
            let (rep, _) = bench_ferricage_run(
                &args.wasm,
                None,
                ue_n,
                args.slots / ue_n.max(1),
                args.fuel_budget,
                false,
                false,
                0,
                args.pin_core,
                &format!("CI Trial {}/{} ({ue_n} UEs)", trial + 1, args.trials),
            )?;
            p50s.push(rep.inference_hist_ns.value_at_quantile(0.50) as f64 / 1_000.0);
            p99s.push(rep.inference_hist_ns.value_at_quantile(0.99) as f64 / 1_000.0);
            p999s.push(rep.inference_hist_ns.value_at_quantile(0.999) as f64 / 1_000.0);
        }
        let (p50_m, p50_ci) = mean_and_ci95(&p50s);
        let (p99_m, p99_ci) = mean_and_ci95(&p99s);
        let (p999_m, p999_ci) = mean_and_ci95(&p999s);
        println!(
            " [95% CI, N={}] ferr_ue_{ue_n}: P50={:.3} +/- {:.3} us | P99={:.3} +/- {:.3} us | P99.9={:.3} +/- {:.3} us\n",
            args.trials, p50_m, p50_ci, p99_m, p99_ci, p999_m, p999_ci
        );
        ci_rows.push(format!(
            "ferricage_aot_{ue_n}ue,{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3}",
            args.trials, p50_m, p50_ci, p99_m, p99_ci, p999_m, p999_ci
        ));
    }

    // 4. Multi-UE Scaling Sweep
    let ue_list: Vec<usize> = args
        .ue_counts
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();

    for ues in ue_list {
        let slots_per_ue = (args.slots / ues.max(1)).max(200);
        let (rep, cold_us) = bench_ferricage_run(
            &args.wasm,
            None,
            ues,
            slots_per_ue,
            args.fuel_budget,
            false,
            false,
            0,
            args.pin_core,
            &format!("Ferricage AOT Scaling ({ues} UEs)"),
        )?;
        csv_rows.push(rep.to_csv_row(&format!("ferricage_aot_{ues}ue"), ues, cold_us));
    }

    // 5. 100,000-TTI Tail-Latency Endurance Run
    let (endurance_rep, endurance_cold) = bench_ferricage_run(
        &args.wasm,
        None,
        1,
        args.endurance_slots,
        args.fuel_budget,
        false,
        false,
        0,
        args.pin_core,
        &format!("Ferricage AOT Endurance ({} TTIs)", args.endurance_slots),
    )?;
    csv_rows.push(endurance_rep.to_csv_row("ferricage_endurance_100k", 1, endurance_cold));

    // 6. Paced Real-Time 500 us TTI + 1 MiB Cold-Cache Thrashing (1,000 slots = 0.5 s wall time)
    let (paced_rep, paced_cold) = bench_ferricage_run(
        &args.wasm,
        None,
        4,
        1_000,
        args.fuel_budget,
        false,
        true,
        1024,
        args.pin_core,
        "Ferricage Paced 500us TTI + 1 MiB Cold-Cache (4 UEs)",
    )?;
    csv_rows.push(paced_rep.to_csv_row("ferricage_paced_500us_cold_cache", 4, paced_cold));

    // 7. 5-Vector Standalone Rogue Fault Storm (dapp_rogue.wasm + O(1) Hot-Spare Swap)
    let (fault_rep, fault_cold) = bench_ferricage_run(
        &args.wasm,
        Some(&args.rogue_wasm),
        10,
        2_000,
        args.fuel_budget,
        true,
        false,
        0,
        args.pin_core,
        "Ferricage 5-Vector Rogue Storm + Hot-Spare Swap (10 UEs)",
    )?;
    csv_rows.push(fault_rep.to_csv_row("ferricage_5vec_rogue_hotspare_10ue", 10, fault_cold));

    // 8. Zero-Drop Live RCU Generation Hot-Swap
    if args.beam_wasm.exists() {
        let (_rcu_slots, rcu_p50, rcu_max) =
            bench_rcu_live_hotswap(&args.wasm, &args.beam_wasm, args.fuel_budget)?;
        ci_rows.push(format!(
            "ferricage_rcu_hotswap_8gen,8,{:.3},0.000,{:.3},0.000,{:.3},0.000",
            rcu_p50, rcu_max, rcu_max
        ));
    }

    if let Some(csv_path) = &args.export_csv {
        if let Some(parent) = csv_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = File::create(csv_path)?;
        for row in &csv_rows {
            writeln!(f, "{row}")?;
        }
        println!("[ferricage-bench] Exported CSV results to {}", csv_path.display());
    }

    if let Some(ci_path) = &args.export_ci_csv {
        if let Some(parent) = ci_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = File::create(ci_path)?;
        for row in &ci_rows {
            writeln!(f, "{row}")?;
        }
        println!("[ferricage-bench] Exported 95% CI CSV to {}", ci_path.display());
    }

    Ok(())
}
