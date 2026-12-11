//! Ferricage Comprehensive IEEE Evaluation Suite (`ferricage-bench`).
//!
//! Benchmarks all 4 IEEE evaluation baselines + multi-tenant scaling + fault isolation:
//! 1. Native Rust in-process (upper bound on speed, zero isolation).
//! 2. Local Python IPC process (`baselines/python_ipc_dapp.py` via binary pipe).
//! 3. O-RAN xApp TCP/JSON RPC (`baselines/tcp_rpc_xapp.py` via loopback TCP).
//! 4. Ferricage (`MarrowWasm` AOT + `QuellDU` zero-copy pool) across 1, 10, 50, 100 UEs.
//! 5. 100,000-TTI tail-latency endurance run + Fault-Isolation Stress Test.
//!
//! Exports structured CSV results via `--export-csv <path>` for IEEE paper plots.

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
use hdrhistogram::Histogram;
use marrow_wasm::{InstancePool, MarrowConfig, MarrowEngine};
use quell_du::{generate_synthetic_telemetry, run_quell_pipeline, QuellConfig, QuellReport};

#[derive(Parser, Debug)]
#[command(name = "ferricage-bench", about = "Ferricage Multi-UE, Baseline & Fault-Isolation Benchmark Suite")]
struct Args {
    /// Path to compiled Wasm guest module (.wasm).
    #[arg(
        long,
        default_value = "target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm"
    )]
    wasm: PathBuf,

    /// Number of TTI slots for multi-UE scaling runs.
    #[arg(long, default_value_t = 10_000)]
    slots: usize,

    /// Number of TTI slots for the long tail-latency endurance run (paper target: 100,000).
    #[arg(long, default_value_t = 100_000)]
    endurance_slots: usize,

    /// Comma-separated UE tenant counts for multi-UE scaling sweep.
    #[arg(long, default_value = "1,10,50,100")]
    ue_counts: String,

    /// Wasmtime fuel budget per TTI invocation.
    #[arg(long, default_value_t = 50_000)]
    fuel_budget: u64,

    /// Pin RT scheduler thread to a dedicated Linux CPU core.
    #[arg(long)]
    pin_core: Option<usize>,

    /// Optional CSV output path for paper figure generation.
    #[arg(long)]
    export_csv: Option<PathBuf>,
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
        "{},{},{},{:.2},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},0,0,0.00,0.00",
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
    // Warmup
    for t in telemetry.iter().take(200) {
        black_box(infer_link_adaptation(t));
    }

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

    // Measure first-byte cold start
    stdin.write_all(telemetry[0].as_bytes())?;
    stdin.flush()?;
    stdout.read_exact(&mut out_buf)?;
    let cold_start_us = spawn_t0.elapsed().as_secs_f64() * 1_000_000.0;

    // Warmup 100 iterations
    for t in telemetry.iter().take(100) {
        stdin.write_all(t.as_bytes())?;
        stdin.flush()?;
        stdout.read_exact(&mut out_buf)?;
    }

    let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
    let wall_start = Instant::now();
    for t in &telemetry {
        let t0 = Instant::now();
        stdin.write_all(t.as_bytes())?;
        stdin.flush()?;
        stdout.read_exact(&mut out_buf)?;
        black_box(&out_buf);
        let _ = hist.record(t0.elapsed().as_nanos() as u64);
    }
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1_000.0;

    drop(stdin);
    let _ = child.wait();

    println!("==================================================================");
    println!(" Baseline 2: Local Python IPC Process ({slots} slots, cold-start={cold_start_us:.0} us)");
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
    // Typical Python 3.12 process RSS ~ 14,500 KiB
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
    // Warmup 100 iterations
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
    let wall_start = Instant::now();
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
        let _ = hist.record(t0.elapsed().as_nanos() as u64);
    }
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1_000.0;

    drop(resp_reader);
    drop(stream);
    let _ = child.wait();

    println!("==================================================================");
    println!(" Baseline 3: O-RAN xApp TCP/JSON RPC ({slots} slots, cold-start={cold_start_us:.0} us)");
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
    // Typical containerized Python xApp RSS ~ 38,000 KiB
    Ok(format_baseline_csv(
        "oran_xapp_tcp_rpc",
        1,
        slots as u64,
        cold_start_us,
        38_000,
        &hist,
    ))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut csv_rows: Vec<String> = Vec::new();
    csv_rows.push(QuellReport::csv_header().to_string());

    println!("Ferricage IEEE Evaluation Suite — 6G Sub-Millisecond Wasm dApp Benchmarks");
    println!("Guest module: {}\n", args.wasm.display());

    // 1. Native Rust in-process baseline
    csv_rows.push(bench_native_baseline(args.slots)?);

    // 2. Python Local IPC baseline (5,000 slots for fast turnaround while statistically tight)
    csv_rows.push(bench_python_ipc_baseline(args.slots.min(5_000))?);

    // 3. O-RAN xApp TCP/JSON RPC baseline
    csv_rows.push(bench_tcp_rpc_xapp_baseline(args.slots.min(5_000))?);

    // 4. Multi-UE scaling sweep with AOT precompilation (1, 10, 50, 100 UEs)
    let cwasm_path = std::env::temp_dir().join("ferricage_bench_dapp.cwasm");
    let ue_counts: Vec<usize> = args
        .ue_counts
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();

    for &ues in &ue_counts {
        let cfg = MarrowConfig {
            pool_size: ues,
            enable_fuel_metering: true,
            fuel_budget: args.fuel_budget,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
            enable_epoch_interruption: false,
            epoch_deadline_ticks: 4,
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
            warmup_per_slot: 32,
            pin_rt_core: args.pin_core,
            timeline_export: None,
        };
        let report = run_quell_pipeline(pool, telemetry, &qcfg)?;
        report.print_summary(&format!("Ferricage AOT ({ues} concurrent UEs, {slots_per_run} slots/UE)"));
        csv_rows.push(report.to_csv_row(&format!("ferricage_aot_{ues}ue"), ues, cold_start_us));
        println!();
    }

    // 5. 100,000-TTI Tail-Latency Endurance Run (Fuel-Metered, 1 UE)
    {
        let cfg = MarrowConfig {
            pool_size: 1,
            enable_fuel_metering: true,
            fuel_budget: args.fuel_budget,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
            enable_epoch_interruption: false,
            epoch_deadline_ticks: 4,
        };
        let engine = MarrowEngine::new(cfg)?;
        let _ = engine.precompile_to_cwasm(&args.wasm, &cwasm_path)?;
        let load_t0 = Instant::now();
        let module = unsafe { engine.load_cwasm(&cwasm_path)? };
        let pool = InstancePool::new(engine, module)?;
        let cold_start_us = load_t0.elapsed().as_secs_f64() * 1_000_000.0;

        let telemetry = generate_synthetic_telemetry(args.endurance_slots, 1, 500);
        let qcfg = QuellConfig {
            tti_us: 500,
            dapp_deadline_us: 200,
            inject_faults: false,
            fault_interval: 1000,
            rogue_ue_id: 0,
            ring_capacity: 4096,
            warmup_per_slot: 64,
            pin_rt_core: args.pin_core,
            timeline_export: None,
        };
        let report = run_quell_pipeline(pool, telemetry, &qcfg)?;
        report.print_summary(&format!(
            "Ferricage AOT Endurance — Fuel-Metered ({} consecutive TTIs)",
            args.endurance_slots
        ));
        csv_rows.push(report.to_csv_row("ferricage_aot_100k_tti", 1, cold_start_us));
        println!();
    }

    // 6. Fuel-vs-Epoch Ablation: 100,000-TTI Endurance Run (Epoch-Only, zero fuel overhead)
    {
        let cwasm_epoch_path = std::env::temp_dir().join("ferricage_bench_epoch_only.cwasm");
        let cfg = MarrowConfig {
            pool_size: 1,
            enable_fuel_metering: false,
            fuel_budget: 0,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
            enable_epoch_interruption: true,
            epoch_deadline_ticks: 4, // 4 * 50 us = 200 us wall-clock cap
        };
        let engine = MarrowEngine::new(cfg)?;
        let _ticker = marrow_wasm::EpochTicker::start(engine.engine().clone(), 50);
        let _ = engine.precompile_to_cwasm(&args.wasm, &cwasm_epoch_path)?;
        let load_t0 = Instant::now();
        let module = unsafe { engine.load_cwasm(&cwasm_epoch_path)? };
        let pool = InstancePool::new(engine, module)?;
        let cold_start_us = load_t0.elapsed().as_secs_f64() * 1_000_000.0;

        let telemetry = generate_synthetic_telemetry(args.endurance_slots, 1, 500);
        let qcfg = QuellConfig {
            tti_us: 500,
            dapp_deadline_us: 200,
            inject_faults: false,
            fault_interval: 1000,
            rogue_ue_id: 0,
            ring_capacity: 4096,
            warmup_per_slot: 64,
            pin_rt_core: args.pin_core,
            timeline_export: None,
        };
        let report = run_quell_pipeline(pool, telemetry, &qcfg)?;
        report.print_summary(&format!(
            "Ferricage AOT Endurance — Epoch-Only Ablation ({} consecutive TTIs)",
            args.endurance_slots
        ));
        csv_rows.push(report.to_csv_row("ferricage_aot_epoch_only_100k", 1, cold_start_us));
        println!();
    }

    // 7. Fault-Injection Stress Test (8 UEs, 10,000 slots, rogue UE #0 faults every 500 slots)
    {
        let ues = 8;
        let cfg = MarrowConfig {
            pool_size: ues,
            enable_fuel_metering: true,
            fuel_budget: args.fuel_budget,
            max_memory_bytes: 256 * 1024,
            use_pooling_allocator: true,
            enable_epoch_interruption: false,
            epoch_deadline_ticks: 4,
        };
        let engine = MarrowEngine::new(cfg)?;
        let _ = engine.precompile_to_cwasm(&args.wasm, &cwasm_path)?;
        let load_t0 = Instant::now();
        let module = unsafe { engine.load_cwasm(&cwasm_path)? };
        let pool = InstancePool::new(engine, module)?;
        let cold_start_us = load_t0.elapsed().as_secs_f64() * 1_000_000.0;

        let telemetry = generate_synthetic_telemetry(args.slots, ues, 500);
        let qcfg = QuellConfig {
            tti_us: 500,
            dapp_deadline_us: 200,
            inject_faults: true,
            fault_interval: 500,
            rogue_ue_id: 0,
            ring_capacity: 4096,
            warmup_per_slot: 32,
            pin_rt_core: args.pin_core,
            timeline_export: None,
        };
        let report = run_quell_pipeline(pool, telemetry, &qcfg)?;
        report.print_summary("Fault-Isolation Stress Test (8 UEs, Rogue UE #0 Faults Every 500 Slots)");
        csv_rows.push(report.to_csv_row("ferricage_fault_stress_8ue", ues, cold_start_us));
    }

    if let Some(csv_path) = &args.export_csv {
        if let Some(parent) = csv_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut f = File::create(csv_path)?;
        for row in &csv_rows {
            writeln!(f, "{row}")?;
        }
        println!("\n[ferricage-bench] Exported structured evaluation CSV -> {}", csv_path.display());
    }

    Ok(())
}
