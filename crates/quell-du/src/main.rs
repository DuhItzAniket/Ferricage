//! QuellDU CLI runner: executes a 10,000-slot real-time TTI simulation
//! with optional Sionna binary trace replay, AOT `.cwasm` precompilation,
//! and toggleable rogue-dApp fault injection.

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use marrow_wasm::{InstancePool, MarrowConfig, MarrowEngine};
use quell_du::{generate_synthetic_telemetry, load_binary_trace, run_quell_pipeline, QuellConfig};

#[derive(Parser, Debug)]
#[command(name = "quell-du", about = "Ferricage QuellDU Real-Time 6G DU Scheduler")]
struct Args {
    /// Path to compiled Wasm guest module (.wasm).
    #[arg(
        long,
        default_value = "target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm"
    )]
    wasm: PathBuf,

    /// Optional path to precompile and load an AOT `.cwasm` artifact.
    #[arg(long)]
    aot_cache: Option<PathBuf>,

    /// Optional binary channel trace file produced by `sionna_env/generate_traces.py`.
    #[arg(long)]
    trace: Option<PathBuf>,

    /// Number of TTI slots to simulate (ignored if --trace is provided).
    #[arg(long, default_value_t = 10_000)]
    slots: usize,

    /// Number of concurrent UEs / dApp instances (ignored if --trace is provided).
    #[arg(long, default_value_t = 1)]
    ues: usize,

    /// TTI duration in microseconds (500 = 0.5 ms, 1000 = 1 ms).
    #[arg(long, default_value_t = 500)]
    tti_us: u64,

    /// Per-dApp execution deadline budget in microseconds.
    #[arg(long, default_value_t = 200)]
    deadline_us: u64,

    /// Wasmtime deterministic instruction-fuel budget per TTI.
    #[arg(long, default_value_t = 50_000)]
    fuel_budget: u64,

    /// Enable rogue dApp fault-injection scenario (InfiniteLoop / OOB / MemoryExhaustion).
    #[arg(long, default_value_t = false)]
    inject_faults: bool,

    /// Slot interval between injected faults when `--inject-faults` is enabled.
    #[arg(long, default_value_t = 1_000)]
    fault_interval: u64,

    /// Enable dual wall-clock epoch interruption watchdog alongside fuel metering.
    #[arg(long, default_value_t = false)]
    epoch_watchdog: bool,

    /// Optional Linux CPU core ID to pin the real-time scheduling thread.
    #[arg(long)]
    pin_core: Option<usize>,

    /// Optional CSV path to export per-slot noisy-neighbor timeline (slots 450..650).
    #[arg(long)]
    export_timeline: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let (telemetry, num_ues, label) = if let Some(trace_path) = &args.trace {
        let (hdr, records) = load_binary_trace(trace_path)?;
        println!(
            "[QuellDU] Loaded Sionna binary trace: {} slots x {} UEs ({} records, TTI={} us)",
            hdr.num_slots,
            hdr.num_ues,
            records.len(),
            hdr.tti_us
        );
        (
            records,
            hdr.num_ues as usize,
            format!(
                "Sionna Trace Replay ({} slots, {} UEs, faults={})",
                hdr.num_slots, hdr.num_ues, args.inject_faults
            ),
        )
    } else {
        let records = generate_synthetic_telemetry(args.slots, args.ues, args.tti_us);
        (
            records,
            args.ues,
            format!(
                "Synthetic 6G TTI Loop ({} slots, {} UEs, faults={})",
                args.slots, args.ues, args.inject_faults
            ),
        )
    };

    let marrow_cfg = MarrowConfig {
        pool_size: num_ues.max(1),
        enable_fuel_metering: true,
        fuel_budget: args.fuel_budget,
        max_memory_bytes: 256 * 1024,
        use_pooling_allocator: true,
        enable_epoch_interruption: args.epoch_watchdog,
        epoch_deadline_ticks: 4,
    };

    let engine = MarrowEngine::new(marrow_cfg)?;
    let _epoch_ticker = if args.epoch_watchdog {
        Some(marrow_wasm::EpochTicker::start(engine.engine().clone(), 50))
    } else {
        None
    };

    let module = if let Some(cwasm_path) = &args.aot_cache {
        let bytes = engine.precompile_to_cwasm(&args.wasm, cwasm_path)?;
        println!(
            "[MarrowWasm] AOT precompiled {} -> {} ({} KiB)",
            args.wasm.display(),
            cwasm_path.display(),
            bytes / 1024
        );
        // SAFETY: We just generated this `.cwasm` with the exact same `MarrowEngine`.
        unsafe { engine.load_cwasm(cwasm_path)? }
    } else {
        engine.load_wasm_file(&args.wasm)?
    };

    let pool = InstancePool::new(engine, module)?;
    let quell_cfg = QuellConfig {
        tti_us: args.tti_us,
        dapp_deadline_us: args.deadline_us,
        inject_faults: args.inject_faults,
        fault_interval: args.fault_interval,
        rogue_ue_id: 0,
        ring_capacity: 4096,
        warmup_per_slot: 32,
        pin_rt_core: args.pin_core,
        timeline_export: args.export_timeline.map(|p| (p, 450, 650)),
    };

    let report = run_quell_pipeline(pool, telemetry, &quell_cfg)?;
    report.print_summary(&label);
    Ok(())
}
