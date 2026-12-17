//! QuellDU v2.0 CLI runner: executes real-time 6G TTI scheduling with standalone untrusted
//! `.wasm` dApps, optional paced cold-cache TTI mode, `mlockall`/`SCHED_FIFO` hardening,
//! and 5-vector adversarial fault injection.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, ValueEnum};
use ferricage_dapp_sdk::ModelScale;
use marrow_wasm::{verify_wasm_simd128, InstancePool, MarrowConfig, MarrowEngine};
use quell_du::{generate_synthetic_telemetry, load_binary_trace, run_quell_pipeline, QuellConfig};

#[derive(ValueEnum, Debug, Clone, Copy)]
enum CliScale {
    Tiny,
    Medium,
    Large,
}

impl From<CliScale> for ModelScale {
    fn from(s: CliScale) -> Self {
        match s {
            CliScale::Tiny => ModelScale::Tiny,
            CliScale::Medium => ModelScale::Medium,
            CliScale::Large => ModelScale::Large,
        }
    }
}

#[derive(Parser, Debug)]
#[command(name = "quell-du", about = "Ferricage v2.0 QuellDU Real-Time 6G DU Scheduler")]
struct Args {
    /// Path to compiled benign Wasm guest module (.wasm).
    #[arg(long, default_value = "target/wasm-guests/dapp_link_adapt.wasm")]
    wasm: PathBuf,

    /// Path to independent adversarial rogue guest module (.wasm) mounted on UE 0 when --inject-faults is set.
    #[arg(long, default_value = "target/wasm-guests/dapp_rogue.wasm")]
    rogue_wasm: PathBuf,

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

    /// Neural policy tier to run on benign slots (tiny = 848 MACs, medium = 8,000 MACs, large = 28,288 MACs).
    #[arg(long, value_enum, default_value_t = CliScale::Tiny)]
    scale: CliScale,

    /// TTI duration in microseconds (500 = 0.5 ms, 1000 = 1 ms).
    #[arg(long, default_value_t = 500)]
    tti_us: u64,

    /// Per-dApp execution deadline budget in microseconds.
    #[arg(long, default_value_t = 200)]
    deadline_us: u64,

    /// Wasmtime deterministic instruction-fuel budget per TTI.
    #[arg(long, default_value_t = 250_000)]
    fuel_budget: u64,

    /// Enable 5-vector rogue dApp fault-injection scenario using standalone `dapp_rogue.wasm`.
    #[arg(long, default_value_t = false)]
    inject_faults: bool,

    /// Slot interval between injected faults when `--inject-faults` is enabled.
    #[arg(long, default_value_t = 1_000)]
    fault_interval: u64,

    /// Pace slot execution to real-time TTI cadence (`--tti-us`).
    #[arg(long, default_value_t = false)]
    paced_tti: bool,

    /// Touch a pre-allocated L1/L2 cache-eviction buffer (KiB) between TTIs (0 = disabled).
    #[arg(long, default_value_t = 0)]
    cache_thrash_kb: usize,

    /// Attempt `mlockall(MCL_CURRENT | MCL_FUTURE)` before entering the RT hot loop.
    #[arg(long, default_value_t = false)]
    mlock: bool,

    /// Optional `SCHED_FIFO` priority (1..=99); degrades gracefully without CAP_SYS_NICE.
    #[arg(long)]
    sched_fifo: Option<i32>,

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

    let wasm_bytes = std::fs::read(&args.wasm)?;
    if let Ok(simd) = verify_wasm_simd128(&args.wasm) {
        println!(
            "[MarrowWasm] Guest SIMD128 verification ({}): total_v128_ops={}, i32x4.dot_i16x8_s={}, v128.load={}",
            args.wasm.display(),
            simd.total_simd_ops,
            simd.i32x4_dot_i16x8_ops,
            simd.v128_loads,
        );
    }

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
                "Sionna Trace Replay ({} slots, {} UEs, scale={:?}, faults={})",
                hdr.num_slots, hdr.num_ues, args.scale, args.inject_faults
            ),
        )
    } else {
        let records = generate_synthetic_telemetry(args.slots, args.ues, args.tti_us);
        (
            records,
            args.ues,
            format!(
                "6G TTI Loop ({} slots, {} UEs, scale={:?}, paced={}, faults={})",
                args.slots, args.ues, args.scale, args.paced_tti, args.inject_faults
            ),
        )
    };

    let marrow_cfg = MarrowConfig {
        pool_size: num_ues.max(1),
        spare_pool_size: 8,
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

    let benign_module = if let Some(cwasm_path) = &args.aot_cache {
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
        engine.load_wasm_bytes(&wasm_bytes)?
    };

    let pool = if args.inject_faults {
        let rogue_module = engine.load_wasm_file(&args.rogue_wasm)?;
        InstancePool::new_with_rogue_slot(engine, benign_module, rogue_module, 0)?
    } else {
        InstancePool::new(engine, benign_module)?
    };

    let quell_cfg = QuellConfig {
        tti_us: args.tti_us,
        dapp_deadline_us: args.deadline_us,
        model_scale: args.scale.into(),
        inject_faults: args.inject_faults,
        fault_interval: args.fault_interval,
        rogue_ue_id: 0,
        ring_capacity: 4096,
        warmup_per_slot: 32,
        pin_rt_core: args.pin_core,
        mlock_memory: args.mlock,
        sched_fifo_priority: args.sched_fifo,
        paced_tti: args.paced_tti,
        cache_thrash_kb: args.cache_thrash_kb,
        timeline_export: args.export_timeline.map(|p| (p, 450, 650)),
    };

    let report = run_quell_pipeline(pool, telemetry, &quell_cfg)?;
    report.print_summary(&label);
    Ok(())
}
