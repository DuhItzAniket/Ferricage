//! Measures what the sandbox costs, what it competes with, and the longest time a hostile guest
//! can hold the real-time thread. Every CSV row is computed from samples taken in this run.
//! Nothing here compares against a network or a container.
//!
//! Linux only. Run on an otherwise idle machine and name the machine with the results.

mod baselines;

use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use baselines::{native_in_process, native_other_process, Jail, Wait};
use clap::Parser;
use ferricage_dapp_sdk::{LinkAdaptationAction, ModelScale, SlotTelemetry};
use hdrhistogram::Histogram;
use marrow_wasm::{ComponentHost, InstancePool, MarrowConfig, MarrowEngine, Recovery, TrapKind};
use quell_du::{generate_synthetic_telemetry, pin_current_thread_to_core, run_quell_pipeline, QuellConfig, QuellReport};

pub const WARMUP: usize = 500;

/// Names of the hostile guest's attacks, in the order of `guests/dapp-rogue/src/lib.rs`.
const ATTACKS: [&str; 13] = [
    "infinite_loop",
    "out_of_bounds_write",
    "memory_growth",
    "stack_overflow",
    "forged_hostcall_pointer",
    "hostcall_loop",
    "memory_fill_loop",
    "slow_instruction_loop",
    "output_mcs_255",
    "output_power_plus_127_db",
    "output_for_another_ue",
    "output_nan",
    "output_for_another_slot",
];
const ATTACK_PERIOD: u64 = 200;

#[derive(Parser)]
struct Args {
    /// Directory with the compiled guests.
    #[arg(long, default_value = "target/wasm-guests")]
    guests: PathBuf,
    /// Calls per latency measurement.
    #[arg(long, default_value_t = 100_000)]
    calls: usize,
    /// Repetitions of each attack.
    #[arg(long, default_value_t = 500)]
    attack_reps: usize,
    /// How long to repeat the slowest attack next to its control.
    #[arg(long, default_value_t = 30)]
    worst_case_seconds: u64,
    /// Rounds of the latency comparison, to show run-to-run spread.
    #[arg(long, default_value_t = 3)]
    rounds: usize,
    /// Slots in each slot-clocked run (500 us each).
    #[arg(long, default_value_t = 10_000)]
    slots: usize,
    /// Core for the real-time thread. Child processes get the core two above it.
    #[arg(long)]
    pin_core: Option<usize>,
    /// Write `latency.csv`, `stall.csv`, `worst_case.csv`, `slots.csv` and `machine.txt` here.
    #[arg(long)]
    out: Option<PathBuf>,
}

pub fn histogram() -> Result<Histogram<u64>> {
    Ok(Histogram::new_with_bounds(1, 60_000_000_000, 3)?)
}

fn quantiles(h: &Histogram<u64>) -> String {
    let us = |q| h.value_at_quantile(q) as f64 / 1_000.0;
    format!("{},{:.3},{:.3},{:.3},{:.3}", h.len(), us(0.50), us(0.99), us(0.999), h.max() as f64 / 1_000.0)
}

fn pool(guests: &Path, names: &[&str], cfg: MarrowConfig) -> Result<InstancePool> {
    let engine = MarrowEngine::new(MarrowConfig { pool_size: names.len(), ..cfg })?;
    let modules = names.iter().map(|n| engine.load_wasm_file(guests.join(n))).collect::<Result<_, _>>()?;
    Ok(InstancePool::with_modules(engine, modules)?)
}

/// Accepted calls, and how many healthy calls the host stopped. The policy itself never fails, so
/// every stop means the operating system paused this thread for longer than the budget.
fn wasm(guests: &Path, telemetry: &[SlotTelemetry], cfg: MarrowConfig) -> Result<(Histogram<u64>, u64)> {
    let mut pool = pool(guests, &["dapp_link_adapt.wasm"], MarrowConfig { max_strikes: u32::MAX, ..cfg })?;
    let (mut h, mut stopped) = (histogram()?, 0);
    for (i, t) in telemetry.iter().enumerate() {
        let t0 = Instant::now();
        let out = pool.invoke_slot(0, t);
        let ns = t0.elapsed().as_nanos() as u64;
        match black_box(out) {
            Ok(_) if i >= WARMUP => h.saturating_record(ns.max(1)),
            Ok(_) => {}
            Err(e) if e.kind == TrapKind::EpochDeadline => stopped += 1,
            Err(e) => anyhow::bail!("healthy guest failed: {:?}", e.kind),
        }
    }
    Ok((h, stopped))
}

fn component(guests: &Path, telemetry: &[SlotTelemetry]) -> Result<(Histogram<u64>, u64)> {
    let new_host = || ComponentHost::from_file(guests.join("dapp_component.wasm"), &MarrowConfig::default());
    let (mut host, mut h, mut stopped) = (new_host()?, histogram()?, 0);
    for (i, t) in telemetry.iter().enumerate() {
        let t0 = Instant::now();
        let out = host.invoke_slot(t);
        let ns = t0.elapsed().as_nanos() as u64;
        match black_box(out) {
            Ok(_) if i >= WARMUP => h.saturating_record(ns.max(1)),
            Ok(_) => {}
            Err(_) => {
                stopped += 1;
                anyhow::ensure!(stopped < 100, "the component guest keeps failing");
                host = new_host()?;
            }
        }
    }
    Ok((h, stopped))
}

/// Time from the call until the host has its fallback and the tenant is replaced.
fn stalls(guests: &Path, attack: usize, reps: usize, cfg: MarrowConfig) -> Result<(Histogram<u64>, Vec<String>)> {
    let mut pool = pool(guests, &["dapp_rogue.wasm"], MarrowConfig { max_strikes: u32::MAX, ..cfg })?;
    pool.warmup(50);
    let t = SlotTelemetry { slot_id: (attack as u64 + 1) * ATTACK_PERIOD, ue_id: 7, ..Default::default() };
    let mut h = histogram()?;
    let mut kinds: Vec<String> = Vec::new();
    while h.len() < reps as u64 {
        let t0 = Instant::now();
        let out = pool.invoke_slot(0, &t);
        black_box(LinkAdaptationAction::safe_fallback(&t));
        let recovery = pool.recover_tenant(0);
        let ns = t0.elapsed().as_nanos() as u64;
        match out {
            Ok(o) => anyhow::bail!("{} was accepted: {:?}", ATTACKS[attack], o.action),
            Err(e) if e.kind == TrapKind::AwaitingSpare => {}
            Err(e) => {
                h.saturating_record(ns);
                let kind = format!("{:?}", e.kind).replace(',', ";");
                if !kinds.contains(&kind) {
                    kinds.push(kind);
                }
            }
        }
        if recovery == Recovery::AwaitingSpare {
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
    Ok((h, kinds))
}

/// The attack that holds the thread longest, taking turns with a busy-wait of about the same
/// length that involves no guest. Both are paused by the machine equally often, so the busy-wait
/// shows how much of the attack's tail is the machine.
fn worst_case(guests: &Path, seconds: u64) -> Result<[(&'static str, Histogram<u64>); 2]> {
    let mut pool = pool(guests, &["dapp_rogue.wasm"], MarrowConfig { max_strikes: u32::MAX, ..Default::default() })?;
    let slow = ATTACKS.iter().position(|a| *a == "slow_instruction_loop").context("attack list")? as u64;
    let t = SlotTelemetry { slot_id: (slow + 1) * ATTACK_PERIOD, ..Default::default() };
    let (mut attack, mut control) = (histogram()?, histogram()?);
    let begin = Instant::now();
    while begin.elapsed().as_secs() < seconds {
        let t0 = Instant::now();
        let out = pool.invoke_slot(0, &t);
        pool.recover_tenant(0);
        let ns = t0.elapsed().as_nanos() as u64;
        match out {
            Err(e) if e.kind == TrapKind::AwaitingSpare => {}
            Err(_) => attack.saturating_record(ns),
            Ok(_) => anyhow::bail!("the attack was accepted"),
        }
        let t0 = Instant::now();
        while t0.elapsed().as_micros() < 200 {
            std::hint::spin_loop();
        }
        control.saturating_record(t0.elapsed().as_nanos() as u64);
        while pool.available_spares(0) == 0 {
            std::hint::spin_loop();
        }
    }
    Ok([("slow_instruction_loop", attack), ("busy_wait_200us_no_guest", control)])
}

fn slot_run(guests: &Path, names: &[&str], args: &Args, cfg: MarrowConfig, quell: QuellConfig) -> Result<QuellReport> {
    let telemetry = generate_synthetic_telemetry(args.slots, names.len(), quell.tti_us);
    run_quell_pipeline(pool(guests, names, cfg)?, telemetry, &QuellConfig { pin_rt_core: args.pin_core, ..quell })
}

/// Enough about the machine to read the numbers; no host or user name.
fn machine() -> String {
    let read = |p: &str| fs::read_to_string(p).unwrap_or_default();
    let cpu = read("/proc/cpuinfo");
    let model = cpu.lines().find(|l| l.starts_with("model name")).unwrap_or("model name: unknown").to_string();
    format!(
        "{model}\nlogical cpus: {}\nkernel: {}load average: {}governor: {}\n",
        cpu.lines().filter(|l| l.starts_with("processor")).count(),
        read("/proc/sys/kernel/osrelease"),
        read("/proc/loadavg"),
        read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").trim().replace('\n', "")
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    let g = args.guests.as_path();
    if let Some(core) = args.pin_core {
        anyhow::ensure!(pin_current_thread_to_core(core), "cannot pin to core {core}");
    }
    let child_core = args.pin_core.map(|c| c + 2);
    let info = machine();
    print!("{info}");

    let telemetry = generate_synthetic_telemetry(args.calls + WARMUP, 1, 500);
    let tenth = &telemetry[..args.calls / 10 + WARMUP];
    let fuel_only = MarrowConfig { enable_epoch_interruption: false, ..Default::default() };
    let mut latency = vec!["round,setup,healthy_calls_stopped,n,p50_us,p99_us,p999_us,max_us".to_string()];
    for round in 1..=args.rounds {
        let mut row = |name: &str, (h, stopped): (Histogram<u64>, u64)| {
            latency.push(format!("{round},{name},{stopped},{}", quantiles(&h)));
            println!("{}", latency[latency.len() - 1]);
        };
        row("native_in_process", (native_in_process(&telemetry)?, 0));
        row("wasm_default_limits", wasm(g, &telemetry, MarrowConfig::default())?);
        row("wasm_fuel_only", wasm(g, &telemetry, fuel_only.clone())?);
        row("wasm_component_model", component(g, &telemetry)?);
        row("process_shm_spin", (native_other_process(&telemetry, Wait::Spin, Jail::None, child_core)?, 0));
        row("process_shm_spin_seccomp_strict", (native_other_process(&telemetry, Wait::Spin, Jail::Strict, child_core)?, 0));
        row("process_shm_futex_seccomp_filter", (native_other_process(tenth, Wait::Futex, Jail::FutexOnly, child_core)?, 0));
    }

    let mut stall = vec!["limits,attack,stopped_by,n,p50_us,p99_us,p999_us,max_us".to_string()];
    for (limits, cfg) in [("default", MarrowConfig::default()), ("fuel_only", fuel_only)] {
        for (i, name) in ATTACKS.iter().enumerate() {
            let (h, kinds) = stalls(g, i, args.attack_reps, cfg.clone())?;
            stall.push(format!("{limits},{name},{},{}", kinds.join("|"), quantiles(&h)));
            println!("{}", stall[stall.len() - 1]);
        }
    }

    let mut worst = vec!["what,n,p50_us,p99_us,p999_us,max_us".to_string()];
    for (name, h) in worst_case(g, args.worst_case_seconds)? {
        worst.push(format!("{name},{}", quantiles(&h)));
        println!("{}", worst[worst.len() - 1]);
    }

    let paced = QuellConfig { paced_tti: true, mlock_memory: true, ..Default::default() };
    let mut slots = vec![QuellReport::csv_header().to_string()];
    let healthy = vec!["dapp_link_adapt.wasm"; 10];
    let mut one_rogue = healthy.clone();
    one_rogue[0] = "dapp_rogue.wasm";
    // The large load burns more than the default fuel; it is a load, not an attack.
    let more_fuel = MarrowConfig { fuel_budget: 2_000_000, ..Default::default() };
    let never_evict = MarrowConfig { max_strikes: u32::MAX, ..Default::default() };
    for (name, names, cfg, quell) in [
        ("paced_10_healthy", &healthy, MarrowConfig::default(), paced.clone()),
        ("paced_10_healthy_1mib_cache_sweep", &healthy, MarrowConfig::default(), QuellConfig { cache_thrash_kb: 1024, ..paced.clone() }),
        ("paced_9_healthy_1_rogue", &one_rogue, MarrowConfig::default(), paced.clone()),
        ("paced_9_healthy_1_rogue_never_evicted", &one_rogue, never_evict, paced.clone()),
        ("paced_10_large_load", &healthy, more_fuel, QuellConfig { model_scale: ModelScale::Large, ..paced.clone() }),
    ] {
        let report = slot_run(g, names, &args, cfg, quell)?;
        report.print_summary(name);
        slots.push(report.to_csv_row(name, names.len()));
    }

    if let Some(dir) = &args.out {
        fs::create_dir_all(dir)?;
        for (name, rows) in [("latency.csv", &latency), ("stall.csv", &stall), ("worst_case.csv", &worst), ("slots.csv", &slots)] {
            fs::write(dir.join(name), rows.join("\n") + "\n").with_context(|| name)?;
        }
        fs::write(dir.join("machine.txt"), info)?;
        println!("wrote {}", dir.display());
    }
    Ok(())
}
