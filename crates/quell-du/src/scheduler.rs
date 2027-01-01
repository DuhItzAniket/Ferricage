//! QuellDU: a slot-clocked test scheduler around the tenant pool.
//!
//! Three threads: a telemetry producer, the real-time loop, and a metrics collector, joined by
//! single-producer single-consumer rings. The telemetry is synthetic or a recorded file. No
//! radio stack is attached.
//!
//! Counting rules, used only with `paced_tti` because without a clock nothing can be late:
//!   - a slot is **dropped** if the loop reaches it after the slot has already ended; none of
//!     its calls are made;
//!   - an action is **late** if it is finished after the end of its own slot.

use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use ferricage_dapp_sdk::{LinkAdaptationAction, ModelScale, SlotTelemetry};
use hdrhistogram::Histogram;
use marrow_wasm::{InstancePool, Recovery, TrapKind};
use rtrb::RingBuffer;

use crate::rt_sys::{
    apply_rt_hardening, pace_until, CacheThrasher, RtHardeningStatus, ThreadRusage,
};

/// Configuration for a QuellDU real-time scheduling run.
#[derive(Debug, Clone)]
pub struct QuellConfig {
    /// TTI interval in microseconds (e.g., 500 us for 30 kHz SCS, 1000 us for 15 kHz SCS).
    pub tti_us: u64,
    /// Per-dApp execution deadline budget in microseconds (e.g., 200 us).
    pub dapp_deadline_us: u64,
    /// Neural policy tier to execute on benign slots (`Tiny`, `Medium`, or `Large`).
    pub model_scale: ModelScale,
    /// Capacity of lock-free ingress/egress ring buffers.
    pub ring_capacity: usize,
    /// Unmeasured warmup invocations per pool slot prior to real-time latency recording.
    pub warmup_per_slot: usize,
    /// Optional Linux CPU core ID to pin the real-time scheduling thread via `sched_setaffinity`.
    pub pin_rt_core: Option<usize>,
    /// Attempt `mlockall(MCL_CURRENT | MCL_FUTURE)` prior to entering the hot loop.
    pub mlock_memory: bool,
    /// Optional `SCHED_FIFO` priority (1..=99); falls back gracefully if unprivileged.
    pub sched_fifo_priority: Option<i32>,
    /// Pace slot arrivals to genuine real-time `tti_us` cadence (instead of back-to-back saturation).
    pub paced_tti: bool,
    /// Pre-allocated cache-eviction buffer size in KiB touched between paced TTIs (0 = disabled).
    pub cache_thrash_kb: usize,
    /// Optional (path, slot_start, slot_end) to export per-slot noisy-neighbor timeline CSV off the hot path.
    pub timeline_export: Option<(std::path::PathBuf, u64, u64)>,
}

impl Default for QuellConfig {
    fn default() -> Self {
        Self {
            tti_us: 500,
            dapp_deadline_us: 200,
            model_scale: ModelScale::Tiny,
            ring_capacity: 4096,
            warmup_per_slot: 32,
            pin_rt_core: None,
            mlock_memory: false,
            sched_fifo_priority: None,
            paced_tti: false,
            cache_thrash_kb: 0,
            timeline_export: None,
        }
    }
}

/// What happened to one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallResult {
    /// The guest's answer was used.
    Accepted,
    /// The guest misbehaved; the host fallback was used.
    Faulted(TrapKind),
    /// The guest was not run (waiting for a spare, or evicted); the host fallback was used.
    NotRun(TrapKind),
    /// The whole slot was dropped.
    SlotDropped,
}

/// One row per call, sent to the collector.
#[derive(Debug, Clone, Copy)]
struct SlotMetric {
    slot_id: u64,
    ue_id: u32,
    /// From just before the call until its answer or its fallback is ready, recovery included.
    latency_ns: u64,
    swap_ns: Option<u64>,
    fuel_consumed: u64,
    mcs_index: u8,
    result: CallResult,
    late: bool,
}

/// Slot accounting against the slot clock.
#[derive(Debug, Clone, Copy, Default)]
pub struct SlotClock {
    pub slots: u64,
    pub dropped_slots: u64,
    pub late_actions: u64,
}

/// Everything measured in one run. Latencies include fault handling.
#[derive(Debug)]
pub struct QuellReport {
    pub calls: u64,
    pub accepted: u64,
    pub faults: u64,
    pub faults_out_of_fuel: u64,
    pub faults_oob_memory: u64,
    pub faults_unreachable: u64,
    pub faults_stack_overflow: u64,
    pub faults_wall_clock: u64,
    /// The guest returned normally but the host refused its answer.
    pub faults_invalid_output: u64,
    pub faults_other: u64,
    /// Healthy or not, the guest was stopped because the operating system paused the host
    /// thread. Not a strike. Included in `faults`.
    pub host_pauses: u64,
    /// Calls answered by the fallback because the tenant had no instance.
    pub not_run: u64,
    pub evicted_tenants: usize,
    pub hostcall_rejections: u64,
    /// Calls longer than `dapp_deadline_us`, faulted ones included.
    pub calls_over_budget: u64,
    /// `None` if the run had no slot clock.
    pub slot_clock: Option<SlotClock>,
    pub avg_fuel_consumed: f64,
    pub total_linear_mem_kb: usize,
    pub wall_time_ms: f64,
    pub rt_hardening: RtHardeningStatus,
    pub rt_rusage_delta: ThreadRusage,
    /// Accepted calls.
    pub accepted_ns: Histogram<u64>,
    /// Faulted calls: until the trap or refusal, plus fallback and recovery.
    pub fault_ns: Histogram<u64>,
    /// The spare swap alone.
    pub swap_ns: Histogram<u64>,
}

fn us(h: &Histogram<u64>, q: f64) -> String {
    if h.is_empty() {
        "na".into()
    } else {
        format!("{:.3}", h.value_at_quantile(q) as f64 / 1_000.0)
    }
}

impl QuellReport {
    pub fn csv_header() -> &'static str {
        "scenario,tenants,calls,guest_mem_kib,p50_us,p99_us,p999_us,max_us,stdev_us,faults,host_pauses,invalid_outputs,not_run,evicted,fault_call_p50_us,fault_call_max_us,swap_p50_us,calls_over_budget,slots,dropped_slots,late_actions,ru_nivcsw"
    }

    pub fn to_csv_row(&self, scenario: &str, tenants: usize) -> String {
        let h = &self.accepted_ns;
        let clock = self.slot_clock.map_or("na,na,na".to_string(), |c| {
            format!("{},{},{}", c.slots, c.dropped_slots, c.late_actions)
        });
        format!(
            "{scenario},{tenants},{},{},{},{},{},{},{:.3},{},{},{},{},{},{},{},{},{},{clock},{}",
            self.calls,
            self.total_linear_mem_kb,
            us(h, 0.50),
            us(h, 0.99),
            us(h, 0.999),
            us(h, 1.0),
            h.stdev() / 1_000.0,
            self.faults,
            self.host_pauses,
            self.faults_invalid_output,
            self.not_run,
            self.evicted_tenants,
            us(&self.fault_ns, 0.50),
            us(&self.fault_ns, 1.0),
            us(&self.swap_ns, 0.50),
            self.calls_over_budget,
            self.rt_rusage_delta.nivcsw,
        )
    }

    pub fn print_summary(&self, label: &str) {
        println!("== {label}");
        println!(
            "   calls {}, accepted {}, faults {}, not run {}, evicted tenants {}",
            self.calls, self.accepted, self.faults, self.not_run, self.evicted_tenants
        );
        println!(
            "   faults: fuel {}, wall clock {}, memory {}, unreachable {}, stack {}, refused answer {}, other {}, host paused {}; host pointers refused {}",
            self.faults_out_of_fuel,
            self.faults_wall_clock,
            self.faults_oob_memory,
            self.faults_unreachable,
            self.faults_stack_overflow,
            self.faults_invalid_output,
            self.faults_other,
            self.host_pauses,
            self.hostcall_rejections
        );
        for (name, h) in [("accepted", &self.accepted_ns), ("faulted", &self.fault_ns), ("swap only", &self.swap_ns)] {
            println!(
                "   {name:<10} n={:<7} P50 {} P99 {} P99.9 {} max {} us",
                h.len(),
                us(h, 0.50),
                us(h, 0.99),
                us(h, 0.999),
                us(h, 1.0)
            );
        }
        match self.slot_clock {
            Some(c) => println!(
                "   slot clock: {} slots, {} dropped, {} late actions; {} calls over budget",
                c.slots, c.dropped_slots, c.late_actions, self.calls_over_budget
            ),
            None => println!("   no slot clock in this run; {} calls over budget", self.calls_over_budget),
        }
        println!(
            "   fuel per accepted call {:.0}; guest memory {} KiB; involuntary switches {}; wall {:.1} ms; mlock {}, fifo {}",
            self.avg_fuel_consumed,
            self.total_linear_mem_kb,
            self.rt_rusage_delta.nivcsw,
            self.wall_time_ms,
            self.rt_hardening.mlockall_ok,
            self.rt_hardening.sched_fifo_ok
        );
    }
}

fn histogram() -> Result<Histogram<u64>> {
    Ok(Histogram::new_with_bounds(1, 60_000_000_000, 3)?)
}

/// Collector state.
struct Totals {
    accepted_ns: Histogram<u64>,
    fault_ns: Histogram<u64>,
    swap_ns: Histogram<u64>,
    /// fuel, wall clock, memory, unreachable, stack, refused answer, other, host paused
    by_kind: [u64; 8],
    not_run: u64,
    over_budget: u64,
    late: u64,
    fuel: u64,
}

fn result_code(r: CallResult) -> &'static str {
    match r {
        CallResult::Accepted => "accepted",
        CallResult::SlotDropped => "slot_dropped",
        CallResult::NotRun(TrapKind::Evicted) => "evicted",
        CallResult::NotRun(_) => "awaiting_spare",
        CallResult::Faulted(k) => match k {
            TrapKind::OutOfFuel => "fuel",
            TrapKind::EpochDeadline => "wall_clock",
            TrapKind::HostPaused => "host_paused",
            TrapKind::MemoryOutOfBounds => "memory",
            TrapKind::Unreachable => "unreachable",
            TrapKind::StackOverflow => "stack",
            TrapKind::InvalidOutput(_) => "refused_answer",
            _ => "other",
        },
    }
}

/// Replay `telemetry_stream` (ordered by slot) through the pool. UE `u` is served by tenant
/// `u % pool_size`.
pub fn run_quell_pipeline(
    mut pool: InstancePool,
    telemetry_stream: Vec<SlotTelemetry>,
    cfg: &QuellConfig,
) -> Result<QuellReport> {
    let rt_hardening = apply_rt_hardening(cfg.mlock_memory, cfg.sched_fifo_priority, cfg.pin_rt_core);
    pool.warmup(cfg.warmup_per_slot);
    let mut thrasher = CacheThrasher::new(cfg.cache_thrash_kb);

    let total = telemetry_stream.len();
    let pool_size = pool.pool_size();
    let budget_ns = cfg.dapp_deadline_us * 1_000;
    let tti = Duration::from_micros(cfg.tti_us);
    let (mut ingress_tx, mut ingress_rx) = RingBuffer::<SlotTelemetry>::new(cfg.ring_capacity);
    let (mut egress_tx, mut egress_rx) = RingBuffer::<SlotMetric>::new(cfg.ring_capacity);
    // Two above, because the next number is often the other hyperthread of the same core.
    let housekeeping_core = cfg.pin_rt_core.map(|c| c + 2);

    let producer = thread::spawn(move || {
        if let Some(c) = housekeeping_core {
            crate::rt_sys::pin_current_thread_to_core(c);
        }
        for mut item in telemetry_stream {
            while let Err(rtrb::PushError::Full(back)) = ingress_tx.push(item) {
                item = back;
                // Yield: this thread and the collector may share one core.
                thread::yield_now();
            }
        }
    });

    let timeline = cfg.timeline_export.clone();
    let collector = thread::spawn(move || -> Result<Totals> {
        use std::io::Write;
        if let Some(c) = housekeeping_core {
            crate::rt_sys::pin_current_thread_to_core(c);
        }
        let mut t = Totals {
            accepted_ns: histogram()?,
            fault_ns: histogram()?,
            swap_ns: histogram()?,
            by_kind: [0; 8],
            not_run: 0,
            over_budget: 0,
            late: 0,
            fuel: 0,
        };
        let mut file = match &timeline {
            Some((path, _, _)) => {
                let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
                writeln!(f, "slot_id,ue_id,latency_us,swap_us,result,mcs_index,late")?;
                Some(f)
            }
            None => None,
        };
        let mut received = 0;
        while received < total {
            let Ok(m) = egress_rx.pop() else {
                thread::yield_now();
                continue;
            };
            received += 1;
            if let (Some(f), Some((_, from, to))) = (&mut file, &timeline) {
                if (*from..=*to).contains(&m.slot_id) {
                    writeln!(
                        f,
                        "{},{},{:.3},{:.3},{},{},{}",
                        m.slot_id,
                        m.ue_id,
                        m.latency_ns as f64 / 1_000.0,
                        m.swap_ns.unwrap_or(0) as f64 / 1_000.0,
                        result_code(m.result),
                        m.mcs_index,
                        m.late as u8
                    )?;
                }
            }
            t.late += m.late as u64;
            t.over_budget += (m.latency_ns > budget_ns) as u64;
            if let Some(ns) = m.swap_ns {
                t.swap_ns.saturating_record(ns.max(1));
            }
            match m.result {
                CallResult::Accepted => {
                    t.fuel += m.fuel_consumed;
                    t.accepted_ns.saturating_record(m.latency_ns.max(1));
                }
                CallResult::Faulted(kind) => {
                    t.fault_ns.saturating_record(m.latency_ns.max(1));
                    t.by_kind[match kind {
                        TrapKind::OutOfFuel => 0,
                        TrapKind::EpochDeadline => 1,
                        TrapKind::MemoryOutOfBounds => 2,
                        TrapKind::Unreachable => 3,
                        TrapKind::StackOverflow => 4,
                        TrapKind::InvalidOutput(_) => 5,
                        TrapKind::HostPaused => 7,
                        _ => 6,
                    }] += 1;
                }
                CallResult::NotRun(_) => t.not_run += 1,
                CallResult::SlotDropped => {}
            }
        }
        Ok(t)
    });

    // ---- real-time loop: no allocation, no locks ----
    let rusage_before = ThreadRusage::snapshot();
    let mut clock = SlotClock::default();
    let mut current_slot: Option<u64> = None;
    let mut dropping = false;
    // With a clock, slot k (counted from the first) runs from `start + k * tti` for one `tti`.
    let start = Instant::now() + tti;
    let mut slot_start = start;
    let mut first_slot = 0;

    for _ in 0..total {
        let telemetry = loop {
            match ingress_rx.pop() {
                Ok(t) => break t,
                Err(_) => std::hint::spin_loop(),
            }
        };

        if current_slot != Some(telemetry.slot_id) {
            if current_slot.is_none() {
                first_slot = telemetry.slot_id;
            }
            current_slot = Some(telemetry.slot_id);
            thrasher.thrash();
            if cfg.paced_tti {
                let k = telemetry.slot_id.saturating_sub(first_slot);
                slot_start = start + Duration::from_nanos(tti.as_nanos() as u64 * k);
                pace_until(slot_start);
                clock.slots += 1;
                dropping = Instant::now() >= slot_start + tti;
                clock.dropped_slots += dropping as u64;
            }
            let _ = pool.poll_generation_swap();
            pool.begin_slot();
        }

        let fallback = LinkAdaptationAction::safe_fallback(&telemetry);
        let t0 = Instant::now();
        let mut metric = SlotMetric {
            slot_id: telemetry.slot_id,
            ue_id: telemetry.ue_id,
            latency_ns: 0,
            swap_ns: None,
            fuel_consumed: 0,
            mcs_index: fallback.mcs_index,
            result: CallResult::SlotDropped,
            late: false,
        };
        if !dropping {
            let tenant = telemetry.ue_id as usize % pool_size;
            match pool.invoke_slot_scaled(tenant, &telemetry, cfg.model_scale) {
                Ok(outcome) => {
                    metric.result = CallResult::Accepted;
                    metric.mcs_index = outcome.action.mcs_index;
                    metric.fuel_consumed = outcome.fuel_consumed;
                }
                Err(e) if e.kind.is_fault() => {
                    metric.result = CallResult::Faulted(e.kind);
                    metric.fuel_consumed = e.fuel_consumed;
                    if let Recovery::Replaced { swap_ns } = pool.recover_tenant(tenant) {
                        metric.swap_ns = Some(swap_ns);
                    }
                }
                Err(e) => metric.result = CallResult::NotRun(e.kind),
            }
            metric.latency_ns = t0.elapsed().as_nanos() as u64;
            metric.late = cfg.paced_tti && Instant::now() > slot_start + tti;
        }

        while let Err(rtrb::PushError::Full(back)) = egress_tx.push(metric) {
            metric = back;
            std::hint::spin_loop();
        }
    }

    let rt_rusage_delta = ThreadRusage::snapshot().delta_since(&rusage_before);
    let wall_time_ms = start.elapsed().as_secs_f64() * 1_000.0;
    producer.join().map_err(|_| anyhow!("telemetry producer panicked"))?;
    let t = collector.join().map_err(|_| anyhow!("metrics collector panicked"))??;
    clock.late_actions = t.late;

    let accepted = t.accepted_ns.len();
    Ok(QuellReport {
        calls: total as u64,
        accepted,
        faults: t.by_kind.iter().sum(),
        faults_out_of_fuel: t.by_kind[0],
        faults_wall_clock: t.by_kind[1],
        faults_oob_memory: t.by_kind[2],
        faults_unreachable: t.by_kind[3],
        faults_stack_overflow: t.by_kind[4],
        faults_invalid_output: t.by_kind[5],
        faults_other: t.by_kind[6],
        host_pauses: t.by_kind[7],
        not_run: t.not_run,
        evicted_tenants: pool.evicted_tenants(),
        hostcall_rejections: pool.hostcall_rejections(),
        calls_over_budget: t.over_budget,
        slot_clock: cfg.paced_tti.then_some(clock),
        avg_fuel_consumed: if accepted > 0 { t.fuel as f64 / accepted as f64 } else { 0.0 },
        total_linear_mem_kb: pool.total_linear_memory_bytes() / 1024,
        wall_time_ms,
        rt_hardening,
        rt_rusage_delta,
        accepted_ns: t.accepted_ns,
        fault_ns: t.fault_ns,
        swap_ns: t.swap_ns,
    })
}
