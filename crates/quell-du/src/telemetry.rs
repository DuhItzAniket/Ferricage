//! Telemetry ingress, binary Sionna trace replay, and lock-free ring buffer types.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use ferricage_dapp_sdk::{FaultMode, SlotTelemetry, TraceHeader, TRACE_MAGIC, TRACE_VERSION};

/// Load a binary 6G fading channel trace exported by `sionna_env/generate_traces.py`.
pub fn load_binary_trace(path: impl AsRef<Path>) -> Result<(TraceHeader, Vec<SlotTelemetry>)> {
    let mut file = File::open(path.as_ref())
        .with_context(|| format!("failed to open trace file {}", path.as_ref().display()))?;

    let mut hdr_bytes = [0u8; 32];
    file.read_exact(&mut hdr_bytes)
        .context("failed to read 32-byte TraceHeader")?;

    // SAFETY: TraceHeader is #[repr(C)], 32 bytes, plain integer fields.
    let header: TraceHeader = unsafe { core::ptr::read_unaligned(hdr_bytes.as_ptr() as *const TraceHeader) };

    if header.magic != TRACE_MAGIC {
        bail!("invalid trace magic header (expected FERRICAG)");
    }
    if header.version != TRACE_VERSION {
        bail!("unsupported trace version {}", header.version);
    }

    let total_records = (header.num_slots as usize) * (header.num_ues as usize);
    let mut records = Vec::with_capacity(total_records);
    let mut buf = [0u8; 64];
    for _ in 0..total_records {
        if file.read_exact(&mut buf).is_err() {
            break;
        }
        records.push(SlotTelemetry::from_bytes(&buf));
    }

    Ok((header, records))
}

/// Generate a deterministic synthetic 6G multi-UE fading channel telemetry sequence
/// (AR(1) correlated Rayleigh/Rician SINR + Doppler + HARQ feedback) when no external
/// Sionna binary trace is provided.
pub fn generate_synthetic_telemetry(
    num_slots: usize,
    num_ues: usize,
    tti_us: u64,
) -> Vec<SlotTelemetry> {
    let mut out = Vec::with_capacity(num_slots * num_ues);

    // Simple deterministic xorshift64 PRNG (reproducible across runs).
    let mut rng_state: u64 = 0x5EED_6666_F377_1CA6;
    let mut next_f32 = || -> f32 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        ((rng_state >> 40) as f32) * (1.0 / ((1u64 << 24) as f32))
    };

    let mut ue_sinr = vec![12.0f32; num_ues];
    let mut ue_sinr_avg = vec![12.0f32; num_ues];
    let mut ue_bler = vec![0.05f32; num_ues];
    let mut ue_prev_mcs = vec![12u8; num_ues];
    let mut ue_beam = vec![0u8; num_ues];

    for ue in 0..num_ues {
        let base = -2.0 + (ue as f32) * (26.0 / (num_ues.max(1) as f32));
        ue_sinr[ue] = base;
        ue_sinr_avg[ue] = base;
        ue_beam[ue] = ((ue * 7) % 64) as u8;
    }

    for slot in 0..num_slots {
        let ts_ns = (slot as u64) * tti_us * 1_000;
        for ue in 0..num_ues {
            // Correlated slow+fast fading step
            let u1 = next_f32() - 0.5;
            let u2 = next_f32() - 0.5;
            let noise = (u1 + u2) * 3.5;
            let target_mean = 2.0 + 18.0 * ((slot as f32 * 0.002 + ue as f32 * 0.7).sin() * 0.5 + 0.5);
            ue_sinr[ue] = (0.88 * ue_sinr[ue] + 0.12 * target_mean + noise).clamp(-8.0, 29.0);
            ue_sinr_avg[ue] = 0.90 * ue_sinr_avg[ue] + 0.10 * ue_sinr[ue];

            let cqi = (((ue_sinr[ue] + 6.0) * 0.45).clamp(0.0, 15.0)) as u8;
            let harq_ack = if next_f32() > ue_bler[ue] { 1u8 } else { 0u8 };
            ue_bler[ue] = (0.92 * ue_bler[ue] + 0.08 * if harq_ack == 0 { 1.0 } else { 0.0 }).clamp(0.001, 0.5);

            let doppler_hz = 25.0 + ((ue as f32) * 45.0) + next_f32() * 30.0;
            let prb_util = (0.35 + 0.50 * next_f32()).clamp(0.05, 0.98);

            out.push(SlotTelemetry {
                slot_id: slot as u64,
                ue_id: ue as u32,
                cell_id: 0,
                cqi,
                harq_ack,
                ri: if ue_sinr[ue] > 14.0 { 2 } else { 1 },
                fault_mode: FaultMode::None as u8,
                sinr_db: ue_sinr[ue],
                sinr_avg_db: ue_sinr_avg[ue],
                doppler_hz,
                bler_ewma: ue_bler[ue],
                prb_utilization: prb_util,
                buffer_occupancy_kb: 16.0 + next_f32() * 128.0,
                prev_mcs: ue_prev_mcs[ue],
                prev_beam_idx: ue_beam[ue],
                _reserved: [0; 2],
                timestamp_ns: ts_ns,
                _pad: [0; 8],
            });

            ue_prev_mcs[ue] = ((cqi as u16 * 28) / 15) as u8;
        }
    }

    out
}
