//! Second Reference AI dApp: `#![no_std]` 6G mmWave 64-Beam Predictive Tracker.
//!
//! Demonstrates multi-dApp generality inside Ferricage: executes a lightweight
//! INT8 quantized angular-velocity & SINR-gradient beam-tracking policy (zero heap
//! allocations) to predict the next optimal 64-element codebook beam index under
//! high-Doppler FR2/6G mobility.

use crate::weights::MCS_SPECTRAL_EFFICIENCY;
use crate::{LinkAdaptationAction, SlotTelemetry, STATUS_VALID};

/// Compact INT8 quantized 2-layer beam-delta classifier (6 features -> 8 hidden -> 5 beam deltas: -2, -1, 0, +1, +2).
static BEAM_W1: [[i8; 6]; 8] = [
    [ 64, -48,  32,  16, -12,   8],
    [-64,  48, -32,  16,  12,  -8],
    [ 40,  40, -24,  48, -20,  16],
    [-40, -40,  24,  48,  20, -16],
    [ 24, -56,  64, -32,  16,  12],
    [-24,  56, -64, -32, -16, -12],
    [ 16,  16,  16,  64, -48,  24],
    [ 48, -32,  24, -48,  32, -16],
];

static BEAM_B1: [i32; 8] = [128, 128, 64, 64, 96, 96, 128, 64];

/// Output weights for 5 beam step deltas: [-2, -1, 0, +1, +2].
static BEAM_W2: [[i8; 8]; 5] = [
    [-48,  56, -24,  32, -40,  44, -16, -20], // delta = -2
    [-28,  36, -12,  24, -24,  32,  12, -10], // delta = -1
    [ 20,  20,  44,  44,  12,  12,  48,  24], // delta =  0 (hold current beam)
    [ 36, -28,  24, -12,  32, -24,  12,  28], // delta = +1
    [ 56, -48,  32, -24,  44, -40, -16,  40], // delta = +2
];

static BEAM_B2: [i32; 5] = [-240, -80, 620, -80, -240];

#[inline(always)]
fn q7(v: f32) -> i8 {
    let c = if v > 1.0 { 1.0 } else if v < -1.0 { -1.0 } else { v };
    (c * 127.0) as i8
}

/// Deterministic zero-alloc mmWave 64-beam predictive tracking inference.
#[inline]
pub fn infer_beam_tracking(t: &SlotTelemetry) -> LinkAdaptationAction {
    let sinr_grad = (t.sinr_db - t.sinr_avg_db) * 0.15;
    let x: [i8; 6] = [
        q7(sinr_grad),
        q7((t.sinr_db - 10.0) * 0.05),
        q7((t.doppler_hz * 0.002) - 1.0),
        q7((t.bler_ewma * 4.0) - 1.0),
        if t.harq_ack != 0 { 127 } else { -127 },
        q7((t.prev_beam_idx as f32 - 31.5) * (1.0 / 31.5)),
    ];

    let mut h = [0i8; 8];
    let mut i = 0;
    while i < 8 {
        let mut acc = BEAM_B1[i];
        let mut j = 0;
        while j < 6 {
            acc += (BEAM_W1[i][j] as i32) * (x[j] as i32);
            j += 1;
        }
        h[i] = if acc <= 0 { 0 } else { ((acc >> 8).min(127)) as i8 };
        i += 1;
    }

    let mut best_idx = 2usize; // default delta = 0
    let mut best_logit = i32::MIN;
    let mut d = 0;
    while d < 5 {
        let mut acc = BEAM_B2[d];
        let mut j = 0;
        while j < 8 {
            acc += (BEAM_W2[d][j] as i32) * (h[j] as i32);
            j += 1;
        }
        if acc > best_logit {
            best_logit = acc;
            best_idx = d;
        }
        d += 1;
    }

    let delta: i32 = (best_idx as i32) - 2;
    let next_beam = ((t.prev_beam_idx as i32 + delta).rem_euclid(64)) as u8;
    let mcs = ((t.cqi as usize * 28) / 15).min(28);

    LinkAdaptationAction {
        slot_id: t.slot_id,
        ue_id: t.ue_id,
        mcs_index: mcs as u8,
        beam_index: next_beam,
        tx_power_offset_db: if delta != 0 { 1 } else { 0 },
        status_flags: STATUS_VALID,
        expected_bler: t.bler_ewma,
        spectral_efficiency: MCS_SPECTRAL_EFFICIENCY[mcs],
        inference_ops: (6 * 8 + 8 * 5) as u32,
        _reserved: 0,
    }
}
