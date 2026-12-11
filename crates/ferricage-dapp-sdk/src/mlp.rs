//! Zero-allocation `#![no_std]` INT8 quantized MLP inference engine for 6G Link Adaptation.
//!
//! Designed to auto-vectorize cleanly under `wasm32-unknown-unknown` with `+simd128`
//! as well as native `x86_64` AVX2/SSE for apples-to-apples native vs. Wasm benchmarking.

use crate::weights::{B1, B2, B3, HIDDEN1_DIM, HIDDEN2_DIM, INPUT_DIM, MCS_SPECTRAL_EFFICIENCY, NUM_MCS, W1, W2, W3};
use crate::{LinkAdaptationAction, SlotTelemetry, STATUS_VALID};

/// Clamp and quantize a floating-point value in [-1.0, 1.0] into Q7 signed INT8 [-127, 127].
#[inline(always)]
fn quantize_q7(val: f32) -> i8 {
    let clamped = if val > 1.0 {
        1.0
    } else if val < -1.0 {
        -1.0
    } else {
        val
    };
    (clamped * 127.0) as i8
}

/// ReLU + Q7 requantization from an INT32 accumulator.
#[inline(always)]
fn relu_requantize_q7(acc: i32, shift: u32) -> i8 {
    if acc <= 0 {
        return 0;
    }
    let shifted = acc >> shift;
    if shifted > 127 {
        127
    } else {
        shifted as i8
    }
}

/// Normalize raw DU slot telemetry into an 8-element Q7 INT8 feature vector.
#[inline(always)]
fn extract_features_q7(t: &SlotTelemetry) -> [i8; INPUT_DIM] {
    // SINR range [-10 dB, 30 dB] -> [-1.0, 1.0]
    let sinr_norm = (t.sinr_db - 10.0) * 0.05;
    let sinr_avg_norm = (t.sinr_avg_db - 10.0) * 0.05;
    // CQI [0, 15] -> [-1.0, 1.0]
    let cqi_norm = (t.cqi as f32 - 7.5) * (1.0 / 7.5);
    // BLER [0.0, 0.5] -> [-1.0, 1.0]
    let bler_norm = (t.bler_ewma * 4.0) - 1.0;
    // HARQ ACK (1) -> +1.0, NACK (0) -> -1.0
    let harq_norm = if t.harq_ack != 0 { 1.0 } else { -1.0 };
    // Doppler [0 Hz, 4000 Hz] (FR2 28 GHz up to ~150 km/h) -> [-1.0, 1.0]
    let doppler_norm = (t.doppler_hz * 0.0005) - 1.0;
    // PRB utilization [0.0, 1.0] -> [-1.0, 1.0]
    let prb_norm = (t.prb_utilization * 2.0) - 1.0;
    // Previous MCS [0, 28] -> [-1.0, 1.0]
    let prev_mcs_norm = (t.prev_mcs as f32 - 14.0) * (1.0 / 14.0);

    [
        quantize_q7(sinr_norm),
        quantize_q7(sinr_avg_norm),
        quantize_q7(cqi_norm),
        quantize_q7(bler_norm),
        quantize_q7(harq_norm),
        quantize_q7(doppler_norm),
        quantize_q7(prb_norm),
        quantize_q7(prev_mcs_norm),
    ]
}

/// Deterministic, zero-allocation INT8 MLP forward pass.
///
/// Computes the optimal 3GPP NR MCS index (0..=28), beam refinement index,
/// and outer-loop Tx power offset for a single UE slot.
#[inline]
pub fn infer_link_adaptation(telemetry: &SlotTelemetry) -> LinkAdaptationAction {
    let x = extract_features_q7(telemetry);

    // Layer 1: 8 -> 16 (INT8 MAC into INT32 accumulator)
    let mut h1 = [0i8; HIDDEN1_DIM];
    let mut i = 0;
    while i < HIDDEN1_DIM {
        let mut acc = B1[i];
        let mut j = 0;
        while j < INPUT_DIM {
            acc += (W1[i][j] as i32) * (x[j] as i32);
            j += 1;
        }
        h1[i] = relu_requantize_q7(acc, 8);
        i += 1;
    }

    // Layer 2: 16 -> 16
    let mut h2 = [0i8; HIDDEN2_DIM];
    let mut i = 0;
    while i < HIDDEN2_DIM {
        let mut acc = B2[i];
        let mut j = 0;
        while j < HIDDEN1_DIM {
            acc += (W2[i][j] as i32) * (h1[j] as i32);
            j += 1;
        }
        h2[i] = relu_requantize_q7(acc, 9);
        i += 1;
    }

    // Layer 3: 16 -> 29 MCS logits + argmax
    let mut best_mcs: usize = 0;
    let mut best_logit: i32 = i32::MIN;
    let mut m = 0;
    while m < NUM_MCS {
        let mut acc = B3[m];
        let mut j = 0;
        while j < HIDDEN2_DIM {
            acc += (W3[m][j] as i32) * (h2[j] as i32);
            j += 1;
        }
        if acc > best_logit {
            best_logit = acc;
            best_mcs = m;
        }
        m += 1;
    }

    // Outer-loop HARQ safety guard: back off 1 MCS step on NACK if BLER > 10%
    if telemetry.harq_ack == 0 && telemetry.bler_ewma > 0.10 && best_mcs > 0 {
        best_mcs -= 1;
    }

    // Lightweight beam tracking refinement (keep beam on high SINR, probe adjacent beam on sudden drop)
    let sinr_delta = telemetry.sinr_db - telemetry.sinr_avg_db;
    let beam_index = if sinr_delta < -3.0 {
        (telemetry.prev_beam_idx.wrapping_add(1)) & 63
    } else {
        telemetry.prev_beam_idx & 63
    };

    // Closed-loop Tx power offset (-3 dB .. +3 dB)
    let tx_power_offset_db: i8 = if telemetry.bler_ewma > 0.15 {
        2
    } else if telemetry.sinr_db > 22.0 && telemetry.bler_ewma < 0.02 {
        -1
    } else {
        0
    };

    // Estimate expected BLER from SINR margin
    let target_sinr = (best_mcs as f32) * 0.95 - 4.0;
    let margin = telemetry.sinr_db - target_sinr;
    let expected_bler = if margin >= 4.0 {
        0.01
    } else if margin >= 0.0 {
        0.08 - margin * 0.0175
    } else {
        let b = 0.10 + (-margin) * 0.06;
        if b > 0.95 { 0.95 } else { b }
    };

    LinkAdaptationAction {
        slot_id: telemetry.slot_id,
        ue_id: telemetry.ue_id,
        mcs_index: best_mcs as u8,
        beam_index,
        tx_power_offset_db,
        status_flags: STATUS_VALID,
        expected_bler,
        spectral_efficiency: MCS_SPECTRAL_EFFICIENCY[best_mcs],
        // Total INT8 MAC ops: 8*16 + 16*16 + 16*29 = 128 + 256 + 464 = 848
        inference_ops: (INPUT_DIM * HIDDEN1_DIM + HIDDEN1_DIM * HIDDEN2_DIM + HIDDEN2_DIM * NUM_MCS) as u32,
        _reserved: 0,
    }
}
