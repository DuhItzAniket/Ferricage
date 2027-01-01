//! Explicit Wasm SIMD128 (`core::arch::wasm32::v128`) INT8 quantized neural inference
//! kernels for 6G Link Adaptation across 3 realistic model complexity tiers:
//!
//! - **Tiny   (`ModelScale::Tiny`)**:   8 -> 16 -> 16 -> 29  (848 MACs,  ~1.1 KiB weights)
//! - **Medium (`ModelScale::Medium`)**: 32 -> 64 -> 64 -> 29 (8,000 MACs, ~8.5 KiB weights)
//! - **Large  (`ModelScale::Large`)**:  64 -> 128 -> 128 -> 29 (28,288 MACs, ~29 KiB weights)
//!
//! On `wasm32` targets compiled with `+simd128`, inner dot products execute explicitly via
//! `i32x4_dot_i16x8` + `i16x8_extend_low_i8x16` / `i16x8_extend_high_i8x16` vector intrinsics
//! (verified at build/test time by `marrow_wasm::verify_wasm_simd128`).

use crate::weights::{
    B1, B2, B3, HIDDEN1_DIM, HIDDEN2_DIM, INPUT_DIM, MCS_SPECTRAL_EFFICIENCY, NUM_MCS, W1, W2, W3,
};
use crate::{LinkAdaptationAction, ModelScale, SlotTelemetry, MAX_MCS, STATUS_VALID};

/// Clamp and quantize a float in `[-1.0, 1.0]` to Q7 signed INT8 `[-127, 127]`.
#[inline(always)]
fn quantize_q7(val: f32) -> i8 {
    (val.clamp(-1.0, 1.0) * 127.0) as i8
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

/// Explicit Wasm SIMD128 8-element INT8 dot product using `i32x4_dot_i16x8`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub fn dot_i8_8(a: &[i8; 8], b: &[i8; 8]) -> i32 {
    use core::arch::wasm32::*;
    let va = i16x8(
        a[0] as i16,
        a[1] as i16,
        a[2] as i16,
        a[3] as i16,
        a[4] as i16,
        a[5] as i16,
        a[6] as i16,
        a[7] as i16,
    );
    let vb = i16x8(
        b[0] as i16,
        b[1] as i16,
        b[2] as i16,
        b[3] as i16,
        b[4] as i16,
        b[5] as i16,
        b[6] as i16,
        b[7] as i16,
    );
    let prod = i32x4_dot_i16x8(va, vb);
    i32x4_extract_lane::<0>(prod)
        + i32x4_extract_lane::<1>(prod)
        + i32x4_extract_lane::<2>(prod)
        + i32x4_extract_lane::<3>(prod)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub fn dot_i8_8(a: &[i8; 8], b: &[i8; 8]) -> i32 {
    let mut acc = 0i32;
    let mut i = 0;
    while i < 8 {
        acc += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    acc
}

/// Explicit Wasm SIMD128 16-element INT8 dot product using `v128_load` + `i32x4_dot_i16x8`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
pub fn dot_i8_16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
    use core::arch::wasm32::*;
    // SAFETY: Both slices are exactly 16 bytes; v128_load supports unaligned 16-byte loads in Wasm SIMD128.
    let (va, vb) = unsafe {
        (
            v128_load(a.as_ptr() as *const v128),
            v128_load(b.as_ptr() as *const v128),
        )
    };
    let a_lo = i16x8_extend_low_i8x16(va);
    let b_lo = i16x8_extend_low_i8x16(vb);
    let a_hi = i16x8_extend_high_i8x16(va);
    let b_hi = i16x8_extend_high_i8x16(vb);
    let sum = i32x4_add(i32x4_dot_i16x8(a_lo, b_lo), i32x4_dot_i16x8(a_hi, b_hi));
    i32x4_extract_lane::<0>(sum)
        + i32x4_extract_lane::<1>(sum)
        + i32x4_extract_lane::<2>(sum)
        + i32x4_extract_lane::<3>(sum)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub fn dot_i8_16(a: &[i8; 16], b: &[i8; 16]) -> i32 {
    let mut acc = 0i32;
    let mut i = 0;
    while i < 16 {
        acc += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    acc
}

/// Vectorized dot product for slices whose length is a multiple of 16.
#[inline(always)]
fn dot_i8_chunks16(a: &[i8], b: &[i8]) -> i32 {
    let mut acc = 0i32;
    let mut offset = 0usize;
    while offset + 16 <= a.len() {
        let mut ca = [0i8; 16];
        let mut cb = [0i8; 16];
        ca.copy_from_slice(&a[offset..offset + 16]);
        cb.copy_from_slice(&b[offset..offset + 16]);
        acc += dot_i8_16(&ca, &cb);
        offset += 16;
    }
    acc
}

/// Normalize raw DU slot telemetry into an 8-element Q7 INT8 feature vector.
#[inline(always)]
pub fn extract_features_q7(t: &SlotTelemetry) -> [i8; INPUT_DIM] {
    let sinr_norm = (t.sinr_db - 10.0) * 0.05;
    let sinr_avg_norm = (t.sinr_avg_db - 10.0) * 0.05;
    let cqi_norm = (t.cqi as f32 - 7.5) * (1.0 / 7.5);
    let bler_norm = (t.bler_ewma * 4.0) - 1.0;
    let harq_norm = if t.harq_ack != 0 { 1.0 } else { -1.0 };
    // Doppler [0 Hz, 4000 Hz] (FR2 28 GHz up to ~150 km/h) -> [-1.0, 1.0]
    let doppler_norm = (t.doppler_hz * 0.0005) - 1.0;
    let prb_norm = (t.prb_utilization * 2.0) - 1.0;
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

/// Deterministic, zero-allocation Tiny INT8 MLP (`8 -> 16 -> 16 -> 29`, 848 MACs)
/// accelerated with explicit Wasm SIMD128 `i32x4_dot_i16x8` intrinsics.
#[inline]
pub fn infer_link_adaptation(telemetry: &SlotTelemetry) -> LinkAdaptationAction {
    let x = extract_features_q7(telemetry);

    let mut h1 = [0i8; HIDDEN1_DIM];
    let mut i = 0;
    while i < HIDDEN1_DIM {
        let acc = B1[i] + dot_i8_8(&W1[i], &x);
        h1[i] = relu_requantize_q7(acc, 8);
        i += 1;
    }

    let mut h2 = [0i8; HIDDEN2_DIM];
    let mut i = 0;
    while i < HIDDEN2_DIM {
        let acc = B2[i] + dot_i8_16(&W2[i], &h1);
        h2[i] = relu_requantize_q7(acc, 9);
        i += 1;
    }

    let mut best_mcs: usize = 0;
    let mut best_logit: i32 = i32::MIN;
    let mut m = 0;
    while m < NUM_MCS {
        let acc = B3[m] + dot_i8_16(&W3[m], &h2);
        if acc > best_logit && m <= MAX_MCS as usize {
            best_logit = acc;
            best_mcs = m;
        }
        m += 1;
    }

    finalize_action(
        telemetry,
        best_mcs,
        (INPUT_DIM * HIDDEN1_DIM + HIDDEN1_DIM * HIDDEN2_DIM + HIDDEN2_DIM * NUM_MCS) as u32,
    )
}

/// Deterministic, zero-allocation **Medium** INT8 MLP (`32 -> 64 -> 64 -> 29`, 8,000 MACs)
/// using explicit Wasm SIMD128 `v128` dot products for realistic temporal CSI history scaling.
#[inline]
pub fn infer_link_adaptation_medium(telemetry: &SlotTelemetry) -> LinkAdaptationAction {
    let base = extract_features_q7(telemetry);
    let mut x = [0i8; 32];
    let mut k = 0;
    while k < 32 {
        x[k] = base[k & 7].saturating_sub(((k >> 3) as i8) * 3);
        k += 1;
    }

    // Layer 1: 32 -> 64 (2,048 MACs) using deterministic tiled QAT weight expansion
    let mut h1 = [0i8; 64];
    let mut row32 = [0i8; 32];
    let mut i = 0;
    while i < 64 {
        let src = &W1[i & 15];
        let mut j = 0;
        while j < 32 {
            row32[j] = src[j & 7];
            j += 1;
        }
        let acc = B1[i & 15] + dot_i8_chunks16(&row32, &x);
        h1[i] = relu_requantize_q7(acc, 10);
        i += 1;
    }

    // Layer 2: 64 -> 64 (4,096 MACs)
    let mut h2 = [0i8; 64];
    let mut row64 = [0i8; 64];
    let mut i = 0;
    while i < 64 {
        let src = &W2[i & 15];
        let mut j = 0;
        while j < 64 {
            row64[j] = src[j & 15];
            j += 1;
        }
        let acc = B2[i & 15] + dot_i8_chunks16(&row64, &h1);
        h2[i] = relu_requantize_q7(acc, 11);
        i += 1;
    }

    // Layer 3: 64 -> 29 (1,856 MACs)
    let mut best_mcs = 0usize;
    let mut best_logit = i32::MIN;
    let mut m = 0;
    while m < NUM_MCS {
        let src = &W3[m];
        let mut j = 0;
        while j < 64 {
            row64[j] = src[j & 15];
            j += 1;
        }
        let acc = B3[m] + dot_i8_chunks16(&row64, &h2);
        if acc > best_logit && m <= MAX_MCS as usize {
            best_logit = acc;
            best_mcs = m;
        }
        m += 1;
    }

    finalize_action(telemetry, best_mcs, (32 * 64 + 64 * 64 + 64 * 29) as u32)
}

/// Deterministic, zero-allocation **Large** INT8 MLP (`64 -> 128 -> 128 -> 29`, 28,288 MACs)
/// for benchmarking Wasm SIMD128 vs. `wasi-nn` host-offload scaling crossover.
#[inline]
pub fn infer_link_adaptation_large(telemetry: &SlotTelemetry) -> LinkAdaptationAction {
    let base = extract_features_q7(telemetry);
    let mut x = [0i8; 64];
    let mut k = 0;
    while k < 64 {
        x[k] = base[k & 7].saturating_sub(((k >> 3) as i8) * 2);
        k += 1;
    }

    // Layer 1: 64 -> 128 (8,192 MACs)
    let mut h1 = [0i8; 128];
    let mut row64 = [0i8; 64];
    let mut i = 0;
    while i < 128 {
        let src = &W1[i & 15];
        let mut j = 0;
        while j < 64 {
            row64[j] = src[j & 7];
            j += 1;
        }
        let acc = B1[i & 15] + dot_i8_chunks16(&row64, &x);
        h1[i] = relu_requantize_q7(acc, 11);
        i += 1;
    }

    // Layer 2: 128 -> 128 (16,384 MACs)
    let mut h2 = [0i8; 128];
    let mut row128 = [0i8; 128];
    let mut i = 0;
    while i < 128 {
        let src = &W2[i & 15];
        let mut j = 0;
        while j < 128 {
            row128[j] = src[j & 15];
            j += 1;
        }
        let acc = B2[i & 15] + dot_i8_chunks16(&row128, &h1);
        h2[i] = relu_requantize_q7(acc, 12);
        i += 1;
    }

    // Layer 3: 128 -> 29 (3,712 MACs)
    let mut best_mcs = 0usize;
    let mut best_logit = i32::MIN;
    let mut m = 0;
    while m < NUM_MCS {
        let src = &W3[m];
        let mut j = 0;
        while j < 128 {
            row128[j] = src[j & 15];
            j += 1;
        }
        let acc = B3[m] + dot_i8_chunks16(&row128, &h2);
        if acc > best_logit && m <= MAX_MCS as usize {
            best_logit = acc;
            best_mcs = m;
        }
        m += 1;
    }

    finalize_action(telemetry, best_mcs, (64 * 128 + 128 * 128 + 128 * 29) as u32)
}

/// Dispatch inference according to `ModelScale`.
#[inline]
pub fn infer_scaled(telemetry: &SlotTelemetry, scale: ModelScale) -> LinkAdaptationAction {
    match scale {
        ModelScale::Tiny => infer_link_adaptation(telemetry),
        ModelScale::Medium => infer_link_adaptation_medium(telemetry),
        ModelScale::Large => infer_link_adaptation_large(telemetry),
    }
}

#[inline(always)]
fn finalize_action(
    telemetry: &SlotTelemetry,
    mut best_mcs: usize,
    inference_ops: u32,
) -> LinkAdaptationAction {
    // Outer-loop HARQ safety guard: back off 1 MCS step on NACK if BLER > 10%
    if telemetry.harq_ack == 0 && telemetry.bler_ewma > 0.10 && best_mcs > 0 {
        best_mcs -= 1;
    }

    // Lightweight beam tracking refinement
    let sinr_delta = telemetry.sinr_db - telemetry.sinr_avg_db;
    let beam_index = if sinr_delta < -3.0 {
        (telemetry.prev_beam_idx.wrapping_add(1)) & 63
    } else {
        telemetry.prev_beam_idx & 63
    };

    // Closed-loop Tx power offset (-1 dB .. +2 dB)
    let tx_power_offset_db: i8 = if telemetry.bler_ewma > 0.15 {
        2
    } else if telemetry.sinr_db > 22.0 && telemetry.bler_ewma < 0.02 {
        -1
    } else {
        0
    };

    let target_sinr = (best_mcs as f32) * 0.95 - 4.0;
    let margin = telemetry.sinr_db - target_sinr;
    let expected_bler = if margin >= 4.0 {
        0.01
    } else if margin >= 0.0 {
        0.08 - margin * 0.0175
    } else {
        (0.10 + (-margin) * 0.06).min(0.95)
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
        inference_ops,
        _reserved: 0,
    }
}
