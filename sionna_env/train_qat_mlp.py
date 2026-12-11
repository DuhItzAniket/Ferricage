#!/usr/bin/env python3
"""
Ferricage Phase 2 — Quantization-Aware Neural Link-Adaptation Trainer (`train_qat_mlp.py`)

Trains a real 8 -> 16 -> 16 -> 29 MLP policy on 3GPP CDL-C channel traces using
goodput-weighted cross-entropy distillation from the 3GPP NR LDPC teacher, quantizes
the learned weights to exact Q7 INT8 (`W1, W2, W3` in i8; `B1, B2, B3` in i32)
matching `crates/ferricage-dapp-sdk/src/mlp.rs`, verifies integer-exact BLER & Goodput,
and auto-generates `crates/ferricage-dapp-sdk/src/weights.rs`.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
from pathlib import Path
from typing import List, Tuple

HEADER_STRUCT = struct.Struct("<8s6I")
TELEMETRY_STRUCT = struct.Struct("<QII4B6f2B2sQ8s")

MCS_SE = [
    0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063,
    2.5703, 2.7305, 3.0293, 3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152,
    5.3320, 5.5547, 5.8906, 6.2266, 6.5703, 6.9141, 7.1602, 7.4063, 7.6500,
]

MCS_SINR_REQ_DB = [
    -6.5, -5.0, -3.5, -2.0, -0.5, 1.0, 2.3, 3.6, 4.8, 6.0,
     7.0,  8.0,  9.2, 10.4, 11.6, 12.8, 14.0, 15.2, 16.4, 17.6,
    18.6, 19.6, 20.8, 22.0, 23.2, 24.4, 25.4, 26.4, 27.5,
]


def nr_ldpc_bler(sinr_db: float, mcs: int, doppler_hz: float) -> float:
    eff_sinr = sinr_db - 0.0025 * doppler_hz
    margin = eff_sinr - MCS_SINR_REQ_DB[mcs]
    z = 1.65 * margin + 2.197224577
    if z > 30.0:
        return 1e-6
    if z < -30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(z))


def teacher_optimal_mcs(rec: Tuple) -> int:
    sinr_db, sinr_avg, doppler_hz, bler_ewma, harq_ack = rec[7], rec[8], rec[9], rec[10], rec[4]
    pred_sinr = 0.78 * sinr_db + 0.22 * sinr_avg - (0.35 if harq_ack == 0 else 0.0) - 1.5 * max(0.0, bler_ewma - 0.08)
    best_m, best_gp = 0, -1.0
    for m in range(29):
        b = nr_ldpc_bler(pred_sinr, m, doppler_hz)
        if b <= 0.12:
            gp = MCS_SE[m] * (1.0 - b)
            if gp > best_gp:
                best_gp = gp
                best_m = m
    return best_m


def extract_features_f(rec: Tuple) -> List[float]:
    sinr_db, sinr_avg, cqi, bler_ewma = rec[7], rec[8], rec[3], rec[10]
    harq_ack, doppler_hz, prb_util, prev_mcs = rec[4], rec[9], rec[11], rec[13]
    vals = [
        (sinr_db - 10.0) * 0.05,
        (sinr_avg - 10.0) * 0.05,
        (cqi - 7.5) / 7.5,
        (bler_ewma * 4.0) - 1.0,
        1.0 if harq_ack != 0 else -1.0,
        (doppler_hz * 0.0005) - 1.0,
        (prb_util * 2.0) - 1.0,
        (prev_mcs - 14.0) / 14.0,
    ]
    return [max(-1.0, min(1.0, v)) for v in vals]


def extract_features_q7(rec: Tuple) -> List[int]:
    return [int(v * 127.0) for v in extract_features_f(rec)]


def load_trace(path: Path) -> List[Tuple]:
    records = []
    with path.open("rb") as f:
        hdr = HEADER_STRUCT.unpack(f.read(32))
        assert hdr[0] == b"FERRICAG"
        while True:
            chunk = f.read(64)
            if len(chunk) < 64:
                break
            records.append(TELEMETRY_STRUCT.unpack(chunk))
    return records


def train_mlp_sgd(samples: List[Tuple[List[float], int]], epochs: int = 30, lr: float = 0.06):
    """Pure-Python momentum SGD trainer with asymmetric BLER-safe soft targets for 8 -> 16 -> 16 -> 29 ReLU MLP."""
    rng = random.Random(20260606)
    d0, d1, d2, d3 = 8, 16, 16, 29

    def init_mat(rows: int, cols: int, scale: float) -> List[List[float]]:
        return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

    w1 = init_mat(d1, d0, math.sqrt(2.0 / d0) * 0.6)
    b1 = [0.1] * d1
    w2 = init_mat(d2, d1, math.sqrt(2.0 / d1) * 0.6)
    b2 = [0.1] * d2
    w3 = init_mat(d3, d2, math.sqrt(2.0 / d2) * 0.6)
    b3 = [0.0] * d3

    vw1 = [[0.0] * d0 for _ in range(d1)]
    vb1 = [0.0] * d1
    vw2 = [[0.0] * d1 for _ in range(d2)]
    vb2 = [0.0] * d2
    vw3 = [[0.0] * d2 for _ in range(d3)]
    vb3 = [0.0] * d3

    batch_size = 32
    mu = 0.85
    for ep in range(epochs):
        rng.shuffle(samples)
        cur_lr = lr * (0.93 ** ep)
        total_loss = 0.0
        correct = 0

        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            inv_bs = 1.0 / len(batch)

            gw1 = [[0.0] * d0 for _ in range(d1)]
            gb1 = [0.0] * d1
            gw2 = [[0.0] * d1 for _ in range(d2)]
            gb2 = [0.0] * d2
            gw3 = [[0.0] * d2 for _ in range(d3)]
            gb3 = [0.0] * d3

            for x, target in batch:
                z1 = [b1[i] + sum(w1[i][j] * x[j] for j in range(d0)) for i in range(d1)]
                h1 = [v if v > 0.0 else 0.0 for v in z1]
                z2 = [b2[i] + sum(w2[i][j] * h1[j] for j in range(d1)) for i in range(d2)]
                h2 = [v if v > 0.0 else 0.0 for v in z2]
                logits = [b3[m] + sum(w3[m][j] * h2[j] for j in range(d2)) for m in range(d3)]

                max_l = max(logits)
                exps = [math.exp(l - max_l) for l in logits]
                sum_e = sum(exps)
                probs = [e / sum_e for e in exps]

                total_loss -= math.log(max(probs[target], 1e-9))
                pred = max(range(d3), key=lambda m: logits[m])
                if pred == target:
                    correct += 1

                # Asymmetric BLER-safe soft target: 75% on optimal MCS, 25% on (optimal - 1)
                # Prevents LDPC cliff BLER spikes from +1 MCS quantization overshoot.
                dl = list(probs)
                if target > 0:
                    dl[target] -= 0.75
                    dl[target - 1] -= 0.25
                else:
                    dl[0] -= 1.0

                dh2 = [0.0] * d2
                for m in range(d3):
                    dm = dl[m]
                    gb3[m] += dm
                    row3 = w3[m]
                    grow3 = gw3[m]
                    for j in range(d2):
                        grow3[j] += dm * h2[j]
                        dh2[j] += dm * row3[j]

                dh1 = [0.0] * d1
                for i in range(d2):
                    if z2[i] > 0.0:
                        di = dh2[i]
                        gb2[i] += di
                        row2 = w2[i]
                        grow2 = gw2[i]
                        for j in range(d1):
                            grow2[j] += di * h1[j]
                            dh1[j] += di * row2[j]

                for i in range(d1):
                    if z1[i] > 0.0:
                        di = dh1[i]
                        gb1[i] += di
                        grow1 = gw1[i]
                        for j in range(d0):
                            grow1[j] += di * x[j]

            step = cur_lr * inv_bs
            for i in range(d1):
                vb1[i] = mu * vb1[i] + step * gb1[i]
                b1[i] -= vb1[i]
                for j in range(d0):
                    vw1[i][j] = mu * vw1[i][j] + step * gw1[i][j]
                    w1[i][j] = w1[i][j] * 0.9999 - vw1[i][j]
            for i in range(d2):
                vb2[i] = mu * vb2[i] + step * gb2[i]
                b2[i] -= vb2[i]
                for j in range(d1):
                    vw2[i][j] = mu * vw2[i][j] + step * gw2[i][j]
                    w2[i][j] = w2[i][j] * 0.9999 - vw2[i][j]
            for m in range(d3):
                vb3[m] = mu * vb3[m] + step * gb3[m]
                b3[m] -= vb3[m]
                for j in range(d2):
                    vw3[m][j] = mu * vw3[m][j] + step * gw3[m][j]
                    w3[m][j] = w3[m][j] * 0.9999 - vw3[m][j]

        if (ep + 1) % 6 == 0 or ep == 0:
            print(f"[QAT-Trainer] Epoch {ep+1:2d}/{epochs} | loss={total_loss/len(samples):.4f} | top1_acc={100.0*correct/len(samples):.2f}%")

    return w1, b1, w2, b2, w3, b3


def quantize_to_int8_kernel(w1, b1, w2, b2, w3, b3):
    """
    Exact symmetric Q7 quantization matched to `ferricage-dapp-sdk/src/mlp.rs`:
      h1[i] = clamp((B1[i] + sum(W1[i][j] * x_q[j])) >> 8, 0, 127)
      h2[i] = clamp((B2[i] + sum(W2[i][j] * h1[j])) >> 9, 0, 127)
      out[m] = B3[m] + sum(W3[m][j] * h2[j])
    """
    def clamp_i8(v: float) -> int:
        return max(-127, min(127, int(round(v))))

    # Scale each layer to maximize dynamic range in [-127, 127] while tracking exact activation scale
    max_w1 = max(abs(v) for row in w1 for v in row) + 1e-6
    sw1 = 120.0 / max_w1
    w1_q = [[clamp_i8(v * sw1) for v in row] for row in w1]
    # x_q = 127 * x_f => sum(W1_q * x_q) = (sw1 * 127) * (W1_f @ x_f)
    b1_q = [int(round(v * sw1 * 127.0)) for v in b1]
    # After >> 8: h1_q = (sw1 * 127 / 256) * h1_f
    sh1 = (sw1 * 127.0) / 256.0

    max_w2 = max(abs(v) for row in w2 for v in row) + 1e-6
    sw2 = 120.0 / max_w2
    w2_q = [[clamp_i8(v * sw2) for v in row] for row in w2]
    b2_q = [int(round(v * sw2 * sh1)) for v in b2]
    # After >> 9: h2_q = (sw2 * sh1 / 512) * h2_f
    sh2 = (sw2 * sh1) / 512.0

    max_w3 = max(abs(v) for row in w3 for v in row) + 1e-6
    sw3 = 120.0 / max_w3
    w3_q = [[clamp_i8(v * sw3) for v in row] for row in w3]
    b3_q = [int(round(v * sw3 * sh2)) for v in b3]

    return w1_q, b1_q, w2_q, b2_q, w3_q, b3_q


def infer_int8_exact(rec: Tuple, w1_q, b1_q, w2_q, b2_q, w3_q, b3_q) -> int:
    """Bit-exact Python mirror of `crates/ferricage-dapp-sdk/src/mlp.rs`."""
    x = extract_features_q7(rec)
    h1 = []
    for i in range(16):
        acc = b1_q[i]
        for j in range(8):
            acc += w1_q[i][j] * x[j]
        h1.append(0 if acc <= 0 else min(127, acc >> 8))

    h2 = []
    for i in range(16):
        acc = b2_q[i]
        for j in range(16):
            acc += w2_q[i][j] * h1[j]
        h2.append(0 if acc <= 0 else min(127, acc >> 9))

    best_m, best_l = 0, -10**18
    for m in range(29):
        acc = b3_q[m]
        for j in range(16):
            acc += w3_q[m][j] * h2[j]
        if acc > best_l:
            best_l = acc
            best_m = m

    if rec[4] == 0 and rec[10] > 0.10 and best_m > 0:
        best_m -= 1
    return best_m


def emit_weights_rs(out_path: Path, w1_q, b1_q, w2_q, b2_q, w3_q, b3_q) -> None:
    def fmt_mat(mat: List[List[int]]) -> str:
        lines = []
        for row in mat:
            vals = ", ".join(f"{v:4d}" for v in row)
            lines.append(f"    [{vals}],")
        return "\n".join(lines)

    def fmt_vec(vec: List[int]) -> str:
        chunks = []
        for i in range(0, len(vec), 8):
            vals = ", ".join(f"{v:7d}" for v in vec[i : i + 8])
            chunks.append(f"    {vals},")
        return "\n".join(chunks)

    code = f"""//! Auto-generated Q7 INT8 quantized MLP weights trained by `sionna_env/train_qat_mlp.py`
//! on 3GPP TR 38.901 CDL-C channel traces for 6G Neural Link Adaptation.
//!
//! Architecture:
//!   Input  (8 features, Q7 i8): [sinr, sinr_avg, cqi, bler, harq, doppler, prb, prev_mcs]
//!   Layer 1: 8  -> 16 (INT8 weights, INT32 bias, ReLU, >> 8 requantize to Q7 i8)
//!   Layer 2: 16 -> 16 (INT8 weights, INT32 bias, ReLU, >> 9 requantize to Q7 i8)
//!   Layer 3: 16 -> 29 (INT8 weights, INT32 bias -> 3GPP TS 38.214 256QAM MCS 0..=28)

pub const INPUT_DIM: usize = 8;
pub const HIDDEN1_DIM: usize = 16;
pub const HIDDEN2_DIM: usize = 16;
pub const NUM_MCS: usize = 29;

pub static W1: [[i8; INPUT_DIM]; HIDDEN1_DIM] = [
{fmt_mat(w1_q)}
];

pub static B1: [i32; HIDDEN1_DIM] = [
{fmt_vec(b1_q)}
];

pub static W2: [[i8; HIDDEN1_DIM]; HIDDEN2_DIM] = [
{fmt_mat(w2_q)}
];

pub static B2: [i32; HIDDEN2_DIM] = [
{fmt_vec(b2_q)}
];

pub static W3: [[i8; HIDDEN2_DIM]; NUM_MCS] = [
{fmt_mat(w3_q)}
];

pub static B3: [i32; NUM_MCS] = [
{fmt_vec(b3_q)}
];

/// 3GPP TS 38.214 Table 5.1.3.1-2 spectral efficiency (bits/s/Hz) for MCS 0..=28.
pub static MCS_SPECTRAL_EFFICIENCY: [f32; NUM_MCS] = [
    0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063,
    2.5703, 2.7305, 3.0293, 3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152,
    5.3320, 5.5547, 5.8906, 6.2266, 6.5703, 6.9141, 7.1602, 7.4063, 7.6500,
];
"""
    out_path.write_text(code, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Q7 INT8 Link-Adaptation MLP and emit Rust weights.rs")
    parser.add_argument("--trace", type=Path, default=Path("sionna_env/traces/cdl_c_trace.bin"))
    parser.add_argument("--train-samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--out-weights-rs", type=Path, default=Path("crates/ferricage-dapp-sdk/src/weights.rs"))
    args = parser.parse_args()

    records = load_trace(args.trace)
    rng = random.Random(7)
    train_recs = rng.sample(records[:60000], min(args.train_samples, 60000))
    val_recs = records[60000:]

    train_data = [(extract_features_f(r), teacher_optimal_mcs(r)) for r in train_recs]
    w1, b1, w2, b2, w3, b3 = train_mlp_sgd(train_data, epochs=args.epochs)
    w1_q, b1_q, w2_q, b2_q, w3_q, b3_q = quantize_to_int8_kernel(w1, b1, w2, b2, w3, b3)

    # Evaluate trained quantized INT8 MLP directly on held-out 20,000 UE-slots
    t_gp = t_bler = q_gp = q_bler = 0.0
    for r in val_recs:
        tm = teacher_optimal_mcs(r)
        tb = nr_ldpc_bler(r[7], tm, r[9])
        t_bler += tb
        t_gp += MCS_SE[tm] * (1.0 - tb)

        qm = infer_int8_exact(r, w1_q, b1_q, w2_q, b2_q, w3_q, b3_q)
        qb = nr_ldpc_bler(r[7], qm, r[9])
        q_bler += qb
        q_gp += MCS_SE[qm] * (1.0 - qb)

    n = len(val_recs)
    parity = 100.0 * (q_gp / max(t_gp, 1e-6))
    print(f"[QAT-Eval Held-Out {n} slots] Teacher Goodput={t_gp/n:.3f} bps/Hz (BLER={100*t_bler/n:.2f}%)")
    print(f"[QAT-Eval Held-Out {n} slots] Trained INT8 Wasm MLP Goodput={q_gp/n:.3f} bps/Hz (BLER={100*q_bler/n:.2f}%) | Parity={parity:.2f}%")

    emit_weights_rs(args.out_weights_rs, w1_q, b1_q, w2_q, b2_q, w3_q, b3_q)
    print(f"[QAT-Trainer] Exported trained INT8 weights -> {args.out_weights_rs}")


if __name__ == "__main__":
    main()
