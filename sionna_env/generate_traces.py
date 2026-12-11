#!/usr/bin/env python3
"""
Ferricage Offline Physics & Policy Export (`sionna_env/generate_traces.py`)

Generates realistic 5G/6G fading channel traces (3GPP CDL-C / TDL-A) using NVIDIA Sionna
when installed (recommended on GPU / Google Colab+), with a deterministic 3GPP-modeled
Jakes/Rayleigh fading fallback when executed on CPU-only hosts without TensorFlow/Sionna.

Outputs:
  1. Binary channel trace file (`--out-trace`, default `sionna_env/traces/cdl_c_trace.bin`)
     matching `ferricage_dapp_sdk::TraceHeader` (32 B) + `SlotTelemetry` (64 B) #[repr(C)] ABI
     so `quell-du --trace <path>` can replay it zero-copy.
  2. Quantized INT8 MLP policy weight files (`--out-weights-dir`):
     - `link_adapt_int8.json` (human-readable audit + paper reproducibility)
     - `link_adapt_int8.bin`  (flat little-endian binary consumable by `no_std` Wasm guests)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
from pathlib import Path
from typing import List, Tuple

# Exact ABI constants matching crates/ferricage-dapp-sdk/src/lib.rs
TRACE_MAGIC = b"FERRICAG"
TRACE_VERSION = 1

# TraceHeader: 8s + 6*I = 32 bytes
HEADER_STRUCT = struct.Struct("<8s6I")
# SlotTelemetry: Q I I 4B 6f 2B 2B Q 8B = 64 bytes
TELEMETRY_STRUCT = struct.Struct("<QII4B6f2B2sQ8s")

assert HEADER_STRUCT.size == 32
assert TELEMETRY_STRUCT.size == 64

CHANNEL_MODEL_MAP = {
    "CDL-A": 0,
    "CDL-B": 1,
    "CDL-C": 2,
    "TDL-A": 3,
    "TDL-C": 4,
}


def try_generate_sionna_sinr(
    num_slots: int,
    num_ues: int,
    channel_model: str,
    carrier_freq_hz: float,
    ue_speed_mps: float,
) -> Tuple[List[List[float]], str]:
    """
    Use NVIDIA Sionna 3GPP TR 38.901 CDL/TDL channel model if installed;
    otherwise fall back to a deterministic correlated 3GPP fading generator.
    """
    try:
        import numpy as np
        import tensorflow as tf
        try:
            # NVIDIA Sionna >= 1.0 API
            from sionna.phy.channel.tr38901 import CDL, TDL, PanelArray
        except ImportError:
            # NVIDIA Sionna 0.19 API
            from sionna.channel.tr38901 import CDL, TDL, PanelArray

        model_letter = channel_model.split("-")[-1] if "-" in channel_model else "C"
        if channel_model.startswith("TDL"):
            channel = TDL(
                model=model_letter,
                delay_spread=100e-9,
                carrier_frequency=carrier_freq_hz,
                min_speed=ue_speed_mps,
                max_speed=ue_speed_mps + 5.0,
            )
        else:
            ut_array = PanelArray(
                num_rows_per_panel=1,
                num_cols_per_panel=1,
                polarization="single",
                polarization_type="V",
                antenna_pattern="omni",
                carrier_frequency=carrier_freq_hz,
            )
            bs_array = PanelArray(
                num_rows_per_panel=2,
                num_cols_per_panel=2,
                polarization="dual",
                polarization_type="cross",
                antenna_pattern="38.901",
                carrier_frequency=carrier_freq_hz,
            )
            channel = CDL(
                model=model_letter,
                delay_spread=100e-9,
                carrier_frequency=carrier_freq_hz,
                ut_array=ut_array,
                bs_array=bs_array,
                direction="downlink",
                min_speed=ue_speed_mps,
                max_speed=ue_speed_mps + 5.0,
            )

        # Sample channel impulse responses in batches and derive per-slot post-equalization SINR (dB)
        batch_size = min(num_slots, 256)
        sinr_matrix: List[List[float]] = []
        remaining = num_slots
        base_snr_db = np.linspace(2.0, 22.0, num_ues)

        while remaining > 0:
            cur = min(batch_size, remaining)
            a, _tau = channel(batch_size=cur * num_ues, num_time_steps=1, sampling_frequency=1.0 / 500e-6)
            # Channel power gain |h|^2 averaged across antenna elements & paths
            power_gain = tf.reduce_mean(tf.abs(a) ** 2, axis=list(range(1, len(a.shape)))).numpy()
            power_gain = power_gain.reshape(cur, num_ues)
            gain_db = 10.0 * np.log10(np.maximum(power_gain, 1e-6))
            for s in range(cur):
                row = [
                    float(np.clip(base_snr_db[u] + gain_db[s, u], -8.0, 29.0))
                    for u in range(num_ues)
                ]
                sinr_matrix.append(row)
            remaining -= cur

        return sinr_matrix, f"NVIDIA Sionna GPU 3GPP {channel_model}"
    except Exception as exc:
        print(f"[Ferricage/Sionna] Note: Sionna GPU unavailable ({exc}); using 3GPP fallback")
        # Deterministic 3GPP-inspired correlated Jakes/shadowing fallback (zero extra deps)
        rng = random.Random(20260606)
        sinr_matrix = []
        state = [
            -2.0 + u * (24.0 / max(num_ues - 1, 1)) if num_ues > 1 else 14.0
            for u in range(num_ues)
        ]
        doppler_rad = 2.0 * math.pi * (ue_speed_mps * carrier_freq_hz / 3e8) * 500e-6
        for s in range(num_slots):
            row: List[float] = []
            for u in range(num_ues):
                # Multi-path Jakes envelope + AR(1) shadow fading
                fading = (
                    2.8 * math.sin(doppler_rad * s + u * 1.3)
                    + 1.6 * math.cos(0.37 * doppler_rad * s + u * 2.1)
                )
                target = 10.0 + 8.0 * math.sin(0.0015 * s + u * 0.8) + fading
                noise = rng.gauss(0.0, 1.4)
                state[u] = max(-8.0, min(29.0, 0.86 * state[u] + 0.14 * target + noise))
                row.append(state[u])
            sinr_matrix.append(row)
        return sinr_matrix, f"Deterministic 3GPP-Fallback {channel_model} (install Sionna for GPU CDL)"


def export_binary_trace(
    out_path: Path,
    sinr_matrix: List[List[float]],
    tti_us: int,
    channel_model: str,
    carrier_freq_hz: float,
    ue_speed_mps: float,
) -> int:
    """Write `TraceHeader` + packed `SlotTelemetry` records matching `ferricage-dapp-sdk` ABI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_slots = len(sinr_matrix)
    num_ues = len(sinr_matrix[0]) if num_slots > 0 else 0
    model_code = CHANNEL_MODEL_MAP.get(channel_model, 2)

    rng = random.Random(1337)
    sinr_avg = [sinr_matrix[0][u] for u in range(num_ues)]
    bler_ewma = [0.05 for _ in range(num_ues)]
    prev_mcs = [12 for _ in range(num_ues)]
    prev_beam = [(u * 7) % 64 for u in range(num_ues)]
    doppler_base_hz = ue_speed_mps * carrier_freq_hz / 3e8

    with out_path.open("wb") as f:
        f.write(
            HEADER_STRUCT.pack(
                TRACE_MAGIC,
                TRACE_VERSION,
                num_slots,
                num_ues,
                tti_us,
                model_code,
                0,
            )
        )

        for slot in range(num_slots):
            ts_ns = slot * tti_us * 1_000
            for ue in range(num_ues):
                sinr = sinr_matrix[slot][ue]
                sinr_avg[ue] = 0.90 * sinr_avg[ue] + 0.10 * sinr
                cqi = int(max(0, min(15, (sinr + 6.0) * 0.45)))
                harq_ack = 1 if rng.random() > bler_ewma[ue] else 0
                bler_ewma[ue] = max(
                    0.001,
                    min(0.5, 0.92 * bler_ewma[ue] + 0.08 * (0.0 if harq_ack else 1.0)),
                )
                ri = 2 if sinr > 14.0 else 1
                doppler_hz = doppler_base_hz * (0.8 + 0.4 * rng.random())
                prb_util = max(0.05, min(0.98, 0.35 + 0.50 * rng.random()))
                buf_kb = 16.0 + 128.0 * rng.random()

                record = TELEMETRY_STRUCT.pack(
                    slot,            # slot_id: u64
                    ue,              # ue_id: u32
                    0,               # cell_id: u32
                    cqi,             # cqi: u8
                    harq_ack,        # harq_ack: u8
                    ri,              # ri: u8
                    0,               # fault_mode: u8 (Normal)
                    sinr,            # sinr_db: f32
                    sinr_avg[ue],    # sinr_avg_db: f32
                    doppler_hz,      # doppler_hz: f32
                    bler_ewma[ue],   # bler_ewma: f32
                    prb_util,        # prb_utilization: f32
                    buf_kb,          # buffer_occupancy_kb: f32
                    prev_mcs[ue],    # prev_mcs: u8
                    prev_beam[ue],   # prev_beam_idx: u8
                    b"\x00\x00",     # _reserved: [u8; 2]
                    ts_ns,           # timestamp_ns: u64
                    b"\x00" * 8,     # _pad: [u8; 8]
                )
                f.write(record)
                prev_mcs[ue] = int((cqi * 28) // 15)

    return num_slots * num_ues


def export_quantized_policy_weights(out_dir: Path) -> Tuple[Path, Path]:
    """
    Export a compact Q7 INT8 quantized MLP policy (8 -> 16 -> 16 -> 29) in both
    JSON and flat little-endian binary format for `no_std` Wasm guest consumption.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    def rand_q7(rows: int, cols: int) -> List[List[int]]:
        return [[max(-127, min(127, int(rng.gauss(0, 32)))) for _ in range(cols)] for _ in range(rows)]

    payload = {
        "architecture": "INT8_MLP_8_16_16_29",
        "quantization": "Q7_SYMMETRIC_INT8",
        "input_dim": 8,
        "hidden1_dim": 16,
        "hidden2_dim": 16,
        "num_mcs": 29,
        "w1": rand_q7(16, 8),
        "b1": [128] * 16,
        "w2": rand_q7(16, 16),
        "b2": [64] * 16,
        "w3": rand_q7(29, 16),
        "b3": [0] * 29,
    }

    json_path = out_dir / "link_adapt_int8.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    bin_path = out_dir / "link_adapt_int8.bin"
    with bin_path.open("wb") as bf:
        # Header: magic + dims
        bf.write(b"FCWT")
        bf.write(struct.pack("<4H", 8, 16, 16, 29))
        for mat_key in ("w1", "w2", "w3"):
            for row in payload[mat_key]:
                bf.write(struct.pack(f"<{len(row)}b", *row))
        for bias_key in ("b1", "b2", "b3"):
            bias = payload[bias_key]
            bf.write(struct.pack(f"<{len(bias)}i", *bias))

    return json_path, bin_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Ferricage Sionna 6G Trace & INT8 Policy Exporter")
    parser.add_argument("--slots", type=int, default=10_000, help="Number of TTI slots")
    parser.add_argument("--ues", type=int, default=8, help="Number of concurrent UEs")
    parser.add_argument("--tti-us", type=int, default=500, help="TTI interval in microseconds (500 or 1000)")
    parser.add_argument(
        "--channel-model",
        type=str,
        default="CDL-C",
        choices=list(CHANNEL_MODEL_MAP.keys()),
        help="3GPP channel model",
    )
    parser.add_argument("--carrier-ghz", type=float, default=28.0, help="Carrier frequency in GHz (FR2/6G)")
    parser.add_argument("--ue-speed-mps", type=float, default=10.0, help="UE velocity in m/s")
    parser.add_argument(
        "--out-trace",
        type=Path,
        default=Path("sionna_env/traces/cdl_c_trace.bin"),
        help="Output binary channel trace path",
    )
    parser.add_argument(
        "--out-weights-dir",
        type=Path,
        default=Path("sionna_env/weights"),
        help="Output directory for quantized INT8 policy weights",
    )
    args = parser.parse_args()

    sinr_matrix, backend = try_generate_sionna_sinr(
        num_slots=args.slots,
        num_ues=args.ues,
        channel_model=args.channel_model,
        carrier_freq_hz=args.carrier_ghz * 1e9,
        ue_speed_mps=args.ue_speed_mps,
    )
    total_records = export_binary_trace(
        out_path=args.out_trace,
        sinr_matrix=sinr_matrix,
        tti_us=args.tti_us,
        channel_model=args.channel_model,
        carrier_freq_hz=args.carrier_ghz * 1e9,
        ue_speed_mps=args.ue_speed_mps,
    )
    json_w, bin_w = export_quantized_policy_weights(args.out_weights_dir)

    size_kb = os.path.getsize(args.out_trace) / 1024.0
    print(f"[Ferricage/Sionna] Backend      : {backend}")
    print(f"[Ferricage/Sionna] Trace saved  : {args.out_trace} ({total_records} records, {size_kb:.1f} KiB)")
    print(f"[Ferricage/Sionna] Weights JSON : {json_w}")
    print(f"[Ferricage/Sionna] Weights BIN  : {bin_w} ({os.path.getsize(bin_w)} bytes)")


if __name__ == "__main__":
    main()
