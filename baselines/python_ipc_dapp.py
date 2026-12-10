#!/usr/bin/env python3
"""
Baseline 2: Local Python Process IPC dApp (stdin/stdout binary pipe).

Reads 64-byte `SlotTelemetry` packets from stdin, runs an equivalent link-adaptation
policy in Python, and writes 32-byte `LinkAdaptationAction` packets to stdout.
Used by `ferricage-bench` to measure real OS pipe IPC + Python runtime latency & jitter.
"""

import struct
import sys

TEL_STRUCT = struct.Struct("<QII4B6f2B2sQ8s")
ACT_STRUCT = struct.Struct("<QI2BbB2fII")

MCS_SE = [
    0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063,
    2.5703, 2.7305, 3.0293, 3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152,
    5.3320, 5.5547, 5.8906, 6.2266, 6.5703, 6.9141, 7.1602, 7.4063, 7.6500,
]


def infer_python(buf: bytes) -> bytes:
    (
        slot_id, ue_id, _cell_id, cqi, harq_ack, _ri, _fault,
        sinr_db, sinr_avg_db, _doppler, bler_ewma, _prb, _buf_kb,
        _prev_mcs, prev_beam, _res, _ts, _pad,
    ) = TEL_STRUCT.unpack(buf)

    # Lightweight linear-score link adaptation surrogate in Python
    score = 0.72 * sinr_db + 0.28 * sinr_avg_db + 0.45 * cqi - 12.0 * bler_ewma
    if harq_ack == 0:
        score -= 1.5
    mcs = int(max(0, min(28, round((score + 4.0) * 0.85))))
    beam = ((prev_beam + 1) & 63) if (sinr_db - sinr_avg_db) < -3.0 else (prev_beam & 63)
    tx_off = 2 if bler_ewma > 0.15 else (-1 if sinr_db > 22.0 else 0)
    return ACT_STRUCT.pack(slot_id, ue_id, mcs, beam, tx_off, 1, 0.05, MCS_SE[mcs], 848, 0)


def main() -> None:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        chunk = stdin.read(64)
        if not chunk or len(chunk) < 64:
            break
        stdout.write(infer_python(chunk))
        stdout.flush()


if __name__ == "__main__":
    main()
