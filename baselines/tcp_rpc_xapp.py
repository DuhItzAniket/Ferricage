#!/usr/bin/env python3
"""
Baseline 3: O-RAN Near-RT RIC / Containerized xApp TCP-RPC Server.

Simulates a containerized xApp communicating over loopback TCP with JSON
serialization (representative of O-RAN E2 / gRPC / REST xApp control loops).
Can be run directly on localhost or inside Docker via `baselines/Dockerfile.xapp`.
"""

import json
import socket
import sys

MCS_SE = [
    0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.6953, 1.9141, 2.1602, 2.4063,
    2.5703, 2.7305, 3.0293, 3.3223, 3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152,
    5.3320, 5.5547, 5.8906, 6.2266, 6.5703, 6.9141, 7.1602, 7.4063, 7.6500,
]


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    host = "0.0.0.0" if port != 0 else "127.0.0.1"
    srv.bind((host, port))
    srv.listen(1)
    actual_port = srv.getsockname()[1]
    print(f"READY:{actual_port}", flush=True)

    conn, _addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    reader = conn.makefile("r", encoding="utf-8")
    writer = conn.makefile("w", encoding="utf-8")

    while True:
        line = reader.readline()
        if not line:
            break
        req = json.loads(line)
        sinr = req["sinr_db"]
        cqi = req["cqi"]
        bler = req["bler_ewma"]
        mcs = int(max(0, min(28, round((sinr + 4.0) * 0.85 - 6.0 * bler + 0.1 * cqi))))
        resp = {
            "slot_id": req["slot_id"],
            "ue_id": req["ue_id"],
            "mcs_index": mcs,
            "spectral_efficiency": MCS_SE[mcs],
        }
        writer.write(json.dumps(resp) + "\n")
        writer.flush()

    conn.close()
    srv.close()


if __name__ == "__main__":
    main()
