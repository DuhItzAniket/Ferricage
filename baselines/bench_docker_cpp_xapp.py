#!/usr/bin/env python3
"""
Compiled C++20 (-O3) Docker Containerized O-RAN xApp Baseline Benchmark.

Measures:
  1. Container cold-start latency (`docker run` until TCP READY & first binary RPC reply).
  2. Steady-state per-TTI binary RPC latency (64-byte SlotTelemetry -> 32-byte LinkAdaptationAction)
     across 10,000 slots with TCP_NODELAY (P50, P99, P99.9, P99.99, Max, Jitter).
  3. Live container memory RSS via `docker stats --no-stream`.
"""

import json
import math
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

IMAGE_NAME = "ferricage-cpp-xapp:v2"
CONTAINER_NAME = "ferricage-cpp-xapp-bench"
HOST_PORT = 19091
SLOTS = 10_000


def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(math.ceil(q * len(sorted_vals))) - 1)
    return sorted_vals[max(0, idx)]


def build_image(baselines_dir: Path):
    cmd = [
        "docker", "build",
        "-f", str(baselines_dir / "Dockerfile.cpp_xapp"),
        "-t", IMAGE_NAME,
        str(baselines_dir),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def run_benchmark():
    baselines_dir = Path(__file__).resolve().parent
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    build_image(baselines_dir)

    # 64-byte SlotTelemetry packet
    tel_fmt = "<QIIBBBBffffffBB2sQ8s"
    assert struct.calcsize(tel_fmt) == 64
    sample = struct.pack(
        tel_fmt,
        1, 0, 0, 12, 1, 1, 0,
        18.5, 17.0, 45.0, 0.02, 0.65, 32.0,
        16, 12, b"\x00\x00", 0, b"\x00" * 8,
    )

    t_start = time.perf_counter()
    subprocess.run(
        [
            "docker", "run", "-d", "--rm",
            "--name", CONTAINER_NAME,
            "-p", f"127.0.0.1:{HOST_PORT}:9091",
            IMAGE_NAME,
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Poll until container accepts TCP and returns first 32-byte LinkAdaptationAction
    sock = None
    for _ in range(400):
        try:
            s = socket.create_connection(("127.0.0.1", HOST_PORT), timeout=0.5)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.sendall(sample)
            resp = s.recv(32)
            if len(resp) == 32:
                sock = s
                break
            s.close()
        except OSError:
            time.sleep(0.005)
    cold_start_ms = (time.perf_counter() - t_start) * 1000.0
    if sock is None:
        subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise RuntimeError("Failed to connect to C++20 Docker xApp container")

    # Warmup 200 slots
    for _ in range(200):
        sock.sendall(sample)
        got = b""
        while len(got) < 32:
            got += sock.recv(32 - len(got))

    # Measure 10,000 steady-state TTIs
    lat_us = []
    for slot in range(SLOTS):
        pkt = struct.pack(
            tel_fmt,
            slot, 0, 0, (slot % 15) + 1, 1, 1, 0,
            -2.0 + (slot % 26), 12.0, 40.0, 0.02, 0.6, 24.0,
            12, 8, b"\x00\x00", slot * 500_000, b"\x00" * 8,
        )
        t0 = time.perf_counter_ns()
        sock.sendall(pkt)
        got = b""
        while len(got) < 32:
            chunk = sock.recv(32 - len(got))
            if not chunk:
                raise RuntimeError("Socket closed mid-benchmark")
            got += chunk
        lat_us.append((time.perf_counter_ns() - t0) / 1000.0)

    # Measure container RSS memory
    mem_str = subprocess.check_output(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER_NAME],
        text=True,
    ).strip()

    sock.close()
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    lat_us.sort()
    mean_us = sum(lat_us) / len(lat_us)
    var = sum((x - mean_us) ** 2 for x in lat_us) / len(lat_us)
    stdev_us = math.sqrt(var)

    result = {
        "scenario": "docker_cpp20_o3_binary_xapp",
        "slots": SLOTS,
        "cold_start_ms": round(cold_start_ms, 2),
        "cold_start_us": round(cold_start_ms * 1000.0, 1),
        "mean_us": round(mean_us, 3),
        "p50_us": round(percentile(lat_us, 0.50), 3),
        "p99_us": round(percentile(lat_us, 0.99), 3),
        "p999_us": round(percentile(lat_us, 0.999), 3),
        "p9999_us": round(percentile(lat_us, 0.9999), 3),
        "max_us": round(lat_us[-1], 3),
        "jitter_us": round(stdev_us, 3),
        "mem_usage": mem_str,
    }
    print(json.dumps(result, indent=2))
    out_path = baselines_dir.parent / "benchmarks" / "docker_cpp_xapp_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    try:
        run_benchmark()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
