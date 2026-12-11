#!/usr/bin/env python3
"""
Real Docker Containerized O-RAN xApp Baseline Benchmark (`baselines/bench_docker_xapp.py`).

Builds `baselines/Dockerfile.xapp`, launches a real Docker container on localhost:50051,
measures:
  1. Real Docker container cold-start latency (from `docker run` to first TCP response)
  2. Real container memory RSS (`docker stats --no-stream`)
  3. Real per-TTI TCP/JSON RPC latency distribution (P50, P99, P99.9, Max, Jitter)
     across 5,000 slots.
"""

import json
import math
import socket
import statistics
import subprocess
import time


def percentile(sorted_vals, p):
    idx = min(len(sorted_vals) - 1, int(math.ceil(p * len(sorted_vals))) - 1)
    return sorted_vals[max(0, idx)]


def main():
    img = "ferricage-xapp-baseline:latest"
    cname = "ferricage-xapp-bench"

    print("[Docker-Baseline] Building Docker image from baselines/Dockerfile.xapp ...")
    subprocess.run(
        ["docker", "build", "-q", "-f", "baselines/Dockerfile.xapp", "-t", img, "."],
        check=True,
    )
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Measure cold start from `docker run` until first successful TCP RPC response
    t_cold0 = time.perf_counter()
    subprocess.run(
        ["docker", "run", "-d", "--name", cname, "-p", "127.0.0.1:50051:50051", img],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    sock = None
    for _ in range(200):
        try:
            s = socket.create_connection(("127.0.0.1", 50051), timeout=0.5)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            reader = s.makefile("r", encoding="utf-8")
            s.sendall(b'{"slot_id":0,"ue_id":0,"cqi":10,"sinr_db":14.0,"bler_ewma":0.04}\n')
            line = reader.readline()
            if line:
                sock = s
                break
            s.close()
        except OSError:
            time.sleep(0.02)

    if sock is None:
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raise RuntimeError("Failed to connect to Docker xApp container on port 50051")

    cold_start_us = (time.perf_counter() - t_cold0) * 1e6

    # Read real Docker container RSS memory
    stats_out = subprocess.check_output(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", cname],
        text=True,
    ).strip()

    # Warmup 200 slots
    for i in range(200):
        req = f'{{"slot_id":{i},"ue_id":0,"cqi":{(i%15)+1},"sinr_db":{10.0+(i%12):.2f},"bler_ewma":0.04}}\n'
        sock.sendall(req.encode("utf-8"))
        _ = reader.readline()

    # Measure 5,000 slots
    N = 5000
    lats_us = []
    t_wall0 = time.perf_counter()
    for i in range(N):
        req = f'{{"slot_id":{i},"ue_id":0,"cqi":{(i%15)+1},"sinr_db":{10.0+(i%12):.2f},"bler_ewma":0.04}}\n'.encode("utf-8")
        t0 = time.perf_counter_ns()
        sock.sendall(req)
        _ = reader.readline()
        lats_us.append((time.perf_counter_ns() - t0) / 1000.0)
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0

    sock.close()
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    lats_us.sort()
    p50 = percentile(lats_us, 0.50)
    p99 = percentile(lats_us, 0.99)
    p999 = percentile(lats_us, 0.999)
    mx = lats_us[-1]
    mean = statistics.mean(lats_us)
    jitter = statistics.stdev(lats_us)

    print("==================================================================")
    print(f" Real Docker Container xApp Baseline ({N} slots)")
    print("==================================================================")
    print(f" Cold-start (docker run -> 1st RPC) : {cold_start_us:,.1f} us ({cold_start_us/1000:.1f} ms)")
    print(f" Container MemUsage (docker stats)  : {stats_out}")
    print(f" Wall-clock duration                : {wall_ms:.2f} ms")
    print(f" Mean={mean:.3f} us | P50={p50:.3f} us | P99={p99:.3f} us | P99.9={p999:.3f} us | Max={mx:.3f} us | Jitter={jitter:.3f} us")
    print("==================================================================")


if __name__ == "__main__":
    main()
