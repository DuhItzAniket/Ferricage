#!/usr/bin/env python3
"""Print the README's measurement tables from benchmarks/sandbox/*.csv.

Usage: python3 scripts/readme_tables.py            print the tables
       python3 scripts/readme_tables.py --check    fail if README.md does not contain them
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmarks" / "sandbox"

SETUPS = [
    ("native_in_process", "Native, same process (no isolation)"),
    ("process_shm_spin", "Native, other process, shared memory, both sides polling"),
    ("process_shm_spin_seccomp_strict", "Same, child under strict seccomp"),
    ("wasm_default_limits", "**Ferricage, default limits**"),
    ("wasm_fuel_only", "Ferricage, wall clock off"),
    ("wasm_component_model", "Ferricage, component-model guest"),
    ("process_shm_futex_seccomp_filter", "Native, other process, sleeping between calls, seccomp filter"),
]


def rows(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    x = float(x)
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def span(values):
    lo, hi = num(min(values)), num(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


def latency():
    data = rows("latency.csv")
    out = ["| Setup | P50 (us) | P99 (us) | P99.9 (us) | Max (us) | Healthy calls stopped |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in SETUPS:
        mine = [r for r in data if r["setup"] == key]
        cells = [span([float(r[c]) for r in mine]) for c in ("p50_us", "p99_us", "p999_us", "max_us")]
        stopped = sum(int(r["healthy_calls_stopped"]) for r in mine)
        made = stopped + sum(int(r["n"]) for r in mine)
        cells.append(f"{stopped} of {made:,}" if key.startswith("wasm") else "")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def stall():
    data = rows("stall.csv")
    fuel_only = {r["attack"]: r for r in data if r["limits"] == "fuel_only"}
    out = [
        "| Attack | Stopped by | P50 (us) | P99 (us) | Worst (us) | Worst, wall clock off (us) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in data:
        if r["limits"] != "default":
            continue
        by = " or ".join(f"`{k}`" for k in r["stopped_by"].split("|"))
        out.append(
            f"| {r['attack'].replace('_', ' ')} | {by} | {num(r['p50_us'])} | {num(r['p99_us'])} "
            f"| {num(r['max_us'])} | {num(fuel_only[r['attack']]['max_us'])} |"
        )
    return "\n".join(out)


def worst():
    names = {"slow_instruction_loop": "Slow-instruction attack", "busy_wait_200us_no_guest": "Busy-wait of 200 us, no guest"}
    out = ["| | Times | P50 (us) | P99 (us) | P99.9 (us) | Worst (us) |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows("worst_case.csv"):
        out.append(
            f"| {names[r['what']]} | {int(r['n']):,} | {num(r['p50_us'])} | {num(r['p99_us'])} "
            f"| {num(r['p999_us'])} | {num(r['max_us'])} |"
        )
    return "\n".join(out)


def slots():
    names = {
        "paced_10_healthy": "10 healthy",
        "paced_10_healthy_1mib_cache_sweep": "10 healthy, caches swept before each slot",
        "paced_9_healthy_1_rogue": "9 healthy, 1 hostile",
        "paced_9_healthy_1_rogue_never_evicted": "9 healthy, 1 hostile, eviction off",
        "paced_10_large_load": "10 with a 33 times larger load",
    }
    out = [
        "| Tenants | Slots | Dropped slots | Late actions | Guest faults | Host pauses | Evicted |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows("slots.csv"):
        out.append(
            f"| {names[r['scenario']]} | {int(r['slots']):,} | {r['dropped_slots']} | {r['late_actions']} "
            f"| {int(r['faults']) - int(r['host_pauses'])} | {r['host_pauses']} | {r['evicted']} |"
        )
    return "\n".join(out)


TABLES = {"LATENCY": latency, "STALL": stall, "WORST": worst, "SLOTS": slots}

if __name__ == "__main__":
    tables = {k: f() for k, f in TABLES.items()}
    if "--check" in sys.argv:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        missing = [k for k, t in tables.items() if t not in readme]
        sys.exit(f"README.md does not match benchmarks/sandbox: {missing}" if missing else 0)
    for k, t in tables.items():
        print(f"{k}\n{t}\n")
