#!/usr/bin/env bash
# Ferricage v2.0 One-Command Reproducibility & Verification Script
set -euo pipefail

echo "[1/5] Building all 4 standalone Wasm guest binaries (+simd128 & WASI-P2 WIT Component)..."
./scripts/build_guests.sh

echo "[2/5] Running strict Clippy audit (undocumented_unsafe_blocks = deny, -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[3/5] Running full release test suite (zero-alloc, 5-vector rogue, RCU hot-swap, WIT Component, POSIX SHM fork)..."
cargo test --workspace --release -- --nocapture

echo "[4/5] Running Ferricage v2.0 multi-trial (N=5, 95% CI) systems benchmark suite..."
cargo run --release -p ferricage-bench -- \
  --slots 10000 \
  --endurance-slots 100000 \
  --trials 5 \
  --ue-counts 1,10,50,100 \
  --pin-core 0 \
  --export-csv benchmarks/ferricage_v2_results.csv \
  --export-ci-csv benchmarks/ferricage_v2_ci95.csv

if command -v docker >/dev/null 2>&1; then
  echo "[5/5] Running compiled C++20 (-O3) Docker containerized xApp baseline..."
  python3 baselines/bench_docker_cpp_xapp.py
else
  echo "[5/5] Docker not available; skipping containerized C++20 xApp baseline."
fi

echo "Done! Results saved to benchmarks/ferricage_v2_results.csv and benchmarks/ferricage_v2_ci95.csv"
