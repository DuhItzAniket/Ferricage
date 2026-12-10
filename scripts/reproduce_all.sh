#!/usr/bin/env bash
# Ferricage One-Command Reproducibility Script for IEEE Artifact Evaluation
set -euo pipefail

echo "[1/5] Building #![no_std] Wasm guest dApp (SIMD128 + bounded linear memory)..."
cargo build -p ferricage-dapp-sdk --target wasm32-unknown-unknown --release

echo "[2/5] Building host DU runtime (MarrowWasm, QuellDU, ferricage-bench)..."
cargo build --workspace --release

echo "[3/5] Running unit tests & runtime zero-heap-allocation proof..."
cargo test --workspace --release

echo "[4/5] Generating 3GPP CDL-C binary channel traces & evaluating Wireless KPIs..."
python3 sionna_env/generate_traces.py --slots 10000 --ues 8 --channel-model CDL-C
python3 sionna_env/train_policy.py --trace sionna_env/traces/cdl_c_trace.bin --out-csv benchmarks/wireless_kpis.csv

echo "[5/5] Running full 4-baseline + 100k-TTI + multi-UE + fault-isolation benchmark suite..."
./target/release/ferricage-bench \
  --slots 10000 \
  --endurance-slots 100000 \
  --ue-counts 1,10,50,100 \
  --pin-core 0 \
  --export-csv benchmarks/ferricage_eval_results.csv

echo "Done! Results saved to benchmarks/ferricage_eval_results.csv and benchmarks/wireless_kpis.csv"
