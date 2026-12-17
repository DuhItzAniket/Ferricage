#!/usr/bin/env bash
# Compiles all Ferricage v2.0 WebAssembly guest dApps:
#   1. ferricage_dapp_sdk.wasm (legacy/combined SDK guest)
#   2. dapp_link_adapt.wasm    (standalone benign Tiny/Medium/Large SIMD128 + WASI-NN guest)
#   3. dapp_beam_tracker.wasm  (standalone benign mmWave 64-beam tracker guest)
#   4. dapp_rogue.wasm         (standalone adversarial 5-vector attack guest)
#   5. dapp_component.wasm     (real wasm32-wasip2 WIT Component Model guest)
set -euo pipefail

mkdir -p target/wasm-guests

echo "[1/4] Building standalone dapp-link-adapt (wasm32-unknown-unknown +simd128)..."
cargo build --manifest-path guests/dapp-link-adapt/Cargo.toml --target wasm32-unknown-unknown --release
cp guests/dapp-link-adapt/target/wasm32-unknown-unknown/release/dapp_link_adapt.wasm target/wasm-guests/

echo "[2/4] Building standalone dapp-beam-tracker (wasm32-unknown-unknown +simd128)..."
cargo build --manifest-path guests/dapp-beam-tracker/Cargo.toml --target wasm32-unknown-unknown --release
cp guests/dapp-beam-tracker/target/wasm32-unknown-unknown/release/dapp_beam_tracker.wasm target/wasm-guests/

echo "[3/4] Building standalone adversarial dapp-rogue (wasm32-unknown-unknown)..."
cargo build --manifest-path guests/dapp-rogue/Cargo.toml --target wasm32-unknown-unknown --release
cp guests/dapp-rogue/target/wasm32-unknown-unknown/release/dapp_rogue.wasm target/wasm-guests/

echo "[4/4] Building real WASI-P2 WIT Component Model dapp-component (wasm32-wasip2)..."
cargo build --manifest-path guests/dapp-component/Cargo.toml --target wasm32-wasip2 --release
cp guests/dapp-component/target/wasm32-wasip2/release/dapp_component.wasm target/wasm-guests/

ls -lh target/wasm-guests/
