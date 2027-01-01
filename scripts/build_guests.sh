#!/usr/bin/env bash
# Builds the WebAssembly guests into target/wasm-guests/:
#   dapp_link_adapt.wasm    link-adaptation policy and two larger loads
#   dapp_beam_tracker.wasm  64-beam tracker
#   dapp_rogue.wasm         hostile guest, 13 attacks
#   dapp_component.wasm     component-model guest (wasm32-wasip2)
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
