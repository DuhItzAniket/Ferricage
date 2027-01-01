#!/usr/bin/env bash
# Build the guests, lint, test, and measure. Linux, no Docker, no GPU.
# Usage: ./scripts/reproduce_all.sh [core]   (core for the real-time thread, default 2)
set -euo pipefail
core="${1:-2}"

./scripts/build_guests.sh
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo run --release -p ferricage-bench -- --pin-core "$core" --out benchmarks/sandbox
