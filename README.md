# Ferricage

[![Ferricage CI](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml)

**Deterministic, Memory-Safe WebAssembly Sandbox for Real-Time AI dApps in 6G O-RAN Distributed Units (DUs)**

Ferricage is an open-source academic research prototype developed under the **NVIDIA 6G Developers Program**, targeting **IEEE INFOCOM / IEEE ICMLCN / IEEE TNSM**. It executes `#![no_std]` quantized INT8 neural radio-control dApps (Link Adaptation / MCS selection & mmWave 64-beam tracking) inside a Wasmtime Ahead-of-Time (AOT) sandbox embedded directly in the 6G DU's sub-millisecond TTI loop (0.5 ms / 1 ms), aligned with NVIDIA AI Aerial's `cuPHY`/`cuMAC`/`E3` pipeline.

---

## Headline Measured Results (Linux x86\_64, `hdrhistogram`, RT Core Pinning)

| Scenario | UEs | Invocations | Cold-Start (µs) | Mem (KiB) | P50 (µs) | P99 (µs) | P99.9 (µs) | Jitter (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native C++20 In-Proc (`-O3`) | 1 | 10k | 0.0 | 4 | 0.317 | 0.339 | 0.522 | — |
| Native Rust In-Proc (Unsafe) | 1 | 10k | 0.0 | 4 | 0.347 | 0.425 | 0.703 | 0.790 |
| Local Python IPC (Pipe) | 1 | 5k | 285,501.0 | 14,500 | 50.047 | 144.511 | 287.231 | 21.101 |
| O-RAN xApp (TCP/JSON RPC) | 1 | 5k | 297,001.9 | 38,000 | 91.263 | 256.255 | 598.015 | 46.830 |
| **Docker xApp (Live Container)** | 1 | 5k | 1,915,726.8 | 8,616 | 318.532 | 704.326 | 1,605.762 | 120.054 |
| **Ferricage Fuel (100k TTIs)** | **1** | **100k** | **126.1** | **128** | **0.764** | **0.833** | **6.679** | **1.179** |
| Ferricage Epoch-Only (100k TTIs) | 1 | 100k | 126.1 | 128 | 0.974 | 1.367 | 342.527 | 72.042 |
| **Ferricage AOT (100 UEs)** | **100** | **20k** | **1,530.2** | **12,800** | **0.851** | **1.589** | **20.735** | **80.499** |
| **Ferricage Fault Stress (199 Faults)** | **8** | **80k** | **231.1** | **1,024** | **0.802** | **1.257** | **27.935** | — |

- **845× faster P99**, **15,192× faster cold-start**, **102× lower jitter**, and **67.3× smaller memory footprint** than a live Docker containerized xApp.
- **0 / 100,000 deadline misses** under fuel-metered execution (`Max = 181.2 µs` inside a `200 µs` dApp budget / `500 µs` 6G TTI).
- **0 hot-path heap allocations** mathematically proven at runtime across 10,000 consecutive TTIs via `CountingAllocator` (`crates/quell-du/tests/zero_alloc_hotpath.rs`).
- **199 / 199 rogue faults contained (`100%`)** across Infinite Loops, OOB Memory Writes, and `memory.grow` Exhaustion with **0 dropped adjacent cell slots** and **`13.24 µs` P50 / `49.18 µs` P99** isolated recovery.
- **97.98% Wireless Goodput Parity (`2.502 bps/Hz`, `2.69% BLER`)** verified live inside Wasmtime on 20,000 held-out 3GPP CDL-C UE-slots using a QAT-trained `1.1 KiB` INT8 MLP.

---

## Workspace Layout

```text
Ferricage/
├── .cargo/config.toml                  # wasm32-unknown-unknown (+simd128,+bulk-memory, 128 KiB/256 KiB memory)
├── .github/workflows/ci.yml            # GitHub Actions CI verifying Wasm build, zero-alloc proof & fault isolation
├── crates/
│   ├── ferricage-dapp-sdk/             # #![no_std] zero-copy #[repr(C)] ABI + QAT INT8 MLP + mmWave 64-beam tracker
│   ├── marrow-wasm/                    # Wasmtime AOT (.cwasm) engine, pooling allocator, fuel+epoch preemption, InstancePool
│   ├── quell-du/                       # Lock-free (rtrb) DU scheduler, fault watchdog, timeline logger, zero-alloc proof tests
│   └── ferricage-bench/                # 4-baseline + 1–100 UE scaling + 100k-TTI Fuel-vs-Epoch ablation + CSV export
├── baselines/                          # Native C++20 (-O3), Python IPC, TCP/JSON xApp, & real Docker container benchmark
├── sionna_env/                         # NVIDIA Sionna 3GPP CDL/TDL trace generator, QAT INT8 MLP trainer, Colab+ notebook
├── benchmarks/                         # Exported CSV results & interactive HTML evaluation dashboard
├── paper/                              # Full IEEEtran 2-column LaTeX manuscript, BibTeX, and 4 vector SVG figures
└── scripts/                            # One-command reproducibility script (`reproduce_all.sh`) & figure generators
```

---

## One-Command Artifact Reproduction

```bash
./scripts/reproduce_all.sh
```

Or run individual components:
```bash
# 1. Train QAT INT8 MLP on 3GPP CDL-C traces & export Rust weights.rs
python3 sionna_env/train_qat_mlp.py --trace sionna_env/traces/cdl_c_trace.bin --epochs 30

# 2. Build #![no_std] Wasm guest dApp (Link Adaptation + mmWave 64-Beam Tracker)
cargo build -p ferricage-dapp-sdk --target wasm32-unknown-unknown --release

# 3. Run all runtime proofs (Zero-Alloc 10k-TTI, Epoch-Only Preemption, Live Wasm KPIs & Beam Tracker)
cargo test --workspace --release

# 4. Run real Docker containerized xApp baseline
python3 baselines/bench_docker_xapp.py

# 5. Regenerate interactive HTML dashboard & IEEE vector SVG figures
python3 scripts/generate_paper_dashboard.py
python3 scripts/generate_paper_svg_figures.py
```
