<div align="center">

# Ferricage

**Deterministic, Memory-Safe WebAssembly Sandboxing for Sub-Millisecond AI dApps in 6G O-RAN Distributed Units**

[![Ferricage CI](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/DuhItzAniket/Ferricage?color=0284c7&label=release)](https://github.com/DuhItzAniket/Ferricage/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-stable%20%2B%20wasm32--unknown--unknown-orange.svg)](https://www.rust-lang.org/)
[![Wasm](https://img.shields.io/badge/Wasm-Wasmtime%20AOT%20%2B%20SIMD128-654ff0.svg)](https://wasmtime.dev/)
[![NVIDIA 6G](https://img.shields.io/badge/NVIDIA%206G-Sionna%20%2B%20AI%20Aerial-76b900.svg)](https://developer.nvidia.com/6g-program)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DuhItzAniket/Ferricage/blob/main/sionna_env/colab_sionna_traces.ipynb)

*Developed under the **NVIDIA 6G Developers Program** · Targeting **IEEE INFOCOM / IEEE ICMLCN / IEEE TNSM***

</div>

---

## Overview

6G Open RAN (O-RAN) Distributed Units (DUs) must execute AI-native PHY/MAC control loops—such as **Neural Link Adaptation (MCS Selection)** and **mmWave 64-Beam Predictive Tracking**—within a single **$0.5\text{ ms}$ ($30\text{ kHz}$ SCS) or $1\text{ ms}$ TTI**. Containerized Near-RT RIC xApps suffer multi-second cold-starts and $>700\,\mu\text{s}$ P99 network-RPC jitter, while native C/C++ plugins expose live base stations to catastrophic memory-corruption crashes.

**Ferricage** resolves this trilemma by compiling `#![no_std]` quantized INT8 neural dApps to **Ahead-of-Time (AOT) WebAssembly (`39 KiB` `.cwasm`)** and running them inside a **zero-allocation, lock-free Rust DU runtime** aligned with **NVIDIA AI Aerial (`cuPHY` / `cuMAC` / `E3`)** and trained on **NVIDIA Sionna 3GPP TR 38.901** GPU channels.

### Headline Contributions & Verified Results
- **845× lower P99 latency** (`0.833 µs` vs. `704.3 µs`), **15,192× faster cold-start** (`126.1 µs` vs. `1.92 s`), **102× lower jitter**, and **67.3× smaller memory footprint** (`128 KiB` vs. `8.41 MiB`) than a live Docker containerized xApp.
- **0 / 100,000 deadline misses** across 100,000 consecutive TTIs (`Max = 181.2 µs` inside a `200 µs` dApp budget).
- **Literally 0 hot-path heap allocations** proven at runtime across 10,000 TTIs via a global `CountingAllocator` (`crates/quell-du/tests/zero_alloc_hotpath.rs`).
- **Fuel vs. Epoch Preemption Discovery:** Thread-local instruction-fuel metering outperforms 50 µs background-thread epoch interruption by **51× at P99.9** (`6.68 µs` vs. `342.5 µs`) with `0` false-positive preemptions.
- **100% Fault Containment (199 / 199 Rogue Faults):** Infinite loops, out-of-bounds memory writes, and `memory.grow` exhaustion attacks trap cleanly with **`0` dropped adjacent cell slots** and **`13.2 µs` P50 / `49.2 µs` P99** isolated recovery.
- **508,112 TTIs/sec** aggregate throughput under 2-cell parallel DU sharding (`>250×` real-time).
- **1.6M Real NVIDIA L4 GPU Sionna UE-Slots:** Trained QAT INT8 Wasm MLP (`1.1 KiB` weights) achieves **`97.97%`–`101.00%` goodput parity** vs. FP32 Teacher and up to **`+14.1%` goodput gain** over 3GPP CQI+OLLA under extreme 28 GHz high-Doppler (`3,080 Hz`).

---

## System Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline Physics & Training Plane (NVIDIA L4 GPU / Colab+)"]
        SIO["NVIDIA Sionna 1.x\n3GPP TR 38.901 CDL-A / CDL-C / TDL-A\n(1.6M GPU UE-Slots)"]
        QAT["QAT INT8 Trainer\nsionna_env/train_qat_mlp.py\n(Asymmetric BLER-Safe SGD)"]
        SIO --> QAT
    end

    subgraph Guest["dApp Compilation Plane (#![no_std] -> wasm32-unknown-unknown +simd128)"]
        SDK["ferricage-dapp-sdk\nZero-Copy #[repr(C)] SharedMailbox\n(SlotTelemetry 64 B / Action 32 B)"]
        MLP["INT8 Link-Adaptation MLP\n8 -> 16 -> 16 -> 29 MCS (1.1 KiB)"]
        BEAM["mmWave 64-Beam Tracker\n6 -> 8 -> 5 Delta Classifier"]
        QAT -->|Export Q7 weights.rs| MLP
        SDK --- MLP
        SDK --- BEAM
    end

    subgraph Runtime["Online Real-Time 6G DU Host (Zero Heap Allocs, Zero Mutexes)"]
        ING["PHY/MAC Telemetry Ingress\n(NVIDIA Aerial cuMAC / E3)\nWait-Free rtrb SPSC Ring"]
        QD["QuellDU RT Scheduler & Watchdog\n(Core-Pinned via sched_setaffinity)\nSafe-Mode Fallback + Isolated Recovery"]
        MW["MarrowWasm AOT Engine (.cwasm, 39 KiB)\nPre-Allocated InstancePool (128 KiB/UE)\nThread-Local Fuel Metering + WASI-NN Hook"]
        EGR["Metrics Egress Ring (rtrb)\nhdrhistogram P50/P99/P99.9/P99.99"]
        ING --> QD
        QD <-->|Zero-Copy 64B/32B Linear Mem| MW
        QD --> EGR
    end

    Guest -->|Cranelift AOT .cwasm| MW
```

---

## Verified Benchmark Results

### 1. Systems Evaluation (Linux x86\_64, `hdrhistogram`, RT Core Pinning)

| Scenario | UEs | Invocations | Cold-Start (µs) | Mem (KiB) | P50 (µs) | P99 (µs) | P99.9 (µs) | P99.99 (µs) | Jitter (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native C++20 In-Proc (`-O3`) | 1 | 10k | 0.0 | 4 | 0.317 | 0.339 | 0.522 | 40.871 | — |
| Native Rust In-Proc (Unsafe) | 1 | 10k | 0.0 | 4 | 0.347 | 0.425 | 0.703 | 30.463 | 0.790 |
| Local Python IPC (Pipe) | 1 | 5k | 285,501.0 | 14,500 | 50.047 | 144.511 | 287.231 | 457.471 | 21.101 |
| O-RAN xApp (TCP/JSON RPC) | 1 | 5k | 297,001.9 | 38,000 | 91.263 | 256.255 | 598.015 | 1,386.495 | 46.830 |
| **Docker xApp (Live Container)** | 1 | 5k | 1,915,726.8 | 8,616 | 318.532 | 704.326 | 1,605.762 | 3,001.093 | 120.054 |
| **Ferricage Fuel (100k TTIs)** | **1** | **100k** | **126.1** | **128** | **0.764** | **0.833** | **6.679** | **42.239** | **1.179** |
| Ferricage Epoch-Only (100k TTIs) | 1 | 100k | 126.1 | 128 | 0.974 | 1.367 | 342.527 | 4,095.999 | 72.042 |
| **Ferricage AOT (100 UEs)** | **100** | **20k** | **1,530.2** | **12,800** | **0.851** | **1.589** | **20.735** | **35.007** | **80.499** |
| **Ferricage Fault Stress (199 Faults)** | **8** | **80k** | **231.1** | **1,024** | **0.802** | **1.257** | **27.935** | **8,048.6** | — |

### 2. Real NVIDIA L4 GPU Sionna 3GPP TR 38.901 Wireless KPIs (1.6M UE-Slots)

| NVIDIA Sionna GPU Regime | Policy | Avg BLER | Effective Goodput | Parity vs. FP32 | Gain vs. CQI+OLLA |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FR1 `CDL-A`** (400k slots, 3.5 GHz, 3 m/s) | 3GPP CQI + OLLA | 16.67% | 1.274 bps/Hz | 95.55% | — |
| | Sionna FP32 Teacher | 14.11% | 1.333 bps/Hz | 100.00% | +4.6% |
| | **Ferricage INT8 Wasm** | **14.42%** | **1.334 bps/Hz** | **100.05%** | **+4.7%** |
| **FR2 `CDL-C`** (800k slots, 28 GHz, 15 m/s) | 3GPP CQI + OLLA | 32.09% | 0.885 bps/Hz | 94.84% | — |
| | Sionna FP32 Teacher | 29.18% | 0.933 bps/Hz | 100.00% | +5.4% |
| | **Ferricage QAT MLP** (740k held-out) | **28.36%** | **0.914 bps/Hz** | **97.97%** | **+3.3%** |
| **FR2 `TDL-A`** (400k slots, 28 GHz, 33 m/s) | 3GPP CQI + OLLA | 60.22% | 0.249 bps/Hz | 88.57% | — |
| | Sionna FP32 Teacher | 59.21% | 0.281 bps/Hz | 100.00% | +12.9% |
| | **Ferricage INT8 Wasm** | **59.46%** | **0.284 bps/Hz** | **101.00%** | **+14.1%** |

### 3. Publication Figures

<p align="center">
  <img src="paper/figures/fig1_latency_comparison.svg" width="49%" alt="Control-Loop Tail Latency Comparison" />
  <img src="paper/figures/fig2_multi_ue_scaling.svg" width="49%" alt="Multi-Tenant Scaling (1-100 UEs)" />
</p>
<p align="center">
  <img src="paper/figures/fig3_wireless_kpis.svg" width="49%" alt="Real NVIDIA L4 GPU Sionna Wireless KPIs" />
  <img src="paper/figures/fig4_fault_isolation_timeline.svg" width="49%" alt="Noisy-Neighbor Fault Isolation Timeline" />
</p>

---

## Repository Structure

```text
Ferricage/
├── .cargo/config.toml                  # wasm32-unknown-unknown (+simd128,+bulk-memory, 128 KiB/256 KiB memory)
├── .github/workflows/ci.yml            # GitHub Actions CI verifying Wasm build, zero-alloc proof & fault containment
├── CITATION.cff                        # Machine-readable academic citation metadata
├── LICENSE                             # Apache-2.0 License
├── crates/
│   ├── ferricage-dapp-sdk/             # #![no_std] #[repr(C)] ABI, QAT INT8 MLP (weights.rs), mmWave 64-beam tracker
│   ├── marrow-wasm/                    # Wasmtime AOT (.cwasm), pooling allocator, fuel+epoch preemption, WASI-NN hook
│   ├── quell-du/                       # Lock-free rtrb scheduler, fault watchdog, zero-alloc & ABI/multi-cell proofs
│   └── ferricage-bench/                # 4-baseline + 1–100 UE scaling + 100k-TTI Fuel-vs-Epoch ablation + CSV export
├── baselines/                          # Native C++20 (-O3), Python IPC, TCP/JSON xApp, & real Docker xApp benchmark
├── sionna_env/                         # NVIDIA Sionna 1.x GPU trace generator, QAT trainer, Colab+ GPU notebook
├── benchmarks/                         # Exported CSV results & interactive HTML evaluation dashboard
├── paper/                              # Full IEEEtran 2-column LaTeX manuscript, 25-ref BibTeX & vector SVG/PDF figs
└── scripts/                            # One-command reproduction script (`reproduce_all.sh`) & figure generators
```

---

## Quickstart & Artifact Reproduction

### Prerequisites
- Rust stable toolchain + `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- Python 3.10+ (standard library only for local fallback; NVIDIA Sionna 1.x + GPU via the Colab+ notebook above)
- Optional: `g++` (C++20 baseline) and `docker` (live Docker container baseline)

### One-Command Full Reproduction
```bash
./scripts/reproduce_all.sh
```

### Step-by-Step Commands
```bash
# 1. Compile the #![no_std] Wasm guest dApp (Link Adaptation + mmWave 64-Beam Tracker)
cargo build -p ferricage-dapp-sdk --target wasm32-unknown-unknown --release

# 2. Build the host DU runtime & benchmark suite
cargo build --workspace --release

# 3. Run all unit tests & runtime proofs (Zero-Alloc 10k-TTI, Epoch Preemption, ABI & Multi-Cell 508k TTIs/s)
cargo test --workspace --release -- --nocapture

# 4. Run QuellDU with 10,000-slot trace replay & rogue-dApp fault injection
./target/release/quell-du \
  --trace sionna_env/traces/cdl_c_trace.bin \
  --aot-cache /tmp/link_adapt.cwasm \
  --inject-faults --fault-interval 50 --pin-core 0

# 5. Run live Docker container xApp baseline & Native C++20 baseline
python3 baselines/bench_docker_xapp.py
g++ -O3 -march=native -std=c++20 baselines/native_cpp_dapp.cpp -o /tmp/native_cpp_dapp && /tmp/native_cpp_dapp
```

---

## Citation

If you use **Ferricage** in your research, please cite:

```bibtex
@misc{kumar2026ferricage,
  author       = {Aniket Kumar},
  title        = {Ferricage: Deterministic, Memory-Safe WebAssembly Sandboxing for Sub-Millisecond AI dApps in 6G O-RAN Distributed Units},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/DuhItzAniket/Ferricage}},
  note         = {Release v1.1.0-sionna-gpu, NVIDIA 6G Developers Program}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
