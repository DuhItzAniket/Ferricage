<div align="center">

<img src="assets/ferricage_banner.svg" alt="Ferricage v2.0 — Zero-CVE Deterministic WebAssembly Sandbox for 6G AI-RAN dApps" width="100%"/>

<br/><br/>

[![CI & RustSec Audit](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml)
[![Release v2.0.0](https://img.shields.io/badge/release-v2.0.0-76B900?style=flat&logo=github)](https://github.com/DuhItzAniket/Ferricage/releases/tag/v2.0.0)
[![Security: 0 CVEs](https://img.shields.io/badge/RustSec-0_CVEs_(296_crates)-76B900?style=flat&logo=rust)](SECURITY.md)
[![Wasmtime 51.0.1](https://img.shields.io/badge/Wasmtime-51.0.1_AOT-654FF0?style=flat&logo=webassembly&logoColor=white)](crates/marrow-wasm)
[![NVIDIA 6G](https://img.shields.io/badge/NVIDIA_6G-AI_Aerial_%26_Sionna_LDPC5G-76B900?style=flat&logo=nvidia&logoColor=white)](docs/NVIDIA_DEVTOOLS_EVIDENCE.md)
[![TESSERON Ecosystem](https://img.shields.io/badge/TESSERON-Apsidal_Engine_Origin-F59E0B?style=flat)](https://github.com/DuhItzAniket/TESSERON)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Zero-CVE, memory-safe, zero-allocation WebAssembly (`Wasmtime 51.0.1`) sandbox for executing untrusted third-party AI dApps inside a 6G O-RAN Distributed Unit (DU) at sub-millisecond (`0.5 ms` / `1.0 ms` TTI) timescales.**

[Architecture](#architecture) •
[v2.0 Highlights](#whats-new-in-v20) •
[Benchmarks & 95% CI](#experimental-evaluation-v20) •
[Wireless & Sionna LDPC](#wireless-kpis--nvidia-sionna-5g-nr-ldpc) •
[TESSERON 6G Ecosystem](#tesseron-unified-6g-ai-ran-ecosystem) •
[NVIDIA DevTools Proof](docs/NVIDIA_DEVTOOLS_EVIDENCE.md) •
[Security (0 CVEs)](SECURITY.md) •
[Quick Start](#quick-start--reproducibility)

</div>

---

## Overview

Modern O-RAN **xApps** run as containerized microservices over TCP/HTTP/E2 interfaces, incurring multi-millisecond tail latency (`4.24 ms` P99 even for a statically linked compiled **C++20 `-O3` binary TCP Docker container**!) that violates 6G real-time **dApp** budgets (`< 200 µs` inside a `500 µs` 30 kHz SCS slot). Conversely, embedding untrusted third-party C/C++ AI models directly inside the Distributed Unit (DU) risks memory corruption, infinite loops, stack smashing, and cascading cell outages.

**Ferricage v2.0** resolves this isolation–latency dilemma by embedding **Wasmtime 51.0.1 AOT** directly inside the real-time Rust DU path with:
- **Zero-CVE Security Posture (`0 CVEs` across 296 locked crates):** Upgraded to `wasmtime = "51.0.1"` + `wasmtime-wasi = "51.0.1"` (patching `RUSTSEC-2026-0641..0648`, including `GHSA-fc7q-w4mv-833p`), enforced via `[workspace.lints.clippy] undocumented_unsafe_blocks = "deny"`, `cargo clippy --workspace --all-targets -- -D warnings`, and CI `rustsec/audit-check@v2`.
- **O(1) Zero-Alloc Standby Hot-Spare Fault Recovery (`344 ns` P50, `919 ns` Max):** When an adversarial guest traps, `QuellDU` emits an instant `safe_fallback` MCS, pops a pre-warmed standby `Store` from a lock-free `rtrb` ring in **`344 ns`** with **0 RT heap allocations and 0 RT syscalls** (`38.5×` faster than v1.x's `13.24 µs` synchronous reset), and retires the poisoned `Store` to an off-core `marrow-recycler` thread.
- **Zero-Drop Live RCU Double-Buffered Hot-Swap (`123 ns` P50, `0` dropped slots):** Swaps entire active tenant instance banks across **8 live generations / 64,000 invocations** in **`123 ns`** with **0 dropped slots** and **0 RT allocations**.
- **4 Independent Untrusted Guest Binaries (`guests/*`):** Eliminates host-flag fault mocks — `dapp_link_adapt.wasm` (`8.3 KiB`), `dapp_beam_tracker.wasm` (`2.0 KiB`), `dapp_rogue.wasm` (`4.0 KiB`, 5 real uncooperative attacks), and `dapp_component.wasm` (`61 KiB`, real `wasm32-wasip2` WIT Component Model).
- **Verified Explicit WebAssembly SIMD128 (`177` `v128` opcodes, `19` `i32x4.dot_i16x8_s`):** Verified statically by `wasmparser 0.264`, slashing per-TTI fuel in half (`~7,400 -> 3,553` instructions) across **3 model tiers** (Tiny `848 MACs`, Medium `8,000 MACs`, Large `28,288 MACs`) + **real host-side `wasi-nn` offload** (`20.59 µs` P50).
- **True Cross-Process POSIX `/dev/shm` IPC (`crates/ferricage-shm`):** Verified via `libc::fork()` transferring `10,000` `SlotTelemetry` frames across separate OS address spaces for zero-copy L1/PHY (`cuPHY` / `BorrowPHY`) ingestion.

---

## Architecture

<div align="center">
  <img src="assets/ferricage_architecture.svg" alt="Ferricage v2.0 Three-Plane Architecture and TESSERON Lineage" width="100%"/>
</div>

### Workspace Layout

```text
Ferricage/
├── Cargo.toml                         # Workspace root (Wasmtime 51.0.1, wasmparser 0.264, rtrb 0.4, deny undocumented unsafe)
├── SECURITY.md                        # Zero-CVE posture, 5-vector threat model, unsafe discipline
├── wit/ferricage-dapp.wit             # Official WASI-P2 WIT Component Model interface (ferricage:dapp@2.0.0)
├── crates/
│   ├── ferricage-dapp-sdk/            # #![no_std] ABI (64B SlotTelemetry / 32B LinkAdaptationAction) + explicit v128 SIMD128 MLP (Tiny/Med/Large) + 64-Beam Tracker
│   ├── ferricage-shm/                 # POSIX /dev/shm shm_open + mmap lock-free SPSC ring (tested across OS fork())
│   ├── marrow-wasm/                   # Wasmtime 51 AOT pool, O(1) standby hot-spares, off-core recycler, RCU hot-swap, real WASI-NN, WIT ComponentHost, wasmparser SIMD verifier
│   ├── quell-du/                      # Core-pinned RT DU scheduler, mlockall/SCHED_FIFO/RUSAGE_THREAD, paced cold-cache TTI, zero-alloc proofs
│   └── ferricage-bench/               # Multi-trial (N=5, 95% CI) evaluation runner across all baselines & ablations
├── guests/
│   ├── dapp-link-adapt/               # Standalone benign #![no_std] link-adaptation dApp (8.3 KiB, 177 v128 ops)
│   ├── dapp-beam-tracker/             # Standalone benign #![no_std] mmWave 64-beam tracker (2.0 KiB)
│   ├── dapp-rogue/                    # Standalone adversarial binary: 5 attacks (InfLoop, OOB, OOM, StackOverflow, HostcallSpoof)
│   └── dapp-component/                # Real wasm32-wasip2 WIT Component Model dApp (61 KiB)
├── baselines/
│   ├── cpp_tcp_xapp.cpp               # Compiled C++20 (-O3) static binary TCP O-RAN xApp microservice
│   ├── Dockerfile.cpp_xapp            # Minimal multi-stage Docker container for C++20 xApp (440 KiB RSS)
│   ├── bench_docker_cpp_xapp.py       # Live Docker benchmark harness for C++20 xApp
│   ├── python_ipc_dapp.py             # Local Python binary-pipe IPC baseline
│   └── tcp_rpc_xapp.py                # Loopback TCP/JSON O-RAN xApp baseline
├── sionna_env/
│   ├── sionna_ldpc_link_sim.py        # End-to-end NVIDIA Sionna 5G NR LDPC5GEncoder/Decoder + eMBB/URLLC OLLA vs QAT evaluator
│   ├── colab_sionna_v2_ldpc_qat.ipynb # Turnkey Colab+ L4/A100 GPU notebook + automated NVIDIA DevTools PNG proof capture
│   ├── generate_traces.py             # 3GPP TR 38.901 CDL-A / CDL-C / TDL-A binary trace generator
│   └── train_qat_mlp.py               # Quantization-Aware Training (QAT) Q7 INT8 weight exporter
├── docs/                              # Full engineering docs + NVIDIA_DEVTOOLS_EVIDENCE.md
└── scripts/
    ├── build_guests.sh                # Builds all 4 standalone .wasm guests into target/wasm-guests/
    └── reproduce_all.sh               # One-command full build, Clippy, tests, benchmarks, and Docker baseline
```

---

## Experimental Evaluation (v2.0)

All measurements below were captured live on Linux (`rustc 1.100.0`, `wasmtime 51.0.1`, `hdrhistogram` 3-sig-digit precision) via `./scripts/reproduce_all.sh` (`benchmarks/ferricage_v2_results.csv`, `benchmarks/ferricage_v2_ci95.csv`, `benchmarks/docker_cpp_xapp_results.json`).

### 1. Industry Baselines vs. Ferricage v2.0 (10,000–100,000 TTIs)

| Runtime / Isolation Architecture | Cold Start | Memory Footprint | P50 (µs) | P99 (µs) | P99.9 (µs) | Jitter (µs) | vs. C++20 Docker P99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Native Rust In-Process *(zero isolation upper bound)* | `0 µs` | `4 KiB` | `0.385` | `0.451` | `5.131` | `0.699` | — |
| **Ferricage v2.0 Bare Zero-Copy (`1 UE`, `N=5` 95% CI)** | **`613 µs`** | **`128 KiB`** | **`1.135 ± 0.005`** | **`1.500 ± 0.238`** | **`44.51 ± 12.15`** | **`3.023`** | **`2,825×` faster** |
| **Ferricage v2.0 Endurance (`100,000 TTIs`, `1 UE`)** | **`613 µs`** | **`128 KiB`** | **`1.127`** | **`1.521`** | **`44.191`** | **`3.464`** | **`2,785×` faster** |
| **Ferricage v2.0 Paced `500 µs` TTI + `1 MiB` Cold-Cache (`4 UEs`)** | **`698 µs`** | **`512 KiB`** | **`1.679`** | **`4.067`** | **`33.951`** | **`2.442`** | **`1,042×` faster (`0` misses)** |
| WASI-P2 WIT Component Model (`dapp_component.wasm`) | `81.29 ms` | `1,152 KiB` | `1.966` | `2.641` | `31.247` | `2.292` | `1,604×` faster |
| Local Python IPC Process (binary stdin/stdout pipe) | `325.14 ms` | `14,500 KiB` | `57.663` | `148.479` | `379.135` | `24.518` | `28.5×` faster |
| O-RAN xApp TCP/JSON RPC (loopback) | `330.85 ms` | `18,200 KiB` | `102.079` | `222.975` | `466.943` | `31.508` | `19.0×` faster |
| **Compiled C++20 `-O3` Binary TCP Docker Container** | **`822.87 ms`** | **`440 KiB` RSS** | **`270.236`** | **`4,236.807`** | **`6,136.620`** | **`788.429`** | `1.0×` *(misses `500 µs` TTI by `8.5×`)* |

> **Key Takeaway:** Even a stripped, statically linked **C++20 `-O3` binary TCP microservice inside Docker** (`440 KiB` RSS, `TCP_NODELAY`, zero Python/JSON overhead) exhibits **`4.24 ms` P99 latency** and **`823 ms` cold-start** due to Linux veth-bridge TCP networking and kernel scheduling. Ferricage v2.0 achieves **`1.52 µs` P99** (`2,785×` faster) and **`613 µs` AOT cold-start** (`1,341×` faster) with full memory-safe fault isolation.

### 2. 3-Tier Explicit SIMD128 Model Scaling & Real Host-Side `wasi-nn` Offload

Static bytecode verification via `wasmparser 0.264` confirms **`177` Wasm SIMD128 instructions** (`19 × i32x4.dot_i16x8_s`, `22 × v128.load`) in `dapp_link_adapt.wasm`, cutting per-TTI fuel from `~7,400` to **`3,553` instructions**:

| Policy Tier / Execution Path | Architecture | MACs / TTI | P50 (µs) | P99 (µs) | P99.9 (µs) | Fits `200 µs` dApp Budget? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tiny** (`infer_slot`, guest SIMD128) | `10 → 16 → 16 → 29` Q7 INT8 | `848` | `1.071` | `1.242` | `29.167` | Yes (`161×` headroom at P99) |
| **Medium** (`infer_slot_medium`, guest SIMD128) | `32 → 64 → 64 → 29` INT8 | `8,000` | `8.687` | `32.527` | `49.759` | Yes (`6.1×` headroom at P99) |
| **Large** (`infer_slot_large`, guest SIMD128) | `64 → 128 → 128 → 29` INT8 | `28,288` | `29.167` | `63.807` | `91.071` | Yes (`3.1×` headroom at P99) |
| **Large via `wasi-nn`** (`ferricage_wasi_nn::infer_tensor`) | Host-side zero-copy offload (`28,288` MACs) | `28,288` | **`20.591`** | **`49.215`** | **`83.071`** | **Yes (`29.4%` faster P50 than guest)** |

### 3. Multi-Tenant Scaling, 5-Vector Rogue Fault Containment & Zero-Drop RCU Hot-Swap

| Scenario | UEs / Pool | Linear Mem | P50 (µs) | P99 (µs) | Recovery / Swap P50 | Dropped Adj. Slots | RT `ru_nivcsw` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Multi-UE Scaling (`1 UE`) | `1` | `128 KiB` | `1.152` | `1.519` | — | `0` | `6` |
| Multi-UE Scaling (`10 UEs`, `N=5` CI) | `10` | `1,280 KiB` | `1.155 ± 0.002` | `1.527 ± 0.223` | — | `0` | `7` |
| Multi-UE Scaling (`50 UEs`) | `50` | `6,400 KiB` | `1.232` | `2.069` | — | `0` | `9` |
| Multi-UE Scaling (`100 UEs`) | `100` | `12,800 KiB` | `1.281` | `2.399` | — | `0` | `19` |
| **5-Vector Rogue Storm (`dapp_rogue.wasm`)** | `10` | `1,280 KiB` | **`1.160`** | **`1.618`** | **`0.344 µs` (`344 ns`) hot-spare** | **`0`** | `14` |
| **Live RCU Hot-Swap (`8` generations, `64k` slots)** | `8` | `1,024 KiB` | — | — | **`0.123 µs` (`123 ns`) bank swap** | **`0`** | `0` |

> **Verified Adversarial Vectors (`guests/dapp-rogue`):** `attack_infloop` (`Trap::OutOfFuel`), `attack_oob_write` (`Trap::MemoryOutOfBounds`), `attack_oom_grow` (`StoreLimits` 256 KiB cap -> `Trap::Unreachable`), `attack_stack_overflow` (64 KiB stack cap -> `Trap::StackOverflow`), and `attack_hostcall_spoof` (`0xFFFF_FFF0` -> `WASI_NN_ERR_BOUNDS = -1`). Zero RT heap allocations proved via thread-scoped `CountingAllocator` (`pthread_self()`) across both 10,000 healthy TTIs **and** standby hot-spare swaps.

---

## Wireless KPIs & NVIDIA Sionna 2.2.1 5G NR LDPC (`A100-SXM4-80GB`)

Ferricage integrates two tiers of NVIDIA GPU wireless validation:
1. **1.6M UE-Slot Multi-Regime 3GPP TR 38.901 Traces (NVIDIA L4 GPU + Sionna 1.x):**
   - `FR1 3.5 GHz CDL-A` (`400k` slots), `FR2 28 GHz CDL-C` (`800k` slots), and `FR2 28 GHz TDL-A High-Doppler 3,080 Hz` (`400k` slots).
   - QAT INT8 MLP (`85.98%` top-1 MCS accuracy) achieves **`97.97%–101.0%` FP32 goodput parity** and up to **`+14.1%` goodput gain** over 3GPP CQI+OLLA across 740,000 held-out UE-slots.
2. **v2.0 End-to-End 5G NR LDPC5G Codeword Decoding (`573,440` Codewords on `NVIDIA A100-SXM4-80GB`, `CUDA 13.0`, `Sionna 2.2.1`, `97.06 s`):**
   - Full 3GPP TS 38.212 `LDPC5GEncoder` (with circular-buffer bit repetition & Chase LLR combining for MCS 0–2) -> QAM `Mapper` -> Channel -> `Demapper` (APP LLR) -> `LDPC5GDecoder` (20 BP iterations) across 16 MCS × 35 SNR points (`benchmarks/sionna_ldpc_v2_results.json`).
   - Verified **NVIDIA A100-SXM4-80GB**, Driver `580.82.07`, `CUDA 13.0`, `Sionna 2.2.1`, and `NVIDIA Nsight Systems 2025.3.1.0` proof cards archived in [`docs/NVIDIA_DEVTOOLS_EVIDENCE.md`](docs/NVIDIA_DEVTOOLS_EVIDENCE.md):

<div align="center">
  <img src="assets/devtools_proof/03_sionna_ldpc_bler_results_card.png" alt="NVIDIA A100-SXM4-80GB Sionna 2.2.1 5G NR LDPC5G Codeword BLER Waterfall and eMBB/URLLC Evaluation" width="96%"/>
</div>

---

## TESSERON Unified 6G AI-RAN Ecosystem

**Ferricage** is one of four foundational Rust 6G AI-RAN research repositories unified inside [**TESSERON (`v1.0.0`)**](https://github.com/DuhItzAniket/TESSERON) (`184.82 µs` P50 end-to-end inside a `250 µs` µ=2 6G slot across 6 real-time engines):

| Research Repository | Role | TESSERON Engine | Primary Domain |
| :--- | :--- | :--- | :--- |
| [**Ferricage**](https://github.com/DuhItzAniket/Ferricage) *(this repo)* | Zero-CVE Wasmtime 51 AI dApp Sandbox | **`Apsidal`** (Class-B) | Sub-ms AI dApp isolation, hot-spares, RCU swap, WASI-P2 |
| [**BorrowPHY**](https://github.com/DuhItzAniket/BorrowPHY) | Zero-Copy Rust 6G L1 Baseband PHY | **`Zevrik`** (Class-A) | Affine-borrowed L1 OFDM / LDPC / CSI pipeline |
| [**GlintSDF**](https://github.com/DuhItzAniket/GlintSDF) | Neural Beamforming & ISAC Sensing | **`Kymara`** (Class-B) | GPU neural SDF propagation & mmWave beam steering |
| [**PithRoute**](https://github.com/DuhItzAniket/PithRoute) | Deterministic Fronthaul QoS & Routing | **`Oktara`** (Class-A) | Bounded-jitter eCPRI / O-RAN 7.2x fronthaul transport |
| [**TESSERON**](https://github.com/DuhItzAniket/TESSERON) | Unified 6G AI-RAN Integration Stack | **All 6 Engines** (`+Kovara`, `+Collima`) | End-to-end closed-loop 6G DU orchestration |

---

## Quick Start & Reproducibility

### Prerequisites
- Rust stable toolchain with `wasm32-unknown-unknown` and `wasm32-wasip2` targets:
  ```bash
  rustup target add wasm32-unknown-unknown wasm32-wasip2
  ```
- Optional: Docker (for compiled C++20 `-O3` xApp baseline) and NVIDIA GPU / Google Colab+ (for `sionna_env/colab_sionna_v2_ldpc_qat.ipynb`).

### One-Command Full Build, Security Lint, Tests & Benchmarks
```bash
./scripts/reproduce_all.sh
```

### Individual Commands
```bash
# 1. Compile all 4 standalone Wasm guest binaries into target/wasm-guests/
./scripts/build_guests.sh

# 2. Enforce zero warnings & zero undocumented unsafe blocks
cargo clippy --workspace --all-targets -- -D warnings

# 3. Run all 10 release verification tests (zero-alloc, 5-vector rogue, RCU swap, WIT Component, POSIX SHM fork)
cargo test --workspace --release -- --nocapture

# 4. Run QuellDU in paced real-time 500 us TTI mode with 1 MiB cold-cache thrashing
cargo run --release -p quell-du -- --slots 1000 --ues 4 --paced-tti --cache-thrash-kb 1024 --pin-core 0

# 5. Run the multi-trial (N=5, 95% CI) benchmark suite
cargo run --release -p ferricage-bench -- --trials 5 --pin-core 0 \
  --export-csv benchmarks/ferricage_v2_results.csv \
  --export-ci-csv benchmarks/ferricage_v2_ci95.csv

# 6. Run the compiled C++20 (-O3) Docker containerized xApp baseline
python3 baselines/bench_docker_cpp_xapp.py
```

---

## Documentation Hub

| Document | Contents |
| :--- | :--- |
| [`SECURITY.md`](SECURITY.md) | Zero-CVE `wasmtime 51.0.1` audit, 5-vector threat model, `undocumented_unsafe_blocks = "deny"` |
| [`docs/NVIDIA_DEVTOOLS_EVIDENCE.md`](docs/NVIDIA_DEVTOOLS_EVIDENCE.md) | NVIDIA 6G Developer Program toolchain, Colab+ automated PNG proof cards, portal redaction guide |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Three-plane architecture, standby hot-spare pool, off-core recycler, RCU hot-swap |
| [`docs/ABI_AND_CONTRACTS.md`](docs/ABI_AND_CONTRACTS.md) | `#[repr(C)]` `SlotTelemetry` / `LinkAdaptationAction`, POSIX `/dev/shm` layout, `wit/ferricage-dapp.wit` |
| [`docs/INVARIANTS_AND_VERIFICATION.md`](docs/INVARIANTS_AND_VERIFICATION.md) | Zero-alloc proofs, SIMD128 opcode verification, fuel vs. epoch ablation |
| [`docs/CRATE_API_REFERENCE.md`](docs/CRATE_API_REFERENCE.md) | Public Rust API signatures across all 5 workspace crates |
| [`docs/INTEGRATION_SURFACE.md`](docs/INTEGRATION_SURFACE.md) | Wiring guide for **TESSERON** (`BorrowPHY`, `GlintSDF`, `PithRoute`) & NVIDIA AI Aerial |
| [`CHANGELOG.md`](CHANGELOG.md) | Full release history from `v1.0.0` through `v2.0.0` |

---

## License & Citation

Licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).
