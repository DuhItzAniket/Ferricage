# Changelog

All notable changes to **Ferricage** are documented in this file.

## Unreleased
### Security
- A wall clock now limits every call by default, and host functions charge fuel for their work.
- The host checks every answer: slot, UE, MCS, beam, power, status and error-rate estimate.
- Spares belong to one tenant and its own module. Repeat offenders are evicted.
- Wasmtime 51.0.2 (fixes RUSTSEC-2026-0691, -0692 and -0693).

### Changed
- The hostile guest attacks from inside `infer_slot`; the host sets no flag. 13 attacks.
- Dropped and late slots are counted against a slot clock.
- The benchmark compares with native code and a seccomp process, and measures worst-case stalls.
  The Python, TCP and Docker comparisons are no longer part of it.
- MCS 28 is no longer accepted or produced.

### Withdrawn
- See [`CORRECTIONS.md`](CORRECTIONS.md). Entries below this line describe claims as they were made.

## [v2.0.0] — 2026-12-17
### Security & Zero-Vulnerability Hardening
- Upgraded `wasmtime` and `wasmtime-wasi` from `27.0.0` to **`51.0.1`** (`wasmparser = "0.264"`, `rtrb = "0.4"`), patching all 2025–2026 RustSec advisories (`RUSTSEC-2026-0641..0648`, including `GHSA-fc7q-w4mv-833p`). Verified **0 CVEs and 0 informational advisories** across all 296 locked crates (`Cargo.lock` + all 4 guest lockfiles).
- Enforced `[workspace.lints.clippy] undocumented_unsafe_blocks = "deny"`, `cargo clippy --workspace --all-targets -- -D warnings`, `max_wasm_stack = 64 KiB`, and automated CI `rustsec/audit-check@v2`. Added `SECURITY.md`.

### Added
- **O(1) Zero-Alloc Standby Hot-Spare Pool & Off-Core Async Recycler (`marrow-wasm`):** Lock-free `rtrb` hot-spare swaps recover faulted slots in **`344 ns` P50 (`919 ns` Max)** with **0 RT heap allocations and 0 RT syscalls** (`38.5×` faster than v1.x's `13.24 µs` synchronous reset).
- **Zero-Drop Live RCU Generation Hot-Swap (`marrow-wasm`):** Double-buffered instance bank swaps across 8 live generations / 64,000 invocations in **`123 ns` P50 (`267 ns` Max)** with `0` dropped slots.
- **4 Standalone Untrusted Guest Binaries (`guests/*`):** Separated `dapp_link_adapt.wasm` (`8.3 KiB`), `dapp_beam_tracker.wasm` (`2.0 KiB`), `dapp_rogue.wasm` (`4.0 KiB`, 5 independent attacks: `attack_infloop`, `attack_oob_write`, `attack_oom_grow`, `attack_stack_overflow`, `attack_hostcall_spoof`), and `dapp_component.wasm` (`61 KiB`, real `wasm32-wasip2` WIT Component Model against `wit/ferricage-dapp.wit`).
- **Explicit `wasm32::v128` SIMD128 Kernels & 3-Tier Scaling:** Verified **`177` `v128` opcodes** (`19 × i32x4.dot_i16x8_s`) via `wasmparser`, halving per-TTI fuel (`~7,400 -> 3,553`) across Tiny (`848 MACs`, `1.07 µs`), Medium (`8,000 MACs`, `8.69 µs`), and Large (`28,288 MACs`, `29.17 µs`).
- **Real Host-Side `wasi-nn` Inference Engine (`wasi_nn_hook.rs`):** Executes genuine 28,288-MAC inference (`20.59 µs` P50) over overflow-safe `checked_add`-validated guest slices, blocking spoofed pointers with `WASI_NN_ERR_BOUNDS (-1)`.
- **Cross-Process POSIX `/dev/shm` Ring Buffer (`crates/ferricage-shm`):** Verified via `libc::fork()` transferring 10,000 frames across separate OS processes.
- **Compiled C++20 `-O3` Static Binary Docker xApp Baseline (`baselines/cpp_tcp_xapp.cpp`):** Proved `270.24 µs` P50 / `4,236.81 µs` P99 (`2,785×` slower than Ferricage P99) and `822.87 ms` cold-start even for a `440 KiB` RSS compiled C++20 Docker container.
- **Paced Real-Time TTI Mode, L1/L2 Cache Thrashing & Linux OS Instrumentation (`quell-du/src/rt_sys.rs`):** `mlockall`, `SCHED_FIFO`, `getrusage(RUSAGE_THREAD)`, and multi-trial (`N=5`) 95% CI reporting (`ferricage-bench`).
- **End-to-End NVIDIA Sionna 5G NR LDPC5G Link Simulator & Automated DevTools Evidence Capture:** `sionna_env/sionna_ldpc_link_sim.py`, `sionna_env/colab_sionna_v2_ldpc_qat.ipynb`, and `docs/NVIDIA_DEVTOOLS_EVIDENCE.md`.

## [v1.3.0] — 2026-12-13
### Added
- Custom precision vector SVG project banner (`assets/ferricage_banner.svg`) in NVIDIA Green (`#76B900`), obsidian black, crisp white, and multi-layer technical accents.
- Custom vector end-to-end 3-plane architecture and **TESSERON** lineage schematic (`assets/ferricage_architecture.svg`).
- Full **TESSERON Unified 6G AI-RAN Stack** (`v1.0.0`) & sibling repository (`BorrowPHY v2.0.0`, `GlintSDF v0.2.1`, `PithRoute v1.0.1`) section in `README.md`, mapping Ferricage's direct evolution into TESSERON's Class-B `Apsidal` engine (`0.85 µs` P50, `174 ns` standby spare swap).

### Changed
- Made repository branding, README, topics, and release metadata venue-agnostic.

## [v1.2.0] — 2026-12-13
### Added
- Full engineering documentation suite in [`docs/`](docs/): `ARCHITECTURE.md`, `ABI_AND_CONTRACTS.md`, `CRATE_API_REFERENCE.md`, `INVARIANTS_AND_VERIFICATION.md`, `SIONNA_AND_TRAINING.md`, and `INTEGRATION_SURFACE.md` (TESSERON 6G Rust ecosystem wiring).
- 300-DPI PNG figures (`paper/figures/fig1–fig4.png`) and zero-config Overleaf bundle (`paper/ferricage_overleaf.zip` with `main.tex`).
- Canonical full Apache-2.0 `LICENSE` text and `CITATION.cff` metadata.
- Polished flagship `README.md` with Mermaid architecture diagram, 4-figure gallery, 5-baseline & 1.6M Sionna GPU KPI tables, and ecosystem links (`BorrowPHY`, `GlintSDF`, `PithRoute`, `TESSERON`).

### Fixed
- Wrapped Table I (`\textwidth`) and Table II (`\columnwidth`) in `paper/ferricage_ieee.tex` with `\resizebox` to eliminate IEEEtran two-column overflow.

## [v1.1.0-sionna-gpu] — 2026-12-11
### Added
- Real **NVIDIA L4 GPU + NVIDIA Sionna 1.x** (`sionna.phy.channel.tr38901`) datasets across **1.6M 3GPP TR 38.901 UE-slots** (`CDL-A` FR1 3.5 GHz, `CDL-C` FR2 28 GHz, `TDL-A` 28 GHz high-Doppler 3,080 Hz).
- Trained QAT INT8 MLP weights (`85.98%` top-1 MCS accuracy, `97.97%` goodput parity across 740k held-out UE-slots) compiled directly into `crates/ferricage-dapp-sdk/src/weights.rs`.
- Extended Q7 Doppler normalization range to `[0, 4000 Hz]` for FR2 high-speed mobility and pinned `h5py<3.15.0` in `sionna_env/colab_sionna_traces.ipynb`.
- Updated `fig3_wireless_kpis` and IEEE manuscript Table II with 3-regime GPU Sionna KPIs.

## [v1.0.0-artifact] — 2026-12-11
### Added
- Full 4-crate Rust workspace (`ferricage-dapp-sdk`, `marrow-wasm`, `quell-du`, `ferricage-bench`) with `#![no_std]` `wasm32-unknown-unknown` (`+simd128,+bulk-memory`, bounded `128–256 KiB` linear memory).
- Dual `#![no_std]` AI dApps: QAT INT8 Link-Adaptation MLP (`infer_slot`) and mmWave 64-Beam Predictive Tracker (`infer_beam_slot`).
- Runtime proof of **0 hot-path heap allocations** across 10,000 TTIs (`CountingAllocator`), Fuel-vs.-Epoch 100k-TTI preemption ablation (`0` deadline misses under fuel), 199-fault noisy-neighbor containment (`0` dropped slots), Zero-Copy vs. Scalar-Marshaled ABI ablation, 2-cell parallel sharding (`508,112 TTIs/s`), and bounded `wasi_nn_hook` GPU-offload hostcall.
- 5-baseline evaluation suite including **Native C++20 `-O3`**, **Native Rust**, **Local Python IPC**, **O-RAN TCP/JSON xApp**, and **Live Docker Container** (`845×` P99 speedup, `15,192×` faster cold-start).
- GitHub Actions CI (`.github/workflows/ci.yml`), one-command reproduction (`scripts/reproduce_all.sh`), and interactive HTML dashboard.
