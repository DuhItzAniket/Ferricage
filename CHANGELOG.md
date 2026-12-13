# Changelog

All notable changes to **Ferricage** are documented in this file.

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
