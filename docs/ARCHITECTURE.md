# Ferricage v2.0 — System Architecture

## 1. End-to-End Architectural Planes

Ferricage v2.0 strictly separates **offline GPU wireless physics & QAT**, **independent untrusted WebAssembly guest compilation**, and **zero-CVE, zero-allocation online 6G DU execution**:

- **Plane 1 — Offline NVIDIA Sionna GPU & QAT (`sionna_env/`):**
  - 1.6M UE-slot 3GPP TR 38.901 multi-regime channel traces (`CDL-A`, `CDL-C`, `TDL-A`) plus v2.0 end-to-end 5G NR `LDPC5GEncoder`/`LDPC5GDecoder` link-level simulation targeting **10% eMBB** and **1% URLLC** BLER (`sionna_ldpc_link_sim.py` & `colab_sionna_v2_ldpc_qat.ipynb`).
- **Plane 2 — 4 Independent Untrusted Wasm Guest Binaries (`guests/` -> `target/wasm-guests/`):**
  - `dapp_link_adapt.wasm` (`8.3 KiB`): Benign `#![no_std]` link-adaptation dApp with explicit `v128` SIMD128 (`177` verified ops, `19 × i32x4.dot_i16x8_s`), 3 model tiers (`Tiny` 848 / `Medium` 8k / `Large` 28k MACs), and `infer_slot_wasi_nn`.
  - `dapp_beam_tracker.wasm` (`2.0 KiB`): Standalone mmWave 64-beam predictive tracker.
  - `dapp_rogue.wasm` (`4.0 KiB`): Completely uncooperative adversarial module exporting 5 real attacks (`attack_infloop`, `attack_oob_write`, `attack_oom_grow`, `attack_stack_overflow`, `attack_hostcall_spoof`).
  - `dapp_component.wasm` (`61 KiB`): Standards-compliant `wasm32-wasip2` WebAssembly Component Model guest compiled against `wit/ferricage-dapp.wit`.
- **Plane 3 — Online 6G DU Host (`crates/ferricage-shm`, `crates/marrow-wasm`, `crates/quell-du`):**
  - **Cross-Process Ingress (`ferricage-shm`):** POSIX `/dev/shm` `shm_open` + `mmap` lock-free SPSC ring buffer for zero-copy L1 PHY (`cuPHY` / `BorrowPHY`) telemetry ingestion.
  - **Core-Pinned RT Scheduler (`quell-du`):** `mlockall`/`SCHED_FIFO` hardening (graceful unprivileged fallback), housekeeping thread core isolation, `getrusage(RUSAGE_THREAD)` accounting, and paced cold-cache TTI execution.
  - **Wasmtime 51.0.1 Execution Pool (`marrow-wasm`):** Pre-allocated pooling allocator (`max_memory_size = 256 KiB`, `max_wasm_stack = 64 KiB`), O(1) lock-free standby hot-spare pool (`344 ns` P50 swap, 0 RT allocs, 0 RT syscalls), off-core `marrow-recycler` thread (`park_timeout(2 ms)`), double-buffered zero-drop RCU live generation hot-swap (`123 ns` P50), real host-side `wasi-nn` 28k-MAC inference (`20.59 µs` P50) with `checked_add` bounds checks, and `ComponentHost` (`wasmtime::component::bindgen!`).

---

## 2. Fault Containment & Live RCU Upgrade Lifecycle

### Standby Hot-Spare Fault Recovery (`344 ns` P50, `0` RT Allocs)
1. Adversarial tenant traps (`OutOfFuel`, `MemoryOutOfBounds`, `Unreachable`, or `StackOverflow`) or triggers `WASI_NN_ERR_BOUNDS` (`-1`).
2. `QuellDU` immediately emits `LinkAdaptationAction::safe_fallback(&telemetry)` so adjacent cell slots are **never dropped**.
3. `pool.swap_faulted_with_spare(slot_idx)` pops a pre-warmed standby `Box<PooledInstance>` from `spare_rx`, swaps in place (`core::mem::swap`, **0 heap allocations**), and pushes the poisoned `Store` onto `retire_tx` (**0 syscalls**).
4. Off-core `marrow-recycler` drops the poisoned `Store` and instantiates a fresh standby back into `spare_tx`.

### Zero-Drop Live RCU Generation Hot-Swap (`123 ns` P50, `0` Drops)
1. Control plane calls `prepare_generation_bank(&new_module, gen + 1)` off the RT core and publishes via lock-free `commit_generation_bank(bank)`.
2. On the next TTI boundary, the RT loop calls `poll_generation_swap()`, swapping `self.instances` via O(1) `Vec` pointer exchange (`123 ns` P50) and shipping the retired generation bank to `marrow-recycler` for off-core teardown.

---

## 3. Alignment with NVIDIA AI Aerial & TESSERON

| Ecosystem Layer | Timing Budget | Ferricage v2.0 Counterpart |
| :--- | :--- | :--- |
| NVIDIA Aerial `cuPHY` / **BorrowPHY** (`Zevrik`) | `250–500 µs` slot | `ferricage-shm` POSIX `/dev/shm` ring + `wasi_nn_hook` bounded hostcall |
| NVIDIA Aerial `cuMAC` / **TESSERON** (`Apsidal`) | `< 200 µs` dApp budget | `LinkAdaptationAction` (`32 B`, `1.50 µs` P99, `344 ns` hot-spare recovery) |
| **GlintSDF** (`Kymara`) & **PithRoute** (`Oktara`) | Multi-slot beam + fronthaul QoS | `dapp_beam_tracker.wasm` (`2.0 KiB`) + zero-jitter RT telemetry stream |
