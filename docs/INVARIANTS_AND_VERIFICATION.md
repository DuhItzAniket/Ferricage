# Ferricage v2.0 — Real-Time Invariants & Automated Verification

Ferricage v2.0 enforces strict systems, security, and real-time invariants required for running untrusted third-party AI modules inside a live 6G Distributed Unit (`500 µs` / `1 ms` TTI). Every invariant is continuously verified by automated Rust integration tests and GitHub Actions CI (`.github/workflows/ci.yml`).

---

## 1. Strict Real-Time & Security Invariants

| # | Invariant | Mechanism | Verification Test |
| :---: | :--- | :--- | :--- |
| **I1** | **Zero Heap Allocations on RT Hot Path (Healthy & Fault Recovery)** | Pre-allocated `InstancePool`, standby hot-spare `rtrb` ring, off-core `marrow-recycler`, static guest `SharedMailbox`, `Copy` ABI structs | `quell-du/tests/zero_alloc_hotpath.rs` (thread-scoped `pthread_self()` `CountingAllocator` asserts `0` RT allocs across `10,000` healthy TTIs **and** during `swap_faulted_with_spare`) |
| **I2** | **Zero Blocking Mutexes & Zero RT Syscalls** | Lock-free `rtrb::RingBuffer` for ingress, egress, hot-spare swaps, and RCU swaps; single-owner `&mut InstancePool`; housekeeping threads pinned off RT core | `quell-du/src/scheduler.rs`, `marrow-wasm/src/pool.rs` (`ru_nivcsw = 0..1` on paced/isolated runs) |
| **I3** | **Hard Per-Tenant Linear Memory & Stack Bounds** | Linker `--initial-memory=131072 --max-memory=262144`, `StoreLimitsBuilder::memory_size(256 KiB)`, `max_wasm_stack(64 KiB)`, `PoolingAllocationConfig` | `dapp_rogue.wasm` (`attack_oom_grow` → `TrapKind::Unreachable`, `attack_stack_overflow` → `TrapKind::StackOverflow`, `attack_oob_write` → `TrapKind::MemoryOutOfBounds`) |
| **I4** | **Deterministic Execution-Time Preemption** | Thread-local Wasmtime 51 fuel metering (`3,553` fuel/TTI for Tiny SIMD128; `250,000` budget) + optional `EpochTicker` | `attack_infloop` → `TrapKind::OutOfFuel` & `prove_epoch_only_infinite_loop_preemption` → `TrapKind::EpochDeadline` |
| **I5** | **Bounded Zero-Copy Hostcall Verification** | Overflow-safe `checked_add` linear-memory bounds validation in `wasi_nn_hook.rs` | `attack_hostcall_spoof` (`0xFFFF_FFF0`) → `WASI_NN_ERR_BOUNDS (-1)`, zero UB; benign `invoke_wasi_nn_slot` executes 28,288 MACs cleanly |
| **I6** | **Sub-Microsecond Fault Isolation & Live RCU Upgrade** | `safe_fallback` MCS + `swap_faulted_with_spare` (`344 ns` P50) + double-buffered `poll_generation_swap` (`123 ns` P50) | `0` dropped adjacent slots across 5-vector rogue storm and 8 live RCU generations (`64,000` invocations) |
| **I7** | **Verified SIMD128 Vector Emission** | Explicit `core::arch::wasm32::v128` (`i32x4_dot_i16x8`) verified statically by `wasmparser 0.264` | `prove_simd128_opcodes_and_3tier_and_wasi_nn_inference` (`177` `v128` ops, `19 × i32x4.dot_i16x8_s`, `22 × v128.load`) |
| **I8** | **Zero-CVE Dependency & Unsafe Code Discipline** | `wasmtime = "51.0.1"`, `wasmtime-wasi = "51.0.1"`, `[workspace.lints.clippy] undocumented_unsafe_blocks = "deny"`, CI `rustsec/audit-check@v2` | `0 CVEs` across all 296 locked crates; `cargo clippy --workspace --all-targets -- -D warnings` passes with `0` warnings |
| **I9** | **Cross-Process POSIX `/dev/shm` IPC Integrity** | `shm_open` + `mmap` lock-free SPSC ring (`FCAGE3SH` header magic, acquire/release atomics) | `crates/ferricage-shm`: `test_cross_process_posix_shm_ring_10k_frames` across real `libc::fork()` |

---

## 2. Automated Verification Suite (`10 / 10` Release Tests)

```bash
./scripts/build_guests.sh
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release -- --nocapture
```

1. **`ferricage-dapp-sdk` (3 tests):** ABI layout roundtrip (`32B / 64B / 32B`), monotonic INT8 MLP MCS scaling, mmWave 64-beam tracker.
2. **`ferricage-shm` (1 test):** Cross-process `libc::fork()` POSIX `/dev/shm` transfer of 10,000 `SlotTelemetry` frames.
3. **`quell-du/tests/zero_alloc_hotpath.rs` (5 tests):**
   - `prove_simd128_opcodes_and_3tier_and_wasi_nn_inference`
   - `prove_zero_heap_allocations_hotpath_and_5vector_rogue_spare_swap`
   - `prove_zero_drop_rcu_live_generation_hotswap`
   - `prove_epoch_only_infinite_loop_preemption`
   - `prove_heterogeneous_beam_dapp_and_live_wasm_kpis`
4. **`quell-du/tests/abi_and_multicell.rs` (1 comprehensive ablation test):**
   - `ablation_wit_component_vs_zero_copy_and_multicell_and_paced_tti` (WASI-P2 WIT Component Model vs. Bare Zero-Copy SharedMailbox, 2-cell 100k-TTI parallel sharding, and Paced 500 µs Cold-Cache TTI).
