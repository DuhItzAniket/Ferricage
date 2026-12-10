# Ferricage

**Deterministic, Memory-Safe WebAssembly Sandbox for Real-Time AI dApps in 6G O-RAN Distributed Units (DUs)**

Ferricage is a systems-research prototype targeting **IEEE INFOCOM / IEEE ICMLCN / IEEE TNSM**. It executes quantized neural radio-control policies (e.g., sub-millisecond Link Adaptation / MCS selection & mmWave beam tracking) inside a Wasmtime Ahead-of-Time (AOT) sandbox embedded directly in the DU's real-time TTI path (0.5 ms / 1 ms), achieving microsecond P99.9 tail latency, zero per-TTI heap allocations, and strict fault isolation against misbehaving third-party dApps.

## Workspace Layout

```text
Ferricage/
├── .cargo/config.toml                  # wasm32-unknown-unknown (+simd128, bounded 128 KiB/256 KiB memory)
├── Cargo.toml                          # Root Rust workspace manifest
├── crates/
│   ├── ferricage-dapp-sdk/             # #![no_std] zero-copy #[repr(C)] ABI + INT8 MLP guest dApp
│   ├── marrow-wasm/                    # Wasmtime AOT (.cwasm) engine, pooling allocator, fuel metering, InstancePool
│   ├── quell-du/                       # Lock-free (rtrb) DU scheduler, fault-containment watchdog, hdrhistogram CLI
│   └── ferricage-bench/                # Multi-UE scaling, native Rust vs Wasmtime AOT, & fault-recovery benchmark suite
└── sionna_env/
    ├── requirements.txt                # NVIDIA Sionna / TensorFlow / NumPy dependencies (for GPU / Colab+)
    └── generate_traces.py              # 3GPP CDL/TDL binary trace generator + quantized INT8 policy weight exporter
```

## Quickstart & Exact CLI Commands

### 1. Add the WebAssembly target (one-time)
```bash
rustup target add wasm32-unknown-unknown
```

### 2. Compile the `#![no_std]` INT8 MLP Wasm guest dApp
```bash
cargo build -p ferricage-dapp-sdk --target wasm32-unknown-unknown --release
```
Output: `target/wasm32-unknown-unknown/release/ferricage_dapp_sdk.wasm`

### 3. Build the host DU runtime & benchmark suite
```bash
cargo build --workspace --release
```

### 4. Generate 6G fading channel traces (Sionna / 3GPP CDL-C fallback)
```bash
python3 sionna_env/generate_traces.py --slots 10000 --ues 8 --channel-model CDL-C
```
Outputs:
- `sionna_env/traces/cdl_c_trace.bin` (binary `TraceHeader` + `SlotTelemetry` stream)
- `sionna_env/weights/link_adapt_int8.json` & `link_adapt_int8.bin`

### 5. Run QuellDU (10,000-slot TTI loop)
```bash
# Clean 10,000-slot run with AOT .cwasm caching
./target/release/quell-du --slots 10000 --ues 1 --aot-cache /tmp/link_adapt.cwasm

# Replay binary channel trace with rogue-dApp fault injection enabled
./target/release/quell-du \
  --trace sionna_env/traces/cdl_c_trace.bin \
  --aot-cache /tmp/link_adapt.cwasm \
  --inject-faults \
  --fault-interval 1000
```

### 6. Run the full `ferricage-bench` suite (Native baseline + Multi-UE scaling + Fault isolation)
```bash
./target/release/ferricage-bench --slots 10000 --ue-counts 1,10,50
```

### 7. Run unit tests
```bash
cargo test --workspace
```
