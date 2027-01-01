# What is tested

Run everything with `./scripts/build_guests.sh && cargo test --workspace --release`.

| Property | Test file |
| :--- | :--- |
| 13 attacks from inside `infer_slot` are stopped or refused, each in under 1 ms, with default settings | `quell-du/tests/hostile_guest.rs` |
| Own spares, strikes, eviction, no work on the real-time thread when spares run out, old versions never reused | `quell-du/tests/tenant_isolation.rs` |
| Overload is reported as dropped and late slots; runs without a clock report neither | `quell-du/tests/tenant_isolation.rs` |
| Healthy calls, tenant replacement and generation swaps neither allocate nor free | `quell-du/tests/zero_alloc_hotpath.rs` |
| Every output field is checked at and beyond its limits | `marrow-wasm/src/validate.rs` |
| The ring delivers 10,000 records in order between two processes | `ferricage-shm/src/lib.rs` |
| Record sizes; the component-model guest works | `ferricage-dapp-sdk/src/lib.rs`, `quell-du/tests/abi_and_multicell.rs` |

The 1 ms bound in the attack tests takes the best of five tries, so that a busy test machine does
not cause false failures. It proves the mechanism, not the tail. The measured tails are in
`benchmarks/sandbox/stall.csv`.

Not tested: a real-time kernel, a real radio stack, long runs, side channels.
