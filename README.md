<div align="center">

<img src="assets/ferricage_banner.svg" alt="Ferricage: a WebAssembly sandbox for untrusted radio control apps" width="100%"/>

[![CI](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml/badge.svg)](https://github.com/DuhItzAniket/Ferricage/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-76B900.svg)](LICENSE)

</div>

> **Earlier published figures are withdrawn**: a 2,825x speed-up, "zero CVE", "zero drops" and
> radio gains. [`CORRECTIONS.md`](CORRECTIONS.md) lists each one and why.
>
> **Releases up to v2.0.0 are affected by sandbox holes.** In them, a hostile guest can hold the host
> thread for hundreds of milliseconds and have harmful answers accepted. Use the current `main`.

## What it is

A base station could let other people's small programs help with decisions such as which data rate
to use next. Such a program must answer within a slot, here 0.5 ms, and it must not be able to
crash, stall or mislead the base station.

Ferricage is a Rust host that runs such programs as WebAssembly modules in
[Wasmtime](https://wasmtime.dev/) and assumes they are hostile. It is research code driven by
synthetic or recorded telemetry. **It is not connected to a radio, a base station or NVIDIA
Aerial.**

## What protects the host

- **Time.** Fuel counts instructions and a wall clock counts microseconds. Both are on by default.
  Host functions charge fuel for their work and refuse to start once time is up.
- **Memory.** 256 KiB per tenant, 64 KiB of stack, every pointer checked.
- **Answers.** The host checks the slot, the user, the MCS, the beam, the power and the error
  estimate. If anything is off, it uses its own fallback.
- **Tenants.** A faulted instance is replaced by a spare of the same module. Repeat offenders are
  evicted.

<img src="assets/ferricage_architecture.svg" alt="Ferricage architecture" width="100%"/>

## Measurements

All from one run on 2027-01-01 on a laptop (Intel i7-14650HX, WSL2 under Windows 11, no GPU used)
**that was busy with other work**. Typical values (P50) are useful. Tails are mostly the machine:
Windows pauses the virtual CPU, and nothing inside it can prevent or see that. The raw files, the
command and the source commit are in [`benchmarks/sandbox/`](benchmarks/sandbox/). Ranges cover
three rounds.

### What the sandbox costs, and where it loses

The same small policy every time: 848 integer multiplications, one call at a time.

| Setup | P50 (us) | P99 (us) | P99.9 (us) | Max (us) | Healthy calls stopped |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Native, same process (no isolation) | 0.27 to 0.30 | 0.59 to 0.68 | 1.78 to 30 | 111 to 273 |  |
| Native, other process, shared memory, both sides polling | 0.47 to 0.49 | 0.83 to 1.72 | 14 to 50 | 198 to 752 |  |
| Same, child under strict seccomp | 0.46 to 0.54 | 0.77 to 1.06 | 11 to 61 | 138 to 5001 |  |
| **Ferricage, default limits** | 0.64 to 0.77 | 0.98 to 2.33 | 5.62 to 44 | 157 to 242 | 7 of 300,000 |
| Ferricage, wall clock off | 0.61 to 0.71 | 1.03 to 1.18 | 7.66 to 11 | 367 to 438 | 0 of 300,000 |
| Ferricage, component-model guest | 1.10 to 1.20 | 2.44 to 4.87 | 24 to 31 | 119 to 260 | 2 of 300,000 |
| Native, other process, sleeping between calls, seccomp filter | 32 to 41 | 131 to 187 | 322 to 5636 | 3203 to 14606 |  |

- **Against native code, the sandbox loses.** A call takes about 2.6 times as long.
- **Against a native process locked down with seccomp, it also loses** while both sides poll, and
  that process is a strong barrier too. Its price is a CPU core per program that never rests.
- **If that process sleeps between calls, the sandbox wins** by a wide margin, because waking a
  process is slow.
- So the case for WebAssembly is many programs on one core, not raw speed.

### How long a hostile guest can hold the thread

The hostile guest attacks from inside its normal entry point, with default limits. Times run from
the call until the host has its fallback and a replacement guest.

| Attack | Stopped by | P50 (us) | P99 (us) | Worst (us) | Worst, wall clock off (us) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| infinite loop | `OutOfFuel` or `EpochDeadline` | 35 | 305 | 370 | 244 |
| out of bounds write | `MemoryOutOfBounds` or `EpochDeadline` | 13 | 92 | 2300 | 356 |
| memory growth | `Unreachable` | 13 | 74 | 279 | 69 |
| stack overflow | `StackOverflow` or `EpochDeadline` | 37 | 345 | 837 | 119 |
| forged hostcall pointer | `InvalidOutput(ReturnCode(-1))` | 7.39 | 66 | 124 | 89 |
| hostcall loop | `OutOfFuel` or `EpochDeadline` | 37 | 143 | 239 | 217 |
| memory fill loop | `OutOfFuel` or `EpochDeadline` | 49 | 409 | 627 | 149 |
| slow instruction loop | `EpochDeadline` | 202 | 756 | 4252 | 2406 |
| output mcs 255 | `InvalidOutput(McsOutOfRange(255))` | 6.08 | 39 | 96 | 64 |
| output power plus 127 db | `InvalidOutput(PowerOutOfRange(127))` | 5.54 | 20 | 44 | 122 |
| output for another ue | `InvalidOutput(WrongUe)` | 6.04 | 40 | 61 | 72 |
| output nan | `InvalidOutput(BadBler)` | 6.14 | 37 | 75 | 73 |
| output for another slot | `InvalidOutput(WrongSlot)` | 6.76 | 66 | 99 | 397 |

Before the limits were added, the host-function loop held the thread for 373 ms and the bad answers
were accepted ([log](benchmarks/earlier/hostile_guest_before_fix.log)).

The slowest attack uses instructions that take long and cost little fuel, so only the wall clock
stops it. Here it takes turns with a busy-wait that involves no guest:

| | Times | P50 (us) | P99 (us) | P99.9 (us) | Worst (us) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Slow-instruction attack | 67,561 | 194 | 749 | 4395 | 23380 |
| Busy-wait of 200 us, no guest | 67,561 | 200 | 244 | 2470 | 16892 |

**The worst stall measured was 23.4 ms.** With no guest at all, the same laptop paused the
thread for up to 16.9 ms, so this is not a bound on the sandbox. It is also not proof that the
sandbox stays within a 0.5 ms slot: 749 us at P99 is above the control's 244 us, most
likely because the clock thread is delayed by the same pauses. That needs a machine with reserved cores.

### Against a slot clock

| Tenants | Slots | Dropped slots | Late actions | Guest faults | Host pauses | Evicted |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 healthy | 10,000 | 590 | 436 | 44 | 0 | 2 |
| 10 healthy, caches swept before each slot | 10,000 | 548 | 600 | 46 | 2 | 0 |
| 9 healthy, 1 hostile | 10,000 | 517 | 696 | 57 | 0 | 1 |
| 9 healthy, 1 hostile, eviction off | 10,000 | 512 | 325 | 73 | 1 | 0 |
| 10 with a 33 times larger load | 10,000 | 1456 | 1115 | 81 | 2 | 10 |

Ten tenants run one after another on one thread, 500 us per slot.

- Slots are dropped even with no hostile guest, again because of the pauses.
- **Healthy tenants were evicted here:** 2 of 10 in the first row, all 10 under the larger load. To
  the wall clock, a pause by the hypervisor looks like a slow guest. Pauses by Linux itself are
  recognised and forgiven; these are not. Without reserved cores, raise `epoch_deadline_ticks` or
  `max_strikes`.

## Not shown

- That any policy here is *good*. The shipped network lost to a plain OLLA baseline in our check.
- Behaviour on a real-time kernel or a dedicated machine.
- Protection against side channels or bugs in Wasmtime. See [`SECURITY.md`](SECURITY.md).
- Anything on a GPU.

Running WebAssembly in the radio network is not new; [`CORRECTIONS.md`](CORRECTIONS.md#not-claimed-as-new)
names earlier work.

## Run it

Linux or WSL2, stable Rust, no Docker and no GPU:

```bash
rustup target add wasm32-unknown-unknown wasm32-wasip2
./scripts/build_guests.sh
cargo test --workspace --release
cargo run --release -p ferricage-bench -- --pin-core 2 --out benchmarks/sandbox
```

`./scripts/reproduce_all.sh` does all of this and runs Clippy.

## Find your way

| Path | What is there |
| :--- | :--- |
| `crates/marrow-wasm` | The sandbox: limits, host function, output checks, tenant pool |
| `crates/quell-du` | Test scheduler with a slot clock, and the integration tests |
| `crates/ferricage-dapp-sdk` | Record layouts and example policies |
| `crates/ferricage-bench` | The measurements above |
| `crates/ferricage-shm` | Shared-memory ring, tested but not used by the scheduler yet |
| `guests/` | Example guests, including the hostile one |
| `sionna_env/` | Training and link-simulation scripts, with known problems noted |
| [`docs/`](docs/) | [Architecture](docs/ARCHITECTURE.md), [record layouts](docs/ABI_AND_CONTRACTS.md), [what is tested](docs/INVARIANTS_AND_VERIFICATION.md), [connecting it](docs/INTEGRATION_SURFACE.md) |
| `paper/` | Withdrawn draft |

Ferricage is a supporting part of [TESSERON](https://github.com/DuhItzAniket/TESSERON).
Licensed under [Apache-2.0](LICENSE). The author is a member of the NVIDIA 6G Developer Program;
NVIDIA has not reviewed or endorsed this work.
