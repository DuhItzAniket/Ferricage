# Architecture

![Architecture](../assets/ferricage_architecture.svg)

## One call

1. The scheduler (`quell-du`) takes one 64-byte telemetry record and picks the tenant.
2. The pool (`marrow-wasm`) sets the fuel and the wall-clock deadline, copies the record into the
   guest's memory and calls `infer_slot`.
3. The guest writes a 32-byte answer into its own memory and returns.
4. The host copies the answer out and checks it (`validate.rs`): return code, slot, UE, MCS, beam,
   power, status, error-rate estimate. Spectral efficiency is recomputed, not believed.
5. If anything went wrong, the scheduler uses a fallback computed from the telemetry alone, and
   the pool replaces the guest.

## Two limits on time, and why both

**Fuel** counts instructions. It is exact and repeatable, but one unit can be an addition or a
slow square root, and it says nothing about time spent in host functions. **The wall clock** is a
thread that advances a counter every 50 us; guest code compares it at loop ends and function
entries. It measures real time but depends on that thread being scheduled. By default it stops
a guest after 100 us at the earliest and a few hundred microseconds on a busy machine. If the
operating system pauses the host thread, a healthy guest can be stopped too. `begin_slot` lets the
pool compare wall time with the thread's own CPU time; if a pause explains the stop, the guest is
replaced without a strike. Pauses by a hypervisor cannot be seen this way.

Host code cannot be interrupted by either. So every host function must first check the time, then
charge fuel for the work it is about to do.

## When a guest faults

Each tenant is `Ready`, `Faulted`, `AwaitingSpare` or `Evicted`.

- A fault adds a strike. 1,000 healthy calls remove one. Eight strikes evict the tenant.
- A faulted instance is never run again. A warm spare of the **same module** replaces it.
- If no spare is left, the tenant waits and its slots use the fallback. Nothing is built on the
  real-time thread.
- A background thread destroys old instances and builds new spares. It polls every 500 us, because
  waking it would cost the real-time thread a system call.

## Dropped and late

With `paced_tti`, slot *k* runs from `start + k * slot length`. A slot is **dropped** if the loop
reaches it after it ended. An action is **late** if it is ready after its slot ended. Without
pacing there is no clock, and the report says so.

## Crates

| Crate | Role |
| :--- | :--- |
| `ferricage-dapp-sdk` | Record layouts and the example policies, used by host and guests |
| `marrow-wasm` | The sandbox: limits, host function, output checks, tenant pool |
| `quell-du` | Test scheduler with the slot clock, and the integration tests |
| `ferricage-shm` | A shared-memory ring, tested across processes, not used by the scheduler yet |
| `ferricage-bench` | Measurements against native code and a seccomp process |
