# Security

Ferricage is research code. It has not had an independent security review. Do not run it in a
live network.

## What it defends against

An app that arrives as a WebAssembly module and is written by someone who may be careless or
hostile. The module may do anything WebAssembly allows, and it knows how the host works.

| Attack | Defence | Test |
| :--- | :--- | :--- |
| Endless loop | Fuel, and a wall clock that is on by default | `infinite_loop`, `the_wall_clock_alone_stops_an_infinite_loop` |
| Slow instructions that cost little fuel | Wall clock | `slow_instruction_loop` |
| Hiding work inside a host function | The host function charges fuel before it works and refuses once time is up | `hostcall_loop`, `either_time_limit_alone_stops_the_hostcall_loop` |
| Large bulk memory operations | Wasmtime charges fuel by size | `memory_fill_loop` |
| Writing outside its memory, deep recursion, growing memory | Wasmtime bounds checks, 64 KiB stack, 256 KiB memory | `out_of_bounds_write`, `stack_overflow`, `memory_growth` |
| Forged pointers to a host function | Bounds checked before use | `forged_hostcall_pointer` |
| A harmful answer: bad MCS, beam or power, another UE or slot, NaN | Checked in the host; the host picks the fallback | `output_*`, and the unit tests in `validate.rs` |
| Misbehaving again and again | Strikes, then eviction | `a_repeat_offender_is_evicted_and_neighbours_keep_running` |
| Getting its code run as another tenant | Spares are built per tenant from that tenant's module | `a_faulted_healthy_tenant_gets_its_own_module_back` |

The attacks are in `guests/dapp-rogue`, the tests in `crates/quell-du/tests`.

## What it does not defend against

- **Bad but legal answers.** MCS 27 on a weak link passes every check and loses data.
- **Side channels.** Tenants share a core, its caches and one address space.
- **Bugs in Wasmtime or in this host.** One bug there is enough to escape. A separate process
  adds a second wall; this project does not use one.
- **Long code without a loop or call.** The clock is checked at loop ends and function entries.
  Fuel still bounds such code.
- **A host function that is itself slow.** It is not interrupted. Keep them short.
- **The clock thread being starved.** If nothing else can run, only fuel and the host functions'
  own time check remain.
- **A busy host.** If the real-time thread is paused, a healthy guest can be stopped. Pauses by the
  operating system are recognised and cost no strike; pauses by a hypervisor are not. Conversely,
  a guest that overruns in the same slot as a real pause is excused. Reserve a core.
- **Occasional faults below the eviction rate.** Each one costs its slot the fallback.
- **Who wrote a module.** There are no signatures. `load_cwasm` runs native code and must only be
  given files this engine produced.
- **Anything with a GPU.** Guests have no GPU access.

## Dependencies

CI checks `Cargo.lock` against the RustSec database on every push. That is a dated result, not a
guarantee: an earlier check passed hours before three Wasmtime advisories came out.

## Reporting

Please use a private GitHub security advisory on this repository.
