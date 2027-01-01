# Corrections

Earlier published figures for this project were audited on 2027-01-01, and many did not hold. They
are listed here instead of being quietly removed. The result files behind them are in
[`benchmarks/earlier/`](benchmarks/README.md).

"Audit" below means code reading plus measurements on a laptop under WSL2.

## Withdrawn

| What was said | What is true | Why it was wrong |
| :--- | :--- | :--- |
| "2,825x faster" and "2,785x faster" than a C++20 Docker app; earlier "845x" | Ferricage is **slower** than native code and not faster than a native process over shared memory. See the README. | One side was a function call. The other was a TCP round trip through Docker's published port, timed in Python. The ratio measured networking. |
| "1,341x" and "15,192x" faster cold start | No comparison is made. | Ours left out compilation and process start. The Docker figure included `docker run`. |
| "67.3x smaller memory footprint" | No comparison is made. | Ours counted guest memory only; the other counted a process. Two baseline memory figures were typed in, not measured. |
| "Zero-CVE", "0 CVEs (296 crates)" | `wasmtime 51.0.1` had three advisories: RUSTSEC-2026-0691, -0692 and -0693. Ferricage now uses 51.0.2, which fixes them. | True when CI ran; the advisories were published hours later. "No known advisories" is a dated check, not a property. The 296 also counted shared crates twice; CI audited 212. |
| "0 dropped slots", "zero-drop" | Drops and late actions are now counted against a slot clock. Runs without a clock report no drop figure. | The value was the constant `0` in the source, and a test checked that it equalled 0. |
| "Zero host flags", "eliminates host-flag fault mocks" | The hostile guest now decides by itself, inside its normal entry point. | The guests and traps were real, but the scheduler set a flag and called a named attack function. |
| "100% fault containment", "5 attacks contained" | Two attacks outside the original five were **not** contained. Both are now regression tests. | See "Holes that were closed". |
| "344 ns fault recovery", "919 ns max" | That was the spare swap alone, over 8 faults. Full handling takes tens of microseconds. | The time until the trap was reported was left out, and trapped calls were missing from the latency figures. |
| "0 heap allocations during fault recovery" | True for the swap. False for the whole fault: Wasmtime allocates when it reports a trap. | The counter was armed after the trap. |
| "0 RT syscalls" | Not claimed. | Never measured. The generation swap woke another thread, which is a system call. That wake-up is gone. |
| "Zero-drop live RCU hot-swap, 123 ns" | A swap of a list between two slots, on one thread. | It was not RCU, the timer excluded part of the work, and the "confidence interval" was the constant 0. |
| "+14.1% goodput over 3GPP CQI+OLLA", also +4.7% and +5.5% | **No radio gain is claimed.** | The winning row was not the network that ships. It was a rounded copy of the formula that also did the scoring. It saw the exact SINR; the baseline saw a 4-bit CQI. |
| "97.97% to 101% FP32 parity" | Not claimed. | Mixed two different policies. The "FP32 teacher" was a formula, not a network. |
| "QAT INT8" policy, "+3.5% vs OLLA" at the 1% target | Plain OLLA wins. At an equal error rate near 5% it delivered 4.3% more. | The policy in that result was a hand-written rule with no network in it, and it missed the 1% target by a factor of five. |
| LDPC results over "CDL-C" with OFDM and LMMSE | The sweep is real but the channel is AWGN only. | The channel name was copied into the result file and never used. |
| "Real host-side wasi-nn", "TensorRT seam" | A private host function that runs on the CPU. | It does not follow the wasi-nn standard and uses no GPU. |
| "Medium" and "Large" models | Synthetic loads for timing. | They repeat the small network's weights. They were never trained. |
| "Zero-copy cuPHY ingestion", "aligned with cuMAC/E3" | Not connected to NVIDIA Aerial or to any base station. | The shared-memory ring has its own format, and nothing reads from it yet. |
| "Hardware proof" cards | Pictures of command output from a cloud session. | A picture is not a log. Nsight Systems was listed but never used to record anything. |
| "NVIDIA 6G Developer Program" as banner and affiliation | The author is a member of that programme. NVIDIA has not reviewed or endorsed this work. | It read as endorsement. |

The IEEE-style draft in `paper/` rests on these claims and is withdrawn as a whole.

## Holes that were closed

| Hole | Before | Now |
| :--- | :--- | :--- |
| A guest looping on the host function | Held the thread for 199 to 373 ms within its default fuel | Host functions charge fuel first and refuse to start once time is up; a wall clock is on by default |
| Harmful answers (MCS 255, +127 dB, another user's id, NaN) | Accepted | Checked in the host; the fallback is chosen outside the guest |
| A healthy tenant that faulted | Received the hostile tenant's module | Each tenant has its own spares, built from its own module |
| A tenant that faults again and again | Reinstated every time | Evicted after a set number of strikes |
| No spare left | Built a new instance on the real-time thread | The tenant waits; its slots use the fallback |
| MCS index 28 | Could be chosen, with an invented rate | Refused: the 3GPP 256QAM table defines 0 to 27 for new transmissions |

## Not claimed as new

WebAssembly in the radio network, Wasmtime-hosted dApps, fuel limits, and range checks on outputs
have all been published by others: WA-RAN (HotNets 2024), arXiv 2603.17880, Janus (MobiCom 2023),
and the OCUDU dApp platform (arXiv 2609.07805 and 2609.07843).
