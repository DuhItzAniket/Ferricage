# Result files

| Path | Status |
| :--- | :--- |
| `sandbox/` | Current. Written by `ferricage-bench --out`; `machine.txt` names the machine. |
| `sionna_ldpc_awgn_results.json` | LDPC curves, valid for **AWGN**. The `channel_model`, `carrier_freq_hz` and `speed_mps` fields were never used. `ferricage_qat_int8` is a hand-written rule, not a network. |
| `earlier/` | Behind earlier published figures. Kept so that [`CORRECTIONS.md`](../CORRECTIONS.md) can be checked. Do not cite. |

In `earlier/`:

- `systems_results.csv`, `systems_ci95.csv`: latencies were measured with Wasmtime 51.0.1. The
  `dropped_slots` column was a constant, and the memory column was typed in for the Python, TCP,
  component and native rows.
- `docker_cpp_xapp_results.json`: one run of a container over TCP. Not a fair comparison.
- `ferricage_eval_results.csv`, `fault_isolation_timeline.csv`, `ferricage_evaluation_report.html`:
  measured with Wasmtime 27.
- `kpi_sionna_*.csv`, `wireless_kpis.csv`: withdrawn.
- `hostile_guest_before_fix.log`: the attack tests against the code before the fix.
