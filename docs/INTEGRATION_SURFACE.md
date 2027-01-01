# Connecting Ferricage to something real

Nothing is connected today. This page says what would be needed.

## NVIDIA Aerial's dApp interface (E3)

From the public documentation and the public agent source, read on 2027-01-01:

- Telemetry arrives as JSON over ZMQ, with bulk data in host shared memory. It is **uplink only**.
- **Control is not implemented.** The agent answers every control action with "control actions not
  implemented". A policy could only run in shadow mode: log its action and compare.
- The standalone agent replays recorded traces without a GPU or radio, so an adapter can be tested
  on a laptop.

| `SlotTelemetry` field | E3 stream |
| :--- | :--- |
| `slot_id`, `cell_id`, `timestamp_ns` | sfn 5 and slot 6, cell_id 7, timestamp 4 |
| `ue_id` | rnti 33, through a map to tenants |
| `harq_ack` | tb_crc_fail 16, inverted (uplink CRC) |
| `sinr_db` | sinr 39, may be null |
| `ri` | n_layers 12 |
| `prev_mcs` | mcs_index 23, only with mcs_table_index 24, which the record does not carry |
| `prb_utilization` | from rb_size 26 and n_prb_ul_bwp 80 |
| `cqi`, `doppler_hz`, `buffer_occupancy_kb`, `prev_beam_idx` | not available |

JSON parsing will cost more than the sandbox. Report the whole path, not the call alone.

## Hosting an estimator-selection rule

A small rule that picks a channel estimator fits the sandbox well: a few numbers in, one choice
out. It needs its own record types, an output check that allows only the known estimators, and a
fallback to the classical one. The pool, limits, strikes and tests can be reused as they are.
