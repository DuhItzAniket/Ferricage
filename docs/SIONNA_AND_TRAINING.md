> **No radio gain is claimed.** The evaluations below favoured the policy over the baseline; see
> [`CORRECTIONS.md`](../CORRECTIONS.md). Known problems in these scripts: slots are independent
> draws, so Doppler has no effect on the SINR; the SINR is an average over paths and antennas, not
> a post-equalisation value; and the block-error formula disagrees with the LDPC sweep.

# Training and link-simulation scripts

## 1. Scripts in `sionna_env/`

| File | Purpose |
| :--- | :--- |
| `sionna_env/generate_traces.py` | Generates 3GPP TR 38.901 `CDL-A/B/C` and `TDL-A/C` fading channel traces using **NVIDIA Sionna 1.x** (`sionna.phy.channel.tr38901`, with Sionna 0.19 and pure-Python 3GPP fallback). Exports packed binary `.bin` files (`TraceHeader` 32 B + `SlotTelemetry` 64 B/record). |
| `sionna_env/train_qat_mlp.py` | Trains the `8 -> 16 -> 16 -> 29` ReLU MLP using momentum SGD (`mu = 0.85`) with **asymmetric BLER-safe soft targets** (`75%` optimal MCS, `25%` `MCS - 1` to avoid the 3GPP NR LDPC BLER cliff), quantizes to bit-exact Q7 INT8 (`>> 8`, `>> 9` shifts), evaluates held-out goodput/BLER, and emits `crates/ferricage-dapp-sdk/src/weights.rs`. |
| `sionna_env/train_policy.py` | Evaluates 3GPP CQI+OLLA (closed-loop `+0.05 / -0.45 dB` targeting 10% BLER), Sionna FP32 Teacher, and Ferricage Q7 INT8 policy across any `.bin` trace file. |
| `sionna_env/colab_sionna_traces.ipynb` | One-click Google Colab+ GPU notebook (L4 / A100) that installs `h5py<3.15.0` + `sionna`, generates all 3 regimes (1.6M UE-slots), trains the QAT INT8 MLP, and saves everything to Google Drive. |

---

## 2. Trace files

Three traces (400k, 800k and 400k records) exist outside this repository and are not published.

---

## 3. Regenerating


```bash
# Example: 100k slots, 8 UEs, FR2 28 GHz CDL-C, 500 us TTI
python3 sionna_env/generate_traces.py \
  --slots 100000 --ues 8 --tti-us 500 \
  --channel-model CDL-C --carrier-ghz 28.0 --ue-speed-mps 15.0 \
  --out-trace sionna_env/traces/custom_cdl_c.bin

# Retrain QAT INT8 MLP and auto-overwrite Rust guest weights
python3 sionna_env/train_qat_mlp.py \
  --trace sionna_env/traces/custom_cdl_c.bin \
  --train-samples 20000 --epochs 40 \
  --out-weights-rs crates/ferricage-dapp-sdk/src/weights.rs

# Recompile #![no_std] Wasm guest binary
./scripts/build_guests.sh
```
