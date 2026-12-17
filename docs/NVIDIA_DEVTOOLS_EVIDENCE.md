# NVIDIA 6G Developer Program & DevTools Research Evidence

This document records the verifiable NVIDIA 6G developer toolchain, **NVIDIA A100-SXM4-80GB** GPU acceleration environment, and live timestamped proof artifacts backing **Ferricage v2.0** (and its sister **TESSERON** ecosystem).

---

## 1. Live Verified NVIDIA A100-SXM4-80GB Hardware & DevTools Proof

Captured live on **2026-12-17 18:41:20 UTC** via [`sionna_env/colab_sionna_v2_ldpc_qat.ipynb`](../sionna_env/colab_sionna_v2_ldpc_qat.ipynb):

- **GPU:** `NVIDIA A100-SXM4-80GB` (`81,920 MiB` VRAM, `400 W` TDP, Driver `580.82.07`)
- **CUDA Runtime & Compiler:** `CUDA 13.0` (`nvcc Build cuda_13.0.r13.0/compiler.36424714_0`)
- **NVIDIA Sionna:** `2.2.1` (PyTorch `2.14.1+cu130` CUDA backend)
- **NVIDIA Nsight Systems:** `2025.3.1.0`
- **TensorFlow:** `2.21.0` (`['/physical_device:GPU:0']`)

### Proof Card 1 — Live `nvidia-smi` Hardware Telemetry
![NVIDIA A100-SXM4-80GB nvidia-smi Proof](../assets/devtools_proof/01_nvidia_smi_hardware_proof.png)

### Proof Card 2 — NVIDIA Sionna 2.2.1, CUDA 13.0 & Nsight Systems Fingerprint
![NVIDIA Sionna & CUDA DevTools Verification](../assets/devtools_proof/02_nvidia_sionna_ldpc_env_proof.png)

### Proof Card 3 — Real 5G NR LDPC5G Codeword Decoding (`573,440` Codewords on `A100-SXM4-80GB`, `97.06 s`)
![NVIDIA Sionna 5G NR LDPC5G BLER Waterfall & eMBB/URLLC Evaluation](../assets/devtools_proof/03_sionna_ldpc_bler_results_card.png)

| Traffic Profile & Target BLER | Policy | Decoded LDPC5G BLER | Effective Goodput (`bps/Hz`) | Slots |
| :--- | :--- | :---: | :---: | :---: |
| **eMBB (`10%` target BLER)** | Static 3GPP CQI | `19.88%` *(violates SLA)* | `2.590` | `20,000` |
| **eMBB (`10%` target BLER)** | Outer-Loop OLLA | **`9.95%`** | **`2.652`** | `20,000` |
| **eMBB (`10%` target BLER)** | Ferricage QAT INT8 | `16.72%` | `2.536` | `20,000` |
| **URLLC (`1%` target BLER)** | Static 3GPP CQI | `13.36%` *(`13.4×` SLA violation)* | `2.697` | `20,000` |
| **URLLC (`1%` target BLER)** | Outer-Loop OLLA | **`1.02%`** | `2.476` | `20,000` |
| **URLLC (`1%` target BLER)** | Ferricage QAT INT8 | `5.34%` *(`2.5×` lower BLER vs Static)* | **`2.563`** *(+3.5% vs OLLA)* | `20,000` |

Raw 16-MCS × 35-SNR empirical LDPC5G codeword dataset: [`benchmarks/sionna_ldpc_v2_results.json`](../benchmarks/sionna_ldpc_v2_results.json).

---

## 2. NVIDIA 6G Toolchain & Architectural Alignment

| NVIDIA Tool / SDK | Role in Ferricage v2.0 | Verification Artifact |
|---|---|---|
| **NVIDIA A100-SXM4-80GB + CUDA 13.0** | GPU-accelerated 3GPP 5G NR LDPC5G codeword decoding & QAT INT8 training | [`01_nvidia_smi_hardware_proof.png`](../assets/devtools_proof/01_nvidia_smi_hardware_proof.png) |
| **NVIDIA Sionna 2.2.1 + Nsight Systems 2025.3.1** | 3GPP TR 38.901 CDL-A/CDL-C/TDL-A channel traces + end-to-end 5G NR `LDPC5GEncoder`/`LDPC5GDecoder` BLER sweeps | [`02_nvidia_sionna_ldpc_env_proof.png`](../assets/devtools_proof/02_nvidia_sionna_ldpc_env_proof.png), [`sionna_ldpc_link_sim.py`](../sionna_env/sionna_ldpc_link_sim.py) |
| **NVIDIA Aerial CUDA-Accelerated RAN** | Production L1 PHY / cuPHY + cuMAC alignment (`ferricage-shm` POSIX `/dev/shm` ring + `wasi-nn` TensorRT offload seam) | [`crates/ferricage-shm/`](../crates/ferricage-shm/), [`wasi_nn_hook.rs`](../crates/marrow-wasm/src/wasi_nn_hook.rs) |
| **NVIDIA 6G Developer Program** | Program enrollment & reference architecture alignment | `assets/devtools_proof/nvidia_6g_portal_redacted.png` *(owner-added redacted screenshot)* |
| **NVIDIA NGC Catalog** | Aerial / Sionna / TensorRT container access | `assets/devtools_proof/nvidia_ngc_account_redacted.png` *(owner-added redacted screenshot)* |

---

## 3. Manual Account Screenshots (Privacy-Safe Redaction Checklist)

Because automated cloud agents never sign into personal developer accounts, add the following **2 redacted screenshots** directly from your browser into `assets/devtools_proof/` before sharing with advisors or reviewers:

1. **`assets/devtools_proof/nvidia_6g_portal_redacted.png`** — NVIDIA Developer / 6G Developer Program dashboard (blur personal email/IDs; keep program enrollment status visible).
2. **`assets/devtools_proof/nvidia_ngc_account_redacted.png`** — NVIDIA NGC (`catalog.ngc.nvidia.com`) showing Aerial / Sionna / TensorRT catalog access (blur org IDs & API keys).

> **Security Reminder:** Never commit unredacted NGC API keys (`nvapi-...`), bearer tokens, or private email addresses to Git.
