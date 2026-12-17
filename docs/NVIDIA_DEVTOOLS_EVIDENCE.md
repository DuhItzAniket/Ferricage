# NVIDIA 6G Developer Program & DevTools Research Evidence

This document records the verifiable NVIDIA 6G developer toolchain, GPU acceleration environment, and reproducible proof artifacts backing **Ferricage v2.0** (and its sister **TESSERON** ecosystem).

---

## 1. NVIDIA 6G Toolchain & Architectural Alignment

| NVIDIA Tool / SDK | Role in Ferricage v2.0 | Verification Artifact |
|---|---|---|
| **NVIDIA 6G Developer Program** | Program enrollment, Aerial / Sionna reference alignment | `assets/devtools_proof/nvidia_6g_portal_redacted.png` *(user-added redacted portal screenshot)* |
| **NVIDIA NGC Catalog** | Reference containers & Aerial CUDA-Accelerated RAN SDK | `assets/devtools_proof/nvidia_ngc_account_redacted.png` *(user-added redacted NGC screenshot)* |
| **NVIDIA Sionna (GPU)** | 3GPP TR 38.901 CDL-C / TDL-A fading traces + end-to-end 5G NR `LDPC5GEncoder`/`LDPC5GDecoder` OFDM link-level simulation | `sionna_env/sionna_ldpc_link_sim.py`, `sionna_env/colab_sionna_v2_ldpc_qat.ipynb` |
| **NVIDIA CUDA + L4 / A100 GPU (Colab+)** | GPU-accelerated Sionna LDPC codeword sweeps & PyTorch QAT INT8 training | Automated PNG proof cards generated in `MyDrive/Ferricage/devtools_proof/` |
| **NVIDIA Nsight Systems (`nsys`) / PyTorch Profiler** | GPU kernel occupancy & CUDA runtime verification during Sionna/QAT execution | `devtools_proof/02_nvidia_cuda_sionna_env.png` & `03_gpu_profiler_card.png` |
| **NVIDIA Aerial CUDA-Accelerated RAN** | Production L1 PHY / cuPHY + DPDK / DOCA alignment (`ferricage-shm` POSIX ring + `wasi-nn` TensorRT offload seam) | `crates/ferricage-shm/`, `crates/marrow-wasm/src/wasi_nn_hook.rs` |

---

## 2. Automated GPU & DevTools Proof Generation (Colab+ Notebook)

Running `sionna_env/colab_sionna_v2_ldpc_qat.ipynb` on Google Colab+ (NVIDIA L4 or A100 GPU) automatically captures and renders **3 timestamped, tamper-evident PNG evidence cards** directly to Google Drive (`MyDrive/Ferricage/devtools_proof/`):

1. **`01_nvidia_smi_hardware_proof.png`** — Live `nvidia-smi` GPU model, driver version, CUDA version, VRAM allocation, and UTC timestamp.
2. **`02_nvidia_sionna_ldpc_env_proof.png`** — Verified Python environment (`sionna.__version__`, `tensorflow.__version__`, `torch.__version__`, `nvcc --version`, `nsys --version` if installed) + live Sionna GPU tensor allocation check.
3. **`03_sionna_ldpc_bler_results_card.png`** — Live measured 3GPP 5G NR LDPC5G BLER curves (`eMBB 10% BLER` & `URLLC 1% BLER`) comparing Static CQI, Outer-Loop OLLA, and Ferricage QAT INT8.

---

## 3. Manual Account Screenshots (Privacy-Safe Redaction Checklist)

Because automated cloud agents intentionally never sign into personal developer accounts, add the following **2 redacted screenshots** directly from your browser into `assets/devtools_proof/` before sharing with reviewers or advisors:

1. **`assets/devtools_proof/nvidia_6g_portal_redacted.png`**
   - Open your **NVIDIA Developer / 6G Developer Program** dashboard.
   - Redact/blur your personal email address, phone number, and any API/NGC keys.
   - Keep your enrolled program status ("NVIDIA 6G Developer Program") and visible date/timestamp intact.
2. **`assets/devtools_proof/nvidia_ngc_account_redacted.png`**
   - Open **NVIDIA NGC (`catalog.ngc.nvidia.com`)** showing access to Aerial / Sionna / TensorRT resources.
   - Redact/blur any personal org IDs or API tokens before committing.

> **Security Reminder:** Never commit unredacted NGC API keys (`nvapi-...`), bearer tokens, or private email addresses to Git. All files under `assets/devtools_proof/` should be visually verified before pushing.
