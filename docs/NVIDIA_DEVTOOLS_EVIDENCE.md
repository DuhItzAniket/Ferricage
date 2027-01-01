# What was run on NVIDIA software

- **LDPC error-rate sweep**, 2026-12-17, Sionna 2.2.1 with PyTorch 2.14.1 on a cloud A100: 16 MCS
  values, 35 SNR points, 1,024 blocks each, 97 s. AWGN only. Output:
  [`benchmarks/sionna_ldpc_awgn_results.json`](../benchmarks/sionna_ldpc_awgn_results.json). Script:
  `sionna_env/sionna_ldpc_link_sim.py`.
- **Channel traces**, 2026-12-11, Sionna on a cloud L4. The files are not in this repository.

The images in `assets/devtools_proof/` are pictures of command output and a plot from the first
run. They are not logs and prove nothing by themselves. Nsight Systems was installed but not used.
NVIDIA Aerial, cuPHY and cuMAC were not used. NVIDIA has not reviewed this work.
