# ngspice-cuda Development Roadmap

`ngspice-cuda` is a drop-in CUDA/cuDSS accelerator for mainline `ngspice` focused specifically on **large post-layout R+C+CC PEX simulations** (tens of thousands to hundreds of thousands of parasitic resistors, capacitors, and coupling capacitances), where sparse LU factorization dominates runtime by 85–99%.

> **Honest Scope**: Small pre-layout schematics (hundreds to a few thousand nodes) are already L2/L3-cache resident in CPU KLU and will **not** get faster on GPU. `ngspice-cuda` automatically keeps small circuits on CPU KLU (`NGSPICE_CUDSS_MIN_N`, default `5000`) and offloads large PEX matrices to GPU.

---

## Phase 0 — Zero-Copy Drop-In `cuDSS` Backend (v0.1, Completed)
- Pure-C integration into `ngspice-47` KLU wrapper (`klusmp.c`), zero changes to compact device models (`BSIM4`, `OSDI`, `XSPICE`).
- Zero-copy CSC-to-CSR($A^T$) mapping paired with `CUDSS_SOLVE_MODE_TRANSPOSE` and Nested Dissection reordering (`CUDSS_REORDERING_ALG_DEFAULT`).
- Nonsymmetric MC64 matching (`CUDSS_CONFIG_FORCE_NONSYMMETRIC_MATCHING=1`) and static pivot epsilon (`1e-15`) for ideal voltage sources and floating CDAC/PEX nodes.
- Verified on SKY130 full-block SAR ADC RC-PEX (`N=38k`: **16x E2E**, `max|dV|=0.40 uV`), C-only PEX (`N=11k`: **1.65x E2E**, `0 LSB` exact), DSM ENOB (`|dENOB| <= 0.15 bit`, 834k iters, `0` singular refacs), and 53.8k-eq 15-level DSM RC-PEX (`135k R + 149k C`, `lu_nnz=3.17M`).

## Phase 1 — Tier-1 Zero-Accuracy-Loss Host & Transfer Elimination (v0.2, Current OSS Release)
Verified: **~30x E2E on SAR Full-RC PEX (`N=38k`, `0 LSB`); 31.7x–33x E2E (47.8x Factor+Solve) on 53.8k-eq DSM RC-PEX vs 512-core EPYC CPU KLU** (0.00 dB ENOB loss).
- **GPU Pre-Stamped Linear Passives**: Upload constant linear resistor + shunt (`d_Ax_G`) and linear capacitor (`d_Ax_C`) templates once; each NR iteration transfers only the compact nonlinear device delta (~15% of `nnz`) and assembles `d_Ax = d_Ax_G + ag0 * d_Ax_C + delta_NL` on GPU.
- **Fused Async Single-Stream `Factor + Solve`**: Remove mid-iteration `cudaStreamSynchronize` and blocking `cudssDataGet` calls between `SMPluFac` and `SMPsolve` (one sync per NR iteration).
- **Upstream `ngspice` Overhead Fixes**: Guard dead `OldCKTstate0` transient `mmap/memcpy` in `niiter.c`; OpenMP-parallelize `BSIM4v5convTest`, `NIconvTest`, and `CKTtrunc`.
- **Reproducible OSS Packaging**: Clean unified patch against stock `ngspice-47`, one-command build script, and PDK-free synthetic RC-PEX benchmark suite (`bench/gen_pex_bench.py`).

## Phase 2 — Broadband `.noise`/`.ac` Complex GPU Batch & Algorithmic Acceleration (v0.3)
Target: **55x–65x transient; 190x–290x broadband `.noise`/`.ac`**.
- **Native Complex Uniform-Batch `.noise` / `.ac` Backend**: Replace `ngspice`'s KLU-incompatible SPARSE 1.3 `.noise` loop with GPU `CUDA_C_64F` Uniform-Batch forward + adjoint (`TRANSPOSE`) solves across all frequency points simultaneously (standalone PoC verified **191x cold / 292x steady** at `F=200` on Full-RC PEX, Tellegen reciprocity `2e-13`).
- **Exact $\Delta x$-Residual Chord Modified-Newton + `--enable-predictor`**: Skip ~50% of refactorizations during NR polish iterations using a 4 us GPU SpMV to compute the true nonlinear KCL residual $r = b - Ax$ and enforce $\|r\|_\infty$ convergence gates without biasing ADC ENOB.

## Phase 3 — Multi-GPU Uniform Batch & GPU-Resident Analytical Models (v0.4–v1.0)
Target: **~97x single-run Full-RC PEX; 38x+ faster than 512-core CPU clusters on batched FFT/PVT/`trannoise`**.
- **Multi-GPU Uniform-Batch Daemon**: Aggregate `B = 16..200` identical-topology circuits (SAR FFT chunks, PVT corners, `trannoise` Monte Carlo seeds) into `cuDSS` Uniform Batch (`0.48 ms/ckt` verified on 1 GPU, `0.24 ms/ckt` on 2 GPUs).
- **GPU-Resident Analytical FP64 Compact Models (OpenVAF/OSDI -> NVPTX) + Stateless `cuRAND Philox` Transient Noise**: Keep full analytical FP64 accuracy (avoiding LUT spline harmonic distortion) while eliminating CPU-GPU round-trips completely.
