# ngspice-cuda Development Roadmap

`ngspice-cuda` is a drop-in CUDA/cuDSS accelerator for mainline `ngspice-47` focused specifically on **large post-layout R+C+CC PEX simulations** (tens of thousands to over one million nodes of parasitic resistors, capacitors, and coupling capacitances), where sparse LU factorization dominates runtime by 85%–99%.

> **Honest Scope**: Small pre-layout schematics (hundreds to a few thousand nodes) are already L2/L3-cache resident in CPU KLU and will **not** get faster on GPU. `ngspice-cuda` automatically keeps small circuits on CPU KLU (`NGSPICE_CUDSS_MIN_N`, default `5000`) and offloads large PEX matrices to GPU.

---

## Phase 0 — Zero-Copy Drop-In `cuDSS` Backend (v0.1, Completed)
- Pure-C integration into `ngspice-47` KLU wrapper (`klusmp.c`), zero changes to compact device models (`BSIM4`, `OSDI`, `XSPICE`).
- Zero-copy CSC-to-CSR($A^T$) mapping paired with `CUDSS_SOLVE_MODE_TRANSPOSE` and Nested Dissection reordering (`CUDSS_REORDERING_ALG_DEFAULT`).
- Nonsymmetric MC64 matching (`CUDSS_CONFIG_FORCE_NONSYMMETRIC_MATCHING=1`) and static pivot epsilon (`1e-15`) for ideal voltage sources and floating CDAC/PEX nodes.
- Verified on SKY130 full-block SAR ADC RC-PEX (`N=38k`: **16× E2E**, `max|dV|=0.40 µV`), C-only PEX (`N=11k`: **1.65× E2E**, `0 LSB` exact), DSM ENOB (`|ΔENOB| <= 0.15 bit`, 834k iters, `0` singular refacs), and 53.8k-eq 15-level DSM RC-PEX (`135k R + 149k C`, `lu_nnz=3.17M`).

## Phase 1 — Tier-1 GPU Linear Passives & Fused Async Solve (v0.2, Completed)
- **GPU Pre-Stamped Linear Passives**: Upload constant linear resistor + shunt (`d_Ax_G`) and linear capacitor (`d_Ax_C`) templates once; each NR iteration transfers only the compact nonlinear device delta (~1.4%–34% of `nnz`) and assembles `d_Ax = d_Ax_G + ag0 * d_Ax_C + delta_NL` on GPU.
- **Fused Async Single-Stream `Factor + Solve`**: Remove mid-iteration `cudaStreamSynchronize` and blocking `cudssDataGet` calls between `SMPluFac` and `SMPsolve` (one sync per NR iteration).
- **Upstream `ngspice` Overhead Fixes**: Guard dead `OldCKTstate0` transient `mmap/memcpy` in `niiter.c`; OpenMP-parallelize `BSIM4`/`BSIM4v5` `convTest`, `NIconvTest`, and `CKTtrunc`.
- **Million-Node Sub-100 nm PEX Validation**: Verified **69.3×** on PDK-free `large`, **62.3×** on 53.8k-eq SKY130 DSM PEX, **105.1×** on dense coupling array PEX (`lu_nnz=3.71M`), and unreduced **1.31M-equation / 331.5M-LU-nnz** full-array PEX in `4.6 GB` VRAM.

## Phase 2A — Tier L0 GPU Caps/Gather + Tier L1-B2 AVX-512 `BSIM4v5` + Tier L2-A Chord-Newton (v0.3, Completed)
- **Tier L0-A/B/C/D**: GPU-resident linear capacitor RHS & `CAPtrunc` (zero CPU cap loop), lock-free parallel CSR MOS gather (`h_Ax_NL`), GPU linear-RC pre-assembly overlapped with CPU MOS evaluation, native `C(V)` polynomial capacitor lowering, and OpenMP `ASRC`.
- **Tier L1-B2 (`b4v5_simd8.cpp`)**: 8-wide AVX-512 FP64 SoA `BSIM4v5` engine with inline FP64 `exp`/`log` (zero `libmvec` dependency, `3.2×–4.1×` faster MOS load, `0` mismatches vs. scalar).
- **Tier L2-A**: Optional `CUDSS_PIVOT_NONE` refactor mode (`NGSPICE_CUDSS_PIVOT_TYPE=1`) with automatic singular recovery and GPU exact-residual Adaptive Chord-Newton (`NGSPICE_CUDSS_CHORD=1`).

## Phase 2B — LTE Sawtooth Fix, Gear-2 Predictor, KCL-Residual Chord, Hardening & Single-GPU Speed Milestone (v0.4, Current Release)
- **Algorithmic Transient Acceleration (Explicit Opt-In, Keeping Default `NGSPICE_CUDSS=1` 100% Drop-In Exact)**:
  - **Fixed-Point LTE Controller (`NGSPICE_CUDSS_SMART_LTE=1`)**: Solves the self-consistent `(order+1)`-th root of SPICE3's charge-LTE equation with `0.90` safety factor and 1-step post-reject holdoff, eliminating the ~28% timestep rejection sawtooth (`-55%` rejections, `-14%` to `-23%` iterations).
  - **Variable-Step Lagrange Gear-2 Voltage Predictor (`NGSPICE_CUDSS_GEAR_PRED=1`)**: Quadratic extrapolation from the last 3 converged solutions directly into `CKTrhsOld`, cutting NR iterations and enabling algebraically exact `MODEINITPRED` Chord-Newton.
  - **SPICE-Relative GPU KCL-Residual-Gated Chord-Newton (`NGSPICE_CUDSS_CHORD=1|2`)**: Evaluates exact linearized KCL residual `r = (A_fac - A_cur)(V_{k+1} - V_k)` fused on GPU, normalized per row by `10*abstol + 0.5*reltol*I_scale`, blocking premature convergence when Jacobian staleness matters (~40% refactors skipped, `singular = 0`).
  - **Automatic Exact `C == 0` Stripping + Path-Bounded Passive RCR Reducer (`bench/rcr_reduce.py`)**: Automatically drops exact zero-capacitance stubs at setup (`0 ULP` exact) and provides a hardened SPICE-continuation-safe passive reducer with cumulative path-resistance budget (`--r-path-max`) and `10⁻¹⁴` total capacitance conservation.
- **Correctness, Safety & Portability Hardening**:
  - Global monotonic cache generation (`ngspice_ckt_cache_gen`) keyed across all SoA caches (`b4v5_simd8`, `capload`, `captrunc`, `asrcload`) — verified bit-exact (`0.000e+00 V` diff) across multi-run temperature sweeps (`27°C -> 85°C`) and `alter`.
  - Verified stock non-CUDA build (`./configure --enable-klu --enable-openmp` without `-DNGSPICE_CUDSS`), `cudss_has_cuda_gpu()` protection on `RESMIN` for CPU-only / headless nodes, pure `AVX512F + FMA` SIMD8 with NaN-propagating clamps, `HOST_ARCH_FLAGS` & headless multi-arch `CUDA_ARCH` support in `scripts/build_ngspice_cuda.sh`, and GPU-cap state sync on mid-transient unseed.

## Phase 3 — Native `.noise`/`.ac` Integration, Multi-GPU Uniform Batch & GPU-Resident Models (v0.5–v1.0)
- **Native Complex Uniform-Batch `.noise` / `.ac` Backend**: Integrate the standalone `examples/noise_ubatch/` GPU `CUDA_C_64F` Uniform-Batch forward + adjoint (`TRANSPOSE`) solver directly into `ngspice` (standalone PoC verified **191× cold / 292× steady** at `F=200` on Full-RC PEX, Tellegen reciprocity `2×10⁻¹³`).
- **Multi-GPU Uniform-Batch Daemon**: Aggregate `B = 16..200` identical-topology circuits (PVT corners, Monte Carlo, `trannoise` seeds, reset-type SAR chunks) into `cuDSS` Uniform Batch.
- **GPU-Resident Analytical FP64 Compact Models (`OpenVAF/OSDI -> NVPTX`) + Stateless `cuRAND Philox` Transient Noise**: Keep full analytical FP64 accuracy while eliminating CPU-GPU round-trips on active-heavy circuits.
