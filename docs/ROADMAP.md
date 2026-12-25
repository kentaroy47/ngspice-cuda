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

## Phase 2B — LTE Sawtooth Fix, Gear-2 Predictor, KCL-Residual Chord, Hardening & Single-GPU Speed Milestone (v0.4–v0.4.1, Completed)
- **Algorithmic Transient Acceleration (Explicit Opt-In, Keeping Default `NGSPICE_CUDSS=1` 100% Drop-In Exact)**:
  - **Fixed-Point LTE Controller (`NGSPICE_CUDSS_SMART_LTE=1`)**: Solves the self-consistent `(order+1)`-th root of SPICE3's charge-LTE equation with `0.90` safety factor and 1-step post-reject holdoff, eliminating the ~28% timestep rejection sawtooth (`-55%` rejections, `-14%` to `-23%` iterations).
  - **Variable-Step Lagrange Gear-2 Voltage Predictor (`NGSPICE_CUDSS_GEAR_PRED=1`)**: Quadratic extrapolation from the last 3 converged solutions directly into `CKTrhsOld`, cutting NR iterations and enabling algebraically exact `MODEINITPRED` Chord-Newton.
  - **SPICE-Relative GPU KCL-Residual-Gated Chord-Newton (`NGSPICE_CUDSS_CHORD=1|2`)**: Evaluates exact linearized KCL residual `r = (A_fac - A_cur)(V_{k+1} - V_k)` fused on GPU, normalized per row by `10*abstol + 0.5*reltol*I_scale`, blocking premature convergence when Jacobian staleness matters (~40% refactors skipped, `singular = 0`).
  - **Automatic Exact `C == 0` Stripping + Path-Bounded Passive RCR Reducer (`bench/rcr_reduce.py`)**: Automatically drops exact zero-capacitance stubs at setup (`0 ULP` exact) and provides a hardened SPICE-continuation-safe passive reducer with cumulative path-resistance budget (`--r-path-max`) and `10⁻¹⁴` total capacitance conservation.
- **Correctness, Safety & Portability Hardening (`v0.4.1`)**:
  - Global monotonic cache generation (`ngspice_ckt_cache_gen`) keyed across all SoA caches (`b4v5_simd8`, `capload`, `captrunc`, `asrcload`) plus `if_setparam()` invalidation and GPU capacitor sync on `stop -> alter -> resume` (`0.000e+00 V` parity vs. CPU KLU).
  - Verified stock non-CUDA build (`./configure --enable-klu --enable-openmp` without `-DNGSPICE_CUDSS`), runtime-CPUID-guarded `AVX512F+FMA` dispatch safe on `-march=x86-64-v3`, permanent `CUDSS_PIVOT_AUTO` latch on `PIVOT_NONE` singular recovery, translation-invariant Chord KCL branch scaling, zero-config PyPI wheel (`cu12`/`cu13`) linking, and reproducible **ASAP7 7nm FinFET (`BSIM-CMG 107.0` OSDI)** benchmark suite (`bench/asap7_osdi/`, **60.9×** E2E / **69.1×** F+S on `medium`, `RMS = 1.30 µV`).

## Phase 2C — Step-Weighted Chord-Newton, Zero-Copy Double-Buffered GPU Solve, Single-Region Fused Load & Carbon Hardening (v0.5–v0.5.1, Current Release)
- **Step-Weighted + Drift-Weighted Chord-Newton (`L2-B`)**: Supplements relative conductance drift (`JTOL`) with per-iteration Newton step current (`|ΔG|·|V_cur - V_prev_iter| <= VTOL=1e-7 A` on `iterno >= 2`, `|ΔG|·|V_cur - V_fac| <= VTOL1=1e-8 A` on `iterno == 1`) across both BSIM4v5 and non-BSIM4/OSDI paths, with `AG0TOL=0.50`, exact GPU KCL residual check (`STALL_RES=100` on `iterno >= 2`), immediate polish-refactor on converged `res_gate_hit`, and DASSL/IDA timestep deadband (`NGSPICE_CUDSS_LTE_BAND=1.50` inside `SMART_LTE=1`, cutting rejected steps by 38%–40%). Lifts Chord refactor skips from `15.5% -> 50.3%` on Design 2, `40.4% -> 50.7%` on Design 1, and `61.4%` on PDK-free `large` with `0` `E_ITERLIM` and `singular = 0`.
- **Zero-Copy Double-Buffered GPU Solve + Fused Kernels (`L2-C`)**: O(1) pinned pointer swap `h_Ax_NL <-> h_Ax_NL_fac`, O(1) GPU double-buffer swap `d_x <-> d_x_prev` via `cudssMatrixSetValues`, fused RHS + Chord correction kernel (`k_chord_rhs_correct`), fused NL scatter + `d_Ax_NL_fac` snapshot (`k_scatter_nl_delta_save`), skipped redundant `k_assemble_linear_rc` on consecutive Chord skips at constant `ag0`, and fused **GPU `NIconvTest` + `isfinite`** (`NGSPICE_CUDSS_GPU_NICONV=1`).
- **Single-Parallel-Region Fused `CKTload` + `mos_gather` + Auto `ND_LEVELS` + `v0.5.1` Hardening**: Executes `BSIM4v5_simd8` and lock-free CSR MOS gather + Chord check + active-column `h_v_next_iter` tracking inside one `#pragma omp parallel` region, auto-selects `CUDSS_CONFIG_ND_NLEVELS` for `15k <= N <= 100k` PEX matrices (`auto`/`nd` supported, `0` restores cuDSS auto), and hardens Chord singular recovery (zero-overhead host-RHS restoration), collapsed-node `SP_CURRENT` mask sizing, `MODEINITPRED` device allowlist guard, atomic `CKTnoncon` on BSIM4 fallback, `need_reanalyze` state-machine recovery, and exact host `CKTtroubleNode` reporting on failure.
- **1-GPU Continuous Milestones (Zero Chunking, 1× RTX 6000 Ada, 0 Commercial Licenses)**:
  - **PDK-Free `large` (`N=35.6k`, Blackwell opt-in)**: **`4.29 s`** Tran (**`176.6×`** vs. CPU KLU `757.9 s`, `2.20×` faster than v0.4; Chord vs. exact Newton `RMS = 6.7 µV`).
  - **SKY130 11-bit SAR Design 1 (`N=38.3k`, 256-pt FFT)**: **`43.3 min`** Unmodified (**beats 16T Commercial High-Perf `44.9 min` even 100% unmodified on 1 GPU at matched `reltol=3e-4`!**) / **`32.1 min`** `rcr_p05` (**`1.40×`** vs. 16T High-Perf, **`~90–168×`** est. CPU KLU, `256/256 <= 1 LSB`, `RMS 0.38 LSB`).
  - **SKY130 11-bit SAR Design 2 (63.8 dB, `N=33.5k`, 256-pt FFT)**: **`40.2 min`** Unmodified (**`2.61×`** vs. 16T `runlvl=5, delmax=50p` signoff deck `104.9 min`, `248/256` exact, `256/256 <= 1 LSB`, `63.54 dB`) / **`30.8 min`** `rcr_p05` (**`3.41×`** vs. 16T signoff deck, `256/256 <= 1 LSB`, `63.66 dB`).

## Phase 3 — Native `.noise`/`.ac` Integration, Multi-GPU Uniform Batch & GPU-Resident Models (v0.6–v1.0)
- **Native Complex Uniform-Batch `.noise` / `.ac` Backend**: Integrate the standalone `examples/noise_ubatch/` GPU `CUDA_C_64F` Uniform-Batch forward + adjoint (`TRANSPOSE`) solver directly into `ngspice` (standalone PoC verified **191× cold / 292× steady** at `F=200` on Full-RC PEX, Tellegen reciprocity `2×10⁻¹³`).
- **Multi-GPU Uniform-Batch Daemon**: Aggregate `B = 16..200` identical-topology circuits (PVT corners, Monte Carlo, `trannoise` seeds, reset-type SAR chunks) into `cuDSS` Uniform Batch.
- **GPU-Resident Analytical FP64 Compact Models (`OpenVAF/OSDI -> NVPTX`) + Stateless `cuRAND Philox` Transient Noise**: Keep full analytical FP64 accuracy while eliminating CPU-GPU round-trips on active-heavy circuits.
