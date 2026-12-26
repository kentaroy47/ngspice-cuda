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

## Phase 2C — Step-Weighted Chord-Newton, Zero-Copy Double-Buffered GPU Solve, Single-Region Fused Load & Carbon Hardening (v0.5–v0.5.1, Completed)
- **Step-Weighted + Drift-Weighted Chord-Newton (`L2-B`)**: Supplements relative conductance drift (`JTOL`) with per-iteration Newton step current (`|ΔG|·|V_cur - V_prev_iter| <= VTOL=1e-7 A` on `iterno >= 2`, `|ΔG|·|V_cur - V_fac| <= VTOL1=1e-8 A` on `iterno == 1`) across both BSIM4v5 and non-BSIM4/OSDI paths, with `AG0TOL=0.50`, exact GPU KCL residual check (`STALL_RES=100` on `iterno >= 2`), immediate polish-refactor on converged `res_gate_hit`, and DASSL/IDA timestep deadband (`NGSPICE_CUDSS_LTE_BAND=1.50` inside `SMART_LTE=1`, cutting rejected steps by 38%–40%).
- **Zero-Copy Double-Buffered GPU Solve + Fused Kernels (`L2-C`)**: O(1) pinned pointer swap `h_Ax_NL <-> h_Ax_NL_fac`, O(1) GPU double-buffer swap `d_x <-> d_x_prev` via `cudssMatrixSetValues`, fused RHS + Chord correction kernel (`k_chord_rhs_correct`), fused NL scatter + `d_Ax_NL_fac` snapshot (`k_scatter_nl_delta_save`), skipped redundant `k_assemble_linear_rc` on consecutive Chord skips at constant `ag0`, and fused **GPU `NIconvTest` + `isfinite`** (`NGSPICE_CUDSS_GPU_NICONV=1`).
- **Single-Parallel-Region Fused `CKTload` + `mos_gather` + Auto `ND_LEVELS` + `v0.5.1` Hardening**: Executes `BSIM4v5_simd8` and lock-free CSR MOS gather + Chord check + active-column `h_v_next_iter` tracking inside one `#pragma omp parallel` region, auto-selects `CUDSS_CONFIG_ND_NLEVELS` for `15k <= N <= 100k` PEX matrices (`auto`/`nd` supported, `0` restores cuDSS auto), and hardens Chord singular recovery, collapsed-node `SP_CURRENT` mask sizing, `MODEINITPRED` device allowlist guard, atomic `CKTnoncon`, `need_reanalyze` state-machine recovery, and exact host `CKTtroubleNode` reporting.
- **1-GPU Continuous Milestones (Zero Chunking, 1× RTX 6000 Ada, 0 Commercial Licenses)**:
  - **SKY130 11-bit SAR Design 1 (`N=38.3k`, 256-pt FFT)**: **`43.3 min`** Unmodified (**beats 16T Commercial High-Perf `44.9 min` even 100% unmodified on 1 GPU at matched `reltol=3e-4`!**) / **`32.1 min`** `rcr_p05` (**`1.40×`** vs. 16T High-Perf, **`~90–168×`** est. CPU KLU, `256/256 <= 1 LSB`, `RMS 0.38 LSB`).
  - **SKY130 11-bit SAR Design 2 (63.8 dB, `N=33.5k`, 256-pt FFT)**: **`40.2 min`** Unmodified (**`2.61×`** vs. 16T `runlvl=5, delmax=50p` signoff deck `104.9 min`, `248/256` exact, `256/256 <= 1 LSB`, `63.54 dB`) / **`30.8 min`** `rcr_p05` (**`3.41×`** vs. 16T signoff deck, `256/256 <= 1 LSB`, `63.66 dB`).

## Phase 3A — Native `.ac` & `.noise` Complex UBatch + Unified `conservative` / `moderate` / `liberal` Presets (v0.6, Completed)
- **Native Integrated GPU `.ac` & `.noise` (`CUDA_C_64F` Uniform-Batch)**:
  - Integrated directly into `acan.c`, `noisean.c`, `klusmp.c`, `cudss_klu_hook.h`, and `cudss_t1_kernels.cu` (2D grid `k_build_complex_affine_batch`).
  - **2-Endpoint + CSC Column-Norm Affine Probe**: Evaluates `Y(w_a), Y(w_b)` at actual sweep endpoints (zero `omega=0` division hazards) with column 1-norm tolerance (handling BSIM4 cancelled-C FP64 rounding), building all `F` complex matrices directly in VRAM (`affine=1`) with seamless general fallback for transmission lines / NQS models.
  - **VRAM-Safe Auto-Chunking + Multi-Chunk `REFACTORIZATION`**: Auto-sizes `chunk_B <= 256` to 55% free VRAM with OOM shrink-and-retry, `CUDSS_DATA_INFO` + finite checks, pinned staging D2H, and `CUDSS_PHASE_REFACTORIZATION` for `c >= 1`.
  - **Upstream KLU `.noise` & `rshunt` Fixes + OpenMP `RESnoise`**: Fixed `SMPcaSolve` (`klu_z_tsolve` unconjugated transpose + node-collapsing support), `CKTacLoad` complex `rshunt` pointer remapping, `KLUmatrixNrhs` pre-collapse allocation sizing, and `DEVbindCSCComplexToReal` restoration on all exits — enabling native KLU `.noise` even in non-CUDA builds.
  - **Verified Speedup & Accuracy (`F = 201`, `10 Hz – 1 GHz`)**: PDK-free `large` (`35.6k`, `lu_nnz=6.00M`) **`60×` `.ac` (`4.74 s`) / `59×` `.noise` (`4.86 s`, `max_rel = 9.3e-9`)**; ASAP7 7nm OSDI `medium` (`14.2k`) **`1.00 s` / `1.03 s` (`≤ 9.9e-9`)**; SKY130 SAR (`38.3k–42.2k`) **`0.53 s` `.ac` / `0.62 s` `.noise`** (vs. `2,150 s` SPARSE 1.3).
- **Unified Accuracy Presets (`NGSPICE_CUDSS_PRESET=conservative | moderate | liberal`)**:
  - Defaults to **`moderate`** on GPU (`N >= MIN_N`), keeping `NGSPICE_CUDSS=0`, `.option sparse`, `optran` (`CUDSS_in_dctran`), and small schematics (`N < MIN_N`) 100% stock `ngspice-47`.

## Phase 3B — Tier L2-K Matrix-Free Stale-LU Right-GMRES & 1-GPU Multi-Corner Runner (v0.7, Completed)
- **Tier L2-K Row-Weighted Matrix-Free Stale-LU Right-GMRES (`NGSPICE_CUDSS_GMRES=1`)**:
  - Exploits the `5×–21×` GPU `Refactor / Solve` latency ratio on high-fill PEX by applying stale `cuDSS` LU factors (`P = A_fac`) as a right preconditioner inside a SPICE-tolerance row-weighted (`W = diag(1/tol_i)`) matrix-free CGS2 Arnoldi GMRES(`m ≤ 6`) loop entirely on GPU, using the exact compact NL delta (`A_cur - A_fac`) with zero extra `cuDSS` matrix assembly.
  - **Online `R_est = T_refac / T_solve` Calibration & Self-Adaptive Gating**: Calibrates actual GPU `Refactor / Solve` ratio per circuit after cold warmup, applies `R_est ≥ 7.0` `jtol`-bypass gating, `R_est ≥ 4.0` rescue gating, Eisenstat-Walker Inexact-Newton gating (`volt_conv || stalling`), 2-competitive ski-rental refresh policy, and seamless zero-`CKTload` in-place GPU Refactor+Solve fallback on low-fill circuits or stalled Krylov steps.
  - **Universal Exact-Newton (`conservative`) + High-Fill `moderate` Speedups**:
    - PDK-free `large` (`35.6k`, `lu=6.48M`): `moderate` **`2.25 s` (`324×` vs. CPU KLU on Ada, `99.3%` GMRES ok) / `2.84 s` (`267×` on BW)**; `conservative` **`4.25 s` (`2.49×` faster than v0.6, `2.3 µV` RMS)**.
    - ASAP7 7nm FinFET OSDI (`BSIM-CMG 107.0`, Blackwell): `large` **`3.15 s` (`1.31×` vs. v0.6, `95.3%` GMRES ok)**; `xlarge` (`60.4k`, `lu=11.97M`) **`5.13 s` (`1.52×` vs. v0.6, `87.9%` refactors skipped, `94.5%` GMRES ok)** and `conservative` **`8.56 s` (`2.35×` vs. v0.6)**.
    - SKY130 15-Level DSM (`53.8k`, Ada): `moderate` **`5.73 s` (`182×`, `mean RMS = 0.056 mV`)**, `conservative` **`8.94 s` (`1.34×` vs. v0.6, `0.0000 mV` exact RMS)**; SKY130 SAR D1/D2 `conservative` **`1.28×` / `1.11×` faster** than v0.6 with `5/5 ≤ 1 LSB`.
- **Auto `ND_LEVELS=11` (`15k ≤ N < 45k`), `NIpred` De-Duplication & Carbon Hardening**:
  - Auto-selects `ND_NLEVELS = 11` for `15k ≤ N < 45k` (`.tran` + `.ac`/`.noise`), eliminates redundant `NIpred` passes under `GEAR_PRED=1`, and hardens `GPU_NICONV=0` fallback safety, capped `cscale` tolerances, strict pointer aliasing, and Recovery 3 state cleanup across Ada, Blackwell `x86-64-v3`, and stock non-CUDA CPU KLU builds.
- **1-GPU Concurrent Multi-Corner / Monte-Carlo Runner (`scripts/ngspice_cuda_batch.py`)**:
  - Empirically rejected lockstep `cuDSS` Uniform-Batch transient daemons (where divergent adaptive timesteps and `0.70^B` simultaneous refactor collapses negate batching gains), shipping a zero-dependency concurrent multi-process runner with automatic `OMP_NUM_THREADS` partitioning and shared `cuDSS` JIT cache (`2.32×` 1-GPU throughput at `B=4` on medium-fill ADC PEX under user-space MPS; `1.35×` at `B=4` on high-fill PEX with or without MPS).

## Phase 3C — Tier L2-W Cached Incremental Woodbury, Zero-Copy Pinned RHS DMA & Auto-Recovered `PIVOT_NONE`/`MULTIBLOCK` (v0.8, Current Release)
- **Tier L2-W Cached Incremental Partial-Row Sherman-Morrison-Woodbury (`NGSPICE_CUDSS_WOODBURY=1`)**:
  - Exploits constant-`ag0` low-rank nonlinear perturbations (`<= 15–31` active rows) via VRAM-cached basis columns $Y = A_{\mathrm{fac}}^{-1} E_R$ solved in a single Multi-RHS `cuDSS` call (`CUDSS_SOLVE_MODE_TRANSPOSE`), followed by an exact GPU $r \times r$ capacitance solve (`k_woodbury_lu_solve` with row equilibration, subnormal guards, and 1-step FP64 iterative refinement) and amortized single-RHS `cached_Y` hits (`~20 µs`) on subsequent NR iterations.
  - Decouples true-rank active-row collection from `jtol`/`jfloor`, skips L2-W on full-rank `Δag0 * C_lin` changes, enforces exact full-$N$ KCL/KVL residual verification on every converged timestep, and continues seamlessly into Tier L2-K Right-GMRES from the Woodbury iterate $x_0 = x_1 - Y w$ whenever residual remains above threshold.
- **Zero-Copy Pinned `(CKTrhs, CKTrhsOld)` Direct DMA (`DCtran`-Scoped Auto-Unpin)**:
  - Registers ngspice's host RHS vectors with `cudaHostRegister` during `.tran` for zero-staging PCIe H2D/D2H transfers and automatically unpins on every `.tran` exit (`cudss_klu_t1_register_rhs(km, NULL, NULL, 0)`) to prevent post-`.tran` pointer hazards.
- **Auto-Recovered `CUDSS_PIVOT_NONE` + `CUDSS_FACTORIZATION_ALG_MULTIBLOCK` (`nz ≥ 180k`) in `moderate` / `liberal`**:
  - Activates zero-pivot factorization with `STATIC_EPS=0` and a permanent automatic `CUDSS_PIVOT_AUTO` + `DEFAULT` + `STATIC_EPS=1e-15` recovery latch on singular encounter, plus `MULTIBLOCK` on `nz ≥ 180k` matrices (cutting refactor latency `3%–13%` without slowing small-LU trees).
- **Verified 3-Machine Results (`Ada` / `Blackwell x86-64-v3` / Stock Non-CUDA CPU KLU) & Carbon Deep Audit (0 P0, 5 P1 + 6 P2 Fixed)**:
  - PDK-free `large` (`35.6k`, `lu=6.48M`): `moderate` **`2.01 s` (`363×` vs. CPU KLU on Ada, `-10.7%` vs. v0.7, `100.0%` L2-W hit, `0` fallbacks, `RMS 3.73 mV`) / `2.54 s` (`298×` on BW, `100.0%` L2-W)**; `conservative` **`4.29 s` (`17.2 µV` RMS)**.
  - ASAP7 7nm FinFET OSDI (`BSIM-CMG 107.0`, Blackwell): `small` **`0.99 s` (`59.1×`)**, `medium` **`1.48 s` (`134×`, `100%` L2-W; `cons` `2.55 s`, `0.0000 mV` RMS)**, `large` **`2.94 s` (`99.5%` L2-W)**, `xlarge` (`60.4k`) **`4.60 s` (`1.70×` vs. v0.6, `89.5%` skipped, `100.0%` L2-W, `0` fallbacks)**.
  - SKY130 15-Level DSM (`53.8k`, Ada): `moderate` **`5.60 s` (`187×`, `98.1%` L2-W, `mean RMS = 0.056 mV`)**; SKY130 SAR D1 / D2 5-cycle `moderate`: **`49.2 s` (`-12.3%`, `5/5` exact) / `47.7 s` (`-9.1%`, `5/5 ≤ 1 LSB`)**, `singular = 0` everywhere.

## Phase 4 — GPU-Resident Compact Models & OpenVAF/NVPTX (v0.9–v1.0)
- **GPU-Resident `BSIM4v5` + VRAM-Resident NR Loop**: Evaluate compact models directly on GPU and keep `d_x`, `d_b`, `d_Ax` on-GPU across NR iterations until GPU `NIconvTest` converges, targeting `1.4×–1.8×` additional 1-GPU `.tran` speedup on active-heavy, low-fill PEX (`lu_nnz < 1M`, e.g., SAR ADCs where clock-edge switching exceeds low-rank Woodbury limits).
- **OpenVAF/OSDI → NVPTX Analytical FP64 Models + Stateless `cuRAND Philox` Transient Noise**: Keep full analytical FP64 accuracy across arbitrary Verilog-A PDKs (`BSIM-CMG`, `PSP`, `HICUM`) while accelerating active device evaluation and `trannoise` ensembles on GPU.
