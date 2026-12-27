# Changelog

All notable changes to `ngspice-cuda` are documented in this file.

## [1.4.0] — 2026-12-27 (Full RLCK GPU Tier-1 + Frequency-Bounded RF RCR + 82×–380× GPU `DCop`/`.dc` + Paged-Arena `CKTsetup` + OpenMP Active `.noise`/`.sp+NOISE` + Lean `OSDIload`)

### Added & Improved
- **Pillar 1A — Full Coupled RLCK (`L + K + VSRC + E/G/H/F`) GPU Tier-1 + Fused `BSIM4` Load & Gather (`indload.c`, `indtrunc.c`, `vsrcload.c`, `vsrcpar.c`, `b4ld.c`, `cktload.c`, `ckttrunc.c`, `cudss_t1_kernels.cu`, `cudss_klu_hook.h`)**:
  - Pre-stamps constant inductor branch incidence (`±1`), voltage source incidence & RF port admittance (`±1`, `Y₀ = 1/Z₀`), and linear controlled sources (`VCVS`/`VCCS`/`CCVS`/`CCCS`) into GPU `d_Ax_Gconst`, plus linear self/mutual inductances (`-L/m`, `-M`) into GPU `d_Ax_Clin` alongside linear capacitors (`+C`). Masks `SP_CURRENT` rows in `k_spmv_clin_and_inodal` via `d_is_volt` so GPU linear-capacitor history (`L0-A`) coexists seamlessly with coupled `L`/`K` branches without double-counting `-L/-M`.
  - Adds flat OpenMP SoA `IND_t1_build_soa` / `IND_t1_load_rhs_only` / `IND_t1_trunc_parallel`, `VSRC_t1_load_rhs_only`, and single-parallel-region fused `BSIM4_t1_load_and_gather`, excluding all RLCK/source stamps from `nnz_nl` (`57/2,726` in verification; `1,567/127,533 = 1.2%` on 35k RLCK meshes).
  - **Measured (Ada 1-GPU, 35k Coupled RLCK Interposer/PDN `.tran` — `11.2k L + 5.6k K + 11.2k R + 16.8k C + 80 BSIM4`)**: CPU KLU (16T) `11.76 s` → GPU `conservative` **`7.75 s` (`1.52×`, `max|dV| = 5.04e-7 V`)**, GPU `moderate` **`2.80 s` (`4.20×`, `max|dV| = 1.33e-3 V`, `90.6%` refactors skipped, `100%` Woodbury hit)**; `GEAR reltol=1e-6` T1-vs-T0 parity `2.46e-5 V` (`3.29e-8 V` matched-step).
- **Pillar 1B — Frequency-Bounded In-Memory Passive RCR for `.ac`, `.noise`, and `.sp+NOISE` (`cudss_rcr.h`, `cktsetup.c`, `cktdojob.c`, `acdump.c`, `resload.c`, `ressetup.c`, `capsetup.c`)**:
  - Extends setup-time in-memory TICER condensation (`NGSPICE_CUDSS_RCR_AC`, active by default in `moderate`/`liberal`, off in `conservative`) to broadband small-signal & RF analyses with strict `r_short = 0, r_path = 0` (exact DC & Nyquist/Twiss thermal noise), adaptive Elmore ceiling $\tau_{\max} = \min(\tau_{\mathrm{preset}}, \varepsilon_{\mathrm{ac}} / 2\pi f_{\max})$ (`NGSPICE_CUDSS_RCR_AC_EPS`, default `0.005` `mod` / `0.015` `lib`), dynamic protection of all `.noise` probe nodes across multi-`.noise` jobs (`CKTrcrProtNodes[]`), post-DCop `MODEINITSMSIG` full CPU `CKTload` so `1/f` flicker resistor `REScurrent` stays exact, and complex `CKTacDump` eliminated-node reconstruction.
  - **Measured**: Eliminates `297/334` (89%) nodes at 1 GHz (`max_rel = 5.34e-4`) and `214/334` (64%) at 40 GHz (`max_rel = 9.26e-4`, `tau = 0.02 ps`) on RF RC-tree LNA `.sp+NOISE`, `1.20e-4` on `.ac` midpoint reconstruction, `5.90e-5` on multi-`.noise` + `1/f` resistor. On 3D PEX sweeps (Ada, `F=200`, 20 GHz): 4-port 35.3k `.sp` **`40.8×`** (`268.95 s → 6.59 s`, `rel = 3.55e-5`; `cons` `7.19 s`, `1.07e-11`), 2-port 13.8k LNA `.sp+NOISE` **`24.3×`** (`36.11 s → 1.48 s`, `rel = 2.35e-11`).
- **Pillar 2 — Native GPU Tier-1 + Exact-Newton `DCop` (`CKTop`) & `.dc` Sweeps (`DCtrCurv`) + `pyngspice-cuda` `sim.dc()` (`cktop.c`, `dctrcurv.c`, `cktload.c`, `niiter.c`, `klusmp.c`, `cudss_klu_hook.h`, `python/pyngspice_cuda.py`)**:
  - Routes `MODEDCOP`, `MODETRANOP`, and `MODEDCTRANCURVE` (`.dc` on `V`, `I`, `R`, `temp`, and `pre-master-48` Enhancement-62 `@inst[param]` with cache-gen invalidation) directly through GPU Tier-1 + Exact-Newton Mode-3 Woodbury/GMRES with live dynamic `Gmin` GPU tracking, pinned RHS DMA, and automatic host fallback for `.nodeset`/`.ic` `ZeroNoncurRow` passes (`0.000e+00 V` parity on `.nodeset`, `.ic`, and `.tran -> .op` with `.option damped=1`).
  - Added `NgspiceCudaSession.dc()` and `NgspiceCudaPool` `'dc'` task support with strict token validation and SPICE case-insensitive source normalization.
  - **Measured Performance & Accuracy**:
    - **Real-Chip SKY130 DSM 53.8k PEX `DCop`**: Ada CPU KLU `124.50 s` → GPU **`1.52 s` (`81.8×`, `|ΔV| = 1.62e-33 V`)**; Blackwell CPU KLU `129.53 s` → GPU **`1.62 s` (`80.2×`)**.
    - **Real-Chip SKY130 DSM 53.8k Cold-Start `.tran 10 ns` (incl. Arena `CKTsetup` + GPU `DCop`, `moderate`)**: Ada v1.3 `9.07 s` → **`6.12 s` (`-32.5%` / `1.48×` faster; matches warm `6.16 s`)**; Blackwell **`8.00 s`**.
    - **PDK-Free 35.6k PEX `.dc` Transfer Curve (`Vclk 0..1.8 V`, Ada)**: 51-pt CPU KLU `306.17 s` → GPU `cons` **`1.23 s` (`249×`, `max|dV| = 4.10e-13 V`)**, GPU `mod` **`0.80 s` (`380×`, `max|dV| = 4.66e-13 V`)**; 201-pt GPU `mod` **`1.19 s`** (`90.8%` refactors skipped, `96.7%` Woodbury hit).
    - **3× Blackwell `NgspiceCudaPool` 12-temp × 201-pt `.dc` (2,412 DC points on 35.6k PEX)**: 1 GPU `13.63 s` → 3 GPUs (`wpg=1`) `7.35 s` (`1.85×`) → **3 GPUs (`wpg=2`) `5.26 s` (`2.59×`, `2.2 ms/pt`)**.
- **Pillar 3 — Paged-Arena `CKTsetup` + `O(1)` `KLUbindLookup` + OpenMP Active `.noise`/`.sp+NOISE` + Lean `OSDIload` (`klusmp.c`, `klu_ext.h`, `b4noi.c`, `b4v5noi.c`, `osdinoise.c`, `resnoise.c`, `osdiload.c`, `osdiparam.c`, `osdisetup.c`, `20+ *bindCSC.c`)**:
  - Replaced $O(N \log N)$ COO linked-list `qsort` + `bsearch` in `SMPconvertCOOtoCSC` / `KLUbindCSC` with a 64k-entry paged COO arena, $O(N+\text{nnz})$ column counting sort + inline insertion sort, and $O(1)$ `KLUbindLookup` (`drift = 0.000e+00 V` across 4× `alter`/`op` teardown cycles).
  - **Upstream KLU Bugfix (`klusmp.c` `klu_ext_to_compact()`)**: Fixed out-of-bounds `KLUmatrixAp[Col]` access in `SMPfindElt` and `SMPcZeroCol` when KLU node collapsing (or RCR) compacts `KLUmatrixN < KLUmatrixNrhs - 1`, eliminating a `SIGSEGV` on `.ic`/`.nodeset` (`0.000e+00 V` parity).
  - OpenMP-parallelized active device `.noise` and `.sp+NOISE` (`DOING_SP` thread-local $M \times M$ `CY` reduction + `NStpsSm` short-circuit preventing `SPAN` overreads) across `BSIM4` (incl. `tnoiMod=2`), `BSIM4v5`, and `OSDI` (`pre-master-48` `ns + 1` stride preserved): **2,048 `BSIM4`** `.noise` `0.604 s → 0.316 s` (**`1.91×`**, `rel = 2.65e-15`), **1,024 `OSDI BSIM-CMG`** `.noise` `0.297 s → 0.128 s` (**`2.32×`**, `rel = 1.27e-14`), `0.000e+00` 1T-vs-4T parity.
  - Added Lean `OSDIload` (defers `CALC_OP` on transient NR iterations with on-demand `OSDIask` evaluation; parallelizes per-instance reactive `NIintegrate` inside OpenMP with `0.000e+00 V` 1T-vs-4T parity; zero `--disable-openmp -Wall -Wextra -Werror` warnings): **ASAP7 7nm 60.4k OSDI `xlarge`** on Blackwell drops to **`4.10 s` cold / `3.80 s` warm**, and 12-temp 3-GPU PVT drops to **`16.56 s` (`2.46×`)**.
- **Verification & Sync**: Added `bench/test_v14.py` wired into GitHub Actions CI & `Dockerfile`, synced full 79-file `patches/ngspice-pre-master-48-cuda-cudss.patch` & `pre-master-48` branch (including Enhancement-62 `@rswp[resistance]` `5.63e-15 V` / `@mn0[w]` `6.23e-15 V` GPU `.dc` parity), and verified all 5 suites across 4 platforms (Ada, Blackwell 3-GPU, non-CUDA CPU KLU + `--disable-openmp -Werror`, and `pre-master-48` Ada GPU) with `ENTRY_ZMM=0`, `OTHER_ZMM=0`, and `libstdc++.so.6`.

## [1.3.0] — 2026-12-27 (Native GPU `.sp` RF S-Parameter & Noise Figure + Cached Parallel Active Trannoise + Multi-GPU Zero-Parse `NgspiceCudaPool`)

### Added & Improved
- **Native GPU `.sp` RF S-Parameter & RF Noise Figure (`NF`, `NFmin`, `Rn`, `SOpt`, `Cy`) Multi-RHS Uniform-Batch Solver (`span.c`, `resnoise.c`, `cudss_klu_hook.h`, `cudss_t1_kernels.cu`, `klusmp.c`, `klu.h`/`klu_ext.h`)**:
  - Generalized `cudss_klu_complex_batch_solve_mrhs()` (`nrhs = M` ports) with VRAM-only `k_broadcast_complex_batch` RHS replication, `512 MB` host macro-chunking, upfront `HYBRID_MEMORY_MODE` -> `chunk_B=1` clamp, `CUDSS_STATUS_NOT_SUPPORTED` -> `chunk_B=1` retry, and automatic 1-step FP64 iterative refinement (`NGSPICE_CUDSS_AC_IR=1` when `chunk_B > 1`) restoring full `~1e-11`–`1e-13` precision on zero-diagonal `VSRC` branch currents across `.sp`, `.ac`, and `.noise`.
  - Fixed 3 upstream `span.c` bugs (`NInspIter` KLU node-collapsing RHS clearing & `>0` node guards, `irhswoPorts` overwrite typo, `CKTVSRCid` lookup order + `sp_restore_klu_real(ckt)` on all exit paths) and added OpenMP thread-local $M \times M$ `CY` reduction in `resnoise.c` (`DOING_SP`, `6.19e-15` 1T-vs-4T parity).
  - **Verified Performance & Accuracy (1× Ada, `F = 200` frequencies)**:
    - **4-port 35.3k-node 3D 6-Layer Coupled RC-PEX `.sp` (`lu_nnz = 6.67M`, 800 solves)**: CPU KLU `259.44 s` → GPU **`7.57 s`** (`6.13 s` solve) = **`34.3×` faster**, `S_1_1..S_4_4` **`max_rel = 1.08e-11`**.
    - **2-port 13.8k-node Active CMOS LNA + 3D PEX `.sp + RF NOISE` (`lu_nnz = 1.55M`, 400 fwd + 400 adj)**: CPU KLU `29.96 s` → GPU **`1.45 s`** (`0.96 s` solve) = **`20.6×` faster**, `S/Cy/NF/NFmin/Rn/SOpt` **`max_rel = 3.55e-11`**.
- **Per-Timepoint Cached Parallel Active-Device Trannoise & Hoisted `TnOuStepCoef` (`trannoise_gpu.h`, `b4v5ld.c`, `b4ld.c`, `osdiload.c`, `b4v5_simd8.cpp`)**:
  - Replaced serial linked-list per-NR-iteration active noise loops with flat OpenMP-parallel instance caches keyed on `(t, t_prev, scale, acc_cnt, gen, seed)`, hoisted per-step OU exponentials (`TnOuStepCoef`), removed redundant per-instance `ou_omega[32]` arrays (42% smaller struct), and preserved deterministic sequential scatter guaranteeing **`0.000e+00 V` bit-identity** across `OMP_NUM_THREADS` on `BSIM4v5`, `BSIM4`, and `OSDI BSIM-CMG`.
  - Narrowed `b4v5_simd8.cpp` `tn_on` gating to active MOS noise (`devmask & 2`) so resistor-only noise pays zero active-noise writeback cost.
  - **Real-Chip SKY130 DSM 53.8k PEX (`134,942` R + `148,901` C + `3,646` `BSIM4v5`, 10 ns, `tmax=20 ps`, 1× Ada `moderate`)**: Noiseless `8.74 s` → White **`8.94 s` (`1.02×` / +2.3% overhead)**, White+$1/f$ (`1 MHz–5 GHz`) **`9.27 s` (`1.06×` / +6.1% overhead, `2.93×` faster than v1.2.0 `27.17 s`)**, Wide-band 32-pole (`10 Hz–5 GHz`) **`9.56 s` (`1.09×` / +9.4% overhead)**.
- **Multi-GPU Zero-Parse Pool (`NgspiceCudaPool`), `NgspiceCudaSession` Fast PDK Init & Multi-GPU `ngspice_cuda_batch.py` (`python/pyngspice_cuda.py`, `scripts/ngspice_cuda_batch.py`, `bench/test_v13.py`)**:
  - Added `NgspiceCudaSession` `ngbehavior`, `nomodcheck`, `init_cmds`, `load_local_spiceinit`, and `sim.sp()` (slashing 53.8k SKY130 DSM Python `source()` time **`9.1×`**, `41.47 s → 4.57 s`).
  - Added `NgspiceCudaPool` & `NgspiceTaskResult` with pre-`execve` `CUDA_VISIBLE_DEVICES`/`OMP_NUM_THREADS`/`OMP_WAIT_POLICY=PASSIVE` isolation, `KMP_INIT_AT_FORK=FALSE` safety for MKL/Conda NumPy, `<stdin>`/notebook spawn compatibility, bounded-in-flight `imap_unordered` with clean early-break drain, per-worker environment restoration, and `multiprocessing.connection.wait` zero-deadlock crash detection.
  - Extended `scripts/ngspice_cuda_batch.py` with `--gpus`, `--workers-per-gpu`, `--cpu`, `--repeat`, and `--trannoise*` dynamic queue scheduling respecting parent `CUDA_VISIBLE_DEVICES` sandboxes.
  - **Measured Multi-GPU Scaling (3× RTX PRO 6000 Blackwell Max-Q, 16-vCPU host, `moderate`)**:
    - **SKY130 DSM 53.8k (12-seed White+$1/f$)**: 1 GPU `130.73 s` (`10.89 s/seed`) → 2 GPUs `84.43 s` (`1.55×`) → 3 GPUs (`wpg=1`) `63.49 s` (`2.06×`) → **3 GPUs (`wpg=2`) `48.91 s` (`4.08 s/seed`, `2.67×`, `6.66×` faster than v1.2.0)**; Ada 1-GPU 6-seed `wpg=2`: **`42.88 s` (`7.15 s/seed`, `1.30×`)**.
    - **PDK-Free 35.6k PEX (12-seed White+$1/f$)**: 1 GPU `45.50 s` → 2 GPUs `28.67 s` (`1.59×`) → 3 GPUs (`wpg=1`) `19.51 s` (`2.33×`) → **3 GPUs (`wpg=2`) `15.03 s` (`3.03×`, `1.25 s/seed`)**.
    - **ASAP7 7nm FinFET OSDI `xlarge` (60.4k, 12-temp PVT)**: 1 GPU `68.00 s` → 2 GPUs `36.95 s` (`1.84×`) → 3 GPUs (`wpg=1`) `25.14 s` (`2.70×`) → **3 GPUs (`wpg=2`) `19.64 s` (`3.46×`, `1.64 s/corner`)**.
  - Added automated `bench/test_v13.py` suite wired into GitHub Actions CI & `Dockerfile`, ported 100% cleanly to `patches/ngspice-pre-master-48-cuda-cudss.patch` & `pre-master-48` branch, and verified across all 4 platforms (Ada, Blackwell 3-GPU, non-CUDA CPU KLU, and `pre-master-48` Ada GPU).

## [1.2.0] — 2026-12-27 (Native Automatic GPU/CPU Transient Noise + cuDSS Hybrid Memory + `pre-master-48` Branch)

### Added & Improved
- **Native Automatic GPU/CPU Transient Noise (`NGSPICE_CUDSS_TRANNOISE=1`, `trannoise_gpu.h`, `cudss_t1_kernels.cu`, `cudss_klu_hook.h`, `resload.c`, `ressetup.c`, `b4v5_simd8.cpp`, `b4v5ld.c`, `b4ld.c`, `osdiload.c`, `cktload.c`, `cktsetup.c`, `dctran.c`)**:
  - Zero-netlist-edit broadband thermal and $1/f^{\gamma}$ flicker noise injection across **all linear PEX resistors**, **`BSIM4v5` / `BSIM4` MOSFETs**, and **all OpenVAF OSDI compact models** (`BSIM-CMG`, `PSP103`, `HICUM/L2`, etc.).
  - **Stateless `Philox4x32-10` FP64 Box–Muller $C^0$ PWL White Noise**: Evaluates continuous piecewise-linear noise ($i(t) = \sigma[(1-\alpha)Z_m + \alpha Z_{m+1}]$, $\sigma = \text{scale}\sqrt{S_I f_{\max}}$, exact one-sided low-frequency PSD $S_I$) directly in GPU VRAM (`k_trannoise_res_eval`, cached per `CKTtime` across NR iterations, fused with `d_b_C` via `k_vec_add2_inplace`) with bit-identical (`3.25e-19 V`, 1-ULP FP64) CPU KLU parity and automatic CPU fallback on GPU allocation failure. Preserves original resistor IDs across collapsed nodes and respects `noisy=0`, `tstart`, `scale`, and Nyquist-exact passive RCR condensation (`ressetup.c` protects `noisy=0`, custom `temp`/`dtemp`, and `kf != 0` resistors).
  - **Rollback-Safe Stationary Multi-Pole Ornstein–Uhlenbeck $1/f^{\gamma}$ Bank (`fmin > 0`)**: Initializes $u_k(0) \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ for strictly stationary variance at all $t \ge 0$ (preserving low-frequency baseline wander and inter-seed offset) with smooth $C^0$ first-step ramp, 2 poles/decade + 2 guard poles (`TN_OU_MAX_POLES = 32`, covering up to 14 decades with `< 0.2 dB` edge flatness), exact conditional step-average bridge for under-resolved poles ($\omega_k \Delta t > 0.5$) eliminating low-frequency aliasing when `MAXSTEP=0`, Itô-frozen operating points on `CKTaccept()`, and per-`CKTcircuit` lifecycle state preserving OU history across mid-transient `stop -> alter -> resume`.
  - **Active Device `.noise` Parity**: Covers `BSIM4v5` & `BSIM4` (`tnoiMod=0/1/2`, `fnoiMod=0/1`, `rdsMod`, `rgateMod=1/2/3`, `rbodyMod`, gate shot `igs`/`igd`/`igb`, exact `b4v5_simd8.cpp` `qinv`/`nstar`/`AbovVgst2Vtm`/pre-`keta` `Abulk` writeback with `0.000e+00 V` `SIMD8=1` vs. `SIMD8=0` parity) and universal `OSDI` via 3-frequency `(f_lo, f_mid, f_hi)` `descr->load_noise()` probing (immune to $f^2$ induced-gate noise blowup, auto-extracting per-source flicker exponent $\hat{\gamma}$, with dynamic cache slots and collision-free 32-bit `GENmodType`-keyed Philox domains).
  - **Smart Auto-`fmax`**: Derives `fmax = 0.25 / CKTmaxStep` automatically when `NGSPICE_CUDSS_TRANNOISE_FMAX` is unset, preventing low-frequency baseband/audio decks from stalling at 25 ps steps (`1 ms` audio RC completes in `0.001 s`).
  - **Verified Physics & Full-Chip Performance (`bench/test_trannoise.py`)**:
    - Analytical $kT/C$ RC: `60.03 µV` vs. `64.37 µV` theory (`6.8%`), exact `0.000e+00 V` seed reproducibility, `3.25e-19 V` GPU-vs-CPU parity.
    - Active `BSIM4v5` / `BSIM4`: thermal `4.0%–5.2%` vs. `.noise`, white+$1/f$ `2.48%–6.47%`, `fnoiMod=1` `SIMD8` parity `0.000e+00 V`.
    - Universal OSDI (`BSIM-CMG 107.0` 7nm FinFET): `135.4 µV` vs. `150.9 µV` `.noise` (`10.2%`).
    - Real-chip **53.8k-node SKY130 15-Level DSM PEX (`134,942` PEX R + `148,901` C + `3,646` `BSIM4v5`, 10 ns, `tmax=20 ps`)** on 1× Ada (`moderate`): **`16.99 s`/seed** white (`1.61×` vs. noiseless `10.56 s`, `>60×` vs. noiseless CPU KLU, `int1_rms = 35.1–39.0 µV`, `singular = 0`) and **`27.17 s`** white+$1/f$ (`1 MHz–5 GHz`).
- **cuDSS Hybrid GPU+Host Memory Mode (`NGSPICE_CUDSS_HYBRID_MEM=1`, `NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB`, `cudss_klu_hook.h`)**:
  - Enables `CUDSS_CONFIG_HYBRID_MEMORY_MODE` for both `.tran` and `.ac`/`.noise` complex batch solves, automatically suppressing incompatible `MULTIBLOCK` / `COLAMD` modes and clamping `CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT` post-`ANALYSIS` to `>= CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN` so huge PEX matrices spill cleanly to pinned host RAM instead of OOM.
  - Verified on 53.8k-node (`nz=774k`) SKY130 DSM PEX under `moderate` preset (`limit=64 MB` auto-clamped to `77.6 MB` min VRAM): **`max_diff = 2.33e-8 V`** vs. full VRAM.
- **`pyngspice-cuda` v1.2.0 & Dedicated `pre-master-48` Branch**:
  - Added `sim.set_trannoise(...)` and `sim.set_hybrid_mem(...)` with strict argument validation and per-session `os.environ` isolation (`pyngspice_cuda.py`).
  - Ported all v1.2.0 features to `patches/ngspice-pre-master-48-cuda-cudss.patch` and published a dedicated `pre-master-48` Git branch defaulting to `NGSPICE_VER=pre-master-48`, verified across Ada, Blackwell (`SM 12.0`), non-CUDA CPU KLU, and GitHub Actions CI.

## [1.1.0] — 2026-12-26 (`libngspice.so` + `pyngspice-cuda` + O(1) `CKTunsetup` + CI + Docker)

### Added & Improved
- **Self-Contained `libngspice.so` (`--with-ngshared`) + Dynamic Runtime Reload (`scripts/build_ngspice_cuda.sh`, `cktsetup.c`, `klusmp.c`, `cudss_klu_hook.h`, `sharedspice.c`, `b4v5_simd8.cpp`, `b4v5ld.c`, `inpcom.c`, `cktload.c`)**:
  - `scripts/build_ngspice_cuda.sh` now builds **both** `bin/ngspice` and `lib/libngspice.so` by default (`BUILD_CLI=1 BUILD_SHARED=1`), embedding `-fPIC` CUDA & SIMD8 objects strictly into `libngspice.la` (zero static-archive libtool warnings, zero `SHARED_MODULE` `fprintf` clashes, clean incremental reruns, modular CUDA `targets/` auto-detection, comma-separated `CUDA_ARCH`, and `USE_CUDA=0` stock CPU KLU build mode).
  - Exported `__attribute__((visibility("default"))) ngspice_cudss_reload_env()` and keyed all runtime environment caches on `ngspice_ckt_cache_gen()` (plus fixed `cudss_ensure_global_init()` / `cudss_klu_analyze()` so in-process `NGSPICE_CUDSS=0 <-> 1` and `conservative <-> moderate <-> liberal` switching works in both directions with zero re-parse).
- **Zero-Parse In-Process Python API (`python/pyngspice_cuda.py`, `pyproject.toml`, `bench/test_pyngspice.py`)**:
  - Ships zero-dependency `NgspiceCudaSession` with immortal single-init `ngSpice_Init()` trampolines, active-session singleton safety, zero-parse in-process `alter()` (bus-bracket safe), multi-kwarg `altermod()`, `alterparam()`, `set_temp()`, dynamic `set_preset()` / `set_gpu()` (`reset=False` default so prior `alter`/`set_temp` mutations are preserved), silent-error log detection, nutmeg-safe `source()` quoting, and direct zero-file `float64`/`complex128` NumPy vector readback.
  - Verified across Ada, Blackwell (`-march=x86-64-v3`), and non-CUDA CPU KLU (`bench/test_pyngspice.py` 5/5 PASS; genuine GPU `cuDSS` UBatch vs. CPU KLU `.ac`/`.noise` parity `2.06e-12` / `1.07e-12`).
- **`O(1)` `CKTdltNNum()` Node Deletion During `CKTunsetup()` (`cktdltn.c`, `cktsetup.c`)**:
  - Replaced upstream `ngspice-47`'s $O(N^2)$ singly-linked-list head-to-tail scan in `CKTdltNNum()` with a transient `CKTunsetup()`-scoped $O(1)$ prev-pointer lookup table, eliminating a `~19.2 s/run` teardown bottleneck on 53.8k-node SKY130 DSM PEX multi-corner sweeps (`~1,000×` faster `CKTunsetup`).
  - Real-chip **5-temperature (`0–110 °C`) SKY130 DSM 53.8k PEX sweep** on 1× Ada (`moderate`): one-time `source()` `4.43 s` + `7.22–8.03 s/corner` = **`42.74 s` total vs. `63.90 s` for 5× CLI (`1.49×` faster 5-corner E2E; `1.71×` faster steady-state per corner)**.
- **Zero-GPU GitHub Actions CI (`.github/workflows/ci.yml`) & Multi-Stage `Dockerfile`**:
  - CI Job 1 builds non-CUDA CLI + `libngspice.so` (`USE_CUDA=0`), checks `--disable-openmp` OSDI zero-warning compilation, and runs both `bench/run_v1_tests.sh` and `bench/test_pyngspice.py` (`MODE=cpu`).
  - CI Job 2 cross-compiles CUDA 12.6 + `nvidia-cudss-cu12` CLI + `libngspice.so` with `-march=x86-64-v3`, enforces object-level zero-`zmm` leak checks outside CPUID-guarded `b4v5_simd8`, verifies exported symbols and `ldd`, installs the `pyngspice-cuda` wheel, and smoke-tests runtime dynamic loading in CPU fallback mode.
  - Multi-stage `Dockerfile` packages `ngspice` + `libngspice.so` + `pyngspice-cuda` wheel (in system `site-packages`) + `cuDSS` with dynamic `ldconfig` registration (compatible with Docker `--gpus all` and HPC Apptainer/Singularity `--nv --cleanenv`).
- **Optional Upstream `pre-master-48` Support & Standalone Pure-C Upstream PR Patch Series (`patches/ngspice-pre-master-48-cuda-cudss.patch`, `patches/upstream_prs/`)**:
  - Added full `NGSPICE_VER=pre-master-48` support (62-file patch pinned to upstream commit `5314f23`, `b4v5_simd8.cpp` `<complex>` guard for SuiteSparse 7, `klu_ext.h` port, `SMPcaSolve`/`SMPcSolve` node-collapsing fix, upstream `is_section_definition()` inline-comment bugfix, and upfront `autoconf >= 2.70` check) verified on Ada GPU (`run_v1_tests.sh` 5/5 + `test_pyngspice.py` 5/5).
  - Extracted 5 standalone, zero-CUDA, pure-C `git format-patch` PRs in `patches/upstream_prs/` (`0001` `.lib` inline-comment bugfix, `0002` $O(1)$ `CKTdltNNum`, `0003` MSVC OpenMP 2.0-safe flat `OSDIload`/`OSDItrunc` + `MODEINITPRED|MODEINITTRAN` state seed + zero-leak `OSDIunsetup`/`OSDIdestroy`, `0004` PEX parser + binned subckt speedup, `0005` post-`.if`/post-`numparam` `.model` dedup with `set no_dedup_models`), each passing `git apply --check --whitespace=error` individually and stacked with zero default-`./configure` or true `--disable-openmp` warnings.
  - Fixed `IMPEXP` placement above `ngSpice_Reset()` in `src/sharedspice.c` across both `ngspice-47` and `pre-master-48` patches and added CI symbol export + true `!USE_OMP` `-Werror` verification.

## [1.0.0] — 2026-12-26 (Production Release)

### Added & Improved
- **10×–41× Faster PDK Netlist Loader & Multi-Bin Parser (`inpcom.c`, `subckt.c`, `inp.c`)**:
  - **Lazy `.lib` Section `.include` Expansion**: Defers `.include` resolution inside `.lib <section> ... .endl` blocks until the requested section is actually referenced (with ngspice-exact `inp_stripcomments_line` comment/quote handling and line-1 `+` continuation stitching), eliminating ~19× redundant corner file reads on multi-corner PDKs (`70.8 s -> 1.7 s` netlist load on 53.8k-node SKY130 DSM PEX, `41×` faster).
  - **O(1) `inp_quote_params()` Hash Tokenizer & `sourcepath` Fast-Path**: Replaces $O(L \cdot P)$ `strstr` scanning with a single-pass `NGHASHPTR` tokenizer, deduplicates `add_to_sourcepath` in $O(1)$, skips plain numeric R/C lines in `comment_out_unused_subckt_models`, and fast-paths POSIX `stat()` while strictly preserving stock `CWD > user-sourcepath > dir` precedence.
  - **Post-`.if`/Post-`numparam` Multi-Bin `.model` Group Deduplication**: Pre-parses binned subcircuit model bounds (`inp_deckcopy_binned`) and deduplicates byte-identical subcircuit `.model` groups after both `numparam` evaluation and `dotifeval()` (`.if`/`.elseif`/`.else`), slashing SKY130 parse time `12.7×–26×` (`10.4 s -> 0.82 s` on DSM, `6.0 s -> 0.24 s` on SAR) with `0.0000 mV` waveform difference. Automatically preserves Monte Carlo `AGAUSS`/`UNIF` mismatch models and auto-disables on `altermod` (or `NGSPICE_CUDSS_DEDUP_MODELS=0`).
- **2.2×–3.5× Faster OSDI / FinFET Device Evaluation (`osdiload.c`, `osditrunc.c`, `cktload.c`)**:
  - Replaces linked-list `#pragma omp task` overhead in `OSDIload`/`OSDItrunc` with generation-keyed cached flat arrays under `#pragma omp parallel for`, cutting OSDI load time `1.56×–3.45×` and end-to-end transient time `7%–20%` across ASAP7 7nm FinFET (`BSIM-CMG 107.0`) PEX benchmarks with `<= 0.6 µV` parity.
  - Seeds per-instance `descr->num_states` directly on `MODEINITPRED` in `OSDIload`, eliminating redundant multi-MB `CKTstate1 -> CKTstate0` copies when `L0_gpucap` is active.
- **Transient Solver Polish (`niiter.c`, `klusmp.c`, `spiceif.c`, `cktdltm.c`)**:
  - Avoids unnecessary exact-Newton escalation on `fetlim`/`pnjlim`-limited intermediate NR iterations (`-24.8%` on SKY130 DSM `conservative` with `0.0001 mV` mean RMS; convergence remains strictly gated by `CKTnoncon == 0`, `NIconvTest`, and GPU KCL residual).
  - Compact non-RCR RHS zeroing (`CUDSS_zero_rhs_nodes`) in `klusmp.c`, cutting `SMPluFac` time ~20% on collapsed PEX matrices.
  - Complete cache-generation invalidation in `if_setparam_model()` and `CKTdltMod()`.
- **Self-Contained Automated Test Suite (`bench/run_v1_tests.sh`) & Fresh 1-GPU 256-Cycle Unmodified SAR FFTs**:
  - Ships Zero-PDK automated verification covering lazy `.lib`, `.if`/`.else` dedup, `altermod`, RCR physics, `.ac`/`.noise` UBatch, `stop -> alter -> resume`, and all three accuracy presets.
  - Fresh continuous 1-GPU unmodified 256-cycle FFTs on both 11-bit SAR PEX designs beat 16-thread commercial SPICE with zero external netlist scripts.

## [0.9.0] — 2026-12-26
- Setup-time in-memory DC-exact Elmore-bounded passive RCR condensation (`cudss_rcr.h`, `NGSPICE_CUDSS_RCR=1`) with dual cumulative Elmore guards (`cseg` + degree-1 open-stub `tail_tau`), non-mutating output voltage reconstruction, full `CKTunsetup` restoration, and automatic disable on `.ac`/`.noise`/`.dc`/`.op`/`.tf`/`.pz`/`stop`/`@r[i]`/`@c[i]`/`savecurrents`.
- `R`-adaptive `ag0_tol` / `L2-K` rescue gating, `O(n + nz)` KLU matrix compaction, and charge-safe `BSIM4v5` chunk bypass (`NGSPICE_BSIM4_BYPASS=1`).

## [0.8.0] — 2026-12-26
- Tier L2-W cached incremental partial-row Sherman-Morrison-Woodbury GPU solver (`NGSPICE_CUDSS_WOODBURY=1`) with multi-RHS basis caching and exact full-$N$ KCL verification.
- Zero-copy `DCtran`-scoped pinned `(CKTrhs, CKTrhsOld)` DMA and auto-recovered `CUDSS_PIVOT_NONE` + `CUDSS_FACTORIZATION_ALG_MULTIBLOCK` (`nz >= 180k`).

## [0.7.0] — 2026-12-25
- Tier L2-K row-weighted matrix-free stale-LU Right-GMRES (`NGSPICE_CUDSS_GMRES=1`) with online `R_est = T_refac / T_solve` self-adaptive gating.
- Auto `ND_NLEVELS=11` (`15k <= N < 45k`), `NIpred` deduplication, and 1-GPU concurrent multi-corner runner (`scripts/ngspice_cuda_batch.py`).

## [0.6.0] — 2026-12-25
- Native integrated GPU `.ac` & `.noise` (`CUDA_C_64F` Uniform-Batch) with 2-endpoint affine probe, VRAM-safe auto-chunking, and upstream KLU `.noise`/`rshunt` fixes.
- Unified accuracy presets (`NGSPICE_CUDSS_PRESET=conservative | moderate | liberal`).

## [0.5.0] – [0.5.1] — 2026-12-25
- Step-weighted + drift-weighted Chord-Newton (`L2-B`), zero-copy double-buffered GPU solve + fused GPU `NIconvTest` (`L2-C`), single-region fused `CKTload` + `mos_gather`, and DASSL/IDA `LTE_BAND=1.50`.

## [0.4.0] – [0.4.1] — 2026-12-25
- Fixed-point LTE controller (`SMART_LTE`), Lagrange Gear-2 predictor (`GEAR_PRED`), SPICE-relative GPU KCL-residual Chord-Newton (`CHORD=2`), `C==0` stripping, global monotonic cache generation (`ngspice_ckt_cache_gen`), stock non-CUDA build support, runtime-CPUID AVX-512 dispatch, and ASAP7 7nm OSDI benchmark suite.

## [0.3.0] — 2026-12-24
- Tier L0 GPU-resident linear capacitors & `CAPtrunc`, parallel CSR MOS gather, Tier L1-B2 8-wide AVX-512 FP64 `BSIM4v5` engine (`b4v5_simd8.cpp`), and initial `L2-A` Chord-Newton + `PIVOT_NONE`.

## [0.2.0] — 2026-12-24
- Tier-1 GPU pre-stamped linear passive templates (`d_Ax_G`, `d_Ax_C`), fused async single-stream `Factor + Solve`, and million-node PEX validation (`1.31M` equations in `4.6 GB` VRAM).

## [0.1.0] — 2026-12-24
- Initial zero-copy FP64 CUDA `cuDSS` drop-in backend for `ngspice-47` (`CSC -> CSR(A^T)` + `CUDSS_SOLVE_MODE_TRANSPOSE`, MC64 nonsymmetric matching, `MIN_N=5000` automatic threshold).
