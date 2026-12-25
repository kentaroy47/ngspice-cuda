# ngspice-cuda

**Up to 324× Faster Large R+C+CC PEX Transient (and 59× Native `.ac` / `.noise`) in `ngspice` via FP64 CUDA `cuDSS`**

*大規模 R+C+CC ポストレイアウト PEX 過渡解析を CUDA（FP64）で最大 324 倍（ネイティブ `.ac` / `.noise` は最大 59 倍）高速化する ngspice パッチセット*

`ngspice-cuda` is a drop-in CUDA sparse direct solver backend and host-overhead patchset for mainline [ngspice-47](https://ngspice.sourceforge.io/). It keeps `ngspice`'s exact analytical compact models (`BSIM4`, `OSDI`, `XSPICE`) untouched while offloading sparse LU factorization, matrix-free stale-LU Krylov Newton acceleration, linear passive `R`/`C` assembly, and broadband `.ac` / `.noise` frequency sweeps of large post-layout parasitic networks to NVIDIA GPUs in IEEE-754 **FP64**.

**What's New in v0.7 (Tier L2-K Matrix-Free Stale-LU GMRES + 1-GPU Multi-Corner Runner):**
- **Tier L2-K Row-Weighted Matrix-Free Stale-LU Right-GMRES (`NGSPICE_CUDSS_GMRES=1`, on by default)**: Reuses stale `cuDSS` LU factors (`P = A_fac`) as a right preconditioner with SPICE-tolerance row weighting $W = \operatorname{diag}(1/\text{tol}_i)$ and CGS2 single-sync Arnoldi (`m ≤ 6`) entirely on GPU, replacing expensive `Refactor` calls (`5×–21×` slower than `Solve`) with a few fast triangular solves whenever online-calibrated `R_est = T_refac / T_solve` makes Krylov profitable. Speeds up high-fill PEX by **`1.31×–1.55×` in `moderate`** (`bench_pex_large` **`324×`** Ada / **`267×`** BW; **ASAP7 7nm `xlarge` `5.13 s`** with `94.5%` GMRES hit rate and `87.9%` refactors skipped) and accelerates **exact-Newton `conservative` mode by `1.11×–2.49×` across every circuit** (`bench_pex_large` `10.59 s → 4.25 s` at **`2.3 µV` RMS**; SKY130 DSM `11.95 s → 8.94 s` at **`0.0000 mV` RMS**; ASAP7 7nm `xlarge` `20.15 s → 8.56 s`).
- **Auto `ND_LEVELS=11` + `NIpred` De-Duplication + Carbon Code Audit Hardening**: Auto-tunes Nested Dissection depth (`11` for `15k ≤ N < 45k`, `12` for `45k ≤ N ≤ 100k`), skips redundant `NIpred` passes under `GEAR_PRED=1`, enforces Eisenstat-Walker `R_est`-adaptive gating + seamless zero-`CKTload` in-place GPU Refactor+Solve fallback on low-fill circuits, and passed full 3-machine verification (Ada, Blackwell `x86-64-v3`, and stock non-CUDA CPU KLU).
- **1-GPU Multi-Corner / Monte-Carlo Concurrent Runner (`scripts/ngspice_cuda_batch.py`)**: Runs `B = 2..4` independent `ngspice-cuda` workers concurrently on 1 GPU with automatic `OMP_NUM_THREADS` partitioning and shared `cuDSS` JIT cache — preserving 100% per-corner adaptive timesteps, Chord, and GMRES skips while delivering up to **`2.32×`** 1-GPU throughput on medium-fill ADC PEX (`1.35×` on high-fill PEX) without requiring root or a custom IPC daemon.

---

> ### Honest Scope: Read This First
>
> **Small pre-layout schematics do NOT get faster on GPU.** Below a few thousand nodes, CPU KLU fits in L2/L3 cache (`0.03–0.5 ms/iter`), so GPU launch overhead makes them slower if forced. By default (`NGSPICE_CUDSS_MIN_N=5000`), `ngspice-cuda` **automatically keeps small schematics on CPU KLU** (with 100% stock `ngspice-47` stepping) and routes only large post-layout **R+C+CC PEX** matrices (tens of thousands to >1M nodes, where CPU KLU takes 85%–99% of runtime) to the GPU.

---

## Benchmarks at a Glance (Default `moderate` Preset)

Hardware: **Ada** = Xeon w5-3535X + 1× RTX 6000 Ada 48 GB; **Blackwell (BW)** = Xeon 6511P + 1× RTX PRO 6000 Blackwell Max-Q 96 GB (300 W); **CPU Ref** = AMD EPYC server running stock `ngspice-47` (`NGSPICE_CUDSS=0`, KLU 1T). All GPU runs below use **1 single GPU with default `NGSPICE_CUDSS=1` (`preset=moderate`, zero extra flags)** unless noted.

| Benchmark (Extraction Level) | Matrix Size (`N`) | CPU `ngspice` KLU | **1× GPU `ngspice-cuda` v0.7** | **Speedup vs. CPU KLU** | Accuracy |
|---|---:|---:|---:|---:|---|
| **Pre-layout Schematic** *(PDK-free, R=0)* | `839` | **`0.78 s`** | `1.83 s` *(forced)* | **`0.42×`** *(auto CPU)* | `RMS = 0.28 mV` (`cons`) |
| **PDK-Free RC-PEX `large` (`.tran`)** *(`bench/run_bench.sh`)* | `35.6k` | `729 s` / `758 s` | **`2.25 s`** *(Ada)* / **`2.84 s`** *(BW)* | **`324×`** *(Ada)* / **`267×`** *(BW)* | `RMS = 3.92 mV` *(edge)*; `cons` **`2.3 µV`** (`4.25 s`) |
| **PDK-Free RC-PEX `large` (`.ac` / `.noise`, `F=201`)** | `35.6k` | `284 s` / `285 s` | **`4.74 s`** / **`4.86 s`** *(Ada GPU)* | **`60×`** / **`59×`** *(sweep)* | `.noise` `max_rel ≤ 9.3e-9` (`INTNOIZ 1.1e-9`) |
| **ASAP7 7nm FinFET (`BSIM-CMG` OSDI, `med` / `xl`)** | `14.2k` / `60.4k` | `198.3 s` / *>3 h est.* | **`1.59 s`** / **`5.13 s`** *(BW)* | **`125×`** *(med)* / *`1.52×` vs v0.6 xl* | `94.5%` GMRES hit (`xl`); `.ac`/`.noise` `≤ 9.9e-9` |
| **SKY130 15-Level SC-DSM** *(Full R+C+CC, 10 ns)* | `53.8k` | `1,045 s` | **`5.73 s`** *(Ada)* | **`182×`** *(`12.9×` vs. 8T Comm.)* | **`mean RMS = 0.056 mV`** (`cons` `8.94 s`, `0.0000 mV`) |
| **SKY130 11-bit SAR — Design 1** *(Full R+C+CC, 256-pt FFT)* | `38.3k` | `~48–90 h` *(est.\*)* | **`43.3 min`** *(Unmod)* / **`32.1 min`** *(RCR)* | **`~67–124×`** / **`~90–168×`** | **`255/256`** *(Unmod)* / **`256/256` ≤ 1 LSB** *(RCR)* |
| **SKY130 11-bit SAR — Design 2** *(63.8 dB, 256-pt FFT)* | `33.5k` | `~8.1 h` *(est.\*)* | **`40.2 min`** *(Unmod)* / **`30.8 min`** *(RCR)* | **`~12.1×`** / **`~15.9×`** | **`256/256` ≤ 1 LSB** (`63.54` / `63.66` vs. `63.78 dB`) |
| **Sub-100 nm Coupling Tile / Full Macro** *(Full R+C+CC)* | `26.2k` / **`1.31M`** | `1,288 s` / *>10 h est.* | `12.3 s` / `7m 44s` *(`cons`, 4.6 GB)* | **`105×`** *(26k, `cons`)* | `0.3–2.2 mV` RMS vs. Comm. |

---

## Accuracy Presets (`NGSPICE_CUDSS_PRESET`)

Set `NGSPICE_CUDSS_PRESET=conservative | moderate | liberal` (individual env vars always override the preset; automatically disabled on `NGSPICE_CUDSS=0` or `N < MIN_N`):

| Preset | Solver Profile | `large` 35.6k (Ada / BW) | SKY130 DSM 53.8k (Ada) | ASAP7 7nm `med` / `xl` (BW) | Accuracy Summary |
|---|---|---:|---:|---:|---|
| **`conservative`** | Stock LTE, exact Newton (`CHORD=0`) + **Exact-Newton GMRES (`rtol=0.01`)**, partial pivoting | **`4.25 s` (`172×`) / `5.07 s` (`149×`)** | **`8.94 s` (`117×`)** | **`2.57 s` (`77×`) / `8.56 s`** | Exact stock timestep grid & Newton (`0.0000 mV` DSM, **`2.3 µV`** `large`, `1.1×–2.5×` faster than v0.6!) |
| **`moderate`** *(Default)* | `SMART_LTE` (`LTE_BAND=1.50`), `GEAR_PRED=1`, KCL-res `CHORD=2` + **`R`-gated GMRES**, partial pivoting | **`2.25 s` (`324×`) / `2.84 s` (`267×`)** | **`5.73 s` (`182×`)** | **`1.59 s` (`125×`) / `5.13 s`** | DSM `mean RMS 0.056 mV`; SAR 5-cyc `5/5` exact (D1), `256/256 ≤ 1 LSB` (`ΔENOB ≤ 0.04 bit`), `singular = 0` |
| **`liberal`** | `SMART_LTE` (`LTE_BAND=1.60`), `GEAR_PRED=1`, looser `CHORD=2` + GMRES, `PIVOT_NONE` (auto-fallback) | **`2.17 s` (`336×`) / `2.62 s` (`289×`)** | **`5.57 s` (`188×`)** | **`1.47 s` (`135×`)** / — | DSM `mean RMS 0.029 mV`; SAR 5-cyc `5/5` exact (D1) / `5/5 ≤ 1 LSB` (D2); fastest bring-up |

---

## Single-GPU Continuous 256-pt ADC FFT vs. 16-Thread Commercial SPICE

All runs below are **single-GPU continuous transients (zero chunking)** on 1× RTX 6000 Ada (`OMP_NUM_THREADS=16`, `0` commercial licenses) compared against 16-thread Commercial Parallel SPICE on EPYC (`KBIN = 7`, `fin = 140 kHz`, `FS = 5.12 MHz`, `method=gear`):

| SKY130 11-bit SAR PEX Design | Solver Configuration | Wall Time | **vs. CPU `ngspice` (est.\*)** | **vs. 16T Commercial** | **SNDR / ENOB** | Cycle Match vs. 16T Golden (256 cyc) |
|---|---|---:|---:|---:|---|---|
| **Design 1** *(Dense R+C+CC, `N=38.3k`, `lu_nnz=739k`)* | Commercial 16T Std (`runlvl=3`) | `187.7 min` | `~15–29×` | `0.24×` | `50.82 dB` / `8.15 bit` | `202/256` ≤ 1 LSB (`RMS 1.66 LSB`) |
| | Commercial 16T High-Perf *(Golden)* | **`44.9 min`** | `~64–120×` | **`1.00×`** | **`56.41 dB` / `9.08 bit`** | Golden *(filters 6,306 tiny R/zero-C)* |
| | **`ngspice-cuda` (1 GPU, Unmodified)** | **`43.3 min`** | **`~67–124×`** | **`1.04×`** *(`4.3×` vs. Std)* | **`58.30 dB` / `9.39 bit`** | **`255/256` (99.6%) ≤ 1 LSB**, `211/256` exact\*\* |
| | **`ngspice-cuda` (1 GPU, `rcr_reduce`)** | **`32.1 min`** | **`~90–168×`** | **`1.40×`** *(`5.9×` vs. Std)* | **`56.24 dB` / `9.05 bit`** | **`256/256` (100%) ≤ 1 LSB**, **`217/256` (85%) exact** (`RMS 0.38 LSB`) |
| **Design 2** *(High-Lin. Hybrid RC-PEX, `N=33.5k`, `2.45k` MIM)* | Commercial 16T Signoff *(`runlvl=5, delmax=50p`\*\*\*)* | **`104.9 min`** | `~4.7×` | **`1.00×`** | **`63.78 dB` / `10.30 bit`** | Golden *(filters 5,262 zero-C, `SFDR 76.3 dB`)* |
| | **`ngspice-cuda` (1 GPU, Unmodified)** | **`40.2 min`** | **`~12.1×`** | **`2.61×`** | **`63.54 dB` / `10.26 bit`** | **`256/256` (100%) ≤ 1 LSB**, **`248/256` (97%) exact** (`RMS 0.18 LSB`) |
| | **`ngspice-cuda` (1 GPU, `rcr_reduce`)** | **`30.8 min`** | **`~15.9×`** | **`3.41×`** | **`63.66 dB` / `10.28 bit`** | **`256/256` (100%) ≤ 1 LSB**, **`244/256` (95%) exact** (`RMS 0.22 LSB`) |

*\*Estimated CPU `ngspice-47` KLU (`OMP=8`, 1T KLU) times scale directly from measured steady-state per-iteration timings on the exact unmodified netlists: Design 1 `67.6 ms/iter` (Xeon) / `125.6 ms/iter` (EPYC, 93% KLU factor) × `2.57M` stock iters (`~48.3 h` / `~89.7 h`); Design 2 (low-fill tree `lu_nnz=405k`) `9.36 ms/iter` (EPYC steady-state excluding setup) × `3.13M` stock iters (`~8.14 h`).*
*\*\*Design 1 Unmodified sole `>1 LSB` cycle (`j=240`): `ngspice-cuda` landed on the ideal sine wave while the 16T Golden jumped `-8.65 LSB`.*
*\*\*\*On Design 1, tolerances were 100% matched (`reltol=3e-4`, `~2.3M` iters). On Design 2, the 16T Golden used the circuit's signoff deck (`runlvl=5, delmax=50p`, `8.04M` iters, `0.78 ms/iter`), while `ngspice-cuda` ran adaptive `reltol=3e-4, method=gear` (`2.92M` iters, `0.83 ms/iter`, `0.95×` per-iter vs. 16T) — achieving `248/256` (97%) bit-exact parity (`63.54` vs. `63.78 dB`) in `2.75×` fewer steps. The 256-pt runs used `moderate` tolerances (`SMART_LTE=1 GEAR_PRED=1 CHORD=2`) with `PIVOT_TYPE=1` (in v0.6, `moderate` defaults to partial pivoting `PIVOT_TYPE=0` with `LTE_BAND=1.50` for general-circuit safety, achieving ~4%–6% within these times; `liberal` re-enables `PIVOT_TYPE=1` and is ~10%–13% faster on 5-cycle benchmarks with `5/5 ≤ 1 LSB` parity). `rcr_reduce` used `--r-short 0.5 --r-path-max 0.5 --tau-ps 0.5` (`ΔC/C = -1.0e-14`). `0` `E_ITERLIM` and `singular = 0` across all 2.25M timesteps (`10.46M` NR iterations across the 4 runs).*

---

## Native GPU `.ac` & `.noise` Benchmarks (`v0.6`, `F = 201` Frequencies, `10 Hz – 1 GHz`)

Standard `.ac` and `.noise` commands with `.option klu` automatically offload to FP64 `cuDSS` `CUDA_C_64F` Uniform-Batch (with automatic 2-endpoint affine detection `Y(ω) = A₀ + ωD` and general non-affine fallback for transmission lines / NQS models):

| Circuit (`F = 201`, `10 Hz – 1 GHz`) | `N` / `lu_nnz` | CPU Baseline (Sweep) | **GPU UBatch (`affine=1`)** | **Sweep Speedup** | Parity vs. CPU Reference |
|---|---:|---:|---:|---:|---|
| **PDK-Free RC-PEX `medium`** *(BSIM4, Ada)* | `14.1k` / `1.49M` | `34.9 s` / `35.0 s` *(KLU)* | **`0.89 s`** / **`0.91 s`** | **`39×`** / **`39×`** | `.ac` `≤ 2.5e-5`; `.noise` **`1.8e-8`**, `INTNOIZ 0.00` |
| **PDK-Free RC-PEX `large`** *(BSIM4, Ada)* | `35.6k` / `6.00M` | `284.0 s` / `285.1 s` *(KLU)* | **`4.74 s`** / **`4.86 s`** *(3 chunks)* | **`60×`** / **`59×`** | `.ac` `≤ 2.4e-7`; `.noise` **`9.3e-9`**, `INTNOIZ 1.1e-9` |
| **ASAP7 7nm FinFET OSDI `medium`** *(BW)* | `14.2k` / `1.54M` | `~38 s` / `~34 s` *(KLU)* | **`1.00 s`** / **`1.03 s`** | **`~38×`** / **`~33×`** | `.ac` **`≤ 9.9e-9`**; `.noise` **`9.9e-9`**, `INTNOIZ 3.1e-9` |
| **SKY130 11-bit SAR PEX** *(BSIM4v5, Ada)* | `38.3k–42.2k` / `0.78M` | `~70 s` *(KLU `.ac`)* / **`2,150 s`** *(SPARSE `.noise`)* | **`0.53 s`** / **`0.62 s`** | **`~130×`** / **`>3,000×`*** | `.ac` `4.4e-3`; `.noise` `1.5e-3`, `INTNOIZ 4.0e-4` *(OP-matched)* |

*\*Upstream `ngspice-47` did not support `.noise` under `.option klu` and required SPARSE 1.3 (`35m 50s` on the 42.2k-eq SAR PEX). `v0.6` enables both native CPU KLU `.noise` (in CUDA and non-CUDA builds) and GPU `CUDA_C_64F` Uniform-Batch `.noise` (`0.62 s` sweep).*

---

## Detailed Benchmark Tables

<details>
<summary><b>1. Reproducible PDK-Free Suite (<code>bench/run_bench.sh</code> — Default <code>moderate</code> vs. <code>conservative</code> / <code>liberal</code>)</b></summary>

Zero external PDK required (built-in `BSIM4` models + multi-layer `R+C+CC` meshes; `Tran Speedup` excludes one-time parse/symbolic setup):

| Preset | `N` / `nnz(A)` | `lu_nnz` (`KLU → cuDSS`) | CPU KLU (Ada / BW) | GPU `moderate` (Ada / BW) | **Tran Speedup (`moderate`)** | `conservative` / `liberal` (Ada / BW) |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `839` / `5.3k` | `4.4k → 7.3k` | **`1.12 s`** / **`0.78 s`** | `1.84 s` / `1.83 s` *(forced)* | **`0.61×` / `0.42×`** *(auto CPU)* | `RMS 0.28 mV` (`cons`) |
| **`medium`** *(R+C+CC)* | `14.1k` / `101k` | `1.62M → 1.49M` | `97.1 s` / `107.4 s` | — / **`1.53 s`** *(BW)* | **`70.4×`** *(BW, `73.4×` F+S)* | `RMS 2.62 mV`, `0.000000 V` end |
| **`large`** *(R+C+CC)* | `35.6k` / `265k` | `7.00M → 6.48M` | `729.3 s` / `757.9 s` | **`2.25 s`** *(Ada)* / **`2.84 s`** *(BW)* | **`324×`** *(Ada)* / **`267×`** *(BW)* | **`4.25 s` (`172×`, `2.3 µV`) / `5.07 s` (`149×`)** (`cons`) • **`2.17 s` (`336×`) / `2.62 s` (`289×`)** (`lib`) |

</details>

<details>
<summary><b>2. Open-Source ASAP7 7nm FinFET (<code>BSIM-CMG 107.0</code> OSDI — <code>bench/asap7_osdi/</code>)</b></summary>

Reproducible 7nm FinFET (`VDD = 0.70 V`, `Lg = 20 nm`, StrongARM dynamic comparators + active chains + 3D `R+C+CC` mesh via OpenVAF / OSDI on 1× Blackwell Max-Q, 4T OpenMP, `reltol=1e-4`, Gear — zero proprietary PDKs):

| Preset | `N` / `lu_nnz` | FinFETs (`nnz_nl` OSDI) | CPU KLU (`NGSPICE_CUDSS=0`) | **GPU `moderate` (Default)** | **Speedup (`moderate`)** | Notes / Accuracy |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `209` / `1.3k` | `86` (`99.5%`) | **`0.208 s`** | `0.745 s` *(forced)* | **`0.28×`** *(auto CPU)* | `RMS = 13.3 µV` (`cons`) / `4.0 mV` (`mod`, `0.000000 V` end) |
| **`small`** *(R+C+CC)* | `6.7k` / `0.61M` | `108` (`4.5%`) | `58.54 s` | **`1.01 s`** | **`58.0×`** | `64%` skip, `singular = 0` |
| **`medium`** *(R+C+CC)* | `14.2k` / `1.49M` | `108` (`2.1%`) | `198.30 s` | **`1.59 s`** | **`125×`** | `cons`: **`2.57 s`** (`77×`, `1.25×` vs v0.6); `lib`: **`1.47 s`** (`135×`); `.ac`/`.noise` `≤ 9.9e-9` |
| **`large`** *(R+C+CC)* | `35.9k` / `6.23M` | `184` (`1.4%`) | *>1 h est.* | **`3.15 s`** | *`1.31×` vs v0.6* | **`85.7%`** refactors skipped, **`95.3%`** GMRES ok, StrongARM `0.700/0.000 V` (`PASS`) |
| **`xlarge`** *(R+C+CC)* | `60.4k` / `11.97M` | `260` (`1.2%`) | *>3 h est.* | **`5.13 s`** | *`1.52×` vs v0.6* | **`87.9%`** skipped, **`94.5%`** GMRES ok (`rescue 40/40`); `cons`: **`8.56 s`** (`2.35×` vs v0.6) |

Run with: `bash bench/asap7_osdi/setup_asap7_osdi.sh && NGSPICE_BIN=./install/bin/ngspice bash bench/asap7_osdi/run_asap7_bench.sh` (see [bench/asap7_osdi/README.md](bench/asap7_osdi/README.md)).

</details>

<details>
<summary><b>3. Additional SKY130 Mixed-Signal PEX Circuits (15-Level DSM, PLL, C-only, 1,024-pt FFT, 1-GPU Multi-Corner)</b></summary>

| Circuit & Extraction Level | `N` / `nnz(A)` | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (1× Ada) | **Tran Speedup** | Accuracy / Notes |
|---|---:|---:|---:|---:|---|
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ns)* | `53.8k` / `780k` | `1,045.0 s` *(EPYC)* | **`5.73 s`** *(`moderate`)* / **`8.94 s`** *(`cons`)* | **`182×`** *(`117×` `cons`)* | `moderate` vs. `cons`: **`mean RMS = 0.056 mV`** (`92.6%` GMRES ok); `cons` **`0.0000 mV`** RMS |
| **11-bit SAR D1 / D2 — PEX (5-cyc `cons` vs. v0.6)** | `38.3k` / `33.5k` | — | **`71.2 s`** / **`68.9 s`** *(`cons`)* | **`1.28×` / `1.11×`** *vs v0.6* | `moderate`: `56.1 s` (`5/5` exact) / `52.5 s` (`5/5 ≤ 1 LSB`); `liberal`: `49.6 s` / `49.0 s` |
| **11-bit SAR D1 — 1-GPU Multi-Corner (`B=1 → 4`)** | `38.3k` (`lu=740k`) | — | `160.9 →` **`69.3 s/corner`** *(MPS)* | **`2.32×` 1-GPU** *(at `B=4`)* | `scripts/ngspice_cuda_batch.py` (`bench_pex_large`: `1.35×` at `B=4` with or without MPS) |
| **11-bit SAR — PEX (R+C+CC)** *(200 ns, `reltol=1e-4`)* | `38.3k` / `191k` | `~1,207 s` *(iter-scaled)* | `41.0 s` *(`cons`, v0.2)* | **`~29.4×`** *(`cons`)* | **0 LSB** (`951 == 951`), edge `Δ = 7.4 ps` |
| **11-bit SAR — PEX (R+C+CC)** *(1,024-pt FFT, 1,025 cyc)* | `38.3k` / `191k` | `~18.7 days` *(est.)* | `8.45 h` *(v0.2 `cons`)* | **`~53×`** | `ENOB = 9.018 bit` (`Δ = -0.029 bit`), `singular = 0` |
| **800 MHz Integer-N PLL — PEX (R+C+CC)** *(200 ns, low-fill)* | `34.8k` / `166k` | `257.4 s` *(EPYC)* | `39.9 s` *(`cons`, v0.2)* | **`6.45×`** | `max\|dV\| ≤ 5.0 nV`, `OUT RMS = 0.58 nV` |
| **11-bit SAR — PEX (C-only)** *(200 ns, `reltol=1e-3`)* | `11.1k` / `75k` | `27.3 s` | `12.1 s` *(`cons`, v0.2)* | **`2.26×`** | **0 LSB**, `RMS = 62.7 µV` |
| **SC-DSM — Pre-layout Schematics** *(`977` / `12.3k` eqs)* | `1.0k` / `12.3k` | `162 s` / `148 s` | `288 s` *(forced)* / `141 s` | `0.56×` / `1.05×` | Load-bound (stays on CPU for small `N`) |

*Speedup scales directly with LU fill-in (`lu_nnz`): low-fill tree PEX (`405k–517k`) yields `6.5×–16×`, while dense R+C+CC meshes (`1.5M–12M`) yield `70×–324×` (and `1.31×–2.49×` additional speedup from Tier L2-K GMRES whenever `R = T_refac / T_solve ≥ 7×`).*

</details>

<details>
<summary><b>4. Anonymized Sub-100 nm Foundry CMOS PEX (Up to 1.31M Equations / 105× Exact vs. CPU KLU)</b></summary>

Evaluated on 1× Blackwell Max-Q 96 GB vs. 8-thread CPU baselines on EPYC (`conservative` exact stepping with default `NGSPICE_CUDSS_RESMIN=1e-3` stub guard on GPU):

| Anonymized Design (`PEX R+C+CC`) | `N` / `lu_nnz` | CPU KLU (EPYC) | 8T Commercial SPICE | GPU `ngspice-cuda` (BW 96 GB) | **Speedup vs. CPU KLU** |
|---|---:|---:|---:|---:|---:|
| **Design A: Comparator + CDAC Slice** *(4.5 ns)* | `10.3k` / `241k` | *aborted* | `11.3 s` *(Exact)* | **`4.45 s` wall** (`3.65 s` tran) | *GPU completes (`2.5×` vs. 8T)* |
| **Design B: Switched-Cap Array Bank** *(6.0 ns)* | `23.8k` / `897k` | `286 s` wall | `58.8 s` *(Exact)* | **`11.0–13.2 s` wall** | **`25–30×` tran** *(`4.5–5.3×` vs. 8T)* |
| **Design C: High-Density Coupling Tile** *(5.0 ns)* | `26.2k` / **`3.71M`** | `1,292 s` wall | `62.9 s` *(Exact)* | **`14.57 s` wall** (`12.26 s` tran) | **`105.1×` tran** *(`4.3×` vs. 8T)* |
| **Design D: Million-Node Full Macro** *(5.0 ns, ~43k MOS)* | **`1.31M`** / **`331.5M`** | *>10 h est.* | `6m 08s–14m 15s` *(Reduced)* | **`7m 44s` wall** (`4.6 GB` VRAM) | *Zero RC reduction, `1.0 mV` end-value match* |

*`NGSPICE_CUDSS_RESMIN=1e-3` (active only on GPU when `N >= 5000`, skipping `_int1` behavioral-cap resistors) prevents FP64 conditioning blowup from sub-mΩ extracted metal stubs (`≤ 1.3 µV` RMS impact on signal-net PEX). Set `NGSPICE_CUDSS_RESMIN=0` or `1e-5` for PDN IR-drop meshes, sub-mΩ sense shunts, or high-Q inductors.*

</details>

---

## Quick Start

### Prerequisites
- Linux x86_64 with an NVIDIA GPU (Compute Capability ≥ 7.0), `gcc`, `g++`, `make`, `patch`, `curl`, `tar`, `bison`, `flex`, `python3` (`numpy` for `bench/run_bench.sh`)
- NVIDIA CUDA Toolkit (`nvcc`, `libcudart`) and **NVIDIA `cuDSS` 1.0+** (not bundled):
  ```bash
  pip install nvidia-cudss-cu13   # or nvidia-cudss-cu12 for CUDA 12
  ```

### One-Command Build
```bash
# Auto-detects CUDSS_ROOT from python3 site-packages (or pass CUDSS_ROOT=/path/to/cudss).
# Optional: CUDA_ARCH=89|120 for cross-compile; HOST_ARCH_FLAGS="-march=x86-64-v3" for clusters.
CUDA_HOME=/usr/local/cuda ./scripts/build_ngspice_cuda.sh
```

### Run Your Own Netlist
Add `.option klu` (and `.option rshunt=1e12` for floating PEX cap nodes). Set `OMP_NUM_THREADS=8..16` on workstations/servers. Standard `.tran`, `.op`, `.ac`, and `.noise` commands accelerate automatically on GPU:

```bash
# 1. Default Unified Mode (preset=moderate: best speed/accuracy balance for .tran, plus native GPU .ac/.noise):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 ./install/bin/ngspice -b your_pex_deck.cir

# 2. Conservative Exact Mode (stock timestep sequence & exact Newton per iteration):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 NGSPICE_CUDSS_PRESET=conservative ./install/bin/ngspice -b your_pex_deck.cir

# 3. Liberal Fast Mode (fastest bring-up / long pre-screens, KCL-residual & auto-pivot guarded):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 NGSPICE_CUDSS_PRESET=liberal ./install/bin/ngspice -b your_pex_deck.cir

# 4. Multi-Corner / Monte-Carlo Concurrent Sweep on 1 GPU (up to 2.3x 1-GPU throughput):
python3 ./scripts/ngspice_cuda_batch.py --ngspice ./install/bin/ngspice --jobs 4 \
  --preset moderate corner_tt.cir corner_ff.cir corner_ss.cir corner_sf.cir

# 5. Optional Path-Bounded Passive RCR Reducer (conserves C_tot to ~1e-14):
python3 ./bench/rcr_reduce.py input_pex.spice input_pex_rcr.spice \
  --r-short 0.5 --r-path-max 0.5 --tau-ps 0.5

# 6. Stock CPU KLU Comparison (exact same binary, 100% stock ngspice-47 stepping):
OMP_NUM_THREADS=8 NGSPICE_CUDSS=0 ./install/bin/ngspice -b your_pex_deck.cir
```

### Run the PDK-Free Benchmark Suite
```bash
OMP_NUM_THREADS=8 NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
# Add the 35.6k-eq large preset (~12 min CPU KLU vs. ~2.3–2.8 s GPU):
OMP_NUM_THREADS=8 PRESETS="schematic medium large" NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
```

---

## Architecture Overview

```text
  ngspice-47 KLU Wrapper (klusmp.c + cktload.c + acan.c + noisean.c)
  ─────────────────────────────────────────────────────────────────────────
  [1-Time Setup]
    • Zero-copy CSC(A) ──▶ cuDSS CSR(A^T) + CUDSS_SOLVE_MODE_TRANSPOSE (Nested Dissection)
    • Pre-stamp constant linear R+rshunt (d_Ax_Gconst) & C (d_Ax_Clin) onto GPU once; strip C==0
  [Per Newton-Raphson Transient Iteration (.tran)]
    • GPU Overlap     : Pre-assemble d_Ax_Gconst + ag0 * d_Ax_Clin concurrently with CPU load
    • CPU (1 OMP Reg) : Fused 8-wide AVX-512F BSIM4v5 (L1-B2) + CSR MOS gather (L0-B) + Chord check
    • GPU Linear Cap  : Linear-cap RHS & CAPtrunc 100% on GPU (L0-A)
    • Zero-Copy Solve : Compact NL delta only ──▶ Double-buffered d_x/d_x_prev:
                        (a) cuDSS REFACTOR+SOLVE, or
                        (b) Step-Weighted KCL-res CHORD + Tier L2-K Row-Weighted Stale-LU GMRES
                            (matrix-free CGS2 Arnoldi m<=6 on GPU, zero-CKTload in-place fallback)
                        ──▶ Fused GPU NIconvTest ──▶ D2H(x)
  [Broadband Small-Signal Sweeps (.ac & .noise)]
    • Affine Probe    : 2-endpoint Y(w_a), Y(w_b) + CSC column-norm check ──▶ VRAM Y_k = A0 + w_k*D
    • Complex UBatch  : CUDA_C_64F chunked cuDSS (TRANSPOSE forward .ac + NORMAL adjoint .noise)
                        + OpenMP zero-flicker RESnoise (general non-affine fallback for T-lines/NQS)
```

- **FP64 Mandatory**: Post-layout RC-PEX condition numbers routinely exceed `κ ~ 10⁸`; FP64 sparse LU is memory-bandwidth bound and achieves `~10⁻¹⁶` residual even on workstation GPUs.

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `NGSPICE_CUDSS` | `1` | Master switch (`1` = GPU cuDSS, `0` = stock CPU KLU) |
| `NGSPICE_CUDSS_PRESET` | `moderate` | Accuracy/speed preset: `conservative` (stock LTE/Newton), `moderate` (default), or `liberal` (fastest). Auto-disabled on `NGSPICE_CUDSS=0` or `N < MIN_N`. |
| `NGSPICE_CUDSS_MIN_N` | `5000` | Minimum matrix dimension `N` routed to GPU (smaller schematics stay on CPU) |
| `NGSPICE_CUDSS_AC` | `1` | Native GPU `CUDA_C_64F` Uniform-Batch solver for `.ac` & `.noise` (`0` = CPU KLU) |
| `NGSPICE_CUDSS_AC_BATCH` | `auto` | Max frequencies per VRAM UBatch chunk (auto-sized to 55% free VRAM, cap `256`) |
| `NGSPICE_CUDSS_RESMIN` | `1e-3` *(GPU)* / `0` *(CPU)* | Sub-mΩ stub guard on GPU when `N >= MIN_N` (`0` disables; lower/disable for PDN IR-drop or sense shunts) |

<details>
<summary><b>Additional Environment Variable Reference (38 Advanced Overrides)</b></summary>

Any explicit override below takes precedence over `NGSPICE_CUDSS_PRESET`:

| Variable | Default (`moderate`) | Description |
|---|---:|---|
| `NGSPICE_CUDSS_SMART_LTE` | `1` *(preset)* | Fixed-point LTE controller (`0` in `conservative`, `1` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_LTE_BAND` | `1.50` *(preset)* | DASSL/IDA timestep growth deadband inside `SMART_LTE=1` (`1.50` `mod`, `1.60` `lib`, `1.0` off) |
| `NGSPICE_CUDSS_GEAR_PRED` | `1` *(preset)* | Lagrange Gear-2 quadratic voltage predictor (`0` in `conservative`, `1` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_CHORD` | `2` *(preset)* | GPU KCL-residual-gated Chord-Newton (`0` in `conservative`, `2` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_GMRES` | `1` | Tier L2-K row-weighted matrix-free stale-LU Right-GMRES (`0` disables; runs exact-Newton Krylov in `conservative`) |
| `NGSPICE_CUDSS_GMRES_MAX` | `0` *(auto)* | Max GMRES Krylov dimension `m` (`0` = auto `1..6` from calibrated `R_est = T_refac / T_solve`) |
| `NGSPICE_CUDSS_GMRES_EXACT_RTOL` | `0.01` | Relative residual target for exact-Newton GMRES (`conservative` preset) |
| `NGSPICE_CUDSS_GMRES_BYPASS` | `-1` *(auto)* | `jtol`-bypass GMRES mode (`-1` = auto enabled when `R_est ≥ 7.0`; `0` = off; `1` = force on) |
| `NGSPICE_CUDSS_GMRES_KBAD` | `-1` *(auto)* | Max drifted nonlinear slots `n_jbad` eligible for `jtol`-bypass GMRES (`-1` = auto) |
| `NGSPICE_CUDSS_GMRES_STALL` | `0.70` | Early Arnoldi stall-abort residual reduction ratio (triggers zero-`CKTload` in-place fallback) |
| `NGSPICE_CUDSS_PIVOT_TYPE` | `0` *(preset)* | `0` = partial pivoting (`cons`/`mod`), `1` = `CUDSS_PIVOT_NONE` (`lib`, auto-fallback) |
| `NGSPICE_CUDSS_T1` | `1` | Tier-1 GPU linear R+C templates, compact NL upload, and OpenMP ConvTest/Trunc |
| `NGSPICE_CUDSS_ASYNC` | `1` | Fused single-stream async `Factor + Solve` (1 sync per NR iter) |
| `NGSPICE_CUDSS_T1_GPUCAP` | `1` | Tier L0-A GPU-resident linear capacitor RHS and `CAPtrunc` (`0` = CPU SoA) |
| `NGSPICE_CUDSS_T1_MOSGATHER` | `1` | Tier L0-B lock-free parallel CSR MOS gather into pinned `h_Ax_NL` |
| `NGSPICE_CUDSS_T1_OVERLAP` | `1` | Tier L0-C GPU linear-RC pre-assembly overlapped with CPU device load |
| `NGSPICE_NATIVE_POLYCAP` | `1` | Tier L0-D native `C(V)` polynomial capacitor lowering during parse |
| `NGSPICE_BSIM4_SIMD8` | `1` | Tier L1-B2 8-wide pure `AVX512F+FMA` `BSIM4v5` engine (`_VERIFY=1` diffs scalar) |
| `NGSPICE_CUDSS_GPU_NICONV` | `1` | Fused GPU `NIconvTest` + `isfinite` check consumed in O(1) on host (`0` = CPU scan) |
| `NGSPICE_CUDSS_ND_LEVELS` | `auto` | Nested Dissection levels (auto sets `11` for `15k ≤ N < 45k`, `12` for `45k ≤ N ≤ 100k`; `0` restores cuDSS auto) |
| `NGSPICE_CUDSS_AC_REFAC` | `1` | Use `CUDSS_PHASE_REFACTORIZATION` on multi-chunk `.ac`/`.noise` chunks `c >= 1` |
| `NGSPICE_CUDSS_AC_STATIC_EPS` | `0` | Opt-in `1e-15` static pivot epsilon in `.ac`/`.noise` (default `0` preserves low-frequency capacitive pivots) |
| `NGSPICE_CUDSS_CHORD_JTOL` | `0.60` *(0.80 `lib`)* | Chord relative Jacobian drift threshold |
| `NGSPICE_CUDSS_CHORD_JFLOOR` | `3e-5` | Chord conductance floor in Siemens |
| `NGSPICE_CUDSS_CHORD_VTOL` | `1e-7` *(5e-7 `lib`)* | Step-weighted Chord current threshold `\|ΔG\|·\|ΔV_iter\|` [A] (`iterno >= 2`) |
| `NGSPICE_CUDSS_CHORD_VTOL1` | `1e-8` *(5e-8 `lib`)* | Drift-weighted Chord current threshold `\|ΔG\|·\|V - V_fac\|` [A] (`iterno == 1`) |
| `NGSPICE_CUDSS_CHORD_DTOL` | `0.0` | Optional diagonal-scaled Chord threshold (`0` disables) |
| `NGSPICE_CUDSS_CHORD_AG0TOL` | `0.50` *(0.80 `lib`)* | Chord `ag0` timestep-ratio threshold |
| `NGSPICE_CUDSS_CHORD_MAX` | `12` *(16 `lib`)* | Max consecutive Chord skips before forced refactor |
| `NGSPICE_CUDSS_CHORD_MAXIT` | `8` | Max NR iteration index eligible for Chord skip |
| `NGSPICE_CUDSS_CHORD_RTOL` | `1.0` | Normalized GPU KCL residual gate threshold |
| `NGSPICE_CUDSS_CHORD_STALL_RES` | `100.0` | Stall-refactor trigger on normalized GPU KCL residual (`iterno >= 2`) |
| `NGSPICE_CUDSS_ALG` | `default` | Reordering: `default` (Nested Dissection), `nd`, `amd`, `btf`, `colamd` |
| `NGSPICE_CUDSS_DEVICE` | `0` | CUDA GPU index |
| `NGSPICE_CUDSS_DET` | `0` | `1` for bit-deterministic cuDSS execution |
| `NGSPICE_CUDSS_IR` | `0` | Optional iterative refinement steps |
| `NGSPICE_CUDSS_STATIC_EPS` | `1` *(0 `lib`)* | `1e-15` static pivot epsilon for ideal voltage sources (auto-disabled under `PIVOT_NONE`) |
| `NGSPICE_CUDSS_VERBOSE` | `1` | Print GPU init, active preset, fill-in, RESMIN, and summary counters |
| `NGSPICE_CUDSS_CHECK_RES` | `0` | Compute `\|\|Ax-b\|\|/\|\|b\|\|` on first 5 solves |
| `NGSPICE_CUDSS_PROFILE` | `0` | Collect per-stage CUDA event timings |
| `NGSPICE_CUDSS_JIT_CACHE` | *(unset)* | Directory for cuDSS kernel JIT cache |

</details>

---

## Repository Structure

```text
ngspice-cuda/
├── src/
│   ├── cudss_klu_hook.h          # cuDSS FP64 real + CUDA_C_64F UBatch backend, Tier-1/L0/L2/L2-K GMRES engine
│   ├── cudss_t1_kernels.cu       # CUDA kernels: linear-RC, GPU cap RHS/trunc, Chord/GMRES, NIconv, affine UBatch
│   └── b4v5_simd8.cpp            # Tier L1-B2: 8-wide pure AVX-512F+FMA BSIM4v5 (runtime CPUID guarded)
├── patches/
│   └── ngspice-47-cuda-cudss.patch  # Unified patch against upstream ngspice-47 (37 modified files)
├── scripts/
│   ├── build_ngspice_cuda.sh     # Automated fetch, patch, compile (cu12/cu13 auto-detect), and install
│   └── ngspice_cuda_batch.py     # Concurrent 1-GPU multi-corner / Monte-Carlo batch runner (auto OMP + JIT cache)
├── bench/
│   ├── gen_pex_bench.py          # Zero-PDK CMOS + 3D R+C+CC PEX netlist generator
│   ├── run_bench.sh              # End-to-end CPU KLU vs. GPU cuDSS benchmark & accuracy verifier
│   ├── verify_waveforms.py       # Uniform-grid waveform max/RMS diff checker
│   ├── rcr_reduce.py             # Path-bounded passive RCR netlist reducer (conserves C_tot)
│   └── asap7_osdi/               # Reproducible ASAP7 7nm FinFET (BSIM-CMG 107.0 OSDI) suite
├── examples/
│   └── noise_ubatch/             # Standalone CUDA_C_64F Uniform-Batch .noise reference prototype
├── docs/
│   └── ROADMAP.md                # Phased development roadmap (v0.1 → v1.0)
└── LICENSE                       # Modified BSD 3-Clause (matching ngspice)
```

---

## Roadmap & License

See [docs/ROADMAP.md](docs/ROADMAP.md) for the completed Phase 0–3B milestones (`v0.1` → `v0.7`) and upcoming Phase 3C/4 targets (GPU-resident analytical FP64 compact models, VRAM-resident NR loop, and OpenVAF/OSDI → NVPTX).

- **License**: Modified BSD 3-Clause (matching upstream `ngspice`). NVIDIA `cuDSS` and CUDA Toolkit are external dependencies not redistributed here.
- **Acknowledgements**: Built on [ngspice-47](https://ngspice.sourceforge.io/), [SuiteSparse KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse), and [NVIDIA cuDSS](https://developer.nvidia.com/cudss).
