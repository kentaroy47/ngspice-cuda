# ngspice-cuda

**Up to 209× Faster Large R+C+CC PEX Transient (and 59× Native `.ac` / `.noise`) in `ngspice` via FP64 CUDA `cuDSS`**

*大規模 R+C+CC ポストレイアウト PEX 過渡解析を CUDA（FP64）で最大 209 倍（ネイティブ `.ac` / `.noise` は最大 59 倍）高速化する ngspice パッチセット*

`ngspice-cuda` is a drop-in CUDA sparse direct solver backend and host-overhead patchset for mainline [ngspice-47](https://ngspice.sourceforge.io/). It keeps `ngspice`'s exact analytical compact models (`BSIM4`, `OSDI`, `XSPICE`) untouched while offloading sparse LU factorization, linear passive `R`/`C` assembly, and broadband `.ac` / `.noise` frequency sweeps of large post-layout parasitic networks to NVIDIA GPUs in IEEE-754 **FP64**.

**What's New in v0.6 (Native GPU `.ac`/`.noise` + Unified `conservative` / `moderate` / `liberal` Presets):**
- **Native Integrated GPU `.ac` & `.noise` (`CUDA_C_64F` Uniform-Batch)**: Standard `.ac` and `.noise` decks with `.option klu` now run directly on GPU in FP64 (`Y(ω) = A₀ + ωD` 2-endpoint + CSC column-norm affine builder in VRAM, zero-copy `CSC(Y) → CSR(Yᵀ)` with `TRANSPOSE` forward `.ac` and `NORMAL` unconjugated adjoint `.noise`, VRAM-safe auto-chunking with OOM shrink-and-retry, multi-chunk `REFACTORIZATION`, and OpenMP zero-flicker `RESnoise`). Also fixes upstream KLU `SMPcaSolve` (`klu_z_tsolve`) and `rshunt` complex binding so native KLU `.noise` works even in **non-CUDA builds**.
- **Unified Accuracy Presets (`NGSPICE_CUDSS_PRESET=conservative | moderate | liberal`)**: Defaults to **`moderate`** (`SMART_LTE=1` with `LTE_BAND=1.50` + Lagrange `GEAR_PRED=1` + GPU KCL-residual-gated step-weighted `CHORD=2` + partial pivoting `PIVOT_TYPE=0`) — eliminating multi-flag incantations and aligning all default numbers to one reproducible profile. Automatically stays 100% OFF on `NGSPICE_CUDSS=0`, `.option sparse`, and small schematics (`N < NGSPICE_CUDSS_MIN_N`).
- **Carbon Review Hardened**: Fixed KLU collapsed-node `KLUmatrixNrhs` allocation sizing, `CUDSS_in_dctran` isolation of pseudo-transient `optran` DC OP from GPU cap/Chord state, `DEVbindCSCComplexToReal` cleanup on all `.ac`/`.noise` early/pause exits, `OSDI` `CKTstate1 → CKTstate0` sync under `GEAR_PRED`, and `alter` nonlinear-capacitor slot marking.

---

> ### Honest Scope: Read This First
>
> **Small pre-layout schematics do NOT get faster on GPU.** Below a few thousand nodes, CPU KLU fits in L2/L3 cache (`0.03–0.5 ms/iter`), so GPU launch overhead makes them slower if forced. By default (`NGSPICE_CUDSS_MIN_N=5000`), `ngspice-cuda` **automatically keeps small schematics on CPU KLU** (with 100% stock `ngspice-47` stepping) and routes only large post-layout **R+C+CC PEX** matrices (tens of thousands to >1M nodes, where CPU KLU takes 85%–99% of runtime) to the GPU.

---

## Benchmarks at a Glance (Default `moderate` Preset)

Hardware: **Ada** = Xeon w5-3535X + 1× RTX 6000 Ada 48 GB; **Blackwell (BW)** = Xeon 6511P + 1× RTX PRO 6000 Blackwell Max-Q 96 GB (300 W); **CPU Ref** = AMD EPYC server running stock `ngspice-47` (`NGSPICE_CUDSS=0`, KLU 1T). All GPU runs below use **1 single GPU with default `NGSPICE_CUDSS=1` (`preset=moderate`, zero extra flags)** unless noted.

| Benchmark (Extraction Level) | Matrix Size (`N`) | CPU `ngspice` KLU | **1× GPU `ngspice-cuda` v0.6** | **Speedup vs. CPU KLU** | Accuracy |
|---|---:|---:|---:|---:|---|
| **Pre-layout Schematic** *(PDK-free, R=0)* | `839` | **`0.75 s`** | `1.50 s` *(forced)* | **`0.50×`** *(auto CPU)* | `RMS = 0.28 mV` (`cons`) |
| **PDK-Free RC-PEX `large` (`.tran`)** *(`bench/run_bench.sh`)* | `35.6k` | `729 s` / `758 s` | **`3.49 s`** *(Ada)* / **`4.07 s`** *(BW)* | **`209×`** *(Ada)* / **`186×`** *(BW)* | `RMS = 4.2 mV` *(edge)*; Chord vs. Newton `6.7 µV` |
| **PDK-Free RC-PEX `large` (`.ac` / `.noise`, `F=201`)** | `35.6k` | `284 s` / `285 s` | **`4.74 s`** / **`4.86 s`** *(Ada GPU)* | **`60×`** / **`59×`** *(sweep)* | `.noise` `max_rel ≤ 9.3e-9` (`INTNOIZ 1.1e-9`) |
| **ASAP7 7nm FinFET (`BSIM-CMG` OSDI, `med` / `xl`)** | `14.2k` / `60.4k` | `198.3 s` / *>3 h est.* | **`1.50 s`** / **`7.81 s`** *(BW)* | **`132×`** *(med)* / *scaling* | `RMS = 2.86 mV` *(edge)*; `.ac`/`.noise` `≤ 9.9e-9` |
| **SKY130 15-Level SC-DSM** *(Full R+C+CC, 10 ns)* | `53.8k` | `1,045 s` | **`5.79 s`** *(Ada)* | **`181×`** *(`12.8×` vs. 8T Comm.)* | **`mean RMS = 0.056 mV`** (`max 0.27 mV` vs. `cons`) |
| **SKY130 11-bit SAR — Design 1** *(Full R+C+CC, 256-pt FFT)* | `38.3k` | `~48–90 h` *(est.\*)* | **`43.3 min`** *(Unmod)* / **`32.1 min`** *(RCR)* | **`~67–124×`** / **`~90–168×`** | **`255/256`** *(Unmod)* / **`256/256` ≤ 1 LSB** *(RCR)* |
| **SKY130 11-bit SAR — Design 2** *(63.8 dB, 256-pt FFT)* | `33.5k` | `~8.1 h` *(est.\*)* | **`40.2 min`** *(Unmod)* / **`30.8 min`** *(RCR)* | **`~12.1×`** / **`~15.9×`** | **`256/256` ≤ 1 LSB** (`63.54` / `63.66` vs. `63.78 dB`) |
| **Sub-100 nm Coupling Tile / Full Macro** *(Full R+C+CC)* | `26.2k` / **`1.31M`** | `1,288 s` / *>10 h est.* | `12.3 s` / `7m 44s` *(`cons`, 4.6 GB)* | **`105×`** *(26k, `cons`)* | `0.3–2.2 mV` RMS vs. Comm. |

---

## Accuracy Presets (`NGSPICE_CUDSS_PRESET`)

Set `NGSPICE_CUDSS_PRESET=conservative | moderate | liberal` (individual env vars always override the preset; automatically disabled on `NGSPICE_CUDSS=0` or `N < MIN_N`):

| Preset | Solver Profile | `large` 35.6k (Ada / BW) | SKY130 DSM 53.8k (Ada) | ASAP7 7nm `med` (BW) | Accuracy Summary |
|---|---|---:|---:|---:|---|
| **`conservative`** | Stock LTE, exact Newton (`CHORD=0`), partial pivoting | `10.59 s` (`69×`) / `12.15 s` (`62×`) | `11.95 s` (`87×`) | `3.21 s` (`62×`) | Exact stock timestep grid & Newton (`nV–0.4 mV` vs. CPU KLU) |
| **`moderate`** *(Default)* | `SMART_LTE` (`LTE_BAND=1.50`), `GEAR_PRED=1`, KCL-res `CHORD=2`, partial pivoting | **`3.49 s` (`209×`) / `4.07 s` (`186×`)** | **`5.79 s` (`181×`)** | **`1.50 s` (`132×`)** | DSM `mean RMS 0.056 mV`; SAR `256/256 ≤ 1 LSB` (`ΔENOB ≤ 0.04 bit`), `singular = 0` |
| **`liberal`** | `SMART_LTE` (`LTE_BAND=1.60`), `GEAR_PRED=1`, looser `CHORD=2`, `PIVOT_NONE` (auto-fallback) | **`2.78 s` (`262×`) / `3.24 s` (`234×`)** | **`5.38 s` (`194×`)** | **`1.33 s` (`149×`)** | DSM `mean RMS 0.052 mV`; SAR 5-cyc `5/5 ≤ 1 LSB`; fast bring-up & pre-screens |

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
| **`schematic`** *(R=0)* | `839` / `5.3k` | `4.4k → 7.3k` | **`1.12 s`** / **`0.75 s`** | `1.84 s` / `1.50 s` *(forced)* | **`0.61×` / `0.50×`** *(auto CPU)* | `RMS 0.28 mV` (`cons`) |
| **`medium`** *(R+C+CC)* | `14.1k` / `101k` | `1.62M → 1.49M` | `97.1 s` / `102.6 s` | — / **`1.57 s`** *(BW)* | **`65.4×`** *(BW)* | `4.44 s` (`cons`) / `1.39 s` (`lib`, `74×`) |
| **`large`** *(R+C+CC)* | `35.6k` / `265k` | `7.00M → 6.46M` | `729.3 s` / `757.9 s` | **`3.49 s`** *(Ada)* / **`4.07 s`** *(BW)* | **`209×`** *(Ada)* / **`186×`** *(BW)* | `10.59 s` / `12.15 s` (`cons`) • **`2.78 s` (`262×`) / `3.24 s` (`234×`)** (`lib`) |

</details>

<details>
<summary><b>2. Open-Source ASAP7 7nm FinFET (<code>BSIM-CMG 107.0</code> OSDI — <code>bench/asap7_osdi/</code>)</b></summary>

Reproducible 7nm FinFET (`VDD = 0.70 V`, `Lg = 20 nm`, StrongARM dynamic comparators + active chains + 3D `R+C+CC` mesh via OpenVAF / OSDI on 1× Blackwell Max-Q, 4T OpenMP, `reltol=1e-4`, Gear — zero proprietary PDKs):

| Preset | `N` / `lu_nnz` | FinFETs (`nnz_nl` OSDI) | CPU KLU (`NGSPICE_CUDSS=0`) | **GPU `moderate` (Default)** | **Speedup (`moderate`)** | Notes / Accuracy |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `209` / `1.3k` | `86` (`99.5%`) | **`0.208 s`** | `0.745 s` *(forced)* | **`0.28×`** *(auto CPU)* | `RMS = 13.3 µV` (`cons`) / `4.0 mV` (`mod`, `0.000000 V` end) |
| **`small`** *(R+C+CC)* | `6.7k` / `0.61M` | `108` (`4.5%`) | `58.54 s` | **`1.09 s`** | **`53.5×`** | `64.4%` Chord skip, `singular = 0` |
| **`medium`** *(R+C+CC)* | `14.2k` / `1.49M` | `108` (`2.1%`) | `198.30 s` | **`1.50 s`** | **`132×`** | `cons`: `3.21 s` (`62×`, `1.02 µV`); `lib`: `1.33 s` (`149×`); `.ac`/`.noise` `≤ 9.9e-9` |
| **`large`** *(R+C+CC)* | `35.9k` / `6.20M` | `184` (`1.4%`) | *>1 h est.* | **`4.13 s`** | *GPU scaling* | `64.1%` Chord skip, StrongARM `0.700/0.000 V` (`PASS`) |
| **`xlarge`** *(R+C+CC)* | `60.4k` / `11.97M` | `260` (`1.2%`) | *>3 h est.* | **`7.81 s`** | *GPU scaling* | `61.5%` Chord skip, StrongARM `0.700/0.000 V` (`PASS`) |

Run with: `bash bench/asap7_osdi/setup_asap7_osdi.sh && NGSPICE_BIN=./install/bin/ngspice bash bench/asap7_osdi/run_asap7_bench.sh` (see [bench/asap7_osdi/README.md](bench/asap7_osdi/README.md)).

</details>

<details>
<summary><b>3. Additional SKY130 Mixed-Signal PEX Circuits (15-Level DSM, PLL, C-only, 1,024-pt FFT)</b></summary>

| Circuit & Extraction Level | `N` / `nnz(A)` | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (1× Ada) | **Tran Speedup** | Accuracy / Notes |
|---|---:|---:|---:|---:|---|
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ns)* | `53.8k` / `780k` | `1,045.0 s` *(EPYC)* | **`5.79 s`** *(`moderate`)* / `11.95 s` *(`cons`)* | **`181×`** *(`87×` `cons`)* | `moderate` vs. `cons`: **`mean RMS = 0.056 mV`** (`max 0.27 mV`); `cons` `≤ 9.2 nV` vs. KLU |
| **11-bit SAR — PEX (R+C+CC)** *(200 ns, `reltol=1e-4`)* | `38.3k` / `191k` | `~1,207 s` *(iter-scaled)* | `41.0 s` *(`cons`)* | **`~29.4×`** *(`cons`)* | **0 LSB** (`951 == 951`), edge `Δ = 7.4 ps` |
| **11-bit SAR — PEX (R+C+CC)** *(1,024-pt FFT, 1,025 cyc)* | `38.3k` / `191k` | `~18.7 days` *(est.)* | `8.45 h` *(v0.2 `cons`)* | **`~53×`** | `ENOB = 9.018 bit` (`Δ = -0.029 bit`), `singular = 0` |
| **800 MHz Integer-N PLL — PEX (R+C+CC)** *(200 ns, low-fill)* | `34.8k` / `166k` | `257.4 s` *(EPYC)* | `39.9 s` *(`cons`)* | **`6.45×`** | `max\|dV\| ≤ 5.0 nV`, `OUT RMS = 0.58 nV` |
| **11-bit SAR — PEX (C-only)** *(200 ns, `reltol=1e-3`)* | `11.1k` / `75k` | `27.3 s` | `12.1 s` *(`cons`)* | **`2.26×`** | **0 LSB**, `RMS = 62.7 µV` |
| **SC-DSM — Pre-layout Schematics** *(`977` / `12.3k` eqs)* | `1.0k` / `12.3k` | `162 s` / `148 s` | `288 s` *(forced)* / `141 s` | `0.56×` / `1.05×` | Load-bound (stays on CPU for small `N`) |

*Speedup scales directly with LU fill-in (`lu_nnz`): low-fill tree PEX (`405k–517k`) yields `6.5×–16×`, while dense R+C+CC meshes (`1.5M–7.0M`) yield `65×–209×`.*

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

# 4. Optional Path-Bounded Passive RCR Reducer (conserves C_tot to ~1e-14):
python3 ./bench/rcr_reduce.py input_pex.spice input_pex_rcr.spice \
  --r-short 0.5 --r-path-max 0.5 --tau-ps 0.5

# 5. Stock CPU KLU Comparison (exact same binary, 100% stock ngspice-47 stepping):
OMP_NUM_THREADS=8 NGSPICE_CUDSS=0 ./install/bin/ngspice -b your_pex_deck.cir
```

### Run the PDK-Free Benchmark Suite
```bash
OMP_NUM_THREADS=8 NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
# Add the 35.6k-eq large preset (~12 min CPU KLU vs. ~3.5–4.1 s GPU):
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
    • Zero-Copy Solve : Compact NL delta only ──▶ Double-buffered d_x/d_x_prev cuDSS REFACTOR (or
                        Step-Weighted KCL-res CHORD) ──▶ SOLVE ──▶ Fused GPU NIconvTest ──▶ D2H(x)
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
<summary><b>Additional Environment Variable Reference (32 Advanced Overrides)</b></summary>

Any explicit override below takes precedence over `NGSPICE_CUDSS_PRESET`:

| Variable | Default (`moderate`) | Description |
|---|---:|---|
| `NGSPICE_CUDSS_SMART_LTE` | `1` *(preset)* | Fixed-point LTE controller (`0` in `conservative`, `1` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_LTE_BAND` | `1.50` *(preset)* | DASSL/IDA timestep growth deadband inside `SMART_LTE=1` (`1.50` `mod`, `1.60` `lib`, `1.0` off) |
| `NGSPICE_CUDSS_GEAR_PRED` | `1` *(preset)* | Lagrange Gear-2 quadratic voltage predictor (`0` in `conservative`, `1` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_CHORD` | `2` *(preset)* | GPU KCL-residual-gated Chord-Newton (`0` in `conservative`, `2` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_PIVOT_TYPE` | `0` *(preset)* | `0` = partial pivoting (`cons`/`mod`), `1` = `CUDSS_PIVOT_NONE` (`lib`, auto-fallback) |
| `NGSPICE_CUDSS_T1` | `1` | Tier-1 GPU linear R+C templates, compact NL upload, and OpenMP ConvTest/Trunc |
| `NGSPICE_CUDSS_ASYNC` | `1` | Fused single-stream async `Factor + Solve` (1 sync per NR iter) |
| `NGSPICE_CUDSS_T1_GPUCAP` | `1` | Tier L0-A GPU-resident linear capacitor RHS and `CAPtrunc` (`0` = CPU SoA) |
| `NGSPICE_CUDSS_T1_MOSGATHER` | `1` | Tier L0-B lock-free parallel CSR MOS gather into pinned `h_Ax_NL` |
| `NGSPICE_CUDSS_T1_OVERLAP` | `1` | Tier L0-C GPU linear-RC pre-assembly overlapped with CPU device load |
| `NGSPICE_NATIVE_POLYCAP` | `1` | Tier L0-D native `C(V)` polynomial capacitor lowering during parse |
| `NGSPICE_BSIM4_SIMD8` | `1` | Tier L1-B2 8-wide pure `AVX512F+FMA` `BSIM4v5` engine (`_VERIFY=1` diffs scalar) |
| `NGSPICE_CUDSS_GPU_NICONV` | `1` | Fused GPU `NIconvTest` + `isfinite` check consumed in O(1) on host (`0` = CPU scan) |
| `NGSPICE_CUDSS_ND_LEVELS` | `auto` | Nested Dissection levels (auto sets `12` [or `11` for dense `15k–25k`] for `15k <= N <= 100k`; `0` restores cuDSS auto) |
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
│   ├── cudss_klu_hook.h          # cuDSS FP64 real + CUDA_C_64F UBatch backend, Tier-1/L0/L2 engine
│   ├── cudss_t1_kernels.cu       # CUDA kernels: linear-RC, GPU cap RHS/trunc, Chord, NIconv, affine UBatch
│   └── b4v5_simd8.cpp            # Tier L1-B2: 8-wide pure AVX-512F+FMA BSIM4v5 (runtime CPUID guarded)
├── patches/
│   └── ngspice-47-cuda-cudss.patch  # Unified patch against upstream ngspice-47 (37 modified files)
├── scripts/
│   └── build_ngspice_cuda.sh     # Automated fetch, patch, compile (cu12/cu13 auto-detect), and install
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

See [docs/ROADMAP.md](docs/ROADMAP.md) for the completed Phase 0–3A milestones (`v0.1` → `v0.6`) and upcoming Phase 3B/3C targets (Multi-Corner / Monte-Carlo Uniform-Batch daemon and GPU-resident analytical FP64 compact models).

- **License**: Modified BSD 3-Clause (matching upstream `ngspice`). NVIDIA `cuDSS` and CUDA Toolkit are external dependencies not redistributed here.
- **Acknowledgements**: Built on [ngspice-47](https://ngspice.sourceforge.io/), [SuiteSparse KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse), and [NVIDIA cuDSS](https://developer.nvidia.com/cudss).
