# ngspice-cuda

**v1.0.0 — Up to 363× Faster Large R+C+CC PEX Transient, 59× Native `.ac`/`.noise`, and 40× Faster PDK Netlist Loading in `ngspice` via FP64 CUDA `cuDSS`**

*大規模 R+C+CC ポストレイアウト PEX 過渡解析を CUDA（FP64）で最大 363 倍（ネイティブ `.ac` / `.noise` 最大 59 倍、PDK ネットリスト読込 40 倍）高速化する ngspice パッチセット（v1.0.0）*

`ngspice-cuda` is a drop-in CUDA sparse direct solver backend and frontend/host-overhead patchset for mainline [ngspice-47](https://ngspice.sourceforge.io/). It keeps `ngspice`'s exact analytical compact models (`BSIM4`, `OSDI`, `XSPICE`) untouched while offloading sparse LU factorization, DC-exact Elmore-bounded in-memory passive RC condensation, cached incremental Woodbury + matrix-free stale-LU Krylov Newton acceleration, linear passive `R`/`C` assembly, and broadband `.ac` / `.noise` frequency sweeps of large post-layout parasitic networks to NVIDIA GPUs in IEEE-754 **FP64**.

**What's New in v1.0.0 (Production Release — 40× PDK Frontend, 2–3.5× Faster OSDI, Unmodified 1-GPU 256-pt SAR Milestone):**
- **40× Faster PDK Netlist Loading & 12.6×–26× Faster Multi-Bin Parsing (`inpcom.c`, `subckt.c`, `inp.c`)**: Lazy `.lib` section `.include` expansion (with ngspice-exact comment/quote stripping and line-1 `+` continuation stitching), $O(1)$ `NGHASHPTR` tokenizer in `inp_quote_params()`, $O(1)$ `add_to_sourcepath` + stock-precedence POSIX `stat()` fast-path, and post-`.if`/post-`numparam` multi-bin `.model` deduplication slash **SKY130 15-Level DSM (`53.8k`, 10 ns) total end-to-end wall time `6.89×` (`93.0 s → 13.5 s`)** (`load 70.8 → 1.79 s`, `subckt 12.65 → 2.39 s`, `parse 10.40 → 0.83 s`, **`0.0000 mV`** dedup parity) and **SKY130 SAR setup `10×` (`~24 s → 2.4–2.7 s`)**. Fully preserves `tt`/`ff`/`ss` corners, `.if`/`.else` branches, and Monte Carlo `AGAUSS` mismatch, and auto-disables on `altermod` (or `NGSPICE_CUDSS_DEDUP_MODELS=0`).
- **Fresh Single-GPU Continuous Unmodified 256-Cycle SAR ADC FFTs (Zero External Scripts, Pure `NGSPICE_CUDSS=1`)**: With built-in DC-exact in-memory RCR (`r_short=0, tau=0.5 ps`) + L2-W Woodbury + `v1.0` frontend, **100% unmodified PEX netlists on 1× RTX 6000 Ada** now run **Design 1 (`N=38.3k`) in `32.98 min`** (`-23.9%` vs. v0.5 unmodified, **`1.36×` faster** than 16T Commercial High-Perf `44.9 min`, **`256/256 (100.0%) ≤ 1 LSB`**, `RMS 0.204 LSB`, `max 0.50 LSB`) and **Design 2 (`N=33.5k`, 63.8 dB) in `34.67 min`** (`-13.8%` vs. v0.5 unmodified, **`3.03×` faster** than 16T Commercial Signoff `104.9 min`, **`240/256` exact, `256/256 (100.0%) ≤ 1 LSB`**, `63.46` vs. `63.78 dB`, `SFDR 76.25` vs. `76.34 dB`, `singular = 0`).
- **1.56×–3.45× Faster OSDI / FinFET Device Load (`osdiload.c`, `osditrunc.c`, `cktload.c`)**: Replaces linked-list `#pragma omp task` overhead with generation-keyed flat arrays under `#pragma omp parallel for` and per-instance `MODEINITPRED` `num_states` seeding, speeding up **ASAP7 7nm FinFET (`BSIM-CMG 107.0` OSDI)** transient runtime across all sizes on Blackwell (`small 0.85 s [-19.2%, 69× vs. CPU]`, `medium 1.24 s [-11.6%, 160× vs. CPU]`, `large 2.77 s [-9.1%]`, `xlarge 4.35 s [-7.5%, load 1.75×]`, `≤ 0.6 µV` parity vs. v0.9).
- **Solver Polish, Self-Contained Automated Verification (`bench/run_v1_tests.sh`), & Carbon Audit**: Eliminates unnecessary exact-Newton escalation on `fetlim`/`pnjlim`-limited intermediate steps (`dsm_cons 9.39 → 7.04 s` [`-25%`], `0.0001 mV` mean RMS), adds compact non-RCR RHS zeroing (`SMPluFac −20%`), adds `bench/run_v1_tests.sh` + [CHANGELOG.md](CHANGELOG.md), and passed a full 11-item Carbon P0/P1/P2 audit and 3-platform verification (Ada, Blackwell `x86-64-v3`, and stock non-CUDA CPU KLU incl. `--disable-openmp`).

---

> ### Honest Scope: Read This First
>
> **Small pre-layout schematics do NOT get faster on GPU.** Below a few thousand nodes, CPU KLU fits in L2/L3 cache (`0.03–0.5 ms/iter`), so GPU launch overhead makes them slower if forced. By default (`NGSPICE_CUDSS_MIN_N=5000`), `ngspice-cuda` **automatically keeps small schematics on CPU KLU** (with 100% stock `ngspice-47` stepping) and routes only large post-layout **R+C+CC PEX** matrices (tens of thousands to >1M nodes, where CPU KLU takes 85%–99% of runtime) to the GPU.

---

## Benchmarks at a Glance (Default `moderate` Preset)

Hardware: **Ada** = Xeon w5-3535X + 1× RTX 6000 Ada 48 GB; **Blackwell (BW)** = Xeon 6511P + 1× RTX PRO 6000 Blackwell Max-Q 96 GB (300 W); **CPU Ref** = AMD EPYC server running stock `ngspice-47` (`NGSPICE_CUDSS=0`, KLU 1T). All GPU runs below use **1 single GPU with default `NGSPICE_CUDSS=1` (`preset=moderate`, zero extra flags)** unless noted.

| Benchmark (Extraction Level) | Matrix Size (`N`) | CPU `ngspice` KLU | **1× GPU `ngspice-cuda` v1.0.0** | **Speedup vs. CPU KLU** | Accuracy / E2E Highlight |
|---|---:|---:|---:|---:|---|
| **Pre-layout Schematic** *(PDK-free, R=0)* | `839` | **`0.78 s`** | `1.83 s` *(forced)* | **`0.42×`** *(auto CPU)* | `RMS = 0.28 mV` (`cons`) |
| **PDK-Free RC-PEX `large` (`.tran`)** *(`bench/run_bench.sh`)* | `35.6k` | `729 s` / `758 s` | **`2.01 s`** *(Ada)* / **`2.54 s`** *(BW)* | **`363×`** *(Ada)* / **`298×`** *(BW)* | `lib` **`1.86 s` (`392×`)** Ada / **`2.36 s` (`321×`)** BW; `cons` **`17.0 µV`** |
| **PDK-Free RC-PEX `large` (`.ac` / `.noise`, `F=201`)** | `35.6k` | `284 s` / `285 s` | **`4.74 s`** / **`4.86 s`** *(Ada GPU)* | **`60×`** / **`59×`** *(sweep)* | `.noise` `max_rel ≤ 9.3e-9` (`INTNOIZ 1.1e-9`) |
| **ASAP7 7nm FinFET (`BSIM-CMG` OSDI, `med` / `xl`)** | `14.2k` / `60.4k` | `198.3 s` / *>3 h est.* | **`1.24 s`** / **`4.35 s`** *(BW)* | **`160×`** *(med)* / *`1.80×` vs v0.6 xl* | OSDI load **`1.75×–3.45×`** faster; **`≤ 0.6 µV`** vs v0.9 (`xl`/`lg`/`sm`) |
| **SKY130 15-Level SC-DSM** *(Full R+C+CC, 10 ns)* | `53.8k → 48.8k` | `1,045 s` | **`4.77 s` tran / `13.5 s` E2E** *(Ada)* | **`219×` tran** *(`6.9×` E2E vs v0.9!)* | **`mean RMS = 0.056 mV`**; load `40×` (`70.8→1.8s`), `cons` **`7.04 s`** (`0.0001 mV`) |
| **SKY130 11-bit SAR — Design 1** *(Full R+C+CC, 256-pt Unmod)* | `38.3k → 28.7k` | `~48–90 h` *(est.\*)* | **`32.98 min`** *(100% Unmod, 1 GPU)* | **`~88–163×`** *(`1.36×` vs 16T Comm.)* | **`256/256 (100%) ≤ 1 LSB`**, `RMS 0.204 LSB`, `ΔENOB -0.030 b`, setup `2.7 s` |
| **SKY130 11-bit SAR — Design 2** *(63.8 dB, 256-pt Unmod)* | `33.5k → 23.1k` | `~8.1 h` *(est.\*)* | **`34.67 min`** *(100% Unmod, 1 GPU)* | **`~14.1×`** *(`3.03×` vs 16T Signoff)* | **`240/256` exact, `256/256 ≤ 1 LSB`**, **`63.46` vs `63.78 dB`**, setup `2.4 s` |
| **Sub-100 nm Coupling Tile / Full Macro** *(Full R+C+CC)* | `26.2k` / **`1.31M`** | `1,288 s` / *>10 h est.* | `12.3 s` / `7m 44s` *(`cons`, 4.6 GB)* | **`105×`** *(26k, `cons`)* | `0.3–2.2 mV` RMS vs. Comm. |

---

## Accuracy Presets (`NGSPICE_CUDSS_PRESET`)

Set `NGSPICE_CUDSS_PRESET=conservative | moderate | liberal` (individual env vars always override the preset; automatically disabled on `NGSPICE_CUDSS=0` or `N < MIN_N`):

| Preset | Solver Profile | `large` 35.6k (Ada / BW) | SKY130 DSM 53.8k (Ada) | ASAP7 7nm `med` / `xl` (BW) | Accuracy Summary |
|---|---|---:|---:|---:|---|
| **`conservative`** | Stock LTE, exact Newton (`CHORD=0`), **RCR OFF**, Exact L2-W Woodbury & L2-K GMRES, partial pivoting | **`4.30 s` (`170×`) / `5.23 s` (`145×`)** | **`7.04 s` (`148×`, `15.7 s` E2E)** | **`2.25 s` (`88×`) / `8.44 s`** | Exact stock timestep grid & Newton (**`0.0001 mV`** DSM, **`17.0 µV`** `large`) |
| **`moderate`** *(Default)* | `SMART_LTE` (`LTE_BAND=1.50`), `GEAR_PRED=1`, KCL-res `CHORD=2` + L2-W/L2-K, **In-Memory RCR (`r_short=0` DC-exact, `tau=0.5 ps`)**, auto-recovered `PIVOT_NONE` + `MULTIBLOCK` (`nz ≥ 180k`) | **`2.01 s` (`363×`) / `2.54 s` (`298×`)** | **`4.77 s` (`219×`, `13.5 s` E2E)** | **`1.24 s` (`160×`) / `4.35 s`** | DSM `mean RMS 0.056 mV`; SAR 256-pt Unmod **`256/256 ≤ 1 LSB`** (D1 & D2), `singular = 0` |
| **`liberal`** | `SMART_LTE` (`LTE_BAND=1.60`), `GEAR_PRED=1`, looser `CHORD=2` + L2-W/L2-K, **In-Memory RCR (`r_short=0.02 Ω, r_path=0.05 Ω, tau=1 ps`)**, auto-recovered `PIVOT_NONE` + `MULTIBLOCK` | **`1.86 s` (`392×`) / `2.36 s` (`321×`)** | **`4.78 s` (`219×`, `13.3 s` E2E)** | **`1.20 s` (`166×`) / `4.30 s`** | DSM `mean RMS 0.054 mV`; SAR 5-cyc **`5/5 ≤ 1 LSB`** (D1 & D2); fastest bring-up |

---

## Single-GPU Continuous 256-pt ADC FFT vs. 16-Thread Commercial SPICE

All runs below are **single-GPU continuous transients (zero chunking)** on 1× RTX 6000 Ada (`OMP_NUM_THREADS=16`, `0` commercial licenses) compared against 16-thread Commercial Parallel SPICE on EPYC (`KBIN = 7`, `fin = 140 kHz`, `FS = 5.12 MHz`, `method=gear`). In **v1.0.0**, **100% unmodified PEX netlists** with zero external scripts (`NGSPICE_CUDSS=1`, default `moderate` preset) beat 16-thread Commercial High-Perf SPICE on both designs:

| SKY130 11-bit SAR PEX Design | Solver Configuration | Wall Time | **vs. CPU `ngspice` (est.\*)** | **vs. 16T Commercial** | **SNDR / ENOB** | Cycle Match vs. 16T Golden (256 cyc) |
|---|---|---:|---:|---:|---|---|
| **Design 1** *(Dense R+C+CC, `N=38.3k`, `lu_nnz=739k→565k`)* | Commercial 16T Std (`runlvl=3`) | `187.7 min` | `~15–29×` | `0.24×` | `50.82 dB` / `8.15 bit` | `202/256` ≤ 1 LSB (`RMS 1.66 LSB`) |
| | Commercial 16T High-Perf *(Golden)* | **`44.9 min`** | `~64–120×` | **`1.00×`** | **`56.41 dB` / `9.08 bit`** | Golden *(filters 6,306 tiny R/zero-C)* |
| | **`ngspice-cuda` v1.0.0 (1 GPU, 100% Unmodified)** | **`32.98 min`** | **`~88–163×`** | **`1.36×`** *(`5.7×` vs. Std)* | **`56.23 dB` / `9.05 bit`** | **`256/256 (100%) ≤ 1 LSB`**, **`211/256` exact** (`RMS 0.204 LSB`, `max 0.50 LSB`) |
| | `ngspice-cuda` v0.5 *(1 GPU, Unmod / offline `rcr_reduce`)* | `43.3 / 32.1 min` | `~67–168×` | `1.04× / 1.40×` | `58.30 / 56.24 dB` | `255/256` (`256/256` offline RCR) |
| **Design 2** *(High-Lin. Hybrid RC-PEX, `N=33.5k`, `2.45k` MIM)* | Commercial 16T Signoff *(`runlvl=5, delmax=50p`\*\*)* | **`104.9 min`** | `~4.7×` | **`1.00×`** | **`63.78 dB` / `10.30 bit`** | Golden *(filters 5,262 zero-C, `SFDR 76.3 dB`)* |
| | **`ngspice-cuda` v1.0.0 (1 GPU, 100% Unmodified)** | **`34.67 min`** | **`~14.1×`** | **`3.03×`** | **`63.46 dB` / `10.25 bit`** | **`256/256 (100%) ≤ 1 LSB`**, **`240/256` (94%) exact** (`RMS 0.250 LSB`, `SFDR 76.3 dB`) |
| | `ngspice-cuda` v0.5 *(1 GPU, Unmod / offline `rcr_reduce`)* | `40.2 / 30.8 min` | `~12.1–15.9×` | `2.61× / 3.41×` | `63.54 / 63.66 dB` | `248/256` exact (`244/256` offline RCR) |

*\*Estimated CPU `ngspice-47` KLU (`OMP=8`, 1T KLU) times scale directly from measured steady-state per-iteration timings on the exact unmodified netlists: Design 1 `67.6 ms/iter` (Xeon) / `125.6 ms/iter` (EPYC, 93% KLU factor) × `2.57M` stock iters (`~48.3 h` / `~89.7 h`); Design 2 (low-fill tree `lu_nnz=405k`) `9.36 ms/iter` (EPYC steady-state excluding setup) × `3.13M` stock iters (`~8.14 h`).*
*\*\*On Design 1, tolerances were 100% matched (`reltol=3e-4`, `~2.31M` iters). On Design 2, the 16T Golden used the circuit's signoff deck (`runlvl=5, delmax=50p`, `8.04M` iters, `0.78 ms/iter`), while `ngspice-cuda` v1.0.0 ran adaptive `reltol=3e-4, method=gear` (`2.98M` iters, `0.70 ms/iter`, `1.12×` faster per-iter than 16T) — achieving `240/256` (93.8%) bit-exact and `256/256 (100%) ≤ 1 LSB` parity (`63.46` vs. `63.78 dB`, `SFDR 76.25` vs. `76.34 dB`, `HD3 -76.3` vs. `-76.3 dB`) with `0` `E_ITERLIM` and `singular = 0` across all `5.29M` NR iterations (`1.15M` timesteps) and zero external preprocessing scripts (setup time `2.71 s` D1 / `2.44 s` D2).*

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
| **`large`** *(R+C+CC)* | `35.6k` / `265k` | `7.00M → 6.12M` | `729.3 s` / `757.9 s` | **`2.01 s`** *(Ada)* / **`2.54 s`** *(BW)* | **`363×`** *(Ada)* / **`298×`** *(BW)* | **`4.30 s` (`170×`, `17.0 µV`) / `5.23 s` (`145×`)** (`cons`) • **`1.86 s` (`392×`) / `2.36 s` (`321×`)** (`lib`) |

</details>

<details>
<summary><b>2. Open-Source ASAP7 7nm FinFET (<code>BSIM-CMG 107.0</code> OSDI — <code>bench/asap7_osdi/</code>)</b></summary>

Reproducible 7nm FinFET (`VDD = 0.70 V`, `Lg = 20 nm`, StrongARM dynamic comparators + active chains + 3D `R+C+CC` mesh via OpenVAF / OSDI on 1× Blackwell Max-Q, 16T OpenMP, `reltol=1e-4`, Gear — zero proprietary PDKs):

| Preset | `N` / `lu_nnz` | FinFETs (`nnz_nl` OSDI) | CPU KLU (`NGSPICE_CUDSS=0`) | **GPU `moderate` (v1.0.0)** | **Speedup (`moderate`)** | Notes / Accuracy |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `209` / `1.3k` | `86` (`99.5%`) | **`0.208 s`** | `0.745 s` *(forced)* | **`0.28×`** *(auto CPU)* | `RMS = 13.3 µV` (`cons`) / `4.0 mV` (`mod`, `0.000000 V` end) |
| **`small`** *(R+C+CC)* | `6.7k → 6.5k` / `0.57M` | `108` (`4.5%`) | `58.54 s` | **`0.85 s`** | **`69×`** | `-19.2%` vs v0.9, OSDI load **`3.4×`**, **`0.0000 mV`** vs v0.9 |
| **`medium`** *(R+C+CC)* | `14.2k → 14.0k` / `1.53M` | `108` (`2.1%`) | `198.30 s` | **`1.24 s`** | **`160×`** | `cons`: **`2.25 s`** (`88×`, **`0.0000 mV`**); `lib`: **`1.20 s`** (`166×`); OSDI load **`2.5×`** |
| **`large`** *(R+C+CC)* | `35.9k → 35.6k` / `6.14M` | `184` (`1.4%`) | *>1 h est.* | **`2.77 s`** | *`1.49×` vs v0.6* | `-9.1%` vs v0.9, OSDI load **`2.2×`**, **`0.0000 mV`** vs v0.9 |
| **`xlarge`** *(R+C+CC)* | `60.4k → 60.1k` / `11.65M` | `260` (`1.2%`) | *>3 h est.* | **`4.35 s`** | *`1.80×` vs v0.6* | `-7.5%` vs v0.9, OSDI load **`1.75×`**, `lib`: **`4.30 s`**, `cons`: **`8.44 s`**, **`0.0001 mV`** mean RMS vs v0.9 |

Run with: `bash bench/asap7_osdi/setup_asap7_osdi.sh && NGSPICE_BIN=./install/bin/ngspice bash bench/asap7_osdi/run_asap7_bench.sh` (see [bench/asap7_osdi/README.md](bench/asap7_osdi/README.md)).

</details>

<details>
<summary><b>3. Additional SKY130 Mixed-Signal PEX Circuits (15-Level DSM, PLL, C-only, 1,024-pt FFT, 1-GPU Multi-Corner)</b></summary>

| Circuit & Extraction Level | `N` / `nnz(A)` | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (1× Ada) | **Tran Speedup** | Accuracy / Notes |
|---|---:|---:|---:|---:|---|
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ns)* | `53.8k → 48.8k` / `774k` | `1,045.0 s` *(EPYC)* | **`4.77 s` tran / `13.5 s` E2E** *(`mod`)* | **`219×` tran** *(`6.9×` E2E vs v0.9)* | `load 70.8→1.79 s` (`40×`), `parse 10.4→0.83 s` (`12.6×`), `dedup 0.0000 mV`; `cons` **`7.04 s`** (`-25%`) |
| **11-bit SAR D1 / D2 — PEX (5-cyc `moderate` v1.0.0)** | `38.3k→28.7k` / `33.5k→23.1k` | — | **`37.96 s`** / **`39.7 s`** *(`E2E 40.8 / 42.4 s`)* | **Setup `10×`** *(`24→2.4 s`)* | `9.6k` / `10.3k` RCR (`lu −23% / −31%`); D1 **`5/5` exact**, D2 **`5/5 ≤ 1 LSB`** |
| **11-bit SAR D1 — 1-GPU Multi-Corner (`B=1 → 4`)** | `38.3k` (`lu=740k`) | — | `160.9 →` **`69.3 s/corner`** *(MPS)* | **`2.32×` 1-GPU** *(at `B=4`)* | `scripts/ngspice_cuda_batch.py` (`bench_pex_large`: `1.35×` at `B=4` with or without MPS) |
| **11-bit SAR — PEX (R+C+CC)** *(200 ns, `reltol=1e-4`)* | `38.3k` / `191k` | `~1,207 s` *(iter-scaled)* | `41.0 s` *(`cons`, v0.2)* | **`~29.4×`** *(`cons`)* | **0 LSB** (`951 == 951`), edge `Δ = 7.4 ps` |
| **11-bit SAR — PEX (R+C+CC)** *(1,024-pt FFT, 1,025 cyc)* | `38.3k` / `191k` | `~18.7 days` *(est.)* | `8.45 h` *(v0.2 `cons`)* | **`~53×`** | `ENOB = 9.018 bit` (`Δ = -0.029 bit`), `singular = 0` |
| **800 MHz Integer-N PLL — PEX (R+C+CC)** *(200 ns, low-fill)* | `34.8k` / `166k` | `257.4 s` *(EPYC)* | `39.9 s` *(`cons`, v0.2)* | **`6.45×`** | `max\|dV\| ≤ 5.0 nV`, `OUT RMS = 0.58 nV` |
| **11-bit SAR — PEX (C-only)** *(200 ns, `reltol=1e-3`)* | `11.1k` / `75k` | `27.3 s` | `12.1 s` *(`cons`, v0.2)* | **`2.26×`** | **0 LSB**, `RMS = 62.7 µV` |
| **SC-DSM — Pre-layout Schematics** *(`977` / `12.3k` eqs)* | `1.0k` / `12.3k` | `162 s` / `148 s` | `288 s` *(forced)* / `141 s` | `0.56×` / `1.05×` | Load-bound (stays on CPU for small `N`) |

*Speedup scales directly with LU fill-in (`lu_nnz`): low-fill tree PEX (`405k–740k`) yields `6.5×–16×` (plus `1.29×–1.31×` in v0.9 via in-memory DC-exact RCR), while dense R+C+CC meshes (`1.5M–12M`) yield `70×–363×` (`390×` in `liberal`).*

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

### Run the Automated Verification & Benchmark Suites
```bash
# 1. Self-contained v1.0.0 verification suite (lazy .lib, .if/.else dedup, altermod, RCR physics, .ac/.noise, stop->alter->resume, presets):
NGSPICE_BIN=./install/bin/ngspice ./bench/run_v1_tests.sh

# 2. PDK-free CPU KLU vs. GPU cuDSS benchmark suite:
OMP_NUM_THREADS=8 NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
# Add the 35.6k-eq large preset (~12 min CPU KLU vs. ~2.0–2.5 s GPU):
OMP_NUM_THREADS=8 PRESETS="schematic medium large" NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
```

---

## Architecture Overview

```text
  ngspice-47 KLU Wrapper (klusmp.c + cktload.c + acan.c + noisean.c)
  ─────────────────────────────────────────────────────────────────────────
  [1-Time Setup]
    • In-Memory Passive RCR (cudss_rcr.h, mod/lib): DC-exact Elmore-bounded min-heap TICER (deg<=6, tail_tau)
    • O(n+nz) KLU matrix compaction + Zero-copy CSC(A) ──▶ cuDSS CSR(A^T) + CUDSS_SOLVE_MODE_TRANSPOSE
    • Pre-stamp constant linear R+rshunt (d_Ax_Gconst) & C (d_Ax_Clin) onto GPU once; strip C==0
  [Per Newton-Raphson Transient Iteration (.tran)]
    • GPU Overlap     : Pre-assemble d_Ax_Gconst + ag0 * d_Ax_Clin concurrently with CPU load
    • CPU (1 OMP Reg) : Fused 8-wide AVX-512F BSIM4v5 (L1-B2 + opt-in exact-convTest bypass) + CSR MOS gather
    • GPU Linear Cap  : Linear-cap RHS & CAPtrunc 100% on GPU (L0-A)
    • Zero-Copy Solve : Pinned (CKTrhs, CKTrhsOld) direct DMA + compact NL delta ──▶ Double-buffered d_x/d_x_prev:
                        (a) cuDSS REFACTOR+SOLVE (auto-recovered PIVOT_NONE + MULTIBLOCK when nz >= 180k), or
                        (b) Step-Weighted KCL-res CHORD + Tier L2-W Cached Incremental Woodbury (Multi-RHS Y bank)
                            + Tier L2-K Row-Weighted Stale-LU GMRES (CGS2 Arnoldi m<=6, zero-CKTload fallback)
                        ──▶ Fused GPU NIconvTest ──▶ D2H(x) ──▶ Non-mutating RCR output reconstruction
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
| `NGSPICE_CUDSS_RESMIN` | `1e-3` *(GPU)* / `0` *(CPU)* | Sub-mΩ stub guard on GPU when `N >= MIN_N` (`0` disables; applied per-element before parallel RCR summing so merged parallel vias are never over-clamped) |
| `NGSPICE_CUDSS_RCR` | `1` *(mod/lib)* / `0` *(cons)* | In-memory setup-time DC-exact Elmore-bounded passive RCR condensation (`0` disables; auto-disabled on `.ac`/`.noise`/`.dc`/`stop`/`@r[i]`) |
| `NGSPICE_CUDSS_DEDUP_MODELS` | `1` | Post-`.if`/post-`numparam` identical subcircuit `.model` group deduplication (`0` disables; auto-disabled on `altermod`; preserves Monte Carlo `AGAUSS`/`UNIF`) |

<details>
<summary><b>Additional Environment Variable Reference (52 Advanced Overrides)</b></summary>

Any explicit override below takes precedence over `NGSPICE_CUDSS_PRESET`:

| Variable | Default (`moderate`) | Description |
|---|---:|---|
| `NGSPICE_CUDSS_RCR_RSHORT` | `0.0` *(0.02 `lib`)* | Stage-1 tiny-resistor shorting threshold [Ω] (`0.0` in `moderate` guarantees 100% DC-exact IR drop) |
| `NGSPICE_CUDSS_RCR_RPATH` | `0.0` *(0.05 `lib`)* | Stage-1 cumulative shorted path-resistance budget [Ω] |
| `NGSPICE_CUDSS_RCR_TAU_PS` | `0.5` *(1.0 `lib`)* | Stage-2 min-heap TICER & open-stub (`tail_tau`) Elmore delay ceiling [ps] |
| `NGSPICE_CUDSS_RCR_MAXDEG` | `6` | Maximum resistive node degree eligible for Stage-2 TICER elimination (`1..8`) |
| `NGSPICE_CUDSS_RCR_ZEROFILL` | `1` | Enforce zero resistive fill-in growth (`add_r <= deg`) during Stage-2 TICER |
| `NGSPICE_BSIM4_BYPASS` | `0` *(opt-in)* | Opt-in exact-`BSIM4v5convTest` + charge-conserving 8-MOS SIMD chunk bypass (`1` enables) |
| `NGSPICE_BSIM4_BYPASS_VTOL` | `1e-5` | Max terminal voltage delta floor [V] for `NGSPICE_BSIM4_BYPASS=1` |
| `NGSPICE_CUDSS_SMART_LTE` | `1` *(preset)* | Fixed-point LTE controller (`0` in `conservative`, `1` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_LTE_BAND` | `1.50` *(preset)* | DASSL/IDA timestep growth deadband inside `SMART_LTE=1` (`1.50` `mod`, `1.60` `lib`, `1.0` off) |
| `NGSPICE_CUDSS_GEAR_PRED` | `1` *(preset)* | Lagrange Gear-2 quadratic voltage predictor (`0` in `conservative`, `1` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_CHORD` | `2` *(preset)* | GPU KCL-residual-gated Chord-Newton (`0` in `conservative`, `2` in `moderate`/`liberal`) |
| `NGSPICE_CUDSS_WOODBURY` | `1` | Tier L2-W cached incremental partial-row Sherman-Morrison-Woodbury solver (`0` disables) |
| `NGSPICE_CUDSS_WOODBURY_RCAP` | `0` *(auto)* | Max cached Woodbury basis columns `r_cap` (`0` = auto `14..64` from calibrated `R_est`) |
| `NGSPICE_CUDSS_WOODBURY_KMAX` | `0` *(auto)* | Max new active rows per Woodbury Multi-RHS expansion (`0` = auto `8..31` from `R_est`) |
| `NGSPICE_CUDSS_GMRES` | `1` | Tier L2-K row-weighted matrix-free stale-LU Right-GMRES (`0` disables; runs exact-Newton Krylov in `conservative`) |
| `NGSPICE_CUDSS_GMRES_MAX` | `0` *(auto)* | Max GMRES Krylov dimension `m` (`0` = auto `1..6` from calibrated `R_est = T_refac / T_solve`) |
| `NGSPICE_CUDSS_GMRES_EXACT_RTOL` | `0.01` | Relative residual target for exact-Newton GMRES (`conservative` preset) |
| `NGSPICE_CUDSS_GMRES_BYPASS` | `-1` *(auto)* | `jtol`-bypass GMRES mode (`-1` = auto enabled when `R_est ≥ 7.0`; `0` = off; `1` = force on) |
| `NGSPICE_CUDSS_GMRES_KBAD` | `-1` *(auto)* | Max drifted nonlinear slots `n_jbad` eligible for `jtol`-bypass GMRES (`-1` = auto) |
| `NGSPICE_CUDSS_GMRES_STALL` | `0.70` | Early Arnoldi stall-abort residual reduction ratio (triggers zero-`CKTload` in-place fallback) |
| `NGSPICE_CUDSS_PIVOT_TYPE` | `1` *(preset)* | `0` = partial pivoting (`cons`), `1` = `CUDSS_PIVOT_NONE` (`mod`/`lib`, auto-latches to `PIVOT_AUTO` on singular) |
| `NGSPICE_CUDSS_FAC_ALG` | `auto` | Factorization algorithm (`-1` = auto: `MULTIBLOCK` for `PIVOT_NONE` with `nz ≥ 180k`, else cuDSS `DEFAULT`) |
| `NGSPICE_CUDSS_SOLVE_ALG` | `-1` *(auto)* | Optional `cuDSS` solve algorithm override (`-1` = cuDSS default) |
| `NGSPICE_CUDSS_ND_UBFACTOR` | `-1` *(auto)* | Optional Nested Dissection imbalance factor override (`-1` = cuDSS default) |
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
| `NGSPICE_CUDSS_STATIC_EPS` | `0` *(1 `cons`)* | `1e-15` static pivot epsilon for ideal voltage sources (auto-disabled under `PIVOT_NONE`, re-enabled on latch) |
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
│   ├── cudss_klu_hook.h          # cuDSS FP64 real + CUDA_C_64F UBatch backend, Tier-1/L0/L2/L2-K/L2-W engine
│   ├── cudss_t1_kernels.cu       # CUDA kernels: linear-RC, GPU cap RHS/trunc, Chord/Woodbury/GMRES, NIconv, affine UBatch
│   └── b4v5_simd8.cpp            # Tier L1-B2: 8-wide pure AVX-512F+FMA BSIM4v5 (runtime CPUID guarded)
├── patches/
│   └── ngspice-47-cuda-cudss.patch  # Unified patch against upstream ngspice-47 (59 modified/added files, incl. cudss_rcr.h)
├── scripts/
│   ├── build_ngspice_cuda.sh     # Automated fetch, patch, compile (cu12/cu13 auto-detect), and install
│   └── ngspice_cuda_batch.py     # Concurrent 1-GPU multi-corner / Monte-Carlo batch runner (auto OMP + JIT cache)
├── bench/
│   ├── run_v1_tests.sh           # Self-contained v1.0.0 automated verification suite (zero PDK required)
│   ├── gen_pex_bench.py          # Zero-PDK CMOS + 3D R+C+CC PEX netlist generator
│   ├── run_bench.sh              # End-to-end CPU KLU vs. GPU cuDSS benchmark & accuracy verifier
│   ├── verify_waveforms.py       # Uniform-grid waveform max/RMS diff checker
│   ├── rcr_reduce.py             # Path-bounded passive RCR netlist reducer (conserves C_tot)
│   └── asap7_osdi/               # Reproducible ASAP7 7nm FinFET (BSIM-CMG 107.0 OSDI) suite
├── examples/
│   └── noise_ubatch/             # Standalone CUDA_C_64F Uniform-Batch .noise reference prototype
├── docs/
│   └── ROADMAP.md                # Phased development roadmap (v0.1 → v1.0.0 & v1.x)
├── CHANGELOG.md                  # Full version history (v0.1.0 → v1.0.0)
└── LICENSE                       # Modified BSD 3-Clause (matching ngspice)
```

---

## Roadmap, Changelog & License

See [docs/ROADMAP.md](docs/ROADMAP.md) for the completed Phase 0–4 milestones (`v0.1.0` → `v1.0.0`) and post-1.0 research directions, and [CHANGELOG.md](CHANGELOG.md) for the complete release history.

- **License**: Modified BSD 3-Clause (matching upstream `ngspice`). NVIDIA `cuDSS` and CUDA Toolkit are external dependencies not redistributed here.
- **Acknowledgements**: Built on [ngspice-47](https://ngspice.sourceforge.io/), [SuiteSparse KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse), and [NVIDIA cuDSS](https://developer.nvidia.com/cudss).
