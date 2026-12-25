# ngspice-cuda

**Up to 69×–105× Faster Large R+C+CC PEX Transient Simulation in `ngspice` via FP64 CUDA `cuDSS`**

*大規模 R+C+CC ポストレイアウト PEX 過渡解析を CUDA（FP64）で最大 69〜105 倍高速化する ngspice パッチセット*

`ngspice-cuda` is a drop-in CUDA sparse direct solver backend and host-overhead optimization patchset for mainline [ngspice-47](https://ngspice.sourceforge.io/). It preserves `ngspice`'s exact analytical compact model equations (`BSIM4`, `OSDI`, `XSPICE`) without model approximation, while offloading sparse LU factorization and linear passive `R`/`C` matrix assembly of large post-layout parasitic networks to NVIDIA GPUs in IEEE-754 **FP64** precision alongside OpenMP-parallelized `BSIM4` convergence and truncation checks.

> **v0.4 Highlights**: Builds on v0.3's Tier L0 (GPU-resident linear caps, lock-free CSR MOS gather, GPU RC overlap, native `C(V)` polycap, OpenMP `ASRC`) and Tier L1-B2 (pure `AVX512F+FMA` 8-wide FP64 `BSIM4v5` SIMD8) with **four opt-in algorithmic accelerators** — Fixed-Point LTE (`NGSPICE_CUDSS_SMART_LTE=1`, cutting timestep rejections by ~55%), variable-step Lagrange Gear-2 voltage predictor (`NGSPICE_CUDSS_GEAR_PRED=1`), SPICE-relative GPU KCL-residual-gated Chord-Newton (`NGSPICE_CUDSS_CHORD=1|2`), and a path-bounded passive RCR reducer (`bench/rcr_reduce.py`, `10⁻¹⁴` charge conservation) — plus automatic exact `C == 0` stripping, multi-run/temp-sweep cache-generation safety, and verified stock non-CUDA build compatibility. Default `NGSPICE_CUDSS=1` remains a 100% drop-in exact replacement for CPU KLU, while the v0.4 opt-in profile beats 16-thread Commercial High-Perf Parallel SPICE on a **single GPU with zero chunking** across two independent SKY130 11-bit SAR ADC PEX designs (`40.19 min` vs. `44.92 min`, `256/256` ≤ 1 LSB; and on a high-linearity **10.3-bit / 63.8 dB** design: **`58.39 min` unmodified [`1.80×`] / `41.87 min` RCR [`2.51×`] vs. `104.94 min`**, **`249/256` [97.3%] exact 0-LSB**, **`256/256` [100%] ≤ 1 LSB**). GPU acceleration applies to **`.op` and `.tran`** with `.option klu`; `.ac` falls back to CPU KLU and `.noise` uses upstream CPU SPARSE 1.3 (see Section 5 for the standalone `.noise` GPU prototype).

---

> ### Honest Scope: Read This First
>
> **Small pre-layout schematics do NOT get faster with `ngspice-cuda`.**
> For pre-layout schematics (hundreds to a few thousand nodes), CPU SuiteSparse KLU fits comfortably inside CPU L2/L3 cache (`0.03–0.5 ms/iter`), so GPU kernel launch and PCIe synchronization overhead will make them *slower* if forced onto the GPU.
>
> **What DOES get dramatically faster is large element-count full-chip / full-block R+C+CC post-layout PEX simulation** — circuits with tens of thousands to over one million nodes and dense parasitic resistor/capacitor/coupling networks (`R+C+CC`), where sparse LU fill-in causes single-threaded CPU KLU factorization to consume **85%–98%+** of total transient runtime.
>
> By default (`NGSPICE_CUDSS_MIN_N=5000`), `ngspice-cuda` **automatically keeps small schematics on CPU KLU** and routes only large PEX matrices to the GPU.

---

## Verified Benchmarks

Hardware used for the measurements below:
- **Host 1 (Ada)**: Intel Xeon w5-3535X (20C) + NVIDIA RTX 6000 Ada 48 GB (`sm_89`), CUDA 13.4, `cuDSS 1.0.0.35` (`OMP_NUM_THREADS=8` for `BSIM4` OpenMP evaluation)
- **Host 2 (Blackwell)**: Intel Xeon 6511P (16C) + NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition 96 GB (300 W, `sm_120`), CUDA 13.5, `cuDSS 1.0.0.35` (`OMP_NUM_THREADS=8` or `4`)
- **CPU Reference Server (EPYC)**: High-core AMD EPYC server running `ngspice-47` with `OMP_NUM_THREADS=8` for `BSIM4` OpenMP evaluation (note: upstream KLU sparse LU factorization is strictly **single-threaded [1T]**)

### 1. Reproducible PDK-Free RC-PEX Benchmarks (`bench/run_bench.sh`)

Generated on the fly with built-in `BSIM4` (`level=54`) models and multi-layer parasitic `R+C+CC` interconnect/power meshes — zero external PDK required. `bench/run_bench.sh` reports `Transient analysis time` (`Tran Speedup`, excluding one-time netlist parse and symbolic analysis):

| Preset (Abstraction) | Matrix Size (`N`, `nnz(A)`) | `lu_nnz` (`KLU → cuDSS`) | CPU KLU (Host 1 / Host 2) | GPU `ngspice-cuda` (Ada / Blackwell) | **Tran Speedup** (Ada / BW) | Waveform Accuracy vs. KLU |
|---|---|---:|---:|---:|---:|---|
| **`schematic`** *(Pre-layout, R=0)* | `839`, `5.3k` | `4.4k → 7.3k` | **`1.12 s`** / `1.05 s` | `1.84 s` / `1.78 s` *(forced `MIN_N=1`)* | **`0.61×` / `0.59×`** *(CPU by default)* | `worst RMS ≤ 0.42 mV` (`PASS`) |
| **`medium`** *(PEX R+C+CC)* | `14,119`, `101k` | `1.62M → 1.49M` | `97.13 s` / `102.14 s` | **`3.50 s`** / **`4.35 s`** | **`27.8×` / `23.5×`** | `worst RMS = 26–51 µV` (`PASS`) |
| **`large`** *(PEX R+C+CC)* | `35,575`, `265k` | `7.00M → 6.51M` | `729.32 s` / `757.91 s` | **`10.52 s`** *(Ada)* / **`12.17 s`** *(BW default)* / **`9.43 s`** *(BW `SMART_LTE+GEAR_PRED`)* | **`69.3×`** / **`62.3×`** *(BW **`80.4×`** opt-in)* | `worst RMS ≤ 0.55 mV` (`PASS`, `singular=0`) |

### 2. Real Post-Layout Mixed-Signal Circuits (Open-Source SKY130 130 nm)

Internal validation layouts using the open-source SKY130 PDK (not distributed in this repository; use `bench/run_bench.sh` for self-contained reproduction). Every circuit is explicitly labeled by extraction level (**Pre-layout Schematic**, **PEX C-only**, or **PEX R+C+CC**), with identical Newton-Raphson tolerances and `<0.5%` iteration delta between CPU KLU and GPU `ngspice-cuda`:

| Circuit & Extraction Level | Matrix Size (`N`, `nnz(A)`) | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (RTX 6000 Ada, Tier-1) | **Tran Speedup** | Accuracy / ENOB vs. CPU KLU |
|---|---:|---:|---:|---:|---|
| **11-bit SAR ADC — PEX (R+C+CC)** *(5 ns exact, `reltol=1e-3`)* | `38,339`, `191k` | `32.87 s` *(Host 1, Fac 92.7%)* | **`1.38 s`** *(Sync)* / **`1.52 s`** *(Async)* | **`23.8×`** | `max\|dV\| = 0.40 µV`, `singular = 0` |
| **11-bit SAR ADC — PEX (R+C+CC)** *(200 ns, 1 full cycle, `reltol=1e-3`)* | `38,339`, `191k` | `~471 s` *(iter-scaled\*)* | **`15.40 s`** | **`~30.3×`** | Exact 11-bit code (`951 == 951`) |
| **11-bit SAR ADC — PEX (R+C+CC)** *(200 ns signoff, `reltol=1e-4`, 15k iters)* | `38,339`, `191k` | `~1,207 s` *(iter-scaled\*)* | **`41.03 s`** | **`~29.4×`** | **0 LSB** (`951 == 951`), edge `Δ = 7.4 ps` |
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ns exact, 1,342 iters)* | `53,831`, `780k`<br>*(135k R + 149k C)* | `1,045.02 s` *(EPYC, 8T OMP / 1T KLU; Fac 96.1%)* | **`16.79 s`** *(Ada)* / **`19.58 s`** *(BW)* | **`62.25×`**<br>*(`93.7×` Fac+Slv)* | All 9 nodes `max\|dV\| ≤ 9.2 nV`, `RMS ≤ 1.4 nV`, `singular = 0` |
| **800 MHz Integer-N PLL — PEX (R+C+CC)** *(200 ns exact, 20,874 iters)* | `34,756`, `166k`<br>*(45.8k R + 23.7k C, `lu_nnz=517k`)* | `257.43 s` *(EPYC, 8T OMP / 1T KLU; Fac 42%)* | **`39.89 s`**<br>*(Load `16.3 s`, Fac+Slv `21.7 s`)* | **`6.45×`**<br>*(`14 µs` lock: ~5 h → ~46 min)* | `max\|dV\| ≤ 5.0 nV`, `OUT RMS = 0.58 nV`, `singular = 0` |
| **11-bit SAR ADC — PEX (C-only)** *(200 ns, `reltol=1e-3`)* | `11,135`, `75k` | `27.28 s` *(Host 1)* | **`12.06 s`** | **`2.26×`** | **0 LSB** (`964 == 964`), `RMS = 62.7 µV` |
| **3rd-Order 1-bit SC-DSM — Pre-layout Schematic** *(92 µs, 563 cyc, forced GPU)* | `977`, `6.6k` | **`162.0 s`** *(Host 1)* | `288.2 s` *(forced `MIN_N=1`)* | **`0.56×`** *(stays on CPU by default)* | 833,949 iters `singular=0`, `\|ΔENOB\| = 0.01–0.15 bit` |
| **3rd-Order 15-Level SC-DSM — Pre-layout Schematic** *(1.0 µs)* | `12,308`, `85k` | `147.8 s` *(Host 1, Load 51%)* | `141.3 s` | `1.05×` *(Load-bound)* | 46,407 iters `singular=0`, all 15 bits `max\|dV\| = 30.1 nV` |

*\*`iter-scaled` CPU baselines extrapolate measured per-iteration CPU KLU cost from the 5 ns exact run (`486` iters) to the full 200 ns iteration count (`6,964` / `15,075` iters).*

> **Why speedup scales from `6.5×` to `105×` across RC-PEX circuits**: The GPU advantage is governed by sparse LU fill-in (`lu_nnz`). A tree-like low-fill layout (800 MHz PLL RC-PEX, `lu_nnz = 517k`, CPU Factor = 42%) achieves **`6.45×`**, whereas denser RC+CC meshes (`lu_nnz = 1.49M–7.00M`, CPU Factor = 91%–99%) scale to **`28×–105×`**.

### 3. Reference Comparison vs. Commercial Parallel SPICE (SKY130 R+C+CC PEX)

To check practical accuracy and runtime beyond CPU `ngspice`, we also ran two real post-layout **SKY130 R+C+CC PEX** circuits against an anonymized **Commercial Parallel SPICE (8T)** baseline on the EPYC server under matched `reltol` and Gear integration:

| Real SKY130 Circuit (`PEX R+C+CC`) | Commercial Parallel SPICE (8T, Exact Full-RC) | Commercial Parallel SPICE (8T, Reduced-RC) | GPU `ngspice-cuda` (1× RTX 6000 Ada, Exact Full-RC) | **Speedup vs. 8T Exact Full-RC** |
|---|---:|---:|---:|---:|
| **3rd-Order 15-Level SC-DSM + DWA** *(`N = 53,831`, 135k R + 149k C, 10 ns, `reltol=1e-4`)* | `74.39 s` *(tran)* | `28.94 s` *(tran)* | **`16.79 s`** *(Ada)* / **`19.58 s`** *(BW)* | **`4.43×`** |
| **11-bit SAR ADC** *(`N = 38,339`, 35.2k R + 10.7k C, 1 init + 5 conv cycles, `reltol=3e-4`)* | `327.8 s` *(`54.6 s/cyc`)* | — | **`180.2 s`** *(`30.0 s/cyc`)* | **`1.82×`** |

#### Single-GPU Continuous Coherent ADC FFT Verification (Two SKY130 11-bit SAR ADC PEX Designs, Zero Chunking)

All v0.4 GPU runs below execute on **1 single RTX 6000 Ada GPU (`Host 1`)** in a **single uninterrupted continuous transient (zero phase-chunking)** — directly comparable to 16-thread commercial continuous runs and applicable to any stateful mixed-signal circuit:

- **1,024-Point Continuous Coherent FFT — Design 1 (`N = 38,339`, Full R+C+CC PEX, `1,025` cycles = `200.20 µs`, `KBIN = 29`, `fin = 145.000 kHz`, `method=gear`, 1× RTX 6000 Ada, unmodified netlist, v0.2 Tier-1)**: Completed in **`30,437 s` (`8.45 h`, `9.46M` Newton iters, `singular = 0`)** vs. `~18.7 days` projected CPU KLU (`~53×`), achieving **`ENOB = 9.018 bit`** (`SNDR = 56.06 dB`, `SFDR = 70.76 dB`, calibrated bit-weight reconstruction; `ΔENOB = −0.029 bit` vs. `9.047 bit` signoff reference).
- **256-Point Continuous Coherent FFT Showdown (`KBIN = 7`, `fin = 140.000 kHz`, `FS = 5.12 MHz`, `method=gear`) vs. 16-Thread Commercial Parallel SPICE (EPYC 16T)**:

**Design 1 — SKY130 11-bit SAR ADC, Dense Full R+C+CC PEX (`N = 38,339`, `lu_nnz[KLU] = 1.76M`, `257` cycles, `reltol=3e-4, vntol=1e-6, abstol=1e-13`)**:

| Configuration (All Continuous 257 Cycles, Zero Chunking) | Hardware | Netlist / Solver | Wall Time | **Est. Speedup vs. CPU `ngspice` KLU\*** | Speedup vs. 16T Commercial (High-Perf / Std) | Reconstructed ENOB (`SNDR` / `SFDR`) | Cycle-by-Cycle Agreement vs. 16T High-Perf Golden (256 cyc) |
|---|---|---|---:|---:|---:|---|---|
| **Stock CPU `ngspice-47` KLU (`est.`)** | Host 1 Xeon / EPYC (8T OMP / 1T KLU) | Unmodified `N = 38,339`, `gear` | `~48.3 h` / `~89.7 h` *(est.)* | **`1.0×`** | `0.015×` / `0.065×` | — | — |
| **Commercial Parallel SPICE (16T Std)** | EPYC 16T | Unmodified `N = 38,339`, `gear` *(default `runlvl=3, bypass=2`)* | `11,262.4 s` (`187.7 min`) | `~15×` / `~29×` | `0.24×` / `1.00×` | `8.148 bit` (`50.82` / `63.16 dB`) | `88/256` exact, `202/256` ≤ 1 LSB, `RMS = 1.66 LSB`, `max = 15` |
| **Commercial Parallel SPICE (16T High-Perf, Golden)** | EPYC 16T | Unmodified `N = 38,339`, `gear` *(internally filters 6,306 tiny R/zero-C)* | **`2,695.1 s` (`44.92 min`)** | `~64×` / `~120×` | **`1.00×`** / `4.18×` | **`9.078 bit`** (`56.41` / `68.31 dB`) | Golden reference |
| **`ngspice-cuda` v0.4 (1 GPU Continuous, Unmodified)** | **1× RTX 6000 Ada (`Host 1`)** | **100% Unmodified `N = 38,339`**, `gear` (`SMART_LTE+GEAR_PRED+CHORD=2+PIVOT=1`) | **`3,219.6 s` (`53.66 min`)** | **`~54×`** *(Host 1)* / **`~100×`** *(EPYC)* | `0.84×` / **`3.50×`** *(`2.40×` vs. v0.2 1-GPU)* | **`9.382 bit`** (`58.24` / `69.50 dB`) | **`217/256` (84.8%) exact, `255/256` (99.6%) ≤ 1 LSB, `RMS = 0.66 LSB`, `singular = 0`** *(sole >1 LSB cycle `j=241`: v0.4 `-0.06 LSB` vs. ideal sine, Golden `-8.65 LSB`)* |
| **`ngspice-cuda` v0.4 (1 GPU Continuous, Path-Bounded RCR)** | **1× RTX 6000 Ada (`Host 1`)** | `bench/rcr_reduce.py` `r_path≤0.5 Ω, τ≤0.5 ps` (`N = 27,342`, `ΔC = -1.05e-14`), `gear` + v0.4 | **`2,411.4 s` (`40.19 min`)** *(`39.81 min` tran)* | **`~72×`** *(Host 1)* / **`~134×`** *(EPYC)* | **`1.12×`** / **`4.67×`** | **`9.064 bit`** (`56.32` / `67.83 dB`) | **`221/256` (86.3%) exact, `256/256` (100.0%) ≤ 1 LSB, `RMS = 0.38 LSB`, `max = 1.04 LSB`, `singular = 0`** |

**Design 2 — SKY130 11-bit Redundant SAR ADC (High-Linearity 10.3-bit / 63.8 dB), Hybrid R+C+CC PEX (`N = 33,450`, `2,452` MIM caps, `lu_nnz[KLU] = 405k`, `258` cycles)**:

| Configuration (All Continuous 258 Cycles, Zero Chunking) | Hardware | Netlist / Solver | Wall Time | **Est. Speedup vs. CPU `ngspice` KLU\*** | Speedup vs. 16T Commercial High-Perf | **SNDR / SFDR / ENOB** (`HD2 / HD3`) | Cycle-by-Cycle Agreement vs. 16T High-Perf Golden (256 cyc) |
|---|---|---|---:|---:|---:|---|---|
| **Stock CPU `ngspice-47` KLU (`est.`)** | EPYC (8T OMP / 1T KLU) | Unmodified `N = 33,450`, `gear` | `~9.23 h` *(est.)* | **`1.0×`** | `0.19×` | — | — |
| **Commercial Parallel SPICE (16T High-Perf, Golden)** | EPYC 16T | Unmodified `N = 33,450`, signoff `runlvl=5, delmax=50p` *(internally filters 5,262 zero-C)* | **`6,296.5 s` (`104.94 min`)** | `~5.3×` | **`1.00×`** | **`63.784 dB` / `76.34 dB` / `10.303 bit`** (`-80.9 / -76.3`) | Golden reference |
| **`ngspice-cuda` v0.4 (1 GPU Continuous, Unmodified)** | **1× RTX 6000 Ada (`Host 1`)** | **100% Unmodified `N = 33,450`**, `reltol=3e-4, gear` (`SMART_LTE+GEAR_PRED+CHORD=2+PIVOT=1`) | **`3,503.4 s` (`58.39 min`)** | **`~9.5×`** *(EPYC)* | **`1.80×`** | **`63.691 dB` / `76.99 dB` / `10.288 bit`** (`-80.7 / -77.1`) | **`249/256` (97.3%) exact, `256/256` (100.0%) ≤ 1 LSB, `RMS = 0.165 LSB`, `max = 1 LSB`, `singular = 0`** |
| **`ngspice-cuda` v0.4 (1 GPU Continuous, Path-Bounded RCR)** | **1× RTX 6000 Ada (`Host 1`)** | `bench/rcr_reduce.py` `r_path≤0.5 Ω, τ≤0.5 ps` (`N = 22,700`, `ΔC = -9.92e-15`), `reltol=3e-4, gear` + v0.4 | **`2,512.0 s` (`41.87 min`)** *(`41.52 min` tran)* | **`~13.2×`** *(EPYC)* | **`2.51×`** | **`63.757 dB` / `76.29 dB` / `10.299 bit`** (`-81.8 / -76.3`) | **`245/256` (95.7%) exact, `256/256` (100.0%) ≤ 1 LSB, `RMS = 0.207 LSB`, `max = 1 LSB`, `singular = 0`** |

*\*Estimated stock CPU `ngspice-47` KLU (`OMP_NUM_THREADS=8`, 1T KLU factor) wall times are scaled from direct short-window measurements on the exact unmodified netlists: Design 1 `67.63 ms/iter` on Host 1 Xeon (`32.87 s / 486 iters`) and `125.58 ms/iter` on EPYC (`1,051.14 s / 8,370 iters`, `93.2%` KLU factor) × `~2.57M` stock LTE iters (`~48.3 h` / `~89.7 h`); Design 2 (low-fill hybrid tree `lu_nnz = 405k`) `10.62 ms/iter` on EPYC (`5.32 s / 501 iters`) × `~3.13M` stock LTE iters (`~9.23 h`). On Design 2, the 16T commercial golden used the circuit's signoff `runlvl=5, delmax=50p` (`8.04M` iters), while `ngspice-cuda` v0.4 used `reltol=3e-4, method=gear` (`2.68M` iters) and still matched `249/256` (97.3%) cycles bit-for-bit (`256/256` within ±1 LSB). Note also that `method=gear` is essential for switched-capacitor ADC PEX (`method=trap` introduced `−0.35 bit` ringing error at matched tolerances).*

Accuracy observations vs. the 8-thread Commercial Exact Full-RC golden reference:
- **15-Level SC-DSM**: `ngspice-cuda` agrees within **`0.114–0.116 mV` RMS** (`0.006%` VDD) on integrator nodes `op1/on1` and **`0.27–0.34 mV` RMS** on digital outputs `b0..b14` (compared to `5.26–18.6 mV` RMS under commercial RC reduction). Because GPU `ngspice-cuda` matches CPU `ngspice-47` KLU within **`≤ 9.2 nV`**, the `0.11 mV` delta reflects upstream `ngspice` vs. commercial timestep/model differences with zero GPU solver degradation.
- **11-bit SAR ADC**: 4 of 5 conversion cycles are bit-for-bit identical (`0.00 LSB`) across all 11 bits; the remaining cycle is within `−1 LSB`.

### 4. Anonymized Sub-100 nm Foundry CMOS Post-Layout Full-RC PEX (Up to 1.31M Equations / 105× vs. CPU KLU)

To evaluate million-node scaling and raw extracted parasitic behavior on an advanced **Sub-100 nm Foundry CMOS** BSIM4 process (circuit details, foundry PDK, and commercial reference anonymized; evaluated on **Host 2 [Blackwell 96 GB]** vs. 8-thread CPU baselines on the EPYC server):

| Anonymized Circuit (`PEX R+C+CC`) | Matrix Size (`N`, `R / C+CC`, `lu_nnz`) | CPU KLU (`ngspice-47`, EPYC 8T OMP / 1T KLU) | Commercial Parallel SPICE (8T Wall) | GPU `ngspice-cuda` (Blackwell 96 GB, `1 mΩ` stub guard\*) | **Speedup vs. CPU KLU** |
|---|---|---:|---:|---:|---:|
| **Design A: Comparator + Cap-DAC Slice** *(3D RC+CC PEX, 4.5 ns)* | `10.3k`, `12.9k R / 17.1k C`<br>`lu_nnz = 241k` | *aborted at 2.5–15.7 ps* | `11.3 s` *(Exact Full-RC)* | **`4.45 s` wall** *(`3.65 s` tran, `singular=0`)* | *GPU completes; `2.54×` vs. 8T Exact* |
| **Design B: Switched-Capacitor Array Bank** *(RC+CC PEX, 6.0 ns)* | `23.8k`, `27.0k R / 52.0k C`<br>`lu_nnz = 897k` | `286.3 s` wall<br>*(`283.7 s` tran, Fac 92%)* | `58.8 s` *(Exact Full-RC)* | **`11.0–13.2 s` wall**<br>*(`9.39–11.4 s` tran)* | **`25–30×` tran** (`22–26×` wall)<br>*(`4.5–5.3×` vs. 8T Exact)* |
| **Design C: High-Density Coupling Array Tile** *(RC+CC PEX, 5.0 ns)* | `26.2k`, `24.3k R / 111.4k C`<br>**`lu_nnz = 3.71M`** | `1,292.2 s` wall<br>*(`1,288.2 s` tran, Fac 98.7%)* | `62.9 s` *(Exact Full-RC)* | **`14.57 s` wall**<br>*(`12.26 s` tran)* | **`105.1×` tran (`88.7×` wall)**<br>*(`4.3×` vs. 8T Exact)* |
| **Design D: Million-Node Full-Array Macro** *(RC+CC PEX, 5.0 ns, ~43k MOS)* | **`1.31M`**, `1.22M R / 6.08M C`<br>**`lu_nnz = 331.5M`** | *impractical*<br>*(>10 h est.\*\*)* | `6m 08s`–`14m 15s`<br>*(8T Reduced-RC range)* | **`7m 44s` wall (`464.0 s`)**<br>*(`351.9 s` tran, `92.5 s` parse, `4.6 GB` VRAM)* | *Within `1.26×` of fastest 8T Reduced-RC with zero RC reduction* |

*\*On GPU (`N >= 5000`), `NGSPICE_CUDSS_RESMIN=1e-3` clamps extracted sub-mΩ metal stubs (`< 0.1%`–`0.3%` of resistors) while leaving all other parasitics unreduced. On Design A, CPU KLU also aborted early (`15.7 ps`) when tested with identical `1 mΩ` clamping. \*\*Design D CPU KLU runtime is projected from Design C (`89×` smaller `lu_nnz`, already `21m 32s` on CPU KLU).*

Key engineering takeaways from Sub-100 nm million-node PEX:
- **Accuracy without RC reduction**: Against Commercial Exact Full-RC golden waveforms, `ngspice-cuda` achieves `6.1 ps` comparator timing delta on Design A (`6.36–20.4 mV` RMS), `0.72–2.27 mV` RMS on Design B (`0.4–1.3 µV` RMS vs. raw unclamped CPU KLU), and `0.32–1.46 mV` RMS on Design C. On Design D (`1.31M` eq), unreduced GPU `ngspice-cuda` agrees within `1.00 mV` (`2.21 mV` RMS) on the settled macro output against the highest-accuracy commercial reduced-RC reference, while avoiding the `18–20 mV` RMS distortion observed under aggressive RC reduction.
- **Large GPU VRAM headroom**: Even a **1.31M-equation / 331.5M-LU-nnz** unreduced post-layout matrix uses only **`4.6 GB` of GPU VRAM** (`< 5%` of a 96 GB Blackwell GPU) and `10.3 GB` of host RAM.
- **Why `NGSPICE_CUDSS_RESMIN=1e-3` matters (and when to disable it)**: Raw extracted DSPF netlists routinely contain metal stubs down to single-digit `µΩ`, pushing `G_max / g_min > 10¹⁷` beyond FP64 machine precision during pivot-free GPU refactorization. Clamping sub-mΩ stubs to `1 mΩ` in `REStemp` (while skipping `ngspice`'s internal `1 nΩ` behavioral-capacitor `_int1` auxiliary resistors) stabilizes GPU convergence across all four designs with `≤ 1.3 µV` RMS impact on signal-net PEX. **Caution**: For power-grid IR-drop meshes with many series sub-mΩ segments, sub-mΩ current-sense shunts, or high-Q inductor series resistances, lower or disable clamping (`NGSPICE_CUDSS_RESMIN=1e-5` or `0`).

### 5. Standalone Phase 2 Prototype: Broadband `.noise` / `.ac` Complex Uniform Batch (`examples/noise_ubatch/`)

Upstream `ngspice-47` cannot run `.noise` with `.option klu` and falls back to single-threaded SPARSE 1.3. The standalone `examples/noise_ubatch/bench_cudss_noise_complex.cu` prototype (not yet integrated into the `ngspice` binary) solves `F = 200` complex FP64 frequency points exported from real circuits in a single GPU Uniform Batch (forward + `TRANSPOSE` adjoint + GPU PSD reduction):

| Circuit (`F = 200` frequencies) | CPU `ngspice-47` `.noise` (SPARSE 1.3) | GPU `cuDSS` Complex UBatch (Cold / Steady) | **Speedup (Cold / Steady)** | Reciprocity Error |
|---|---:|---:|---:|---:|
| **SAR ADC — PEX (R+C+CC)** (`N = 38k–42k`) | `69.76 s` | **`0.365 s`** / **`0.239 s`** | **`191×`** / **`292×`** | `2.0 × 10⁻¹³` |
| **SAR ADC — PEX (C-only)** (`N = 11k–15k`) | `3.57 s` | **`0.097 s`** / **`0.057 s`** | **`36.6×`** / **`62.7×`** | `1.2 × 10⁻¹²` |

---

## Architecture Overview

```text
  ngspice-47 KLU Wrapper (klusmp.c + cktload.c + restemp.c)
  ─────────────────────────────────────────────────────────────────────────
  [1-Time Setup & Symbolic Analysis]
    • Optional RESMIN guard (REStemp): clamps sub-mΩ extracted metal stubs (skips _int1 C(V) aux)
    • Zero-copy CSC(A) ──▶ cuDSS CSR(A^T) + CUDSS_SOLVE_MODE_TRANSPOSE
    • Nested Dissection reordering (CUDSS_REORDERING_ALG_DEFAULT): ~2× less fill than KLU
    • Nonsymmetric MC64 matching + static pivot epsilon (1e-15) for ideal V-sources
    • Pre-stamp constant linear R+rshunt (d_Ax_Gconst) & C (d_Ax_Clin) onto GPU once

  [Per Newton-Raphson Transient Iteration]
    • GPU Overlap      : Pre-assemble d_Ax_Gconst + ag0 * d_Ax_Clin concurrently with CPU load
    • CPU (OpenMP 4–8T): Evaluate nonlinear devices via 8-wide AVX-512 FP64 SoA BSIM4v5 (L1-B2)
                         + lock-free parallel CSR MOS gather directly into pinned h_Ax_NL (L0-B)
    • GPU Linear Caps  : Compute linear-cap RHS & CAPtrunc 100% on GPU (L0-A, zero CPU cap loop)
    • H2D Transfer     : Compact nonlinear delta ONLY (~1.4%–34% of nnz, pinned memory)
    • GPU Solve Path   : Fused async cuDSS REFACTORIZATION (or optional L2-A GPU Chord-Newton
                         exact-residual SpMV skip) ──▶ H2D(b) + d_b_C ──▶ SOLVE ──▶ D2H(x)
                         (single cudaStreamSynchronize per NR iteration, auto-heal NaN guard)
    • CPU (OpenMP)     : Parallel BSIM4/BSIM4v5 ConvTest & Trunc
```

Key design choices validated by profiling:
- **FP64 Mandatory**: Post-layout RC-PEX networks routinely exhibit condition numbers `κ ~ 10⁸` or higher (mΩ supply grids + kΩ signal traces + fF coupling caps). FP32 + iterative refinement diverges by Volts; FP64 sparse LU is memory-bandwidth bound and achieves `~10⁻¹⁶` residual even on workstation GPUs with 1:64 FP64 ALU ratio.
- **No Accuracy Compromise**: Exact IEEE-754 FP64 direct factorization and unmodified analytical compact device equations yield `0 LSB` SAR ADC code agreement and `≤ 0.15 bit` DSM ENOB agreement vs. CPU KLU.

---

## Quick Start

### Prerequisites

- Linux x86_64 with an NVIDIA GPU (Volta / Ampere / Ada / Hopper / Blackwell; Compute Capability ≥ 7.0)
- `gcc`, `g++`, `make`, `patch`, `curl`, `tar`, `bison`, `flex`, `python3` (plus `numpy` for `bench/run_bench.sh`)
- NVIDIA CUDA Toolkit (`nvcc`, `libcudart`)
- **NVIDIA `cuDSS` 1.0+** (not bundled; install directly from NVIDIA, e.g. via pip or HPC SDK):
  ```bash
  pip install nvidia-cudss-cu13   # or nvidia-cudss-cu12 for CUDA 12
  ```

### One-Command Build

```bash
# Auto-detects CUDSS_ROOT from python3 site-packages if installed via pip,
# or pass CUDSS_ROOT=/path/to/cudss explicitly.
# Pass CUDA_ARCH=89 (or 80, 90, 120) if cross-compiling on a headless node without a local GPU
# (if omitted on a headless node, defaults to portable sm_80/89/90 + PTX).
# Pass HOST_ARCH_FLAGS="-march=x86-64-v3" when sharing binaries across heterogeneous CPU clusters.
CUDA_HOME=/usr/local/cuda ./scripts/build_ngspice_cuda.sh
```

The script downloads stock `ngspice-47.tar.gz`, applies `patches/ngspice-47-cuda-cudss.patch`, compiles `src/cudss_t1_kernels.cu`, and installs the binary to `./install/bin/ngspice`.

### Running Your Own Netlists

Add `.option klu` (and `.option rshunt=1e12` for PEX decks with floating parasitic capacitance nodes) and run:

```bash
OMP_NUM_THREADS=8 NGSPICE_CUDSS=1 ./install/bin/ngspice -b your_pex_deck.cir
```

> **OpenMP Thread Tip**: Cap `OMP_NUM_THREADS` to `4–8` (do not leave unset on high-core-count servers, or per-iteration OpenMP barrier overhead will degrade `BSIM4` load performance).

To enable the **v0.4 High-Throughput Analog/Mixed-Signal Profile** (Fixed-Point LTE + Gear-2 quadratic predictor + SPICE-relative GPU KCL-residual-gated Chord-Newton + `CUDSS_PIVOT_NONE`):

```bash
OMP_NUM_THREADS=8 NGSPICE_CUDSS=1 \
  NGSPICE_CUDSS_SMART_LTE=1 NGSPICE_CUDSS_GEAR_PRED=1 \
  NGSPICE_CUDSS_PIVOT_TYPE=1 NGSPICE_CUDSS_CHORD=2 \
  ./install/bin/ngspice -b your_pex_deck.cir
```

Optional path-bounded passive RC reduction (`C_tot` conserved to `10⁻¹⁴`, protects all active/port/behavioral nodes):

```bash
python3 ./bench/rcr_reduce.py input_pex.spice input_pex_rcr.spice \
  --r-short 0.5 --r-path-max 0.5 --tau-ps 0.5
```

To compare against stock CPU KLU using the exact same binary:

```bash
OMP_NUM_THREADS=8 NGSPICE_CUDSS=0 ./install/bin/ngspice -b your_pex_deck.cir
```

### Run the Reproducible PDK-Free Benchmark Suite

```bash
OMP_NUM_THREADS=8 NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
# Include the 35.6k-eq large stress preset (~12 min CPU KLU vs 10.5 s GPU):
OMP_NUM_THREADS=8 PRESETS="schematic medium large" NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
```

---

## Runtime Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `NGSPICE_CUDSS` | `1` | Master enable (`1` = GPU cuDSS, `0` = stock CPU KLU) |
| `NGSPICE_CUDSS_MIN_N` | `5000` | Minimum MNA dimension `N` to offload to GPU (smaller circuits stay on CPU KLU) |
| `NGSPICE_CUDSS_T1` | `1` | Enable Tier-1 GPU linear R+C templates, compact NL upload, SoA CAP, and OpenMP ConvTest/Trunc |
| `NGSPICE_CUDSS_ASYNC` | `1` | Enable fused single-stream async `Factor + Solve` (1 sync per NR iter) |
| `NGSPICE_CUDSS_ALG` | `default` | Reordering algorithm: `default` (Nested Dissection), `nd`, `amd`, `btf`, `colamd` |
| `NGSPICE_CUDSS_DEVICE` | `0` | CUDA GPU index |
| `NGSPICE_CUDSS_DET` | `0` | Set `1` for bit-deterministic cuDSS execution |
| `NGSPICE_CUDSS_IR` | `0` | Optional iterative refinement steps |
| `NGSPICE_CUDSS_STATIC_EPS` | `1` | Enable `1e-15` static pivot epsilon for ideal voltage sources (`0` to disable) |
| `NGSPICE_CUDSS_RESMIN` | `1e-3` *(GPU)* / `0` *(CPU)* | Minimum resistance guard in Ohms (accepts `1m`, `100u`, `0` to disable) applied in `REStemp` only when a CUDA GPU is present and `N >= MIN_N` to prevent FP64 condition-number blowup from sub-mΩ extracted metal stubs (skips internal `_int1` behavioral-capacitor resistors). Set `0` or `1e-5` for PDN IR-drop meshes, sub-mΩ current-sense shunts, or high-Q inductor series resistors |
| `NGSPICE_CUDSS_VERBOSE` | `1` | Print GPU initialization, fill-in, RESMIN guard, and final solve statistics |
| `NGSPICE_CUDSS_CHECK_RES` | `0` | Set `1` to compute and print exact `||Ax-b||/||b||` on the first 5 solves |
| `NGSPICE_CUDSS_T1_GPUCAP` | `1` | Enable Tier L0-A GPU-resident linear capacitor RHS and `CAPtrunc` (`0` for CPU flat-SoA CAP; exact `C == 0` caps are automatically stripped at setup) |
| `NGSPICE_CUDSS_T1_MOSGATHER` | `1` | Enable Tier L0-B lock-free parallel CSR MOS gather directly into pinned `h_Ax_NL` |
| `NGSPICE_CUDSS_T1_OVERLAP` | `1` | Enable Tier L0-C GPU linear-RC pre-assembly overlapped concurrently with CPU device load |
| `NGSPICE_NATIVE_POLYCAP` | `1` | Enable Tier L0-D native `C(V)` polynomial capacitor lowering during netlist parse (avoids behavioral `ASRC` nodes for MIM caps) |
| `NGSPICE_BSIM4_SIMD8` | `1` | Enable Tier L1-B2 8-wide pure `AVX512F+FMA` FP64 SoA `BSIM4v5` engine (`0` for scalar OMP; `NGSPICE_BSIM4_SIMD8_VERIFY=1` diffs against scalar) |
| `NGSPICE_CUDSS_SMART_LTE` | `0` | Opt-in v0.4 Fixed-Point LTE timestep controller (`1` solves `(order+1)`-th root + `0.90` safety + 1-step holdoff, cutting SPICE3 rejections ~55% and iterations ~14–23%; default `0` preserves exact CPU KLU timestep schedule) |
| `NGSPICE_CUDSS_GEAR_PRED` | `0` | Opt-in v0.4 variable-step Lagrange Gear-2 quadratic voltage predictor (`1` extrapolates `CKTrhsOld` from the last 3 converged steps, cutting NR iters and making `CHORD=2` exact on `MODEINITPRED`) |
| `NGSPICE_CUDSS_PIVOT_TYPE` | `0` | cuDSS pivot mode: `0` = default partial pivoting, `1` = `CUDSS_PIVOT_NONE` (~14% faster refactor; automatically reverts to `CUDSS_PIVOT_AUTO` on singular recovery) |
| `NGSPICE_CUDSS_CHORD` | `0` | Opt-in Tier L2-A SPICE-relative GPU KCL-residual-gated Chord-Newton (`0` = exact Newton, `1` = `MODEINITFLOAT`, `2` = `MODEINITFLOAT + MODEINITPRED`). Tunables: `NGSPICE_CUDSS_CHORD_JTOL` (`0.50`), `NGSPICE_CUDSS_CHORD_JFLOOR` (`3e-5`), `NGSPICE_CUDSS_CHORD_AG0TOL` (`0.35`), `NGSPICE_CUDSS_CHORD_MAXIT` (`6`), `NGSPICE_CUDSS_CHORD_RTOL` (`1.0`) |
| `NGSPICE_CUDSS_PROFILE` | `0` | Set `1` to collect per-stage CUDA event timings (`asm`, `refac`, `H2Db`, `solve`) |
| `NGSPICE_CUDSS_JIT_CACHE` | *(unset)* | Optional directory to cache cuDSS kernel JIT compilation across runs |

---

## Repository Layout

- `patches/ngspice-47-cuda-cudss.patch` — Unified diff against upstream `ngspice-47`
- `src/cudss_klu_hook.h` — Zero-copy cuDSS KLU hook, Tier-1/L0 GPU templates & linear-cap engine, L2-A GPU Chord-Newton, async fused solve, and singular DC-OP auto-heal
- `src/cudss_t1_kernels.cu` — CUDA kernels for GPU `Gconst + ag0 * Clin + delta_NL` assembly, GPU linear-cap RHS/`CAPtrunc`, and zero-atomic Chord-Newton residual correction
- `src/b4v5_simd8.cpp` — Tier L1-B2 8-wide AVX-512 FP64 SoA `BSIM4v5` engine with inline FP64 `exp`/`log` (zero `libmvec` dependency; automatic scalar fallback on non-AVX-512 hosts)
- `scripts/build_ngspice_cuda.sh` — One-command download, patch, and build script
- `bench/` — PDK-free synthetic RC-PEX netlist generator (`gen_pex_bench.py`), waveform verifier (`verify_waveforms.py`), benchmark runner (`run_bench.sh`), and path-bounded passive RCR reducer (`rcr_reduce.py`)
- `examples/noise_ubatch/` — Standalone Phase 2 Complex Uniform-Batch `.noise` / `.ac` adjoint GPU prototype
- `docs/ROADMAP.md` — Development roadmap (Phases 0–3: `.noise` integration, exact Δx-residual Modified-Newton, multi-GPU Uniform Batch, GPU-resident analytical compact models)

---

<details>
<summary><b>日本語サマリー（概要と適用範囲）</b></summary>

**大規模 R+C+CC ポストレイアウト PEX 過渡解析を CUDA（FP64）で最大 69〜105 倍高速化する ngspice パッチセット — `ngspice-cuda`**

- **重要（正直な適用範囲）**: **小規模なプリレイアウト回路（スケマ）は速くなりません**（デフォルトの `NGSPICE_CUDSS_MIN_N=5000` により自動で CPU KLU 実行を維持します）。v0.4 の GPU 対象は `.option klu` 使用時の **`.op` / `.tran`** です（`.ac` は CPU KLU、`.noise` は CPU SPARSE 1.3）。
- **劇的に速くなる対象**: 寄生抵抗・寄生容量・カップリング容量が大量に含まれる **大規模・フルブロック／ミリオンノード級の R+C+CC ポストレイアウト PEX 過渡解析** です。単スレッド CPU KLU のボトルネック（全過渡時間の 85〜99%）であるスパース LU 分解と線形 RC スタンプを IEEE-754 FP64 のまま GPU（`NVIDIA cuDSS 1.0`）へオフロードします。
- **v0.4 実測成果（すべて過渡解析 `Tran Speedup` / 必要に応じて `Wall` を併記）**:
  - **PDK 不要ベンチ**（`medium` 14k / `large` 35.6k R+C+CC）：RTX 6000 Ada で **`27.8×`** / **`69.3×`**、Blackwell Max-Q で **`24.2×`** / **`62.3×`**（v0.4 オプトイン `SMART_LTE+GEAR_PRED` 併用で **`80.4×`**、`9.43 s`）
  - **SKY130 11-bit SAR ADC 2 設計（256 点コヒーレント FFT・1 GPU 連続実行・チャンク分割ゼロ）**：
    - **Design 1（高密度 Full R+C+CC PEX, `N=38.3k`, 9.08-bit）**：**1 基の RTX 6000 Ada（0 ライセンス）** ＋ `rcr_reduce.py`（総容量誤差 `-1.05e-14`）＋ v0.4 オプトインで **`40.19 分`**（推定 CPU `ngspice` KLU 比 **約 `72×`〜`134×`**、16T 商用高速並列 SPICE `44.92 分` 比 **`1.12×`**、16T 標準比 **`4.67×`**）。256 周期中 **`221/256`（86.3%）が 0 LSB、`256/256`（100%）が ±1 LSB、`ENOB = 9.064 bit`（対 `9.078 bit`）**。100% 無改変でも 1 GPU 連続 **`53.66 分`**（推定 CPU 比 **約 `54×`〜`100×`**、`255/256` ±1 LSB）
    - **Design 2（高線形 10.3-bit / 63.8 dB 冗長 SAR, Hybrid R+C+CC PEX, `N=33.5k`, 2,452 MIM 容量）**：**1 基の RTX 6000 Ada（0 ライセンス）・100% 無改変**で **`58.39 分`**（推定 CPU 比 **約 `9.5×`**、16T 商用高速並列 SPICE `104.94 分` 比 **`1.80×`**）、**`SNDR = 63.69 dB / SFDR = 76.99 dB / ENOB = 10.288 bit`**（対 `63.78 dB / 10.303 bit`）、**`249/256`（97.3%）が 0 LSB、`256/256`（100%）が ±1 LSB（`RMS = 0.165 LSB`）**。`rcr_reduce.py` 併用なら 1 GPU 連続 **`41.87 分`**（推定 CPU 比 **約 `13.2×`**、16T 商用比 **`2.51×`**、`63.76 dB`、`245/256` 0 LSB、`256/256` ±1 LSB）
  - **SKY130 実レイアウト PEX（130 nm）**:
    - 15-level SC-DSM **PEX（R+C+CC, 53.8k 方程式, 135k R + 149k C）**：EPYC サーバ（OpenMP 8T / KLU 1T）対比 **`62.25×` tran**（`1,045.0 s → 16.79 s`、全 9 ノード **`max|dV| ≤ 9.2 nV`**）。匿名商用並列 SPICE（8T 無縮約フル RC）比でも **`4.43×`**（`74.39 s → 16.79 s`、`op1/on1` RMS `0.114–0.116 mV`）
    - 11-bit SAR ADC **PEX（R+C+CC, 38.3k）**：匿名商用並列 SPICE（8T 無縮約）比 **`1.82×`**（`327.8 s → 180.2 s`、変換 5 サイクル中 4 サイクル `0.00 LSB` 完全一致）
    - 800 MHz Integer-N PLL **PEX（R+C+CC, 34.8k, 低フィルイン `lu_nnz=517k`）**：EPYC サーバ（OpenMP 8T / KLU 1T）対比 **`6.45×` tran**（`257.4 s → 39.9 s`、`max|dV| ≤ 5.0 nV`）
  - **Sub-100 nm ファウンドリ CMOS 実レイアウト PEX（匿名 Design A–D, Blackwell 96 GB）**:
    - Design C（高密度結合アレイタイル, 26.2k 方程式, 111.4k C+CC, `lu_nnz=3.71M`）：EPYC（OpenMP 8T / KLU 1T, `21m 32s`）比 **`105.1×` tran（`88.7×` wall）**、商用並列 SPICE（8T 無縮約）比 **`4.3×`**、出力誤差 **`0.32–1.46 mV` RMS**
    - Design D（ミリオンノード級マクロ, **131 万方程式**, 1.22M R + 6.08M C+CC, **`lu_nnz=331.5M`**）：無縮約 FP64 のまま **`7m 44s` wall（`351.9 s` tran、VRAM わずか `4.6 GB / 96 GB`）**で完走。商用並列 SPICE（8T 縮約モード群 `6m 08s–14m 15s`）のレンジ内かつ終値 **`1.00 mV` 一致**
  - **Phase 2 単独プロトタイプ**（`examples/noise_ubatch/`, `.noise` 複素 Uniform Batch, `F = 200`）：**`191×`（初回込）〜 `292×`（定常）**（`ngspice` 本体未統合）

</details>

---

## License

Patches, helper CUDA kernels, build scripts, and synthetic benchmarks are released under the **BSD 3-Clause License** (see [LICENSE](LICENSE)), matching upstream `ngspice`. Upstream `ngspice` and NVIDIA `cuDSS` / CUDA Toolkit are **not** bundled and must be obtained separately under their respective licenses.
