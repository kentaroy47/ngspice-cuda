# ngspice-cuda

**Up to 69×–105× Faster Exact (Up to 177× Opt-In) Large R+C+CC PEX Transient Simulation in `ngspice` via FP64 CUDA `cuDSS`**

*大規模 R+C+CC ポストレイアウト PEX 過渡解析を CUDA（FP64）で標準 69〜105 倍（v0.5 オプトイン併用で最大 177 倍）高速化する ngspice パッチセット*

`ngspice-cuda` is a drop-in CUDA sparse direct solver backend and host-overhead patchset for mainline [ngspice-47](https://ngspice.sourceforge.io/). It keeps `ngspice`'s exact analytical compact models (`BSIM4`, `OSDI`, `XSPICE`) untouched while offloading sparse LU factorization and linear passive `R`/`C` assembly of large post-layout parasitic networks to NVIDIA GPUs in IEEE-754 **FP64**.

**What's New in v0.5.1 (1-GPU Continuous Throughput & Carbon Review Hardening Release):**
- **Step-Weighted + Drift-Weighted Chord-Newton (`L2-B`)**: Supplements relative conductance drift (`JTOL`) with per-iteration Newton step current (`VTOL=1e-7 A`, `VTOL1=1e-8 A`, `AG0TOL=0.50`) across both BSIM4v5 and non-BSIM4/OSDI paths, guarded by the exact GPU KCL residual check (`STALL_RES=100`) plus immediate polish-refactor on converged `res_gate_hit` and a DASSL/IDA timestep deadband (`LTE_BAND=1.50` inside `SMART_LTE=1`, cutting rejected steps by 38%–40%). Lifts refactor skips to **`50%–62%`** with `0` `E_ITERLIM` and `singular = 0`.
- **Zero-Copy Double-Buffered GPU Solve + Single-Region Fused Load (`L2-C`)**: O(1) pinned `h_Ax_NL` and GPU `d_x`/`d_x_prev` double-buffer swaps, fused GPU RHS + Chord correction and NL scatter/save kernels, fused **GPU `NIconvTest` + `isfinite`** (with exact host `CKTtroubleNode` fallback on abort and collapsed-node `SP_CURRENT` mask sizing), single `#pragma omp parallel` region fusing `BSIM4v5_simd8` + CSR MOS gather, and auto `CUDSS_CONFIG_ND_NLEVELS` for `15k–100k` PEX matrices.
- **Unmodified 1-GPU Continuous Milestone**: On **1 single RTX 6000 Ada GPU (zero chunking, 0 commercial licenses)**, beats 16-thread Commercial High-Perf Parallel SPICE even on 100% unmodified SKY130 11-bit SAR PEX netlists (**`1.04×`** at matched `reltol=3e-4` on Design 1; **`2.61×`** vs. the circuit's `runlvl=5, delmax=50p` signoff deck at matched `63.5–63.8 dB` SNDR on Design 2; **`1.40×`–`3.41×`** with passive `rcr_reduce`).
- **Carbon Review Hardened & Drop-In Exact by Default (`NGSPICE_CUDSS=1`)**: Zero-overhead host-RHS restoration on Chord singular recovery, collapsed-node `SP_CURRENT` branch tolerance fix, strict `CUDSS_gear_pred_active` + device-allowlist guard on `MODEINITPRED` Chord, atomic `CKTnoncon` on BSIM4 fallback, `need_reanalyze` state-machine fix, `stop → alter → resume` cache-gen & Gear-2 history reset, runtime-CPUID-guarded `AVX512F+FMA` safe on `x86-64-v3`, zero-config PyPI `cu12`/`cu13` build, and reproducible **ASAP7 7nm FinFET `BSIM-CMG` OSDI** suite.

*(GPU acceleration targets `.op` and `.tran` with `.option klu`. `.ac` uses CPU KLU; `.noise` uses CPU SPARSE 1.3 — see the standalone `.noise` GPU prototype below.)*

---

> ### Honest Scope: Read This First
>
> **Small pre-layout schematics do NOT get faster on GPU.** Below a few thousand nodes, CPU KLU fits in L2/L3 cache (`0.03–0.5 ms/iter`), so GPU launch overhead makes them slower if forced. By default (`NGSPICE_CUDSS_MIN_N=5000`), `ngspice-cuda` **automatically keeps small schematics on CPU KLU** and routes only large post-layout **R+C+CC PEX** matrices (tens of thousands to >1M nodes, where CPU KLU takes 85%–99% of runtime) to the GPU.

---

## Benchmarks at a Glance

Hardware: **Ada** = Xeon w5-3535X + 1× RTX 6000 Ada 48 GB; **Blackwell** = Xeon 6511P + 1× RTX PRO 6000 Blackwell Max-Q 96 GB (300 W); **CPU Ref** = AMD EPYC server running `ngspice-47` (`OMP_NUM_THREADS=8`, KLU 1T).

| Benchmark (Extraction Level) | Matrix Size (`N`) | CPU `ngspice` KLU | **1× GPU `ngspice-cuda` v0.5** | **Speedup vs. CPU KLU** | Accuracy |
|---|---:|---:|---:|---:|---|
| **Pre-layout Schematic** *(PDK-free, R=0)* | `839` | **`0.75 s`** | `1.50 s` *(forced)* | **`0.50×`** *(stays on CPU)* | `RMS = 0.31 mV` |
| **PDK-Free RC-PEX `large`** *(`bench/run_bench.sh`)* | `35.6k` | `729 s` / `758 s` | **`10.5 s`** *(Ada)* / **`4.29 s`** *(BW opt-in)* | **`69×`** *(exact)* / **`177×`** *(opt-in)* | `≤ 0.55 mV` *(exact)* / `6.7 µV` *(Chord vs. Newton)* |
| **ASAP7 7nm FinFET (`BSIM-CMG` OSDI)** *(`medium` / `xlarge`)* | `14.2k` / `60.4k` | `198.3 s` / *>3 h est.* | **`3.26 s`** / **`20.2 s`** *(BW)* | **`60.9×`** *(`69×` F+S)* / *scaling* | **`RMS = 1.30 µV`** (`760/760` iters) |
| **SKY130 11-bit SAR — Design 1** *(Full R+C+CC, 256-pt FFT)* | `38.3k` | `~48–90 h` *(est.\*)* | **`32.1 min`** *(RCR)* / **`43.3 min`** *(Unmod)* | **`~90–168×`** *(RCR)* / **`~67–124×`** *(Unmod)* | **`256/256` ≤ 1 LSB** *(RCR `9.05b`)* / **`255/256`** *(Unmod `9.39b`)* |
| **SKY130 11-bit SAR — Design 2** *(High-Lin. 63.8 dB, 256-pt FFT)* | `33.5k` | `~8.1 h` *(est.\*)* | **`30.8 min`** *(RCR)* / **`40.2 min`** *(Unmod)* | **`~15.9×`** *(RCR)* / **`~12.1×`** *(Unmod)* | **`256/256` ≤ 1 LSB** (`63.66` / `63.54` vs. `63.78 dB`) |
| **SKY130 15-Level SC-DSM** *(Full R+C+CC, 10 ns)* | `53.8k` | `1,045 s` | **`16.8 s`** *(Ada)* | **`62×`** *(`4.4×` vs. 8T Comm.)* | `max\|dV\| ≤ 9.2 nV` |
| **Sub-100 nm Coupling Tile / Full Macro** *(Full R+C+CC)* | `26.2k` / **`1.31M`** | `1,288 s` / *>10 h est.* | **`12.3 s`** / **`7m 44s`** *(4.6 GB VRAM)* | **`105×`** *(26k)* / *no RC reduction* | `0.3–2.2 mV` RMS vs. Comm. |

---

## Single-GPU Continuous 256-pt ADC FFT vs. 16-Thread Commercial SPICE

All runs below are **single-GPU continuous transients (zero chunking)** on 1× RTX 6000 Ada (`OMP_NUM_THREADS=16`, `0` commercial licenses) compared against 16-thread Commercial Parallel SPICE on EPYC (`KBIN = 7`, `fin = 140 kHz`, `FS = 5.12 MHz`, `method=gear`):

| SKY130 11-bit SAR PEX Design | Solver Configuration | Wall Time | **vs. CPU `ngspice` (est.\*)** | **vs. 16T Commercial** | **SNDR / ENOB** | Cycle Match vs. 16T Golden (256 cyc) |
|---|---|---:|---:|---:|---|---|
| **Design 1** *(Dense R+C+CC, `N=38.3k`, `lu_nnz=739k`)* | Commercial 16T Std (`runlvl=3`) | `187.7 min` | `~15–29×` | `0.24×` | `50.82 dB` / `8.15 bit` | `202/256` ≤ 1 LSB (`RMS 1.66 LSB`) |
| | Commercial 16T High-Perf *(Golden)* | **`44.9 min`** | `~64–120×` | **`1.00×`** | **`56.41 dB` / `9.08 bit`** | Golden *(filters 6,306 tiny R/zero-C)* |
| | **`ngspice-cuda` v0.5 (1 GPU, Unmodified)** | **`43.3 min`** | **`~67–124×`** | **`1.04×`** *(`4.3×` vs. Std)* | **`58.30 dB` / `9.39 bit`** | **`255/256` (99.6%) ≤ 1 LSB**, `211/256` exact\*\* |
| | **`ngspice-cuda` v0.5 (1 GPU, `rcr_reduce`)** | **`32.1 min`** | **`~90–168×`** | **`1.40×`** *(`5.9×` vs. Std)* | **`56.24 dB` / `9.05 bit`** | **`256/256` (100%) ≤ 1 LSB**, **`217/256` (85%) exact** (`RMS 0.38 LSB`) |
| **Design 2** *(High-Lin. Hybrid RC-PEX, `N=33.5k`, `2.45k` MIM)* | Commercial 16T Signoff *(`runlvl=5, delmax=50p`\*\*\*)* | **`104.9 min`** | `~4.7×` | **`1.00×`** | **`63.78 dB` / `10.30 bit`** | Golden *(filters 5,262 zero-C, `SFDR 76.3 dB`)* |
| | **`ngspice-cuda` v0.5 (1 GPU, Unmodified)** | **`40.2 min`** | **`~12.1×`** | **`2.61×`** | **`63.54 dB` / `10.26 bit`** | **`256/256` (100%) ≤ 1 LSB**, **`248/256` (97%) exact** (`RMS 0.18 LSB`) |
| | **`ngspice-cuda` v0.5 (1 GPU, `rcr_reduce`)** | **`30.8 min`** | **`~15.9×`** | **`3.41×`** | **`63.66 dB` / `10.28 bit`** | **`256/256` (100%) ≤ 1 LSB**, **`244/256` (95%) exact** (`RMS 0.22 LSB`) |

*\*Estimated CPU `ngspice-47` KLU (`OMP=8`, 1T KLU) times scale directly from measured steady-state per-iteration timings on the exact unmodified netlists: Design 1 `67.6 ms/iter` (Xeon) / `125.6 ms/iter` (EPYC, 93% KLU factor) × `2.57M` stock iters (`~48.3 h` / `~89.7 h`); Design 2 (low-fill tree `lu_nnz=405k`) `9.36 ms/iter` (EPYC steady-state excluding setup) × `3.13M` stock iters (`~8.14 h`).*
*\*\*Design 1 Unmodified sole `>1 LSB` cycle (`j=240`): `ngspice-cuda` landed on the ideal sine wave while the 16T Golden jumped `-8.65 LSB`.*
*\*\*\*On Design 1, tolerances were 100% matched (`reltol=3e-4`, `~2.3M` iters). On Design 2, the 16T Golden used the circuit's signoff deck (`runlvl=5, delmax=50p`, `8.04M` iters, `0.78 ms/iter`), while `ngspice-cuda` v0.5 ran adaptive `reltol=3e-4, method=gear` (`2.92M` iters, `0.83 ms/iter`, `0.95×` per-iter vs. 16T) — achieving `248/256` (97%) bit-exact parity (`63.54` vs. `63.78 dB`) in `2.75×` fewer steps. All v0.5 runs above enabled opt-in `SMART_LTE=1 GEAR_PRED=1 PIVOT_TYPE=1 CHORD=2` with all sub-tolerances (`VTOL`, `DTOL`, `RTOL`, `ND_LEVELS`) at built-in defaults (`50.2%–50.8%` Chord skips); `rcr_reduce` used `--r-short 0.5 --r-path-max 0.5 --tau-ps 0.5` (`ΔC/C = -1.0e-14`). `0` `E_ITERLIM` and `singular = 0` across all 2.25M timesteps (`10.46M` NR iterations across the 4 runs).*

---

## Detailed Benchmark Tables

<details>
<summary><b>1. Reproducible PDK-Free Suite (<code>bench/run_bench.sh</code> — Ada &amp; Blackwell)</b></summary>

Zero external PDK required (built-in `BSIM4` models + multi-layer `R+C+CC` meshes; `Tran Speedup` excludes one-time parse/symbolic setup):

| Preset | `N` / `nnz(A)` | `lu_nnz` (`KLU → cuDSS`) | CPU KLU (Ada / BW) | GPU `ngspice-cuda` (Ada / BW) | **Tran Speedup** | Accuracy vs. KLU |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `839` / `5.3k` | `4.4k → 7.3k` | **`1.12 s`** / **`0.75 s`** | `1.84 s` / `1.50 s` *(forced `MIN_N=1`)* | **`0.61×` / `0.50×`** | `RMS = 0.31 mV` (`PASS`) |
| **`medium`** *(R+C+CC)* | `14.1k` / `101k` | `1.62M → 1.49M` | `97.1 s` / `103.7 s` | **`3.50 s`** *(Ada)* / **`4.29 s`** *(BW)* / **`2.06 s`** *(BW opt-in)* | **`27.8×`** / **`24.2×`** / **`50.3×`** | `RMS ≤ 0.42 mV` (`PASS`) |
| **`large`** *(R+C+CC)* | `35.6k` / `265k` | `7.00M → 6.46M` | `729.3 s` / `757.9 s` | **`10.52 s`** *(Ada)* / **`13.95 s`** *(BW)* / **`4.29 s`** *(BW v0.5 opt-in)* | **`69.3×`** / **`54.3×`** / **`176.6×`** | Exact `≤ 0.55 mV` (`PASS`); opt-in Chord vs. Newton **`6.7 µV`** (`1.59 mV` vs. stock LTE) |

</details>

<details>
<summary><b>2. Open-Source ASAP7 7nm FinFET (<code>BSIM-CMG 107.0</code> OSDI — <code>bench/asap7_osdi/</code>)</b></summary>

Reproducible 7nm FinFET (`VDD = 0.70 V`, `Lg = 20 nm`, StrongARM dynamic comparators + active chains + 3D `R+C+CC` mesh via OpenVAF / OSDI on 1× Blackwell Max-Q, 4T OpenMP, `reltol=1e-4`, Gear — zero proprietary PDKs):

| Preset | `N` / `lu_nnz` | FinFETs (`nnz_nl` OSDI) | CPU KLU (`NGSPICE_CUDSS=0`) | GPU `ngspice-cuda` (`T1 + L0-A`) | **Speedup (E2E / F+S)** | CPU vs. GPU Accuracy |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `209` / `1.3k` | `86` (`99.5%`) | **`0.208 s`** | `0.745 s` *(forced)* | **`0.28×`** *(stays on CPU)* | `RMS = 13.3 µV` (`PASS`) |
| **`small`** *(R+C+CC)* | `6.7k` / `0.96M` | `108` (`4.5%`) | `58.54 s` | **`2.00 s`** | **`29.3×`** / **`35.1×`** | `RMS = 72.6 µV` (`PASS`) |
| **`medium`** *(R+C+CC)* | `14.2k` / `1.49M` | `108` (`2.1%`) | `198.30 s` | **`3.15 s`** *(exact)* / **`1.32 s`** *(opt-in)* | **`62.9×`** / **`149.8×`** *(opt-in)* | Exact **`RMS = 1.02 µV`**; Chord (`65.9%` skip) vs. Newton **`2.67 µV`** |
| **`large`** *(R+C+CC)* | `35.9k` / `6.26M` | `184` (`1.4%`) | *>1 h est.* | **`10.66 s`** | *GPU scaling* | StrongARM `0.700/0.000 V` (`PASS`) |
| **`xlarge`** *(R+C+CC)* | `60.4k` / `12.0M` | `260` (`1.2%`) | *>3 h est.* | **`20.15 s`** | *GPU scaling* | StrongARM `0.700/0.000 V` (`PASS`) |

Run with: `bash bench/asap7_osdi/setup_asap7_osdi.sh && NGSPICE_BIN=./install/bin/ngspice bash bench/asap7_osdi/run_asap7_bench.sh` (see [bench/asap7_osdi/README.md](bench/asap7_osdi/README.md)).

</details>

<details>
<summary><b>3. Additional SKY130 Mixed-Signal PEX Circuits (PLL, 15-Level DSM, C-only, 1,024-pt FFT)</b></summary>

| Circuit & Extraction Level | `N` / `nnz(A)` | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (1× Ada) | **Tran Speedup** | Accuracy / Notes |
|---|---:|---:|---:|---:|---|
| **11-bit SAR — PEX (R+C+CC)** *(200 ns signoff, `reltol=1e-4`)* | `38.3k` / `191k` | `~1,207 s` *(iter-scaled)* | **`41.0 s`** | **`~29.4×`** | **0 LSB** (`951 == 951`), edge `Δ = 7.4 ps` |
| **11-bit SAR — PEX (R+C+CC)** *(1,024-pt FFT, 1,025 cyc, v0.2)* | `38.3k` / `191k` | `~18.7 days` *(est.)* | **`8.45 h`** *(9.46M iters)* | **`~53×`** | `ENOB = 9.018 bit` (`Δ = -0.029 bit`), `singular = 0` |
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ns exact)* | `53.8k` / `780k` | `1,045.0 s` *(EPYC)* | **`16.8 s`** *(Ada)* / **`19.6 s`** *(BW)* | **`62.3×`** *(`4.43×` vs. 8T Comm.)* | `max\|dV\| ≤ 9.2 nV` vs. KLU; `0.11 mV` RMS vs. 8T Comm. |
| **800 MHz Integer-N PLL — PEX (R+C+CC)** *(200 ns, low-fill `517k`)* | `34.8k` / `166k` | `257.4 s` *(EPYC)* | **`39.9 s`** | **`6.45×`** | `max\|dV\| ≤ 5.0 nV`, `OUT RMS = 0.58 nV` |
| **11-bit SAR — PEX (C-only)** *(200 ns, `reltol=1e-3`)* | `11.1k` / `75k` | `27.3 s` | **`12.1 s`** | **`2.26×`** | **0 LSB**, `RMS = 62.7 µV` |
| **SC-DSM — Pre-layout Schematics** *(`977` / `12.3k` eqs)* | `1.0k` / `12.3k` | `162 s` / `148 s` | `288 s` *(forced)* / `141 s` | `0.56×` / `1.05×` | Load-bound (stays on CPU for small `N`) |

*Speedup scales directly with LU fill-in (`lu_nnz`): low-fill tree PEX (`405k–517k`) yields `6.5×–12×`, while dense R+C+CC meshes (`1.5M–7.0M`) yield `28×–105×`.*

</details>

<details>
<summary><b>4. Anonymized Sub-100 nm Foundry CMOS PEX (Up to 1.31M Equations / 105× vs. CPU KLU)</b></summary>

Evaluated on 1× Blackwell Max-Q 96 GB vs. 8-thread CPU baselines on EPYC (with default `NGSPICE_CUDSS_RESMIN=1e-3` stub guard on GPU):

| Anonymized Design (`PEX R+C+CC`) | `N` / `lu_nnz` | CPU KLU (EPYC) | 8T Commercial SPICE | GPU `ngspice-cuda` (BW 96 GB) | **Speedup vs. CPU KLU** |
|---|---:|---:|---:|---:|---:|
| **Design A: Comparator + CDAC Slice** *(4.5 ns)* | `10.3k` / `241k` | *aborted* | `11.3 s` *(Exact)* | **`4.45 s` wall** (`3.65 s` tran) | *GPU completes (`2.5×` vs. 8T)* |
| **Design B: Switched-Cap Array Bank** *(6.0 ns)* | `23.8k` / `897k` | `286 s` wall | `58.8 s` *(Exact)* | **`11.0–13.2 s` wall** | **`25–30×` tran** *(`4.5–5.3×` vs. 8T)* |
| **Design C: High-Density Coupling Tile** *(5.0 ns)* | `26.2k` / **`3.71M`** | `1,292 s` wall | `62.9 s` *(Exact)* | **`14.57 s` wall** (`12.26 s` tran) | **`105.1×` tran** *(`4.3×` vs. 8T)* |
| **Design D: Million-Node Full Macro** *(5.0 ns, ~43k MOS)* | **`1.31M`** / **`331.5M`** | *>10 h est.* | `6m 08s–14m 15s` *(Reduced)* | **`7m 44s` wall** (`4.6 GB` VRAM) | *Zero RC reduction, `1.0 mV` end-value match* |

*`NGSPICE_CUDSS_RESMIN=1e-3` (active only on GPU when `N >= 5000`, skipping `_int1` behavioral-cap resistors) prevents FP64 conditioning blowup from sub-mΩ extracted metal stubs (`≤ 1.3 µV` RMS impact on signal-net PEX). Set `NGSPICE_CUDSS_RESMIN=0` or `1e-5` for PDN IR-drop meshes, sub-mΩ sense shunts, or high-Q inductors.*

</details>

<details>
<summary><b>5. Standalone Phase 2 Prototype: Broadband <code>.noise</code> / <code>.ac</code> Complex UBatch (<code>examples/noise_ubatch/</code>)</b></summary>

Standalone `CUDA_C_64F` Uniform-Batch forward + adjoint (`TRANSPOSE`) prototype (`F = 200` frequencies, not yet integrated into the `ngspice` binary):
- **SAR ADC Full-RC PEX (`N = 38k–42k`)**: CPU SPARSE 1.3 `69.76 s` → GPU **`0.365 s` cold (`191×`) / `0.239 s` steady (`292×`)**, Tellegen reciprocity `2.0 × 10⁻¹³`.
- **SAR ADC C-only PEX (`N = 11k–15k`)**: CPU SPARSE 1.3 `3.57 s` → GPU **`0.097 s` cold (`36.6×`) / `0.057 s` steady (`62.7×`)**, reciprocity `1.2 × 10⁻¹²`.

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
Add `.option klu` (and `.option rshunt=1e12` for floating PEX cap nodes). Set `OMP_NUM_THREADS=8..16` on workstations/servers (single fused OpenMP region in v0.5 scales cleanly to 16T).

```bash
# 1. Default Drop-In Exact Mode (matches CPU KLU waveform-for-waveform):
OMP_NUM_THREADS=8 NGSPICE_CUDSS=1 ./install/bin/ngspice -b your_pex_deck.cir

# 2. High-Throughput 1-GPU Profile (v0.5 defaults used for the 256-pt SAR FFT benchmarks above):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 \
  NGSPICE_CUDSS_SMART_LTE=1 NGSPICE_CUDSS_GEAR_PRED=1 \
  NGSPICE_CUDSS_PIVOT_TYPE=1 NGSPICE_CUDSS_CHORD=2 \
  ./install/bin/ngspice -b your_pex_deck.cir

# 3. Optional Path-Bounded Passive RCR Reducer (conserves C_tot to ~1e-14):
python3 ./bench/rcr_reduce.py input_pex.spice input_pex_rcr.spice \
  --r-short 0.5 --r-path-max 0.5 --tau-ps 0.5

# 4. Stock CPU KLU Comparison (exact same binary):
OMP_NUM_THREADS=8 NGSPICE_CUDSS=0 ./install/bin/ngspice -b your_pex_deck.cir
```

### Run the PDK-Free Benchmark Suite
```bash
OMP_NUM_THREADS=8 NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
# Add the 35.6k-eq large preset (~12 min CPU KLU vs. ~10 s GPU):
OMP_NUM_THREADS=8 PRESETS="schematic medium large" NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
```

---

## Architecture Overview

```text
  ngspice-47 KLU Wrapper (klusmp.c + cktload.c + restemp.c)
  ─────────────────────────────────────────────────────────────────────────
  [1-Time Setup]
    • Zero-copy CSC(A) ──▶ cuDSS CSR(A^T) + CUDSS_SOLVE_MODE_TRANSPOSE (Nested Dissection)
    • Pre-stamp constant linear R+rshunt (d_Ax_Gconst) & C (d_Ax_Clin) onto GPU once; strip C==0
  [Per Newton-Raphson Transient Iteration]
    • GPU Overlap     : Pre-assemble d_Ax_Gconst + ag0 * d_Ax_Clin concurrently with CPU load
    • CPU (1 OMP Reg) : Fused 8-wide AVX-512F BSIM4v5 (L1-B2) + CSR MOS gather (L0-B) + Chord check
    • GPU Linear Cap  : Linear-cap RHS & CAPtrunc 100% on GPU (L0-A)
    • Zero-Copy Solve : Compact NL delta only ──▶ Double-buffered d_x/d_x_prev cuDSS REFACTOR (or
                        Step-Weighted KCL-res CHORD) ──▶ SOLVE ──▶ Fused GPU NIconvTest ──▶ D2H(x)
```

- **FP64 Mandatory**: Post-layout RC-PEX condition numbers routinely exceed `κ ~ 10⁸`; FP64 sparse LU is memory-bandwidth bound and achieves `~10⁻¹⁶` residual even on workstation GPUs.

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `NGSPICE_CUDSS` | `1` | Master switch (`1` = GPU cuDSS, `0` = stock CPU KLU) |
| `NGSPICE_CUDSS_MIN_N` | `5000` | Minimum matrix dimension `N` routed to GPU (smaller schematics stay on CPU) |
| `NGSPICE_CUDSS_RESMIN` | `1e-3` *(GPU)* / `0` *(CPU)* | Sub-mΩ stub guard on GPU when `N >= MIN_N` (`0` disables; lower/disable for PDN IR-drop or sense shunts) |
| `NGSPICE_CUDSS_SMART_LTE` | `0` | Opt-in fixed-point LTE controller (`1` cuts timestep rejections ~55% and iterations ~14–23%) |
| `NGSPICE_CUDSS_GEAR_PRED` | `0` | Opt-in Lagrange Gear-2 quadratic voltage predictor (`1` cuts NR iters and pairs with `CHORD=2`) |
| `NGSPICE_CUDSS_PIVOT_TYPE` | `0` | `0` = partial pivoting, `1` = `CUDSS_PIVOT_NONE` (~14% faster refactor) |
| `NGSPICE_CUDSS_CHORD` | `0` | Opt-in SPICE-relative GPU KCL-residual-gated Chord-Newton (`1` = `FLOAT`, `2` = `FLOAT+PRED`) |

<details>
<summary><b>Additional Environment Variable Reference (29 Advanced Options)</b></summary>

| Variable | Default | Description |
|---|---:|---|
| `NGSPICE_CUDSS_T1` | `1` | Tier-1 GPU linear R+C templates, compact NL upload, and OpenMP ConvTest/Trunc |
| `NGSPICE_CUDSS_ASYNC` | `1` | Fused single-stream async `Factor + Solve` (1 sync per NR iter) |
| `NGSPICE_CUDSS_T1_GPUCAP` | `1` | Tier L0-A GPU-resident linear capacitor RHS and `CAPtrunc` (`0` = CPU SoA) |
| `NGSPICE_CUDSS_T1_MOSGATHER` | `1` | Tier L0-B lock-free parallel CSR MOS gather into pinned `h_Ax_NL` |
| `NGSPICE_CUDSS_T1_OVERLAP` | `1` | Tier L0-C GPU linear-RC pre-assembly overlapped with CPU device load |
| `NGSPICE_NATIVE_POLYCAP` | `1` | Tier L0-D native `C(V)` polynomial capacitor lowering during parse |
| `NGSPICE_BSIM4_SIMD8` | `1` | Tier L1-B2 8-wide pure `AVX512F+FMA` `BSIM4v5` engine (`_VERIFY=1` diffs scalar) |
| `NGSPICE_CUDSS_GPU_NICONV` | `1` | Fused GPU `NIconvTest` + `isfinite` check consumed in O(1) on host (`0` = CPU scan) |
| `NGSPICE_CUDSS_LTE_BAND` | `1.50` | DASSL/IDA timestep growth deadband inside `SMART_LTE=1` (`1.0` disables; holds `ag0` constant) |
| `NGSPICE_CUDSS_ND_LEVELS` | `auto` | Nested Dissection levels (auto sets `12` [or `11` for dense `15k–25k`] for `15k <= N <= 100k`; `0` restores cuDSS auto) |
| `NGSPICE_CUDSS_CHORD_JTOL` | `0.60` | Chord relative Jacobian drift threshold |
| `NGSPICE_CUDSS_CHORD_JFLOOR` | `3e-5` | Chord conductance floor in Siemens |
| `NGSPICE_CUDSS_CHORD_VTOL` | `1e-7` | Step-weighted Chord current threshold `\|ΔG\|·\|ΔV_iter\|` [A] (`iterno >= 2`) |
| `NGSPICE_CUDSS_CHORD_VTOL1` | `1e-8` | Drift-weighted Chord current threshold `\|ΔG\|·\|V - V_fac\|` [A] (`iterno == 1`) |
| `NGSPICE_CUDSS_CHORD_DTOL` | `0.0` | Optional diagonal-scaled Chord threshold (`0` disables) |
| `NGSPICE_CUDSS_CHORD_AG0TOL` | `0.50` | Chord `ag0` timestep-ratio threshold |
| `NGSPICE_CUDSS_CHORD_MAX` | `12` | Max consecutive Chord skips before forced refactor |
| `NGSPICE_CUDSS_CHORD_MAXIT` | `8` | Max NR iteration index eligible for Chord skip |
| `NGSPICE_CUDSS_CHORD_RTOL` | `1.0` | Normalized GPU KCL residual gate threshold |
| `NGSPICE_CUDSS_CHORD_STALL_RES` | `100.0` | Stall-refactor trigger on normalized GPU KCL residual (`iterno >= 2`) |
| `NGSPICE_CUDSS_ALG` | `default` | Reordering: `default` (Nested Dissection), `nd`, `amd`, `btf`, `colamd` |
| `NGSPICE_CUDSS_DEVICE` | `0` | CUDA GPU index |
| `NGSPICE_CUDSS_DET` | `0` | `1` for bit-deterministic cuDSS execution |
| `NGSPICE_CUDSS_IR` | `0` | Optional iterative refinement steps |
| `NGSPICE_CUDSS_STATIC_EPS` | `1` | `1e-15` static pivot epsilon for ideal voltage sources |
| `NGSPICE_CUDSS_VERBOSE` | `1` | Print GPU init, fill-in, RESMIN, and summary counters |
| `NGSPICE_CUDSS_CHECK_RES` | `0` | Compute `\|\|Ax-b\|\|/\|\|b\|\|` on first 5 solves |
| `NGSPICE_CUDSS_PROFILE` | `0` | Collect per-stage CUDA event timings |
| `NGSPICE_CUDSS_JIT_CACHE` | *(unset)* | Directory for cuDSS kernel JIT cache |

</details>

---

## Repository Layout

- `patches/ngspice-47-cuda-cudss.patch` — Unified diff against upstream `ngspice-47`
- `src/` — `cudss_klu_hook.h` (cuDSS backend + Tier L0/L2), `cudss_t1_kernels.cu` (GPU assembly, linear caps, KCL-res Chord), `b4v5_simd8.cpp` (8-wide AVX-512F `BSIM4v5`)
- `scripts/build_ngspice_cuda.sh` — One-command download, patch, and build script
- `bench/` — PDK-free RC-PEX suite (`gen_pex_bench.py`, `verify_waveforms.py`, `run_bench.sh`), open ASAP7 7nm FinFET OSDI suite (`bench/asap7_osdi/`), and path-bounded RCR reducer (`rcr_reduce.py`)
- `examples/noise_ubatch/` — Standalone `.noise`/`.ac` Complex Uniform-Batch prototype
- `docs/ROADMAP.md` — Development roadmap (Phases 0–3)

---

<details>
<summary><b>日本語サマリー（概要と主な実測結果）</b></summary>

**大規模 R+C+CC ポストレイアウト PEX 過渡解析を CUDA（FP64）で標準 69〜105 倍（v0.5 オプトイン併用で最大 177 倍）高速化する ngspice パッチセット — `ngspice-cuda` v0.5**

- **適用範囲（正直な前提）**: 小規模スケマは CPU KLU の方が速く、デフォルト（`NGSPICE_CUDSS_MIN_N=5000`）で自動 CPU 実行を維持します。劇的に速くなるのは、寄生抵抗・容量・カップリング容量が大量に含まれる **大規模 R+C+CC PEX 過渡解析**（`.op`/`.tran` + `.option klu`）です。
- **主な実測成果（すべて 1 GPU 単体・チャンク分割ゼロ）**:
  - **PDK 不要ベンチ (`large`, 35.6k)**: 標準厳密 **`69×`**（Ada）／v0.5 オプトイン併用 **`177×`**（Blackwell `4.29 s`, Chord 61.4% スキップ, 対厳密 Newton `RMS = 6.7 µV`）
  - **ASAP7 7nm FinFET (`BSIM-CMG 107.0` OSDI, `bench/asap7_osdi/`)**: `medium`（14.2k, `lu_nnz=2.45M`）で **`60.9×`**（`198.3 s → 3.26 s`, F+S **`69.1×`**, **`RMS = 1.30 µV`**, 760/760 反復一致）、`xlarge`（60.4k, `12.0M`）を **`20.2 s`** で完走
  - **SKY130 11-bit SAR — Design 1（Full R+C+CC, 38.3k, 256 点 FFT）**: **100% 無改変でも `43.3 分`**（16T 商用高速並列 SPICE `44.9 分` を単体 1 GPU で **`1.04×` 上回る**、推定 CPU KLU 比 **`~67〜124×`**）、`rcr_reduce` 併用 **`32.1 分`**（16T 商用比 **`1.40×`**・16T 標準比 **`5.9×`**・推定 CPU KLU 比 **`~90〜168×`**、**`256/256`（100%）が ±1 LSB 以内**、`9.05` vs. `9.08 bit`）
  - **SKY130 11-bit SAR — Design 2（高線形 63.8 dB, Hybrid RC-PEX, 33.5k, 256 点 FFT）**: **`40.2 分`**（無改変）／**`30.8 分`**（RCR）。推定 CPU `ngspice` KLU 比 **約 `12.1〜15.9×`**、16T 商用サインオフ比 **`2.61×`〜`3.41×`**、**`248/256`（97%）が 0 LSB 完全一致・`256/256`（100%）が ±1 LSB 以内**（`63.54〜63.66` vs. `63.78 dB`）
  - **SKY130 15-level SC-DSM（53.8k）**: CPU KLU 比 **`62×`**（`1,045 s → 16.8 s`）、8T 商用比 **`4.4×`**、誤差 `≤ 9.2 nV`
  - **Sub-100 nm 大規模 PEX（匿名）**: 高密度結合タイル（26.2k）で **`105×`**、131 万方程式フルマクロ（`lu_nnz=331.5M`）を無縮約 FP64・VRAM `4.6 GB` で **`7 分 44 秒`** 完走

</details>

---

## License

Patches, CUDA kernels, build scripts, and synthetic benchmarks are released under the **BSD 3-Clause License** ([LICENSE](LICENSE)), matching upstream `ngspice`. Upstream `ngspice` and NVIDIA `cuDSS` / CUDA Toolkit are not bundled.
