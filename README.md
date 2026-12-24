# ngspice-cuda

**Up to 69× Faster Large R+C+CC PEX Transient (and 292× `.noise` Preview) in `ngspice` via FP64 CUDA `cuDSS`**

*大規模 R+C+CC PEX を CUDA（FP64）で最大 69 倍（広帯域 `.noise` は最大 292 倍）高速化する ngspice OSS*

`ngspice-cuda` is a drop-in CUDA sparse direct solver backend and host-overhead optimization patchset for mainline [ngspice-47](https://ngspice.sourceforge.io/). It keeps `ngspice`'s existing compact device models (`BSIM4`, `OSDI`, `XSPICE`) untouched while offloading the dominant sparse LU factorization and linear passive matrix assembly of large post-layout parasitic networks to NVIDIA GPUs in full IEEE-754 **FP64** precision.

---

> ### Honest Scope: Read This First!
>
> **Small pre-layout schematics do NOT get faster with `ngspice-cuda`.**
> For pre-layout schematics (hundreds to a few thousand nodes), CPU SuiteSparse KLU fits comfortably inside CPU L2/L3 cache (`0.03–0.5 ms/iter`), so GPU kernel launch and PCIe synchronization overhead will make them *slower* if forced onto the GPU.
>
> **What DOES get dramatically faster is large element-count full-chip / full-block R+C+CC post-layout PEX simulation** — circuits with tens of thousands of nodes and tens to hundreds of thousands of parasitic resistors, capacitors, and lateral coupling capacitances (`R+C+CC`), where sparse LU fill-in causes CPU KLU factorization to consume **85%–95%+** of total transient runtime.
>
> By default (`NGSPICE_CUDSS_MIN_N=5000`), `ngspice-cuda` **automatically keeps small schematics on CPU KLU** and routes only large PEX matrices to the GPU.

---

## Verified Benchmarks

Hardware used for the measurements below:
- **GPU Host**: Intel Xeon w5-3535X (20C) + NVIDIA RTX 6000 Ada 48 GB (`sm_89`), CUDA 13.4, `cuDSS 1.0.0.35` (`OMP_NUM_THREADS=8` for `BSIM4` OpenMP evaluation)
- **Large-CPU Reference Host**: AMD EPYC 512-core server (`OMP_NUM_THREADS=8` for `ngspice-47` KLU + OpenMP)

### 1. Reproducible PDK-Free RC-PEX Benchmarks (`bench/run_bench.sh`)

Generated on the fly with built-in `BSIM4` (`level=54`) models and multi-layer parasitic `R+C+CC` interconnect/power meshes — zero external PDK required:

| Preset (Abstraction) | Matrix Size (`N`, `nnz(A)`) | `lu_nnz` (`KLU → cuDSS`) | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (Tier-1) | **E2E Speedup** | Waveform Accuracy vs KLU |
|---|---|---:|---:|---:|---:|---|
| **`schematic`** *(Pre-layout, R=0)* | `839`, `5.3k` | `4.4k → 7.3k` | **`1.12 s`** | `1.84 s` *(forced `MIN_N=1`)* | **`0.61×`** *(stays on CPU by default)* | `worst RMS = 0.42 mV` (`PASS`) |
| **`medium`** *(PEX R+C+CC)* | `14,119`, `101k` | `1.62M → 1.49M` | `97.13 s` *(Fac `91.8 s`)* | **`3.50 s`** *(Load `0.11 s`)* | **`27.8×` E2E** | `worst RMS = 26.4 µV` (`PASS`) |
| **`large`** *(PEX R+C+CC)* | `35,575`, `265k` | `7.00M → 6.51M` | `729.32 s` *(Fac `702.1 s`)* | **`10.52 s`** *(Load `0.27 s`, H2D `0.5%`)* | **`69.3×` E2E** | `worst RMS = 66.0 nV` (`PASS`, `singular=0`) |

### 2. Real Post-Layout Mixed-Signal ADC Circuits (SKY130 130 nm)

Every circuit below is explicitly labeled by extraction level (**Pre-layout Schematic**, **PEX C-only**, or **PEX RC / R+C+CC**):

| Circuit & Extraction Level | Matrix Size (`N`, `nnz(A)`) | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (Tier-1) | **Speedup** | Accuracy / ENOB vs CPU KLU |
|---|---:|---:|---:|---:|---|
| **11-bit SAR ADC — PEX (R+C+CC)** *(5 ns exact, `reltol=1e-3`)* | `38,339`, `191k` | `32.87 s` *(Fac 92.7%)* | **`1.38 s`** *(Sync)* / **`1.52 s`** *(Async)* | **`23.8×` E2E** | `max\|dV\| = 0.40 µV`, `singular = 0` |
| **11-bit SAR ADC — PEX (R+C+CC)** *(200 ns, 1 full cycle, `reltol=1e-3`)* | `38,339`, `191k` | `~471 s` *(iter-scaled)* | **`15.40 s`** *(v1 `31.55 s`)* | **`~30.3×` E2E** | Exact 11-bit code `951 == 951` |
| **11-bit SAR ADC — PEX (R+C+CC)** *(200 ns signoff, `reltol=1e-4`, 15k iters)* | `38,339`, `191k` | `~1,207 s` *(iter-scaled)* | **`41.03 s`** *(v1 `90.55 s`)* | **`~29.4×` E2E** | **0 LSB** (`951 == 951`), `dv` edge `Δ = 7.4 ps` |
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ps exact vs 512C EPYC, 116 iters)* | `53,831`, `780k`<br>*(135k R + 149k C)* | `48.14 s` *(512C EPYC)*<br>*(OP+Tran `191.8 s`)* | **`1.52 s`**<br>*(OP+Tran `6.13 s`)* | **`31.7×` E2E**<br>*(`47.8×` Fac+Slv)* | **`max\|dV\| ≤ 7.8 × 10⁻¹⁹ V`**, `singular = 0` |
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ns, 1,342 iters)* | `53,831`, `780k` | `~557 s` *(512C iter-scaled)* | **`16.79 s`** *(v1 `45.61 s`)* | **`~33.2×` E2E** | `max\|dV\| ≤ 0.99 nV` (v1 vs T1), `singular = 0` |
| **800 MHz Integer-N PLL — PEX (R+C+CC)** *(200 ns exact vs 512C EPYC, 20,874 iters)* | `34,756`, `166k`<br>*(45.8k R + 23.7k C, low-fill `lu_nnz=517k`)* | `257.43 s` *(512C EPYC)*<br>*(Fac 42%, Load 36%)* | **`39.89 s`**<br>*(Load `16.3 s`, Fac+Slv `21.7 s`)* | **`6.45×` E2E**<br>*(`14 µs` lock: ~5 h → ~46 min)* | **`max\|dV\| ≤ 5.0 nV`**, `OUT RMS = 0.58 nV`, `singular = 0` |
| **11-bit SAR ADC — PEX (C-only)** *(200 ns, `reltol=1e-3` / `1e-4`)* | `11,135`, `75k` | `27.28 s` / `79.28 s` | **`12.06 s`** *(T1)* / `48.04 s` *(v1)* | **`2.26×`** / `1.65×` | **0 LSB** (`964 == 964`), `RMS = 62.7 µV` |
| **3rd-Order 1-bit SC-DSM — Pre-layout Schematic** *(563 cycles = 92 µs, forced GPU)* | `977`, `6.6k` | **`162.0 s`** | `288.2 s` *(forced `MIN_N=1`)* | **`0.56×`** *(stays on CPU by default)* | **833,949 iters `singular=0`**, `idda` 6-digit match, 289 cycles bit-exact, **`\|ΔENOB\| = 0.01–0.15 bit`** |
| **3rd-Order 15-Level SC-DSM — Pre-layout Schematic** *(1.0 µs)* | `12,308`, `85k` | `147.8 s` *(Load 51%)* | `141.3 s` | `1.05×` *(Load-bound)* | 46,407 iters `singular=0`, all 15 bits `max\|dV\| = 30.1 nV` |

> **Why speedup scales from `6.5×` to `69×` across RC-PEX circuits**: The GPU advantage is governed by sparse LU fill-in (`lu_nnz`). A tree-like low-fill layout (800 MHz PLL RC-PEX, `lu_nnz = 517k`, CPU Factor = 42%) achieves **`6.5×` E2E** (boosted across Factor, GPU RC Load, and OpenMP Trunc/ConvTest), whereas denser RC+CC meshes (`lu_nnz = 1.48M–7.00M`, CPU Factor = 91%–96%) scale to **`30×–69×` E2E**.

### 3. Phase 2 Preview: Broadband `.noise` / `.ac` Complex Uniform Batch (`examples/noise_ubatch/`)

Upstream `ngspice-47` cannot run `.noise` with `option klu` and falls back to single-threaded SPARSE 1.3. The standalone `examples/noise_ubatch/bench_cudss_noise_complex.cu` preview solves $F = 200$ complex FP64 frequency points in a single GPU Uniform Batch (forward + `TRANSPOSE` adjoint + GPU PSD reduction):

| Circuit (`F = 200` frequencies) | CPU `ngspice-47` `.noise` (SPARSE 1.3) | GPU `cuDSS` Complex UBatch (Cold / Steady) | **Speedup** | Reciprocity Error |
|---|---:|---:|---:|---:|
| **SAR ADC — PEX (R+C+CC)** (`N = 38k–42k`) | `69.76 s` | **`0.365 s`** / **`0.239 s`** | **`191×`** / **`292×`** | `2.0 × 10⁻¹³` |
| **SAR ADC — PEX (C-only)** (`N = 11k–15k`) | `3.57 s` | **`0.097 s`** / **`0.057 s`** | **`36.6×`** / **`62.7×`** | `1.2 × 10⁻¹²` |

---

## Architecture Overview

```text
  ngspice-47 KLU Wrapper (klusmp.c + cktload.c)
  ─────────────────────────────────────────────────────────────────────────
  [1-Time Setup & Symbolic Analysis]
    • Zero-copy CSC(A) ──▶ cuDSS CSR(A^T) + CUDSS_SOLVE_MODE_TRANSPOSE
    • Nested Dissection reordering (CUDSS_REORDERING_ALG_DEFAULT): ~2× less fill than KLU
    • Nonsymmetric MC64 matching + static pivot epsilon (1e-15) for ideal V-sources
    • Pre-stamp constant linear R+rshunt (d_Ax_Gconst) & C (d_Ax_Clin) onto GPU once

  [Per Newton-Raphson Transient Iteration]
    • CPU (OpenMP 8T): Evaluate nonlinear devices (BSIM4/OSDI) & flat SoA CAP RHS only
    • H2D Transfer   : Compact nonlinear delta ONLY (~1.4%–26% of nnz, pinned memory)
    • GPU Kernel     : d_Ax = d_Ax_Gconst + ag0 * d_Ax_Clin + delta_NL (+ gmin)
    • Fused Async    : cuDSS REFACTORIZATION ──▶ H2D(b) ──▶ SOLVE ──▶ D2H(x)
                       (single cudaStreamSynchronize per NR iteration, auto-heal NaN guard)
    • CPU (OpenMP)   : Parallel BSIM4/BSIM4v5 ConvTest & Trunc + flat CAP Trunc
```

Key design choices validated by profiling:
- **FP64 Mandatory**: Post-layout RC-PEX networks routinely exhibit condition numbers $\kappa \sim 10^8$ (mΩ supply grids + kΩ signal traces + fF coupling caps). FP32 + iterative refinement diverges by Volts; FP64 sparse LU is memory-bandwidth bound and achieves `~10⁻¹⁶` residual even on consumer/workstation GPUs with 1:64 FP64 ALU ratio.
- **No Accuracy Compromise**: Exact IEEE-754 FP64 direct factorization and unmodified analytical compact device models yield `0 LSB` SAR ADC code agreement and `≤ 0.15 bit` DSM ENOB agreement vs CPU KLU.

---

## Quick Start

### Prerequisites

- Linux x86_64 with an NVIDIA GPU (Volta / Ampere / Ada / Hopper / Blackwell; Compute Capability ≥ 7.0)
- `gcc`, `g++`, `make`, `patch`, `curl`, `tar`
- NVIDIA CUDA Toolkit (`nvcc`, `libcudart`)
- **NVIDIA `cuDSS` 1.0+** (not bundled; install directly from NVIDIA, e.g. via pip or HPC SDK):
  ```bash
  pip install nvidia-cudss-cu13   # or nvidia-cudss-cu12 for CUDA 12
  ```

### One-Command Build

```bash
# Auto-detects CUDSS_ROOT from python3 site-packages if installed via pip,
# or pass CUDSS_ROOT=/path/to/cudss explicitly.
CUDA_HOME=/usr/local/cuda ./scripts/build_ngspice_cuda.sh
```

The script downloads stock `ngspice-47.tar.gz`, applies `patches/ngspice-47-cuda-cudss.patch`, compiles `src/cudss_t1_kernels.cu`, and installs the binary to `./install/bin/ngspice`.

### Running Your Own Netlists

Add `.option klu` (and `.option rshunt=1e12` for PEX decks with floating parasitic capacitance nodes) and run:

```bash
NGSPICE_CUDSS=1 ./install/bin/ngspice -b your_pex_deck.cir
```

To compare against stock CPU KLU using the exact same binary:

```bash
NGSPICE_CUDSS=0 ./install/bin/ngspice -b your_pex_deck.cir
```

### Run the Reproducible PDK-Free Benchmark Suite

```bash
NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
# Include the 35.6k-eq large stress preset (~12 min CPU KLU vs 10.5 s GPU):
PRESETS="schematic medium large" NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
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
| `NGSPICE_CUDSS_VERBOSE` | `1` | Print GPU initialization, fill-in, and final solve statistics |
| `NGSPICE_CUDSS_CHECK_RES` | `0` | Set `1` to compute and print exact `||Ax-b||/||b||` on the first 5 solves |
| `CUDSS_JIT_CACHE_DIR` | *(unset)* | Optional directory to cache cuDSS kernel JIT compilation across runs |

---

## Repository Layout

- `patches/ngspice-47-cuda-cudss.patch` — Unified diff against upstream `ngspice-47`
- `src/cudss_klu_hook.h` — Zero-copy cuDSS KLU hook, Tier-1 template upload, async fused solve, and singular DC-OP auto-heal
- `src/cudss_t1_kernels.cu` — CUDA kernels for GPU `Gconst + ag0 * Clin + delta_NL` matrix assembly
- `scripts/build_ngspice_cuda.sh` — One-command download, patch, and build script
- `bench/` — PDK-free synthetic RC-PEX netlist generator (`gen_pex_bench.py`), waveform verifier (`verify_waveforms.py`), and benchmark runner (`run_bench.sh`)
- `examples/noise_ubatch/` — Standalone Phase 2 Complex Uniform-Batch `.noise` / `.ac` adjoint GPU preview
- `docs/ROADMAP.md` — Development roadmap (Phases 0–3: `.noise` integration, exact $\Delta x$-residual Modified-Newton, multi-GPU Uniform Batch, GPU-resident analytical compact models)

---

## 日本語サマリー（概要と適用範囲）

**大規模 R+C+CC PEX を CUDA（FP64）で最大 69 倍（広帯域 `.noise` は最大 292 倍）高速化する ngspice OSS — `ngspice-cuda`**

- **重要（正直な適用範囲）**: **小規模なプリレイアウト回路（スケマ）は速くなりません**（デフォルトの `NGSPICE_CUDSS_MIN_N=5000` により自動で CPU KLU 実行を維持します）。
- **劇的に速くなる対象**: 寄生抵抗・寄生容量・カップリング容量が大量に含まれる **大規模・フルチップ／フルブロックの R+C+CC ポストレイアウト PEX シミュレーション** です。CPU KLU のボトルネック（全過渡時間の 85〜95%）であるスパース LU 分解と線形 RC スタンプを IEEE-754 FP64 のまま GPU（`NVIDIA cuDSS 1.0`）へオフロードします。
- **実測成果**:
  - PDK 不要ベンチ（`medium` 14k / `large` 35.6k R+C+CC）: **`27.8×` E2E**（`97.1 s → 3.50 s`）/ **`69.3×` E2E**（`729.3 s → 10.52 s`、`worst RMS = 66 nV`）
  - SKY130 11-bit SAR ADC **PEX（RC / R+C+CC, 38k 方程式）**: **約 `30×` E2E**（11-bit コード `0 LSB` 完全一致）
  - SKY130 15-level DSM **PEX（RC / R+C+CC, 53.8k 方程式, 135k R + 149k C）**: 512 コア EPYC CPU KLU 対比 **`31.7×` E2E（10 ps 厳密実測、`max|dV| ≤ 7.8e-19 V`）〜 約 `33×`（10 ns = `16.79 s`）**
  - SKY130 800 MHz Integer-N PLL **PEX（RC / R+C+CC, 34.8k 方程式, 45.8k R + 23.7k C, 低フィルイン `lu_nnz=517k`）**: 512 コア EPYC 対比 **`6.45×` E2E**（200 ns 厳密実測 `257.4 s → 39.9 s`、`max|dV| ≤ 5.0 nV`、14 µs フルロック約 5 時間 → 約 46 分）
  - Phase 2 プレビュー（広帯域 `.noise` 複素 Uniform Batch, $F=200$）: **`191×`（初回込）〜 `292×`（定常）**

---

## License

Patches, helper CUDA kernels, build scripts, and synthetic benchmarks are released under the **BSD 3-Clause License** (see [LICENSE](LICENSE)), matching upstream `ngspice`. Upstream `ngspice` and NVIDIA `cuDSS` / CUDA Toolkit are **not** bundled and must be obtained separately under their respective licenses.
