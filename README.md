<div align="center">

# ngspice-cuda

**Drop-in FP64 CUDA (`cuDSS`) Accelerator for Large Post-Layout PEX in `ngspice`**

*Up to **380×** faster `.dc`, **363×** faster `.tran`, **82×** faster `DCop`, and **60×** faster `.ac`/`.noise`/`.sp` — zero netlist edits, IEEE-754 FP64, single GPU.*

[![CI (pre-master-48)](https://github.com/kentaroy47/ngspice-cuda/actions/workflows/ci.yml/badge.svg?branch=pre-master-48)](https://github.com/kentaroy47/ngspice-cuda/actions/workflows/ci.yml?query=branch%3Apre-master-48)
[![Release](https://img.shields.io/github/v/release/kentaroy47/ngspice-cuda)](https://github.com/kentaroy47/ngspice-cuda/releases)
[![ngspice](https://img.shields.io/badge/ngspice-pre--master--48%20(default)-blue)](#quick-start)
[![CUDA](https://img.shields.io/badge/CUDA-FP64%20cuDSS-76B900)](https://developer.nvidia.com/cudss)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-lightgrey)](LICENSE)

[Quick Start](#quick-start) • [Benchmarks](#benchmarks-at-a-glance) • [Python API (`pyngspice-cuda`)](#zero-parse-python-api-pyngspice-cuda-multi-gpu-ngspicecudapool--transient-noise-sweeps) • [Presets](#accuracy-presets-ngspice_cudss_preset) • [日本語概要](#japanese-summary)

</div>

> **Branch Note (`pre-master-48`)**: This branch defaults `scripts/build_ngspice_cuda.sh`, `Dockerfile`, and CI to upstream `ngspice` **`pre-master-48`** (pinned commit `5314f2386530`, requires `autoconf >= 2.70`, `automake`, `libtool`, `bison`, `flex`). For the stable `ngspice-47` release tarball default, use the [`main`](https://github.com/kentaroy47/ngspice-cuda/tree/main) branch (or pass `NGSPICE_VER=47`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero_benchmark_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero_benchmark_light.png">
    <img alt="ngspice-cuda FP64 GPU Speedup, 1-GPU SAR ADC FFT vs. 8T Commercial SPICE, and 3-GPU Pool Scaling" src="docs/assets/hero_benchmark_light.png" width="100%">
  </picture>
</p>

| **380× / 363×** vs. CPU KLU | **5.1×–5.4×** vs. 8T Commercial | **1.31M** Equations (`4.6 GB`) | **41×–60×** RF & Noise + **+6%** Trannoise |
|---|---|---|---|
| 35.6k PEX `.dc` `306s → 0.80s`<br>35.6k PEX `.tran` `729s → 2.01s` | Unmodified 256-pt 11b SAR FFT on **1 GPU**<br>`256/256 ≤ 1 LSB` · `0` licenses | Unreduced full-macro R+C+CC PEX<br>53.8k SKY130 `DCop` `124.5s → 1.52s` (`82×`) | `.ac`/`.noise`/`.sp` + RF `NF/NFmin`<br>Automatic GPU/CPU white+$1/f$ noise |

> **One-line drop-in** — keeps `ngspice`'s unmodified compact models (`BSIM4`, `OSDI`, `XSPICE`) and netlist syntax; small pre-layout schematics (`< 5k` nodes) automatically stay on CPU KLU (`NGSPICE_CUDSS_MIN_N=5000`) because they already fit in L2/L3 cache.
> ```bash
> OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 ./install/bin/ngspice -b your_pex_deck.cir
> ```

### What `ngspice-cuda` Accelerates (v1.4.0)

| Domain | Key Capabilities | Verified Result |
|---|---|---|
| **Transient (`.tran`) & RLCK** | GPU Tier-1 linear templates (`R+C+L+K+VSRC+E/G/H/F`, `nnz_nl = 1.2%`), GPU linear-cap RHS/`trunc`, fused AVX-512F `BSIM4v5`, Lean `OSDIload`, Chord + Cached Woodbury + Stale-LU GMRES | **363×** on 35.6k RC-PEX (`2.01 s`), **4.20×** on 35k RLCK (`2.80 s`), **5.1×–5.4×** vs. 8T Commercial on 256-pt SAR FFTs |
| **Operating Point (`DCop`) & `.dc`** | Native GPU Tier-1 + Exact-Newton `CKTop` & `DCtrCurv` (`V`/`I`/`R`/`temp` & `pre-master-48` `@inst[param]`), dynamic `Gmin`, `.nodeset`/`.ic` `0.000e+00 V` parity, `sim.dc()` | **81.8×** SKY130 53.8k `DCop` (`1.52 s`, `-32.5%` cold `.tran`), **380×** 35.6k `.dc` (`0.80 s`, `4.66e-13 V`) |
| **RF & Small-Signal (`.ac`/`.noise`/`.sp`)** | `CUDA_C_64F` Multi-RHS Uniform-Batch (`S/Y/Z/Cy/NF/NFmin/Rn/SOpt`), 1-step FP64 IR, frequency-bounded RF RCR (`r_short=0`, `< 0.09%` up to 40 GHz), OpenMP active `.noise` (`1.91×–2.32×`) | **60×** `.ac`/`.noise`, **40.8×** 4-port 35.3k `.sp` (`6.59 s`), **24.3×** 2-port LNA `.sp+NOISE` (`1.48 s`) |
| **Automatic Transient Noise** | Zero-netlist-edit `Philox4x32-10` white + stationary 32-pole OU $1/f^{\gamma}$ flicker across all PEX `R`, `BSIM4v5`/`BSIM4`, and any `OSDI` model (`0.000e+00 V` thread bit-identity) | **+2.3%** white (`8.94 s`) / **+6.1%** white+$1/f$ (`9.27 s`) on 53.8k SKY130 DSM PEX |
| **Setup, Scale & Multi-GPU** | `40×` faster PDK load (lazy `.lib` + `.model` dedup), Paged-Arena `CKTsetup` + `O(1)` `KLUbindLookup`, cuDSS Hybrid GPU+Host VRAM spill, zero-parse `pyngspice-cuda` & `NgspiceCudaPool` | **1.31M eq** in `4.6 GB` VRAM; **3× GPU Pool** runs `2,412` `.dc` pts in `5.26 s` & 12-temp 7nm PVT in `16.56 s` |

See [CHANGELOG.md](CHANGELOG.md) for the complete `v0.1.0 → v1.4.0` engineering history and [bench/test_v14.py](bench/test_v14.py) for the zero-PDK verification suite.

---

## Benchmarks at a Glance

Hardware: **Ada** = Xeon w5-3535X + 1× RTX 6000 Ada 48 GB; **Blackwell (BW)** = Xeon 6511P + 1× RTX PRO 6000 Blackwell Max-Q 96 GB; **CPU Ref** = stock `ngspice-47` (`NGSPICE_CUDSS=0`, KLU 1T). All GPU runs use **1 single GPU with default `NGSPICE_CUDSS=1` (`preset=moderate`)** unless marked `conservative`.

| Benchmark (Extraction Level) | Matrix (`N`) | CPU `ngspice` KLU | **1× GPU `ngspice-cuda`** | **Speedup** | Accuracy / Notes |
|---|---:|---:|---:|---:|---|
| **Pre-layout Schematic** *(PDK-free, R=0)* | `839` | **`0.78 s`** | `1.83 s` *(forced)* | **`0.43×`** *(auto CPU)* | Stays on CPU KLU by default (`MIN_N=5000`) |
| **PDK-Free RC-PEX `large` (`.tran`)** | `35.6k` | `729.3 s` | **`2.01 s`** *(Ada)* | **`363×`** vs. CPU KLU | `RMS 4.84 mV` (`cons` `17.0 µV`, `4.30 s`) |
| **PDK-Free RC-PEX `large` (`.dc` 51-pt / 201-pt)** | `35.6k` | `306.2 s` *(51-pt)* | **`0.80 s`** / **`1.19 s`** *(Ada)* | **`380×`** *(51-pt)* | `max\|dV\| = 4.66e-13 V`; `cons` `1.23 s` (`249×`, `4.10e-13 V`) |
| **3D Coupled RLCK Interposer/PDN (`.tran`)** | `33.9k` | `11.76 s` *(16T)* | **`2.80 s`** *(Ada)* | **`4.20×`** | `11.2k L + 5.6k K + 80 BSIM4`, `nnz_nl=1.2%`; `cons` `5.04e-7 V` |
| **PDK-Free RC-PEX `large` (`.ac` / `.noise`, `F=201`)** | `35.6k` | `284 s` / `285 s` | **`4.74 s`** / **`4.86 s`** *(Ada)* | **`60×`** / **`59×`** | `.noise` `max_rel ≤ 9.3e-9` |
| **3D Coupled RC-PEX (`.sp` 4-port / LNA `.sp+NOISE`)** | `35.3k` / `13.8k` | `268.9 s` / `36.1 s` | **`6.59 s`** / **`1.48 s`** *(Ada)* | **`40.8×`** / **`24.3×`** | `F=200` (20 GHz); `cons` `7.19 s` (`1.07e-11`) / `1.51 s` (`3.53e-11`) |
| **ASAP7 7nm FinFET OSDI `medium` / `xlarge`** | `14.2k` / `60.4k` | `198.3 s` / *>3 h* | **`1.24 s`** / **`3.80 s`** *(BW)* | **`160×`** *(med)* | `cons` `0.0000 mV`; `xl` cold `4.10 s`, 12-temp 3-GPU `16.56 s` |
| **SKY130 15-Level SC-DSM** *(Full R+C+CC, `DCop` & 10 ns)* | `53.8k` | `124.5 s` OP / `1,045 s` tran | **`1.52 s`** OP / **`6.12 s`** cold *(Ada)* | **`81.8×`** OP / **`219×`** tran | `DCop` `1.6e-33 V` (BW `80.2×`); cold `.tran` **`-32.5%`** vs. v1.3 (`9.07 s`) |
| **SKY130 11-bit SAR — Design 1** *(256-pt Unmod)* | `38.3k` | `~48–90 h` *(est.\*)* | **`32.98 min`** *(Ada)* | **`5.37×`** vs. 8T Comm. | `256/256 (100%) ≤ 1 LSB`, `RMS 0.204 LSB`, setup `2.7 s` |
| **SKY130 11-bit SAR — Design 2** *(256-pt Unmod)* | `33.5k` | `~8.1 h` *(est.\*)* | **`34.67 min`** *(Ada)* | **`5.11×`** vs. 8T Comm. | `256/256 (100%) ≤ 1 LSB`, `63.45` vs. `63.78 dB`, setup `2.4 s` |
| **Sub-100 nm Foundry Tile** *(R+C+CC, `cons`)* | `26.2k` | `1,288 s` tran | **`12.26 s`** tran *(BW)* | **`105×`** (`cons`) | `0.3–2.2 mV` RMS; `1.31M`-eq macro runs in `7m 44s` (`4.6 GB`) |

---

## Quick Start

### Prerequisites
- Linux x86_64 with an NVIDIA GPU (Compute Capability ≥ 7.0), `gcc`, `g++`, `make`, `patch`, `curl`, `tar`, `bison`, `flex`, `python3` (with `numpy` for test/benchmark suites)
- NVIDIA CUDA Toolkit (`nvcc`, `libcudart`) and **NVIDIA `cuDSS` 1.0+** (not bundled):
  ```bash
  pip install nvidia-cudss-cu13   # or nvidia-cudss-cu12 for CUDA 12
  ```

### One-Command Build (CLI + `libngspice.so`)
```bash
# Auto-detects CUDSS_ROOT from python3 site-packages (or pass CUDSS_ROOT=/path/to/cudss).
# Builds BOTH ./install/bin/ngspice AND ./install/lib/libngspice.so by default.
# Optional: NGSPICE_VER=pre-master-48 (needs autoconf >= 2.70, automake, libtool);
#           CUDA_ARCH=89|80,89,90; HOST_ARCH_FLAGS="-march=x86-64-v3" for portable clusters;
#           USE_CUDA=0 for stock CPU KLU; BUILD_CLI=0 BUILD_SHARED=1 for libngspice.so only.
CUDA_HOME=/usr/local/cuda ./scripts/build_ngspice_cuda.sh
```

### Zero-Parse Python API (`pyngspice-cuda`), Multi-GPU `NgspiceCudaPool` & Transient Noise Sweeps
Install the zero-dependency Python wrapper (`pip install .` or `PYTHONPATH=./python`) to load large PEX decks & PDKs once into `libngspice.so` and run in-process `alter` / `altermod` / `set_temp` / `set_trannoise` / `set_hybrid_mem` / `op` / `dc` / `tran` / `ac` / `sp` / `noise` sweeps across 1 or more GPUs with direct NumPy vector readback (zero disk I/O, zero re-parse):

```python
from pyngspice_cuda import NgspiceCudaSession, NgspiceCudaPool

# 1. Single-GPU Zero-Parse Session (.dc / .tran / .sp / trannoise)
with NgspiceCudaSession(
    preset="moderate", use_gpu=True, omp_threads=16, ngbehavior="hsa", nomodcheck=True
) as sim:
    sim.source("your_pex_deck.cir")                  # Parse netlist & PDK once (~5.2s on 53.8k SKY130)
    sim.dc("Vclk", 0.0, 1.8, 0.009)                  # 201-pt GPU Tier-1 .dc transfer curve (1.19s on 35.6k)
    sim.sp("lin", 200, "100meg", "20g", do_noise=True)
    s21, nf = sim.vector("S_2_1"), sim.vector("NF")

# 2. Multi-GPU / Multi-Worker Zero-Parse Pool (PVT corners, .dc sweeps, or Monte-Carlo trannoise)
with NgspiceCudaPool(
    "your_pex_deck.cir", gpus=[0, 1, 2], workers_per_gpu=2,
    preset="moderate", ngbehavior="hsa", nomodcheck=True,
) as pool:
    tasks = [
        {
            "temp": float(tc),
            "dc": {"src": "Vclk", "start": 0.0, "stop": 1.8, "step": 0.009},
            "vectors": ("v-sweep", "v(out_0)"),
        }
        for tc in range(0, 120, 10)
    ]
    results = pool.run_sweep(tasks, raise_on_error=True)
```

*Measured on 3× Blackwell GPUs via `NgspiceCudaPool` (`moderate`): **35.6k PEX 12-temp × 201-pt `.dc` (2,412 DC pts)** `13.63 s →` **`5.26 s` (`2.59×`, `2.2 ms/pt`)**; **ASAP7 7nm 60.4k 12-temp PVT** `40.79 s →` **`16.56 s` (`2.46×`, `1.38 s/corner`)**; **SKY130 DSM 53.8k 12-seed white+$1/f$** `130.7 s →` **`48.9 s` (`4.08 s/seed`, `2.67×`)**; **PDK-free 35.6k 12-seed white+$1/f$** `45.5 s →` **`15.0 s` (`3.03×`, `1.25 s/seed`)**.*

### Docker / Apptainer (HPC Clusters)
```bash
# Build portable Volta..Blackwell runtime image (CLI + libngspice.so + pyngspice-cuda + cuDSS):
docker build -t ngspice-cuda:1.4.0 .
# Or target a specific GPU architecture for faster builds (e.g., Ada=89, Hopper=90):
docker build --build-arg CUDA_ARCH=89 -t ngspice-cuda:1.4.0-sm89 .

# Run on a GPU workstation:
docker run --rm --gpus all -v "$PWD:/work" -w /work ngspice-cuda:1.4.0 \
  ngspice -b your_pex_deck.cir

# Run on Slurm / LSF HPC clusters via Apptainer / Singularity (ldconfig baked in, survives --cleanenv):
apptainer build ngspice-cuda.sif docker-daemon://ngspice-cuda:1.4.0
apptainer exec --nv --cleanenv ngspice-cuda.sif ngspice -b your_pex_deck.cir
```

### Run Your Own Netlist
Add `.option klu` (and `.option rshunt=1e12` for floating PEX cap nodes). Set `OMP_NUM_THREADS=8..16` on workstations/servers. Standard `.tran`, `.op`, `.dc`, `.ac`, `.noise`, and `.sp` commands accelerate automatically on GPU:

```bash
# 1. Default Unified Mode (preset=moderate: best speed/accuracy balance for .tran, plus native GPU .ac/.noise):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 ./install/bin/ngspice -b your_pex_deck.cir

# 2. Conservative Exact Mode (stock ngspice timestep sequence, exact Newton, RCR off):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 NGSPICE_CUDSS_PRESET=conservative ./install/bin/ngspice -b your_pex_deck.cir

# 3. Automatic GPU/CPU Transient Noise (zero netlist edits; white + optional 1/f flicker):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 NGSPICE_CUDSS_TRANNOISE=1 \
  NGSPICE_CUDSS_TRANNOISE_FMAX=5G NGSPICE_CUDSS_TRANNOISE_FMIN=1meg NGSPICE_CUDSS_TRANNOISE_SEED=1 \
  ./install/bin/ngspice -b your_pex_deck.cir

# 4. Huge-Circuit Hybrid GPU+Host Memory Mode (spill oversized LU factors to host RAM):
OMP_NUM_THREADS=16 NGSPICE_CUDSS=1 NGSPICE_CUDSS_HYBRID_MEM=1 \
  ./install/bin/ngspice -b your_2m_node_pex.cir

# 5. Multi-GPU / Multi-Corner / Monte-Carlo Concurrent Sweep (1 or more GPUs):
python3 ./scripts/ngspice_cuda_batch.py --ngspice ./install/bin/ngspice --gpus 0,1,2 --workers-per-gpu 1 \
  --repeat 12 --trannoise-fmax 5g --trannoise-fmin 1meg --preset moderate your_pex_deck.cir

# 6. Stock CPU KLU Comparison (exact same binary, 100% stock ngspice-47 stepping):
OMP_NUM_THREADS=8 NGSPICE_CUDSS=0 ./install/bin/ngspice -b your_pex_deck.cir
```

### Run the Automated Verification & Benchmark Suites
```bash
# 1. Self-contained CLI verification suite (zero PDK required; ~15 s):
NGSPICE_BIN=./install/bin/ngspice ./bench/run_v1_tests.sh

# 2. Self-contained pyngspice-cuda / libngspice.so verification suite (GPU + CPU modes):
NGSPICE_LIB=./install/lib/libngspice.so python3 ./bench/test_pyngspice.py

# 3. v1.2.0 Transient Noise & Hybrid Memory physics verification suite (kT/C, BSIM4/4v5, OSDI, Hybrid Mem):
NGSPICE_LIB=./install/lib/libngspice.so python3 ./bench/test_trannoise.py

# 4. v1.3.0 RF .sp/Noise, Cached Parallel Active Trannoise & Multi-Worker Pool verification suite:
NGSPICE_BIN=./install/bin/ngspice NGSPICE_LIB=./install/lib/libngspice.so python3 ./bench/test_v13.py

# 5. v1.4.0 RLCK Tier-1, Frequency-Bounded RCR, GPU DCop/.dc, Arena Setup & OpenMP Active Noise suite:
NGSPICE_BIN=./install/bin/ngspice NGSPICE_LIB=./install/lib/libngspice.so python3 ./bench/test_v14.py

# 6. PDK-free CPU KLU vs. GPU cuDSS benchmark suite:
OMP_NUM_THREADS=8 NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
# Add the 35.6k-eq large preset (~12 min CPU KLU vs. ~2.0–2.5 s GPU):
OMP_NUM_THREADS=8 PRESETS="schematic medium large" NGSPICE_BIN=./install/bin/ngspice ./bench/run_bench.sh
```

---

## Accuracy Presets (`NGSPICE_CUDSS_PRESET`)

Set `NGSPICE_CUDSS_PRESET=conservative | moderate | liberal` (individual env vars always override the preset; automatically disabled on `NGSPICE_CUDSS=0` or `N < MIN_N`):

| Preset | When to Use | Key Mechanisms | 35.6k PEX / 53.8k DSM (Ada) & Accuracy |
|---|---|---|---|
| **`conservative`** | Signoff cross-checks & exact CPU waveform matching | Stock LTE, exact Newton (`CHORD=0`), **RCR OFF**, exact L2-W/L2-K, partial pivoting | **`4.30 s` (`170×`) / `7.04 s` (`148×`)** — `17.0 µV` PEX, **`0.0001 mV`** DSM |
| **`moderate`** *(Default)* | Everyday PEX transient, ADC FFTs, mixed-signal signoff | `SMART_LTE` (`band=1.50`), `GEAR_PRED`, KCL-res `CHORD=2` + L2-W/L2-K, **DC-exact RCR (`r_short=0, tau=0.5 ps`)**, auto-recovered `PIVOT_NONE` | **`2.01 s` (`363×`) / `4.77 s` (`219×`)** — DSM `0.056 mV`, SAR **`256/256 ≤ 1 LSB`**, `singular = 0` |
| **`liberal`** | Fast bring-up & long pre-screens | Looser `SMART_LTE` (`band=1.60`) & `CHORD=2`, **RCR (`r_short=0.02 Ω, r_path=0.05 Ω, tau=1 ps`)**, auto-recovered `PIVOT_NONE` | **`1.86 s` (`392×`) / `4.78 s` (`219×`)** — DSM `0.054 mV`, SAR 5-cyc `5/5 ≤ 1 LSB` |

---

## Single-GPU Continuous 256-pt ADC FFT vs. 8-Thread Commercial SPICE

All GPU runs are **100% unmodified PEX netlists** run continuously on 1× RTX 6000 Ada (`OMP_NUM_THREADS=16`, zero chunking, zero external scripts, zero commercial licenses) against **8-thread Commercial SPICE (standard mode)** on EPYC 9754 at **identical SPICE tolerances** (`reltol=3e-4, vntol=1e-6, abstol=1e-13, method=gear`, `KBIN = 7`, `fin = 140 kHz`, `FS = 5.12 MHz`):

| SKY130 11-bit SAR PEX Design | Solver Configuration | Wall Time | **vs. CPU `ngspice` (est.\*)** | **vs. 8T Commercial** | **SNDR / ENOB** | Cycle Match vs. Signoff Golden\*\* (256 cyc) |
|---|---|---:|---:|---:|---|---|
| **Design 1** *(Dense R+C+CC, `N=38.3k`)* | Commercial 8T Standard (`reltol=3e-4`) | `177.1 min` | `~16–30×` | `1.00×` | `50.82 dB` / `8.15 bit` | `236/256` ≤ 1 LSB (`RMS 0.794 LSB`) |
| | **`ngspice-cuda` (1 GPU, Unmodified)** | **`32.98 min`** | **`~88–163×`** | **`5.37×`** | **`56.23 dB` / `9.05 bit`** | **`256/256 (100%) ≤ 1 LSB`**, **`211/256` exact** (`RMS 0.204 LSB`, `max 0.50 LSB`) |
| **Design 2** *(63.8 dB Hybrid RC-PEX, `N=33.5k`)* | Commercial 8T Standard (`reltol=3e-4`) | `177.2 min` | `~2.8×` | `1.00×` | `57.25 dB` / `9.22 bit` | `253/256` ≤ 1 LSB (`RMS 0.832 LSB`, `max 11 LSB`) |
| | **`ngspice-cuda` (1 GPU, Unmodified)** | **`34.67 min`** | **`~14.1×`** | **`5.11×`** | **`63.45 dB` / `10.25 bit`** | **`256/256 (100%) ≤ 1 LSB`**, **`240/256` (94%) exact** (`RMS 0.250 LSB`, `SFDR 76.25 dB`) |

*\*Estimated CPU `ngspice-47` KLU (`OMP=8`, 1T KLU) runtimes scale directly from measured steady-state per-iteration timings on the exact unmodified netlists (`67.6–125.6 ms/iter × 2.57M` iters = `~48–90 h` on Design 1; `9.36 ms/iter × 3.13M` iters = `~8.1 h` on low-fill Design 2).*
*\*\*Both 8T Commercial SPICE (standard mode, `2.24M` iters on Design 1; `3.07M` iters on Design 2) and `ngspice-cuda` (`2.31M` / `2.98M` iters, `singular = 0` across all `5.29M` NR iterations) ran at matched `reltol=3e-4, method=gear`. Accuracy is audited cycle-by-cycle against the tight signoff commercial golden (`56.41 dB / 9.08 bit` on Design 1; `63.78 dB / 10.30 bit`, `SFDR 76.34 dB` on Design 2), where standard commercial default bypass (`runlvl=3`) drops `~0.9–1.1 bit` ENOB while `ngspice-cuda` stays within `≤ 1 LSB` on `256/256 (100%)` cycles on both designs.*

---

## Native GPU `.ac`, `.noise`, and `.sp` RF Sweeps (`CUDA_C_64F` Uniform-Batch)

Standard `.ac`, `.noise`, and `.sp` (including `donoise=1` RF Noise Figure `NF`/`NFmin`/`Rn`/`SOpt`/`Cy`) commands with `.option klu` automatically offload to FP64 `cuDSS` `CUDA_C_64F` Uniform-Batch (with automatic 2-endpoint + interior affine detection `Y(ω) = A₀ + ωD`, 1-step FP64 iterative refinement under `UBATCH_SIZE > 1` for exact `VSRC` branch currents, VRAM RHS broadcasting, and general non-affine fallback for transmission lines / NQS models):

| Circuit (Broadband Sweep) | `N` / `lu_nnz` | CPU Baseline (Sweep) | **GPU UBatch (`affine=1`)** | **Sweep Speedup** | Parity vs. CPU Reference |
|---|---:|---:|---:|---:|---|
| **PDK-Free RC-PEX `medium` `.ac`/`.noise`** *(F=201, Ada)* | `14.1k` / `1.49M` | `34.9 s` / `35.0 s` *(KLU)* | **`0.89 s`** / **`0.91 s`** | **`39×`** / **`38×`** | `.ac` `≤ 2.5e-5`; `.noise` **`1.8e-8`**, `INTNOIZ 0.00` |
| **PDK-Free RC-PEX `large` `.ac`/`.noise`** *(F=201, Ada)* | `35.6k` / `6.00M` | `284.0 s` / `285.1 s` *(KLU)* | **`4.74 s`** / **`4.86 s`** *(3 chunks)* | **`60×`** / **`59×`** | `.ac` `≤ 2.4e-7`; `.noise` **`9.3e-9`**, `INTNOIZ 1.1e-9` |
| **3D 6-Layer RC-PEX 4-Port `.sp`** *(F=200, 800 solves, Ada)* | `35.3k` / `6.67M` | `259.44 s` *(KLU)* | **`7.57 s`** *(`6.13 s` solve)* | **`34.3×`** | `S_1_1..S_4_4` **`max_rel = 1.08e-11`** |
| **Active LNA + 3D RC-PEX 2-Port `.sp+NOISE`** *(F=200, Ada)* | `13.8k` / `1.55M` | `29.96 s` *(KLU)* | **`1.45 s`** *(`0.96 s` solve)* | **`20.6×`** | `S/Cy/NF/NFmin/Rn/SOpt` **`max_rel = 3.55e-11`** |
| **ASAP7 7nm FinFET OSDI `medium` `.ac`/`.noise`** *(F=201, BW)* | `14.2k` / `1.54M` | `~38 s` / `~34 s` *(KLU)* | **`1.00 s`** / **`1.03 s`** | **`~38×`** / **`~33×`** | `.ac` **`≤ 9.9e-9`**; `.noise` **`9.9e-9`**, `INTNOIZ 3.1e-9` |
| **SKY130 11-bit SAR PEX `.ac`/`.noise`** *(F=201, Ada)* | `38.3k–42.2k` / `0.78M` | `~70 s` *(KLU `.ac`)* / `35.8 min` *(SPARSE `.noise`\*)* | **`0.53 s`** / **`0.62 s`** | **`~130×`** `.ac` *(vs. `35.8 min` SPARSE `.noise`\*)* | `.ac` `4.4e-3`; `.noise` `1.5e-3`, `INTNOIZ 4.0e-4` *(OP-matched)* |

*\*Upstream `ngspice-47` did not support `.noise` under `.option klu` and required legacy `SPARSE 1.3` (`2,150 s` on the 42.2k-eq SAR PEX). `ngspice-cuda` enables both native CPU KLU `.noise` (including non-CUDA builds) and GPU `CUDA_C_64F` Uniform-Batch `.noise` (`0.62 s`).*

---

## Detailed Benchmark Tables

<details>
<summary><b>1. Reproducible PDK-Free Suite (<code>bench/run_bench.sh</code> — Ada &amp; Blackwell across All Presets)</b></summary>

Zero external PDK required (built-in `BSIM4` models + multi-layer `R+C+CC` meshes; `Tran Speedup` excludes one-time parse/symbolic setup):

| Preset | `N` / `nnz(A)` | `lu_nnz` (`KLU → cuDSS`) | CPU KLU (Ada / BW) | GPU `moderate` (Ada / BW) | **Tran Speedup (`moderate`)** | `conservative` / `liberal` (Ada / BW) |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `839` / `5.3k` | `4.4k → 7.3k` | **`1.12 s`** / **`0.78 s`** | `1.84 s` / `1.83 s` *(forced)* | **`0.61×` / `0.43×`** *(auto CPU)* | `RMS 0.28 mV` (`cons`) |
| **`medium`** *(R+C+CC)* | `14.1k` / `101k` | `1.62M → 1.49M` | `97.1 s` / `107.4 s` | — / **`1.53 s`** *(BW)* | **`70.4×`** *(BW, `73.4×` F+S)* | `RMS 2.62 mV`, `0.000000 V` end |
| **`large`** *(R+C+CC)* | `35.6k` / `265k` | `7.00M → 6.12M` | `729.3 s` / `757.9 s` | **`2.01 s`** *(Ada)* / **`2.54 s`** *(BW)* | **`363×`** *(Ada)* / **`298×`** *(BW)* | **`4.30 s` (`170×`, `17.0 µV`) / `5.23 s` (`145×`)** (`cons`) • **`1.86 s` (`392×`) / `2.36 s` (`321×`)** (`lib`) |

</details>

<details>
<summary><b>2. Open-Source ASAP7 7nm FinFET (<code>BSIM-CMG 107.0</code> OSDI — <code>bench/asap7_osdi/</code>)</b></summary>

Reproducible 7nm FinFET (`VDD = 0.70 V`, `Lg = 20 nm`, StrongARM dynamic comparators + active chains + 3D `R+C+CC` mesh via OpenVAF / OSDI on 1× Blackwell Max-Q, 16T OpenMP, `reltol=1e-4`, Gear — zero proprietary PDKs):

| Preset | `N` / `lu_nnz` | FinFETs (`nnz_nl` OSDI) | CPU KLU (`NGSPICE_CUDSS=0`) | **GPU `moderate`** | **Speedup (`moderate`)** | Presets & Verification |
|---|---:|---:|---:|---:|---:|---|
| **`schematic`** *(R=0)* | `209` / `1.3k` | `86` (`99.5%`) | **`0.208 s`** | `0.745 s` *(forced)* | **`0.28×`** *(auto CPU)* | `RMS = 13.3 µV` (`cons`) / `4.0 mV` (`mod`, `0.000000 V` end) |
| **`small`** *(R+C+CC)* | `6.7k → 6.5k` / `0.57M` | `108` (`4.5%`) | `58.54 s` | **`0.85 s`** | **`69×`** | `122` nodes RCR, `100%` L2-W hit, StrongARM `0.700/0.000 V` |
| **`medium`** *(R+C+CC)* | `14.2k → 14.0k` / `1.53M` | `108` (`2.1%`) | `198.30 s` | **`1.24 s`** | **`160×`** | `cons`: **`2.25 s`** (`88×`, **`0.0000 mV`**); `lib`: **`1.20 s`** (`165×`) |
| **`large`** *(R+C+CC)* | `35.9k → 35.6k` / `6.14M` | `184` (`1.4%`) | *>1 h est.* | **`2.77 s`** | — | `229` nodes RCR, `100%` L2-W hit, StrongARM `0.700/0.000 V` (`PASS`) |
| **`xlarge`** *(R+C+CC)* | `60.4k → 60.1k` / `11.65M` | `260` (`1.2%`) | *>3 h est.* | **`4.35 s`** | — | `289` nodes RCR, `lib`: **`4.30 s`**, `cons`: **`8.44 s`**, StrongARM `0.700/0.000 V` (`PASS`) |

Run with: `bash bench/asap7_osdi/setup_asap7_osdi.sh && NGSPICE_BIN=./install/bin/ngspice bash bench/asap7_osdi/run_asap7_bench.sh` (see [bench/asap7_osdi/README.md](bench/asap7_osdi/README.md)).

</details>

<details>
<summary><b>3. Additional SKY130 Mixed-Signal PEX Circuits (15-Level DSM, PLL, C-only, 1,024-pt FFT, 1-GPU Multi-Corner)</b></summary>

| Circuit & Extraction Level | `N` / `nnz(A)` | CPU KLU (`ngspice-47`) | GPU `ngspice-cuda` (1× Ada) | **Tran Speedup** | Accuracy / Notes |
|---|---:|---:|---:|---:|---|
| **3rd-Order 15-Level DSM — PEX (R+C+CC)** *(10 ns)* | `53.8k → 48.8k` / `774k` | `1,045.0 s` *(EPYC)* | **`4.77 s`** *(`mod`)* / **`7.04 s`** *(`cons`)* | **`219×`** *(`148×` `cons`)* | Total E2E **`13.5 s`** (`load 70.8 → 1.79 s`, `parse 10.4 → 0.83 s`, `dedup 0.0000 mV`) |
| **11-bit SAR D1 / D2 — PEX (5-cyc `moderate`)** | `38.3k→28.7k` / `33.5k→23.1k` | — | **`37.96 s`** / **`39.7 s`** *(E2E `40.8 / 42.4 s`)* | Setup **`10×`** (`24 → 2.4 s`) | `9.6k` / `10.3k` RCR (`lu −23% / −31%`); D1 `5/5` exact, D2 `5/5 ≤ 1 LSB` |
| **11-bit SAR D1 — 1-GPU Multi-Corner (`B=1 → 4`)** | `38.3k` (`lu=740k`) | — | `160.9 →` **`69.3 s/corner`** *(MPS)* | **`2.32×` 1-GPU** *(at `B=4`)* | `scripts/ngspice_cuda_batch.py` (`bench_pex_large`: `1.35×` at `B=4` with or without MPS) |
| **11-bit SAR — PEX (R+C+CC)** *(200 ns, `reltol=1e-4`)* | `38.3k` / `191k` | `~1,207 s` *(iter-scaled)* | `41.0 s` *(`conservative`)* | **`~29.4×`** *(`cons`)* | **0 LSB** (`951 == 951`), edge `Δ = 7.4 ps` |
| **11-bit SAR — PEX (R+C+CC)** *(1,024-pt FFT, 1,025 cyc)* | `38.3k` / `191k` | `~18.7 days` *(est.)* | `8.45 h` *(`conservative`)* | **`~53×`** | `ENOB = 9.018 bit` (`Δ = -0.029 bit`), `singular = 0` |
| **800 MHz Integer-N PLL — PEX (R+C+CC)** *(200 ns, low-fill)* | `34.8k` / `166k` | `257.4 s` *(EPYC)* | `39.9 s` *(`conservative`)* | **`6.45×`** | `max\|dV\| ≤ 5.0 nV`, `OUT RMS = 0.58 nV` |
| **11-bit SAR — PEX (C-only)** *(200 ns, `reltol=1e-3`)* | `11.1k` / `75k` | `27.3 s` | `12.1 s` *(`conservative`)* | **`2.26×`** | **0 LSB**, `RMS = 62.7 µV` |
| **SC-DSM — Pre-layout Schematics** *(`977` / `12.3k` eqs)* | `1.0k` / `12.3k` | `162 s` / `148 s` | `288 s` *(forced)* / `141 s` | `0.56×` / `1.05×` | Load-bound (stays on CPU for small `N`) |

*Speedup scales directly with LU fill-in (`lu_nnz`): low-fill tree PEX (`405k–740k`) yields `6.5×–30×`, while dense R+C+CC meshes (`1.5M–12M`) yield `70×–363×` (`392×` in `liberal`).*

</details>

<details>
<summary><b>4. Anonymized Sub-100 nm Foundry CMOS PEX (Up to 1.31M Equations / 105× Exact vs. CPU KLU)</b></summary>

Evaluated on 1× Blackwell Max-Q 96 GB vs. 8-thread CPU baselines on EPYC (`conservative` exact stepping with default `NGSPICE_CUDSS_RESMIN=1e-3` stub guard on GPU):

| Anonymized Design (`PEX R+C+CC`) | `N` / `lu_nnz` | CPU KLU (EPYC) | 8T Commercial SPICE | GPU `ngspice-cuda` (BW 96 GB) | **Speedup vs. CPU KLU** |
|---|---:|---:|---:|---:|---:|
| **Design A: Comparator + CDAC Slice** *(4.5 ns)* | `10.3k` / `241k` | *aborted* | `11.3 s` *(Exact)* | **`4.45 s` wall** (`3.65 s` tran) | *GPU completes (`2.5×` vs. 8T)* |
| **Design B: Switched-Cap Array Bank** *(6.0 ns)* | `23.8k` / `897k` | `286 s` wall | `58.8 s` *(Exact)* | **`11.0–13.2 s` wall** | **`25–30×` tran** *(`4.5–5.3×` vs. 8T)* |
| **Design C: High-Density Coupling Tile** *(5.0 ns)* | `26.2k` / **`3.71M`** | `1,288 s` tran (`1,292 s` wall) | `62.9 s` *(Exact)* | **`12.26 s` tran** (`14.57 s` wall) | **`105.1×` tran** *(`4.3×` vs. 8T)* |
| **Design D: Million-Node Full Macro** *(5.0 ns, ~43k MOS)* | **`1.31M`** / **`331.5M`** | *>10 h est.* | `6m 08s–14m 15s` *(Reduced)* | **`7m 44s` wall** (`4.6 GB` VRAM) | *Zero RC reduction, `1.0 mV` end-value match* |

*`NGSPICE_CUDSS_RESMIN=1e-3` (active only on GPU when `N >= 5000`, skipping `_int1` behavioral-cap resistors) prevents FP64 conditioning blowup from sub-mΩ extracted metal stubs (`≤ 1.3 µV` RMS impact on signal-net PEX). Set `NGSPICE_CUDSS_RESMIN=0` or `1e-5` for PDN IR-drop meshes, sub-mΩ sense shunts, or high-Q inductors.*

</details>

---

## Configuration & Environment Variables

### Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `NGSPICE_CUDSS` | `1` | Master switch (`1` = GPU cuDSS, `0` = stock CPU KLU) |
| `NGSPICE_CUDSS_PRESET` | `moderate` | Accuracy/speed preset: `conservative` (stock LTE/Newton), `moderate` (default), or `liberal` (fastest). Auto-disabled on `NGSPICE_CUDSS=0` or `N < MIN_N`. |
| `NGSPICE_CUDSS_MIN_N` | `5000` | Minimum matrix dimension `N` routed to GPU (smaller schematics stay on CPU) |
| **`NGSPICE_CUDSS_RCR`** | `1` *(mod/lib)* / `0` *(cons)* | In-memory setup-time DC-exact Elmore-bounded passive RCR condensation (`0` disables; covers `.tran` and frequency-bounded `.ac`/`.noise`/`.sp` with `r_short=0`) |
| **`NGSPICE_CUDSS_RCR_AC`** | `1` *(mod/lib)* / `0` *(cons)* | Override frequency-bounded in-memory RCR for `.ac`/`.noise`/`.sp` independently (`NGSPICE_CUDSS_RCR_AC_EPS` controls $\varepsilon_{\mathrm{ac}}$, default `0.005` mod / `0.015` lib) |
| `NGSPICE_CUDSS_DEDUP_MODELS` | `1` | Post-`.if`/post-`numparam` identical subcircuit `.model` group deduplication (`0` disables; auto-disabled on `altermod`; preserves Monte Carlo `AGAUSS`/`UNIF`) |
| `NGSPICE_CUDSS_AC` | `1` | Native GPU `CUDA_C_64F` Uniform-Batch solver for `.ac`, `.noise`, and `.sp` (`0` = CPU KLU) |
| `NGSPICE_CUDSS_AC_BATCH` | `0` *(auto)* | Max frequencies per VRAM UBatch chunk (`0` = auto-sized to 55% free VRAM, cap `256`) |
| `NGSPICE_CUDSS_AC_IR` | `1` *(UBatch)* / `0` | FP64 iterative refinement steps for `.ac`/`.noise`/`.sp` UBatch (`1` by default when `chunk_B > 1` for exact `VSRC` branch currents) |
| `NGSPICE_CUDSS_TRANNOISE` | `0` | Enable automatic GPU/CPU transient noise injection (`1` = on; zero netlist edits) |
| `NGSPICE_CUDSS_TRANNOISE_FMAX` | *auto* | Max noise bandwidth [Hz] (SPICE suffixes `k/meg/g` supported; auto-derived from `0.25 / CKTmaxStep` when unset) |
| `NGSPICE_CUDSS_TRANNOISE_FMIN` | `0` | Optional lower cutoff [Hz] for stationary OU $1/f^{\gamma}$ flicker noise (`0` = white thermal/shot noise only) |
| `NGSPICE_CUDSS_TRANNOISE_SEED` | `1` | 64-bit deterministic `Philox4x32-10` RNG seed for reproducible Monte-Carlo noise ensembles |
| `NGSPICE_CUDSS_HYBRID_MEM` | `0` | Enable `cuDSS` Hybrid GPU+Host memory mode (`1` = spill oversized LU factors into pinned host RAM; `.tran` + `.ac`/`.noise`) |
| `NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB` | `0` *(auto)* | Optional GPU VRAM cap [MB] in Hybrid Memory Mode (`0` = cuDSS auto; clamped to `>= CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN`) |
| `NGSPICE_CUDSS_RESMIN` | `1e-3` *(GPU)* / `0` *(CPU)* | Sub-mΩ stub guard on GPU when `N >= MIN_N` (`0` disables; applied per-element before parallel RCR summing) |

<details>
<summary><b>Advanced Environment Variable Reference (64 Overrides)</b></summary>

Any explicit override below takes precedence over `NGSPICE_CUDSS_PRESET`:

| Variable | Default (`moderate`) | Description |
|---|---:|---|
| `NGSPICE_CUDSS_TRANNOISE_SCALE` | `1.0` | Noise amplitude multiplier (`1.0` = physical, `0.0` = noiseless verification) |
| `NGSPICE_CUDSS_TRANNOISE_TSTART` | `0.0` | Start time [s] for noise injection (smooth $C^0$ ramp over first noise step `dt_n`) |
| `NGSPICE_CUDSS_TRANNOISE_DEVICES` | `all` | Comma-separated subset of noisy device classes: `all`, `res`, `mos`, `osdi` |
| `NGSPICE_CUDSS_TRANNOISE_MAXSTEP` | `1` | Clamp `CKTmaxStep <= 0.25 / fmax` (`0.5 * dt_n`, `>= 2×` Nyquist; `0` uses zero-aliasing step-averaged OU) |
| `NGSPICE_CUDSS_RCR_RSHORT` | `0.0` *(0.02 `lib`)* | Stage-1 tiny-resistor shorting threshold [Ω] (`0.0` in `moderate` guarantees 100% DC-exact IR drop) |
| `NGSPICE_CUDSS_RCR_RPATH` | `0.0` *(0.05 `lib`)* | Stage-1 cumulative shorted path-resistance budget [Ω] |
| `NGSPICE_CUDSS_RCR_TAU_PS` | `0.5` *(1.0 `lib`)* | Stage-2 min-heap TICER & open-stub (`tail_tau`) Elmore delay ceiling [ps] |
| `NGSPICE_CUDSS_RCR_MAXDEG` | `6` | Maximum resistive node degree eligible for Stage-2 TICER elimination (`0..6`) |
| `NGSPICE_CUDSS_RCR_ZEROFILL` | `1` | Enforce zero resistive fill-in growth (`add_r <= deg`) during Stage-2 TICER |
| `NGSPICE_BSIM4_BYPASS` | `1` | Exact-`BSIM4v5convTest` + charge-conserving 8-MOS SIMD chunk bypass (`0` disables) |
| `NGSPICE_BSIM4_BYPASS_VTOL` | `1e-7` | Max terminal voltage delta cap [V] for `NGSPICE_BSIM4_BYPASS=1` (caps `0.1 * vntol`) |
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
| `NGSPICE_CUDSS_FAC_ALG` | `-1` *(auto)* | Factorization algorithm (`-1` = auto: `MULTIBLOCK` for `PIVOT_NONE` with `nz ≥ 180k`, else cuDSS `DEFAULT`) |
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
| `NGSPICE_CUDSS_ND_LEVELS` | `auto` | Nested Dissection levels (`auto` sets `11` for `15k ≤ N < 45k`, `12` for `45k ≤ N ≤ 100k`; `0` restores cuDSS auto) |
| `NGSPICE_CUDSS_AC_REFAC` | `1` | Use `CUDSS_PHASE_REFACTORIZATION` on multi-chunk `.ac`/`.noise` chunks `c >= 1` |
| `NGSPICE_CUDSS_AC_STATIC_EPS` | `0` | Opt-in `1e-15` static pivot epsilon in `.ac`/`.noise` (default `0` preserves low-frequency capacitive pivots) |
| `NGSPICE_CUDSS_CHORD_JTOL` | `0.60` *(0.80 `lib`)* | Chord relative Jacobian drift threshold |
| `NGSPICE_CUDSS_CHORD_JFLOOR` | `3e-5` | Chord conductance floor in Siemens |
| `NGSPICE_CUDSS_CHORD_VTOL` | `1e-7` *(5e-7 `lib`)* | Step-weighted Chord current threshold `\|ΔG\|·\|ΔV_iter\|` [A] (`iterno >= 2`) |
| `NGSPICE_CUDSS_CHORD_VTOL1` | `1e-8` *(5e-8 `lib`)* | Drift-weighted Chord current threshold `\|ΔG\|·\|V - V_fac\|` [A] (`iterno == 1`) |
| `NGSPICE_CUDSS_CHORD_DTOL` | `0.0` | Optional diagonal-scaled Chord threshold (`0` disables) |
| `NGSPICE_CUDSS_CHORD_AG0TOL` | `auto` | Chord `ag0` timestep-ratio threshold (`auto`: `0.05` when `R_est < 11`, else `0.50` `mod` / `0.80` `lib`) |
| `NGSPICE_CUDSS_CHORD_MAX` | `24` *(28 `lib`)* | Max consecutive Chord skips before forced refactor (`12` / `16` when `WOODBURY=0`) |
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

## Architecture Overview

```text
  ngspice-47 Frontend + KLU Wrapper (inpcom.c + subckt.c + klusmp.c + cktload.c + acan.c + noisean.c)
  ────────────────────────────────────────────────────────────────────────────────────────────────────
  [1-Time Frontend & Setup]
    • Lazy .lib section loading + O(1) param tokenizer + post-.if/numparam multi-bin .model dedup
    • In-Memory Passive RCR (cudss_rcr.h, mod/lib): DC-exact Elmore-bounded min-heap TICER (deg<=6, tail_tau)
    • O(n+nz) KLU matrix compaction + Zero-copy CSC(A) ──▶ cuDSS CSR(A^T) + CUDSS_SOLVE_MODE_TRANSPOSE
    • Pre-stamp constant linear R+rshunt (d_Ax_Gconst) & C (d_Ax_Clin) onto GPU once; strip C==0
  [Per Newton-Raphson Transient Iteration (.tran)]
    • GPU Overlap     : Pre-assemble d_Ax_Gconst + ag0 * d_Ax_Clin concurrently with CPU load
    • CPU (OMP)       : Fused 8-wide AVX-512F BSIM4v5 (L1-B2 + charge-safe bypass) / flat-OMP OSDI + CSR gather
    • GPU Linear Cap  : Linear-cap RHS & CAPtrunc 100% on GPU (L0-A)
    • Zero-Copy Solve : Pinned (CKTrhs, CKTrhsOld) direct DMA + compact NL delta ──▶ Double-buffered d_x/d_x_prev:
                        (a) cuDSS REFACTOR+SOLVE (auto-recovered PIVOT_NONE + MULTIBLOCK when nz >= 180k), or
                        (b) Step-Weighted KCL-res CHORD + Tier L2-W Cached Incremental Woodbury (Multi-RHS Y bank)
                            + Tier L2-K Row-Weighted Stale-LU GMRES (CGS2 Arnoldi m<=6, zero-CKTload fallback)
                        ──▶ Fused GPU NIconvTest ──▶ D2H(x) ──▶ Non-mutating RCR output reconstruction
  [Broadband Small-Signal & RF Sweeps (.ac, .noise & .sp)]
    • Affine Probe    : 2-endpoint + interior Y(w_a), Y(w_b) check ──▶ VRAM Y_k = A0 + w_k*D
    • Complex UBatch  : CUDA_C_64F Multi-RHS cuDSS (TRANSPOSE forward .ac/.sp + NORMAL adjoint .noise/.sp)
                        + 1-step FP64 IR (UBatch) + OpenMP RESnoise (general non-affine fallback)
```

- **FP64 Mandatory**: Post-layout RC-PEX condition numbers routinely exceed `κ ~ 10⁸`; FP64 sparse LU is memory-bandwidth bound and achieves `~10⁻¹⁶` residual even on workstation GPUs.

---

## Repository Structure

```text
ngspice-cuda/
├── .github/workflows/
│   └── ci.yml                    # Zero-GPU GitHub Actions CI (non-CUDA CPU + CUDA x86-64-v3 ABI/wheel checks)
├── src/
│   ├── cudss_klu_hook.h          # cuDSS FP64 real + CUDA_C_64F UBatch backend, Tier-1/L0/L2/L2-K/L2-W engine
│   ├── cudss_t1_kernels.cu       # CUDA kernels: linear-RC, GPU cap RHS/trunc, Chord/Woodbury/GMRES, NIconv, affine UBatch
│   └── b4v5_simd8.cpp            # Tier L1-B2: 8-wide pure AVX-512F+FMA BSIM4v5 (runtime CPUID guarded)
├── patches/
│   ├── ngspice-47-cuda-cudss.patch             # Default stable unified patch against upstream ngspice-47 (81 files)
│   ├── ngspice-pre-master-48-cuda-cudss.patch  # Optional patch against upstream pre-master-48 (79 files, pinned SHA)
│   └── upstream_prs/                           # 5 standalone pure-C git format-patch PRs (zero CUDA) for upstream pre-master-48
├── python/
│   └── pyngspice_cuda.py         # Zero-dependency in-process Python API for libngspice.so (direct NumPy readback)
├── scripts/
│   ├── build_ngspice_cuda.sh     # One-command CLI + libngspice.so builder (CUDA cu12/cu13 auto-detect + USE_CUDA=0)
│   └── ngspice_cuda_batch.py     # Multi-GPU / multi-worker concurrent PVT & trannoise batch runner
├── bench/
│   ├── run_v1_tests.sh           # Self-contained CLI automated verification suite (zero PDK required)
│   ├── test_pyngspice.py         # Automated pyngspice-cuda / libngspice.so verification suite (GPU & CPU modes)
│   ├── test_trannoise.py         # Automated v1.2.0 transient noise & Hybrid Memory physics suite
│   ├── test_v13.py               # Automated v1.3.0 RF .sp/noise, parallel trannoise & NgspiceCudaPool suite
│   ├── test_v14.py               # Automated v1.4.0 RLCK Tier-1, freq-RCR, DCop/.dc, Arena & OpenMP noise suite
│   ├── gen_pex_bench.py          # Zero-PDK CMOS + 3D R+C+CC PEX netlist generator
│   ├── run_bench.sh              # End-to-end CPU KLU vs. GPU cuDSS benchmark & accuracy verifier
│   ├── verify_waveforms.py       # Uniform-grid waveform max/RMS diff checker
│   ├── rcr_reduce.py             # Standalone path-bounded passive RCR netlist reducer (conserves C_tot)
│   └── asap7_osdi/               # Reproducible ASAP7 7nm FinFET (BSIM-CMG 107.0 OSDI) suite
├── examples/
│   └── noise_ubatch/             # Standalone CUDA_C_64F Uniform-Batch .noise reference prototype
├── docs/
│   └── ROADMAP.md                # Phased development roadmap (v0.1.0 → v1.4.0 & v1.x)
├── Dockerfile                    # Multi-stage CUDA 12.6 + cuDSS + CLI + libngspice.so + pyngspice-cuda image
├── pyproject.toml                # PEP-621 packaging metadata for pyngspice-cuda
├── CHANGELOG.md                  # Full version history (v0.1.0 → v1.4.0)
└── LICENSE                       # Modified BSD 3-Clause (matching ngspice)
```

---

## Roadmap, Changelog & License

See [docs/ROADMAP.md](docs/ROADMAP.md) for the completed Phase 0–4E milestones (`v0.1.0` → `v1.4.0`) and post-1.4 research directions, and [CHANGELOG.md](CHANGELOG.md) for the complete release history.

- **License**: Modified BSD 3-Clause (matching upstream `ngspice`). NVIDIA `cuDSS` and CUDA Toolkit are external dependencies not redistributed here.
- **Acknowledgements**: Built on [ngspice-47](https://ngspice.sourceforge.io/), [SuiteSparse KLU](https://github.com/DrTimothyAldenDavis/SuiteSparse), and [NVIDIA cuDSS](https://developer.nvidia.com/cudss).

---

<a id="japanese-summary"></a>
## 日本語概要

`ngspice-cuda` は、本家 `ngspice-47` / `pre-master-48` のコンパクト素子モデル（`BSIM4` / `OSDI` / `XSPICE`）やネットリスト書式を一切変えずに、**大規模ポストレイアウト R+C+CC / RLCK PEX 解析**を NVIDIA GPU（IEEE-754 **FP64** `cuDSS`）で高速化するドロップインパッチセットです。

- **圧倒的な高速化（1 GPU・無改変ネットリスト）**：35.6k PEX `.dc` 最大 **`380×`**・`.tran` 最大 **`363×`**・実チップ 53.8k SKY130 DSM `DCop` **`81.8×`**・`.ac`/`.noise` 最大 **`60×`**・4 ポート `.sp` **`40.8×`**・35k 結合 RLCK `.tran` **`4.20×`**。11-bit SAR ADC 256 点 FFT では 1 GPU 単体で 8 スレッド商用 SPICE（標準モード・同一許容誤差）を **`5.1×–5.4×`** 上回り、`1.31M` 方程式の無縮約 PEX を `4.6 GB VRAM` で完走します。
- **小規模回路への誠実な設計**：数千ノード未満のプレレイアウト回路は CPU KLU がすでに L2/L3 キャッシュ内で高速動作するため、デフォルト（`NGSPICE_CUDSS_MIN_N=5000`）では自動的に CPU KLU を維持します。
- **フル機能対応**：自動 GPU/CPU 過渡ノイズ（白雑音＋定常 OU $1/f$ フリッカ、+2.3%〜+6.1% オーバーヘッド）、周波数制限インメモリ RF RCR、Paged-Arena `CKTsetup`、OpenMP 並列アクティブ `.noise`/`.sp+NOISE`、cuDSS ハイブリッドメモリ、およびマルチ GPU ゼロ再パース Python API（`pyngspice-cuda` / `NgspiceCudaPool`）を完備しています。
