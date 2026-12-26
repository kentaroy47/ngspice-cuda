# Open-Source ASAP7 7nm FinFET (BSIM-CMG OSDI) RC-PEX Benchmark Suite

Self-contained, reproducible **7nm FinFET (`BSIM-CMG 107.0` via OpenVAF / OSDI)** mixed-signal post-layout `R+C+CC` PEX benchmarks for `ngspice-cuda`. Zero proprietary PDKs, zero NDA files, zero `sudo` required.

## Why OSDI FinFET Models Work Seamlessly with `ngspice-cuda`

`ngspice-47` supports modern Verilog-A compact models such as **BSIM-CMG** via **OSDI** (`--enable-osdi`, compiled by OpenVAF). Because `ngspice-cuda`'s Tier-1 GPU assembly classifies matrix entries by device class during `CKTsetup`:

- All OSDI FinFET Jacobian entries (`BSIM-CMG`) are automatically tracked in the compact nonlinear update set (`nnz_nl`, typically **1%–5%** of `nnz(A)` in post-layout RC-PEX netlists).
- The remaining **95%–98%+** linear parasitic `R+C+CC` matrix stays **100% GPU-resident** (assembled in VRAM via `CUDSS_T1`), and all linear parasitic capacitors run on GPU via **Tier L0-A (`L0_gpucap`)** for RHS and LTE truncation.
- Exact FP64 `cuDSS` direct LU factorization handles the heavy 3D parasitic fill-in (`lu_nnz` in the millions) without modifying the Verilog-A device equations.

> **Scope note:** This suite uses the open predictive **ASAP7 r1p7** 7nm FinFET PDK (BSD-3-Clause) with standard Berkeley **BSIM-CMG 107.0**. Commercial foundry FinFET PDKs that depend on proprietary binary device-interface plugins (e.g., vendor aging/stress shared libraries) are not supported by ngspice OSDI.

---

## Quick Start (One Command)

Prerequisites: `ngspice-cuda` built with `--enable-osdi` (default in `scripts/build_ngspice_cuda.sh`), `curl`, `python3` with `numpy`, and `libLLVM` 18 (for the prebuilt `openvaf-r` Linux x86_64 binary).

```bash
# 1. One-time zero-sudo setup (~5s): downloads SHA-256-verified OpenVAF-Reloaded,
#    compiles BSIM-CMG 107.0 -> bsimcmg107.osdi, and adapts ASAP7 r1p7 TT/FF/SS cards
bash bench/asap7_osdi/setup_asap7_osdi.sh

# 2. Run CPU KLU vs GPU cuDSS (default: schematic + small + medium, ~4.5 min total)
NGSPICE_BIN=/path/to/ngspice bash bench/asap7_osdi/run_asap7_bench.sh

# 3. Optional GPU-only scaling test on large (36k eqs) & xlarge (60k eqs) (~35s total)
GPU_ONLY=1 PRESETS="large xlarge" NGSPICE_BIN=/path/to/ngspice \
  bash bench/asap7_osdi/run_asap7_bench.sh
```

---

## Benchmark Circuit Description (`gen_asap7_pex_bench.py`)

Each preset generates a mixed-signal **ASAP7 7nm FinFET (`VDD = 0.70 V`, `Lg = 20 nm`)** circuit combining:
1. **Differential 7nm FinFET StrongARM Dynamic Comparators** (`nmos_lvt` / `pmos_lvt`, 11 FinFETs each) resolving a `±5 mV` differential input (`V_in+ = 0.405 V`, `V_in- = 0.395 V`) and verified to reach full rail (`0.700 V / 0.000 V`) during evaluation.
2. **Active FinFET Buffer / Switch Chains** mixing `nmos_rvt`/`pmos_rvt` and high-$V_{th}$ `nmos_sram`/`pmos_sram` devices switching through segmented RC+CC signal interconnects with inter-stage crosstalk coupling.
3. **Multi-Layer 3D Power/Ground + Interconnect `R+C+CC` Mesh** with perimeter power-ring anchors (avoiding artificial hub fill-in so CPU KLU ordering stays fair).

---

## Measured Results (`v1.0.0`, RTX PRO 6000 Blackwell Max-Q, cuDSS 1.0, 16T OpenMP, `reltol=1e-4`, Gear)

| Preset | Equations `N` | `R` / `C+CC` | FinFETs (StrongARM) | `lu_nnz` (cuDSS) | `nnz_nl` (OSDI) | CPU KLU (`NGSPICE_CUDSS=0`) | **GPU `moderate` (Default)** | **Speedup (`moderate`)** | `conservative` / Verification |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`schematic`** | `209` | `0` / `20` | `86` (`2`) | `1.3k` | `99.5%` | **`0.208 s`** | `0.745 s` *(forced)* | **`0.28×`** *(auto CPU)* | `cons` `RMS = 13.3 µV` (**PASS**) |
| **`small`** | `6,691` | `12.5k` / `13.6k` | `108` (`4`) | `0.57M` | `4.5%` | `58.54 s` | **`0.85 s`** | **`69×`** | `122` nodes RCR, StrongARM `0.700/0.000 V` (**PASS**) |
| **`medium`** | `14,179` | `27.4k` / `29.5k` | `108` (`4`) | `1.53M` | `2.1%` | `198.30 s` | **`1.24 s`** | **`160×`** | `cons`: **`2.25 s`** (`88×`, `0.0000 mV`); `lib`: **`1.20 s`** (`165×`) |
| **`large`** | `35,866` | `70.0k` / `79.6k` | `184` (`8`) | `6.14M` | `1.4%` | *(>1 h single-thread KLU)* | **`2.77 s`** | — | `229` nodes RCR, StrongARM `0.700/0.000 V` (**PASS**) |
| **`xlarge`** | `60,434` | `118.5k` / `134.4k` | `260` (`12`) | `11.65M` | `1.2%` | *(>3 h single-thread KLU)* | **`4.35 s`** | — | `cons`: **`8.44 s`**; `lib`: **`4.30 s`**; StrongARM `0.700/0.000 V` (**PASS**) |

- **Honest pre-layout boundary (`schematic`)**: At `N = 209`, GPU launch overhead exceeds CPU KLU (`0.28×` when forced via `NGSPICE_CUDSS_MIN_N=1`); by default (`NGSPICE_CUDSS_MIN_N=5000`), pre-layout circuits automatically stay on CPU KLU.
- **Exact & fast convergence (`medium` / `xlarge`)**: `conservative` preserves stock stepping (`2.25 s` / `88×` on `medium`, exact `RMS ≤ 1.3 µV` vs. CPU KLU); default `moderate` reaches **`160×`** (`1.24 s`) on `medium` and **`4.35 s`** on `60.4k`-eq `xlarge` with flat-OpenMP OSDI load and `0` singular matrices.

---

## Upstream Attributions & Licenses
- **ASAP7 PDK r1p7**: Arizona State University / The OpenROAD Project (`The-OpenROAD-Project/asap7_pdk_r1p7`, BSD-3-Clause).
- **BSIM-CMG 107.0.0**: UC Berkeley BSIM Group (Verilog-A source fetched via `CedarEDA/CMC.jl`).
- **OpenVAF-Reloaded**: `OpenVAF/OpenVAF-Reloaded` (Verilog-A to OSDI compiler).
