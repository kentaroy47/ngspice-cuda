#!/usr/bin/env bash
# Reproducible open-source ASAP7 7nm FinFET (BSIM-CMG 107 OSDI) RC+CC PEX benchmark suite
# comparing CPU KLU vs GPU cuDSS (Tier-1 + L0-A GPUCAP + OSDI).
#
# Usage:
#   NGSPICE_BIN=/path/to/ngspice PRESETS="schematic medium large" ./run_asap7_bench.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NGSPICE_BIN="${NGSPICE_BIN:-ngspice}"
ASAP7_OSDI_DIR="${ASAP7_OSDI_DIR:-$SCRIPT_DIR/asap7_env}"
WORK_DIR="${WORK_DIR:-$(pwd)/asap7_bench_out}"
PRESETS="${PRESETS:-schematic small medium}"
GPU_ONLY="${GPU_ONLY:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CORNER="${CORNER:-tt}"

if [ ! -f "$ASAP7_OSDI_DIR/bsimcmg107/bsimcmg107.osdi" ] || [ ! -f "$ASAP7_OSDI_DIR/models/asap7_osdi.lib" ]; then
  echo "ASAP7 OSDI environment not found at $ASAP7_OSDI_DIR — running setup_asap7_osdi.sh..."
  bash "$SCRIPT_DIR/setup_asap7_osdi.sh" "$ASAP7_OSDI_DIR"
fi

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== ngspice-cuda ASAP7 7nm FinFET (BSIM-CMG OSDI) RC-PEX Benchmark Suite ==="
echo "Binary    : $NGSPICE_BIN"
echo "ASAP7 Dir : $ASAP7_OSDI_DIR (corner=$CORNER)"
echo "Presets   : $PRESETS (accuracy preset: ${NGSPICE_CUDSS_PRESET:-moderate})"
echo ""

if [ -z "${TOL_RMS:-}" ]; then
  case "${NGSPICE_CUDSS_PRESET:-moderate}" in
    conservative|exact|0) TOL_RMS="1e-3" ;;
    *)                    TOL_RMS="1e-2" ;;
  esac
fi

for preset in $PRESETS; do
  deck="$WORK_DIR/bench_asap7_${preset}.cir"
  "$PYTHON_BIN" "$SCRIPT_DIR/gen_asap7_pex_bench.py" \
    --preset "$preset" --asap7-dir "$ASAP7_OSDI_DIR" --corner "$CORNER" --out "$deck"

  if [ "$GPU_ONLY" != "1" ]; then
    echo "--- [$preset] Running CPU KLU (NGSPICE_CUDSS=0) ---"
    OMP_WAIT_POLICY=PASSIVE NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b "$deck" > "$WORK_DIR/log_${preset}_klu.txt" 2>&1
    if grep -qi "tran simulation(s) aborted" "$WORK_DIR/log_${preset}_klu.txt"; then
      echo "ERROR: [$preset] CPU KLU transient aborted!" >&2
      grep -iE "timestep|aborted|error" "$WORK_DIR/log_${preset}_klu.txt" | head -n 5 >&2
      exit 1
    fi
    mv asap7_pex_out.dat "$WORK_DIR/out_${preset}_klu.dat"
  fi

  EXTRA_ENV=""
  if [ "$preset" = "schematic" ]; then
    EXTRA_ENV="NGSPICE_CUDSS_MIN_N=1"
  fi
  echo "--- [$preset] Running GPU cuDSS (NGSPICE_CUDSS=1 NGSPICE_CUDSS_T1=1 $EXTRA_ENV) ---"
  env OMP_WAIT_POLICY=PASSIVE NGSPICE_CUDSS=1 NGSPICE_CUDSS_T1=1 NGSPICE_CUDSS_VERBOSE=1 $EXTRA_ENV \
    "$NGSPICE_BIN" -b "$deck" > "$WORK_DIR/log_${preset}_gpu.txt" 2>&1
  if grep -qi "tran simulation(s) aborted" "$WORK_DIR/log_${preset}_gpu.txt"; then
    echo "ERROR: [$preset] GPU cuDSS transient aborted!" >&2
    grep -iE "timestep|aborted|error" "$WORK_DIR/log_${preset}_gpu.txt" | head -n 5 >&2
    exit 1
  fi
  mv asap7_pex_out.dat "$WORK_DIR/out_${preset}_gpu.dat"

  if [ "$GPU_ONLY" = "1" ]; then
    "$PYTHON_BIN" - "$preset" "$WORK_DIR/log_${preset}_gpu.txt" "$WORK_DIR/out_${preset}_gpu.dat" << 'PY'
import re, sys, numpy as np
preset, fg, fout = sys.argv[1:4]
s = open(fg, errors="ignore").read().replace("\r", "\n")
def get(pat):
    m = re.findall(pat, s)
    return float(m[-1]) if m else 0.0
m_nl = re.search(r"nnz_nl=(\d+)\s*\(([\d.]+)%\)", s)
m_cap = re.search(r"L0_gpucap=\(caps=(\d+)", s)
raw = np.loadtxt(fout)
t = raw[:, 0]
if t[-1] < 1.45e-9:
    raise SystemExit(f"ERROR: [{preset}] GPU simulation ended early at t={t[-1]:.3e}s")
m_ev = (t >= 0.55e-9) & (t <= 0.90e-9)
dp, dn = float(np.median(raw[m_ev, 3])), float(np.median(raw[m_ev, 5]))
cmp_ok = "PASS" if (dp > 0.60 and dn < 0.10) or (dn > 0.60 and dp < 0.10) else "CHECK"
print(f"RESULT [{preset} GPU-ONLY]: N={int(get(r'Circuit Equations\s*=\s*([0-9.eE+-]+)')):,}, "
      f"nnz(A)={int(get(r'Circuit original non-zeroes\s*=\s*([0-9.eE+-]+)')):,}, "
      f"lu_nnz(cuDSS)={int(get(r'Circuit total non-zeroes\s*=\s*([0-9.eE+-]+)')):,} | "
      f"nnz_nl={float(m_nl.group(2)) if m_nl else 0.0:.1f}%, GPU_caps={int(m_cap.group(1)) if m_cap else 0:,}")
print(f"  StrongARM cmp0 eval [0.55..0.90ns]: cmp0_p={dp:.3f}V, cmp0_n={dn:.3f}V ({cmp_ok})")
print(f"  GPU cuDSS: tran={get(r'Transient analysis time\s*=\s*([0-9.eE+-]+)'):.3f}s "
      f"(load={get(r'Transient load time\s*=\s*([0-9.eE+-]+)'):.3f}s, "
      f"fac={get(r'Transient factor time\s*=\s*([0-9.eE+-]+)'):.3f}s, "
      f"slv={get(r'Transient solve time\s*=\s*([0-9.eE+-]+)'):.3f}s, "
      f"trunc={get(r'Transient trunc time\s*=\s*([0-9.eE+-]+)'):.3f}s, "
      f"iters={int(get(r'Transient iterations\s*=\s*([0-9.eE+-]+)')):,})")
print("")
PY
    continue
  fi

  "$PYTHON_BIN" "$SCRIPT_DIR/../verify_waveforms.py" \
    "$WORK_DIR/out_${preset}_klu.dat" "$WORK_DIR/out_${preset}_gpu.dat" \
    --names clk_src cmp0_p cmp0_n out_0 out_mid out_last --dt 0.02e-9 --tol-rms "$TOL_RMS"

  "$PYTHON_BIN" - "$preset" "$WORK_DIR/log_${preset}_klu.txt" "$WORK_DIR/log_${preset}_gpu.txt" "$WORK_DIR/out_${preset}_gpu.dat" << 'PY'
import re, sys, numpy as np
preset, fk, fg, fout = sys.argv[1:5]

def parse(p):
    s = open(p, errors="ignore").read().replace("\r", "\n")
    def get(pat):
        m = re.findall(pat, s)
        return float(m[-1]) if m else 0.0
    m_nl = re.search(r"nnz_nl=(\d+)\s*\(([\d.]+)%\)", s)
    m_cap = re.search(r"L0_gpucap=\(caps=(\d+)", s)
    return dict(
        eq=int(get(r"Circuit Equations\s*=\s*([0-9.eE+-]+)")),
        nz=int(get(r"Circuit original non-zeroes\s*=\s*([0-9.eE+-]+)")),
        totnz=int(get(r"Circuit total non-zeroes\s*=\s*([0-9.eE+-]+)")),
        it=int(get(r"Transient iterations\s*=\s*([0-9.eE+-]+)")),
        tran=get(r"Transient analysis time\s*=\s*([0-9.eE+-]+)"),
        load=get(r"Transient load time\s*=\s*([0-9.eE+-]+)"),
        fac=get(r"Transient factor time\s*=\s*([0-9.eE+-]+)"),
        slv=get(r"Transient solve time\s*=\s*([0-9.eE+-]+)"),
        trunc=get(r"Transient trunc time\s*=\s*([0-9.eE+-]+)"),
        nnz_nl_pct=float(m_nl.group(2)) if m_nl else 0.0,
        gpu_caps=int(m_cap.group(1)) if m_cap else 0,
    )

k, g = parse(fk), parse(fg)
sp_e2e = k["tran"] / max(g["tran"], 1e-9)
sp_fs = (k["fac"] + k["slv"]) / max(g["fac"] + g["slv"], 1e-9)

# Verify full duration completed on both CPU and GPU, and StrongARM resolved cleanly
raw = np.loadtxt(fout)
t = raw[:, 0]
if t[-1] < 1.45e-9:
    raise SystemExit(f"ERROR: [{preset}] GPU simulation ended early at t={t[-1]:.3e}s")
cmp_p = raw[:, 3]
cmp_n = raw[:, 5]
m_ev = (t >= 0.55e-9) & (t <= 0.90e-9)
dp = float(np.median(cmp_p[m_ev])) if np.any(m_ev) else 0.0
dn = float(np.median(cmp_n[m_ev])) if np.any(m_ev) else 0.0
cmp_ok = "PASS" if (dp > 0.60 and dn < 0.10) or (dn > 0.60 and dp < 0.10) else "CHECK"

print(f"RESULT [{preset}]: N={k['eq']:,}, nnz(A)={k['nz']:,}, lu_nnz(KLU)={k['totnz']:,} | nnz_nl={g['nnz_nl_pct']:.1f}%, GPU_caps={g['gpu_caps']:,}")
print(f"  StrongARM cmp0 eval [0.55..0.90ns]: cmp0_p={dp:.3f}V, cmp0_n={dn:.3f}V ({cmp_ok})")
print(f"  CPU KLU  : tran={k['tran']:.3f}s (load={k['load']:.3f}s, fac={k['fac']:.3f}s, slv={k['slv']:.3f}s, trunc={k['trunc']:.3f}s, iters={k['it']:,})")
print(f"  GPU cuDSS: tran={g['tran']:.3f}s (load={g['load']:.3f}s, fac={g['fac']:.3f}s, slv={g['slv']:.3f}s, trunc={g['trunc']:.3f}s, iters={g['it']:,})")
print(f"  SPEEDUP  : {sp_e2e:.2f}x E2E | {sp_fs:.2f}x Factor+Solve")
print("")
PY
done
