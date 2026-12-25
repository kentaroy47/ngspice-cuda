#!/usr/bin/env bash
# Reproducible CPU KLU vs GPU cuDSS benchmark suite (zero external PDK required).
# Default presets ("schematic medium large") demonstrate both:
#   - schematic (~1.2k eqs): pre-layout circuits stay on CPU KLU (or slow down if forced on GPU)
#   - medium / large (~14k / ~36k eqs): R+C+CC PEX meshes achieve large GPU speedups
set -euo pipefail

NGSPICE_BIN="${NGSPICE_BIN:-ngspice}"
WORK_DIR="${WORK_DIR:-$(pwd)/bench_out}"
PRESETS="${PRESETS:-schematic medium}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== ngspice-cuda Reproducible RC-PEX Benchmark Suite ==="
echo "Binary : $NGSPICE_BIN"
echo "Presets: $PRESETS (accuracy preset: ${NGSPICE_CUDSS_PRESET:-moderate})"
echo ""

if [ -z "${TOL_RMS:-}" ]; then
  case "${NGSPICE_CUDSS_PRESET:-moderate}" in
    conservative|exact|0) TOL_RMS="1e-3" ;;
    *)                    TOL_RMS="1e-2" ;;
  esac
fi

for preset in $PRESETS; do
  deck="$WORK_DIR/bench_pex_${preset}.cir"
  "$PYTHON_BIN" "$SCRIPT_DIR/gen_pex_bench.py" --preset "$preset" --out "$deck"

  echo "--- [$preset] Running CPU KLU (NGSPICE_CUDSS=0) ---"
  NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b "$deck" > "$WORK_DIR/log_${preset}_klu.txt" 2>&1
  mv pex_bench_out.dat "$WORK_DIR/out_${preset}_klu.dat"

  # For the small schematic preset, also test with MIN_N=1 so users can see the honest GPU overhead
  EXTRA_ENV=""
  if [ "$preset" = "schematic" ]; then
    EXTRA_ENV="NGSPICE_CUDSS_MIN_N=1"
  fi
  echo "--- [$preset] Running GPU cuDSS (NGSPICE_CUDSS=1 $EXTRA_ENV) ---"
  env NGSPICE_CUDSS=1 NGSPICE_CUDSS_VERBOSE=1 $EXTRA_ENV "$NGSPICE_BIN" -b "$deck" > "$WORK_DIR/log_${preset}_gpu.txt" 2>&1
  mv pex_bench_out.dat "$WORK_DIR/out_${preset}_gpu.dat"

  "$PYTHON_BIN" "$SCRIPT_DIR/verify_waveforms.py" \
    "$WORK_DIR/out_${preset}_klu.dat" "$WORK_DIR/out_${preset}_gpu.dat" \
    --names clk_src out_0 out_mid out_last --dt 0.05e-9 --tol-rms "$TOL_RMS"

  "$PYTHON_BIN" - "$preset" "$WORK_DIR/log_${preset}_klu.txt" "$WORK_DIR/log_${preset}_gpu.txt" << 'PY'
import re, sys
preset, fk, fg = sys.argv[1:4]
def parse(p):
    s = open(p, errors="ignore").read().replace("\r", "\n")
    def get(pat):
        m = re.findall(pat, s)
        return float(m[-1]) if m else 0.0
    return dict(
        eq=int(get(r"Circuit Equations\s*=\s*([0-9.eE+-]+)")),
        nz=int(get(r"Circuit original non-zeroes\s*=\s*([0-9.eE+-]+)")),
        totnz=int(get(r"Circuit total non-zeroes\s*=\s*([0-9.eE+-]+)")),
        it=int(get(r"Transient iterations\s*=\s*([0-9.eE+-]+)")),
        tran=get(r"Transient analysis time\s*=\s*([0-9.eE+-]+)"),
        load=get(r"Transient load time\s*=\s*([0-9.eE+-]+)"),
        fac=get(r"Transient factor time\s*=\s*([0-9.eE+-]+)"),
        slv=get(r"Transient solve time\s*=\s*([0-9.eE+-]+)"),
    )
k, g = parse(fk), parse(fg)
sp_e2e = k["tran"] / max(g["tran"], 1e-9)
sp_fs = (k["fac"] + k["slv"]) / max(g["fac"] + g["slv"], 1e-9)
print(f"RESULT [{preset}]: N={k['eq']:,}, nnz(A)={k['nz']:,}, lu_nnz(KLU)={k['totnz']:,} -> lu_nnz(cuDSS)={g['totnz']:,}")
print(f"  CPU KLU  : tran={k['tran']:.3f}s (load={k['load']:.3f}s, fac={k['fac']:.3f}s, slv={k['slv']:.3f}s, iters={k['it']:,})")
print(f"  GPU cuDSS: tran={g['tran']:.3f}s (load={g['load']:.3f}s, fac={g['fac']:.3f}s, slv={g['slv']:.3f}s, iters={g['it']:,})")
print(f"  SPEEDUP  : {sp_e2e:.2f}x E2E | {sp_fs:.2f}x Factor+Solve")
print("")
PY
done
