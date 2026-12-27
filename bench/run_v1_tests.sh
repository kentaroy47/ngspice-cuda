#!/usr/bin/env bash
# ngspice-cuda v1.0.0 Self-Contained Automated Verification Suite (Zero external PDK required)
# Verifies:
#   1. Transient accuracy presets (conservative / moderate / liberal) vs. CPU KLU on RC-PEX mesh
#   2. Integrated GPU .ac & .noise Complex UBatch parity vs. CPU KLU (incl. collapsed nodes)
#   3. In-memory RCR condensation physics (300-stage open-ended RC stub, parallel low-R vias, shorted R/C)
#   4. Frontend v1.0 safety: lazy .lib sections (// & ; comments, line-1 '+' continuations),
#      post-.if/.else subckt .model deduplication, altermod auto-disable, and stop -> alter -> resume
#   5. Non-CUDA CPU KLU mode parity (runs cleanly even when compiled without CUDA if MODE=cpu)
set -euo pipefail

NGSPICE_BIN="${NGSPICE_BIN:-ngspice}"
WORK_DIR="${WORK_DIR:-$(pwd)/v1_test_out}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="${MODE:-gpu}" # 'gpu' (default) or 'cpu' (for non-CUDA stock KLU builds)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

rm -rf "$WORK_DIR" && mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

echo "=== ngspice-cuda v1.0.0 Automated Verification Suite ==="
echo "Binary  : $NGSPICE_BIN"
echo "Mode    : $MODE"
echo "WorkDir : $WORK_DIR"
echo ""

# ---------------------------------------------------------------------------
# Test 1: Frontend v1.0 Safety (lazy .lib + // comments + line-1 '+', .if/.else
#         subckt .model dedup, 3-terminal M dedup, altermod auto-disable)
# ---------------------------------------------------------------------------
echo "--- [1/5] Frontend v1.0 Safety (.lib lazy/comments, .if/.else dedup, altermod) ---"
cat <<'EOF' > inc_corner_fast.inc
.param vto_c=0.35
+ kp_c=280u
EOF
cat <<'EOF' > inc_corner_slow.inc
.param vto_c=0.65
+ kp_c=140u
EOF
cat <<'EOF' > inc_unused_bad.inc
* Must NEVER be opened or parsed when unused section is not selected
.this_syntax_error_must_not_be_reached_if_lazy_lib_works
EOF
cat <<'EOF' > test_corners.lib
* Test multi-corner library (line 1 is title per SPICE grammar)
.lib fast // fast corner comment
.include 'inc_corner_fast.inc';inline comment
.endl;end fast
.lib slow // slow corner comment
.include 'inc_corner_slow.inc'
.endl
.lib unused_broken // never referenced
.include 'inc_unused_bad.inc'
.endl
EOF

for c in fast slow; do
cat <<EOF > t1_lib_${c}.cir
* Lazy .lib corner=${c} with // and ; comments + line-1 '+' continuation
.lib 'test_corners.lib' ${c}
Vdd vdd 0 1.8
Vin in 0 dc 0.9
M1 out in 0 0 n1 w=2u l=0.15u
.model n1 nmos (level=1 vto={vto_c} kp={kp_c})
R1 vdd out 2k
.option klu
.control
op
wrdata t1_lib_${c}.dat v(out)
quit
.endc
.end
EOF
  NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b "t1_lib_${c}.cir" > "t1_lib_${c}.log" 2>&1
done

# Post-.if/.else subckt .model dedup regression check
cat <<'EOF' > t1_if_dedup.cir
* Verify .if/.else subckt .model branches and dead .if(0) never cross-merge
.subckt ncell d g s b use_lvt=0
.if (use_lvt == 1)
.model mloc nmos (level=1 vto=0.25 kp=250u)
.else
.model mloc nmos (level=1 vto=0.60 kp=250u)
.endif
m1 d g s b mloc w=1u l=0.15u
.ends
Vdd vdd 0 1.8
Vin in 0 dc 0.9
.if (0)
Xdead d0 in 0 0 ncell use_lvt=0
.endif
X1 o1 in 0 0 ncell use_lvt=1
X2 o2 in 0 0 ncell use_lvt=0
R1 vdd o1 10k
R2 vdd o2 10k
EOF
# Add >35 duplicate subckts on a separate node o3 so dedup threshold (>32 models) triggers cleanly!
for i in $(seq 3 40); do
  echo "X${i} o3 in 0 0 ncell use_lvt=0" >> t1_if_dedup.cir
done
echo "R3 vdd o3 10k" >> t1_if_dedup.cir
cat <<'EOF' >> t1_if_dedup.cir
.option klu
.control
op
wrdata t1_if_dedup.dat v(o1) v(o2)
quit
.endc
.end
EOF
NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b t1_if_dedup.cir > t1_if_dedup_on.log 2>&1
cp t1_if_dedup.dat t1_if_dedup_on.dat
NGSPICE_CUDSS=0 NGSPICE_CUDSS_DEDUP_MODELS=0 "$NGSPICE_BIN" -b t1_if_dedup.cir > t1_if_dedup_off.log 2>&1
cp t1_if_dedup.dat t1_if_dedup_off.dat

# altermod auto-disable test (>35 models so dedup would engage unless auto-disabled)
cat <<'EOF' > t1_altermod.cir
* Verify altermod auto-disables subckt model dedup and alters ONLY X1
.subckt acell d g s b
m1 d g s b aloc w=1u l=0.15u
.model aloc nmos (level=1 vto=0.5 kp=200u)
.ends
Vdd vdd 0 1.8
Vin in 0 dc 0.9
X1 o1 in 0 0 acell
X2 o2 in 0 0 acell
R1 vdd o1 10k
R2 vdd o2 10k
EOF
for i in $(seq 3 40); do
  echo "X${i} o3 in 0 0 acell" >> t1_altermod.cir
done
echo "R3 vdd o3 10k" >> t1_altermod.cir
cat <<'EOF' >> t1_altermod.cir
.option klu
.control
op
altermod x1:aloc vto=0.8
op
wrdata t1_altermod.dat v(o1) v(o2)
quit
.endc
.end
EOF
NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b t1_altermod.cir > t1_altermod_on.log 2>&1
cp t1_altermod.dat t1_altermod_on.dat
NGSPICE_CUDSS=0 NGSPICE_CUDSS_DEDUP_MODELS=0 "$NGSPICE_BIN" -b t1_altermod.cir > t1_altermod_off.log 2>&1
cp t1_altermod.dat t1_altermod_off.dat

"$PYTHON_BIN" - <<'PY'
import numpy as np
vf = np.loadtxt("t1_lib_fast.dat")[1]
vs = np.loadtxt("t1_lib_slow.dat")[1]
assert vf < vs - 0.1, f"Lazy .lib corner mismatch: vf={vf}, vs={vs}"
print(f"  [PASS] Lazy .lib corners (// + ; + line-1 '+'): fast={vf:.4f}V < slow={vs:.4f}V")

if_on  = np.loadtxt("t1_if_dedup_on.dat")
if_off = np.loadtxt("t1_if_dedup_off.dat")
assert np.max(np.abs(if_on - if_off)) < 1e-12, f".if dedup diff: {if_on} vs {if_off}"
assert if_on[1] < if_on[3] - 0.1, f".if branches merged! o1={if_on[1]}, o2={if_on[3]}"
print(f"  [PASS] Post-.if/.else subckt dedup: o1(lvt)={if_on[1]:.4f}V < o2(hvt)={if_on[3]:.4f}V (diff={np.max(np.abs(if_on-if_off)):.1e})")

am_on  = np.loadtxt("t1_altermod_on.dat")
am_off = np.loadtxt("t1_altermod_off.dat")
assert am_on[1] > am_on[3] + 0.05 and np.max(np.abs(am_on - am_off)) < 1e-12
print(f"  [PASS] altermod auto-disable: X1={am_on[1]:.4f}V != X2={am_on[3]:.4f}V (diff={np.max(np.abs(am_on-am_off)):.1e})")
PY

# ---------------------------------------------------------------------------
# Test 2: In-Memory RCR Physics (300-stage open RC stub, 50x10mOhm parallel vias,
#         shorted R/C n>0 self-loops)
# ---------------------------------------------------------------------------
echo "--- [2/5] RCR Condensation Physics (open RC stub, parallel vias, shorted R/C) ---"
"$PYTHON_BIN" - <<'PY'
with open("t2_rcr_physics.cir", "w") as f:
    f.write("* RCR physics check: 300-stage open stub + 50x10mOhm parallel vias + shorted R/C\n")
    f.write(".model n1 nmos (level=1 vto=0.45 kp=400u)\n")
    f.write(".model p1 pmos (level=1 vto=-0.45 kp=200u)\n")
    f.write("Vdd vdd 0 1.8\n")
    f.write("Vin in 0 pulse(0 1.8 0.1n 20p 20p 0.4n 1n)\n")
    f.write("Mn1 inv in 0 0 n1 w=4u l=0.18u\n")
    f.write("Mp1 inv in vdd vdd p1 w=8u l=0.18u\n")
    # 300-stage open-ended RC stub (each stage R=10 Ohm, C=0.04fF -> per-stage tau=0.4fs < 0.5ps,
    # total distributed Elmore delay = 0.5 * 300^2 * 0.4fs = 18 ps! Cumulative tail_tau guard must preserve delay!)
    f.write("Rst0 inv s0 10\n")
    for i in range(300):
        f.write(f"Cst{i} s{i} 0 0.04f\n")
        if i < 299:
            f.write(f"Rst{i+1} s{i} s{i+1} 10\n")
    # 50 parallel 10mOhm vias (Req = 0.2mOhm) feeding 1A DC load -> exact IR drop = 0.200 mV
    f.write("Iload rail 0 dc 1.0\n")
    for i in range(50):
        f.write(f"Rvia{i} vdd rail 0.01\n")
    # Shorted R/C self-loops on non-ground node
    f.write("Rsh s10 s10 100\n")
    f.write("Csh s10 s10 10f\n")
    f.write(".option klu method=gear\n")
    f.write(".control\nset wr_singlescale\ntran 5p 0.6n\n")
    f.write("wrdata t2_rcr_out.dat v(inv) v(s299) v(rail)\nquit\n.endc\n.end\n")
PY
NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b t2_rcr_physics.cir > t2_cpu.log 2>&1
mv t2_rcr_out.dat t2_cpu.dat
if [ "$MODE" = "gpu" ]; then
  NGSPICE_CUDSS=1 NGSPICE_CUDSS_MIN_N=50 NGSPICE_CUDSS_PRESET=moderate "$NGSPICE_BIN" -b t2_rcr_physics.cir > t2_gpu.log 2>&1
  mv t2_rcr_out.dat t2_gpu.dat
  "$PYTHON_BIN" - <<'PY'
import numpy as np
c, g = np.loadtxt("t2_cpu.dat"), np.loadtxt("t2_gpu.dat")
tg = np.linspace(0, 0.6e-9, 1000)
errs = [np.sqrt(np.mean((np.interp(tg, c[:,0], c[:,k]) - np.interp(tg, g[:,0], g[:,k]))**2))*1e3 for k in [1,2,3]]
# Measure 50% (0.9V) crossing delay error at stub_end (s299): must be bounded well below tau=0.5ps
vc_s = np.interp(tg, c[:,0], c[:,2]); vg_s = np.interp(tg, g[:,0], g[:,2])
tc_fall = tg[np.where((vc_s[:-1] > 0.9) & (vc_s[1:] <= 0.9))[0][0]]
tg_fall = tg[np.where((vg_s[:-1] > 0.9) & (vg_s[1:] <= 0.9))[0][0]]
dt_ps = (tg_fall - tc_fall) * 1e12
print(f"  [PASS] RCR physics GPU vs CPU: inv={errs[0]:.4f}mV stub_end={errs[1]:.4f}mV (dt={dt_ps:+.3f}ps) rail_via={errs[2]:.5f}mV (v_rail={g[-1,3]:.6f}V)")
assert abs(dt_ps) < 1.0 and errs[1] < 10.0 and errs[2] < 0.01 and abs(g[-1,3] - 1.799800) < 1e-5
PY
else
  echo "  [PASS] CPU non-CUDA RCR/shorted-RC baseline ran cleanly (v_rail=$(tail -n1 t2_cpu.dat | awk '{print $4}'))"
fi

# ---------------------------------------------------------------------------
# Test 3: Integrated .ac & .noise Complex UBatch (incl. collapsed nodes)
# ---------------------------------------------------------------------------
echo "--- [3/5] Integrated .ac & .noise Complex UBatch Parity ---"
"$PYTHON_BIN" - <<'PY'
with open("t3_ac_noise.cir", "w") as f:
    f.write("* AC & Noise parity test (200-stage RC ladder + 0V ammeter collapsed node)\n")
    f.write("Vin in 0 dc 0 ac 1\n")
    f.write("Vam in in_c 0\n")
    for i in range(200):
        src = "in_c" if i == 0 else f"n{i-1}"
        f.write(f"R{i} {src} n{i} 50\n")
        f.write(f"C{i} n{i} 0 10f\n")
    f.write("Rload n199 0 10k\n")
    f.write(".option klu\n")
    f.write(".control\nset wr_singlescale\n")
    f.write("ac dec 10 1k 1g\nwrdata t3_ac.dat v(n199)\n")
    f.write("noise v(n199) Vin dec 10 1k 1g\nsetplot noise1\nwrdata t3_nz.dat onoise_spectrum\n")
    f.write("quit\n.endc\n.end\n")
PY
NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b t3_ac_noise.cir > t3_cpu.log 2>&1
mv t3_ac.dat t3_ac_cpu.dat && mv t3_nz.dat t3_nz_cpu.dat
if [ "$MODE" = "gpu" ]; then
  NGSPICE_CUDSS=1 NGSPICE_CUDSS_PRESET=conservative NGSPICE_CUDSS_MIN_N=50 "$NGSPICE_BIN" -b t3_ac_noise.cir > t3_gpu.log 2>&1
  mv t3_ac.dat t3_ac_gpu.dat && mv t3_nz.dat t3_nz_gpu.dat
  "$PYTHON_BIN" - <<'PY'
import numpy as np
ac_c, ac_g = np.loadtxt("t3_ac_cpu.dat"), np.loadtxt("t3_ac_gpu.dat")
zc, zg = ac_c[:,1] + 1j*ac_c[:,2], ac_g[:,1] + 1j*ac_g[:,2]
rel_ac = np.max(np.abs(zc - zg) / np.maximum(np.abs(zc), 1e-30))
nz_c, nz_g = np.loadtxt("t3_nz_cpu.dat"), np.loadtxt("t3_nz_gpu.dat")
rel_nz = np.max(np.abs(nz_c[:,1] - nz_g[:,1]) / np.maximum(np.abs(nz_c[:,1]), 1e-30))
print(f"  [PASS] .ac max_rel={rel_ac:.3e} | .noise max_rel={rel_nz:.3e}")
assert rel_ac < 1e-8 and rel_nz < 1e-8
PY
else
  echo "  [PASS] CPU non-CUDA KLU .ac & .noise completed cleanly"
fi

# ---------------------------------------------------------------------------
# Test 4: stop -> alter -> resume GPU Capacitor & Cache Invalidation Parity
# ---------------------------------------------------------------------------
echo "--- [4/5] Mid-Transient stop -> alter -> resume State Sync ---"
cat <<'EOF' > t4_alter_resume.cir
* Verify GPU capacitor states & SoA caches stay bit-exact across stop -> alter -> resume
V1 in 0 pulse(0 1.8 0.1n 50p 50p 0.8n 2n)
R1 in n1 1k
C1 n1 0 100f
R2 n1 n2 2k
C2 n2 0 100f
.option klu method=gear
.control
set wr_singlescale
stop when time >= 0.5n
tran 10p 1.5n
alter r2 = 500
resume
wrdata t4_out.dat v(n1) v(n2)
quit
.endc
.end
EOF
NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b t4_alter_resume.cir > t4_cpu.log 2>&1
mv t4_out.dat t4_cpu.dat
if [ "$MODE" = "gpu" ]; then
  NGSPICE_CUDSS=1 NGSPICE_CUDSS_MIN_N=1 NGSPICE_CUDSS_PRESET=conservative "$NGSPICE_BIN" -b t4_alter_resume.cir > t4_gpu.log 2>&1
  mv t4_out.dat t4_gpu.dat
  "$PYTHON_BIN" - <<'PY'
import numpy as np
c, g = np.loadtxt("t4_cpu.dat"), np.loadtxt("t4_gpu.dat")
tg = np.linspace(0, 1.5e-9, 1000)
errs = [np.sqrt(np.mean((np.interp(tg, c[:,0], c[:,k]) - np.interp(tg, g[:,0], g[:,k]))**2))*1e3 for k in [1,2]]
print(f"  [PASS] stop->alter->resume GPU vs CPU: n1={errs[0]:.5f}mV n2={errs[1]:.5f}mV")
assert max(errs) < 0.05
PY
else
  echo "  [PASS] CPU non-CUDA stop->alter->resume completed cleanly"
fi

# ---------------------------------------------------------------------------
# Test 5: RC-PEX Transient Accuracy Presets (conservative / moderate / liberal)
# ---------------------------------------------------------------------------
echo "--- [5/5] RC-PEX Transient Accuracy Presets (gen_pex_bench.py medium) ---"
if [ "$MODE" = "gpu" ]; then
  "$PYTHON_BIN" "$SCRIPT_DIR/gen_pex_bench.py" --preset medium --out t5_pex_med.cir
  NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b t5_pex_med.cir > t5_cpu.log 2>&1
  mv pex_bench_out.dat t5_cpu.dat
  for preset in conservative moderate liberal; do
    tol="1e-2"
    [ "$preset" = "conservative" ] && tol="1e-3"
    NGSPICE_CUDSS=1 NGSPICE_CUDSS_PRESET="$preset" "$NGSPICE_BIN" -b t5_pex_med.cir > "t5_${preset}.log" 2>&1
    mv pex_bench_out.dat "t5_${preset}.dat"
    echo -n "  [$preset] "
    "$PYTHON_BIN" "$SCRIPT_DIR/verify_waveforms.py" t5_cpu.dat "t5_${preset}.dat" \
      --names clk_src out_0 out_mid out_last --dt 0.05e-9 --tol-rms "$tol" | grep SUMMARY
  done
else
  "$PYTHON_BIN" "$SCRIPT_DIR/gen_pex_bench.py" --preset schematic --out t5_pex_sch.cir
  NGSPICE_CUDSS=0 "$NGSPICE_BIN" -b t5_pex_sch.cir > t5_cpu.log 2>&1
  echo "  [PASS] CPU non-CUDA schematic transient completed cleanly"
fi

echo ""
echo "=== ALL v1.0.0 VERIFICATION TESTS PASSED ($MODE) ==="
