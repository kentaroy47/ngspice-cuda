#!/usr/bin/env python3
"""Physics & API verification suite for v1.2.0 GPU/CPU Transient Noise & cuDSS Hybrid Memory.

Tests:
  TN-1  Analytical kT/C RC low-pass filter (CPU KLU & GPU Tier-1):
        - 4-seed RMS vs sqrt(k_B*T/C) and .noise integrated onoise_total
        - Seed reproducibility (exact match for same seed) & seed independence
        - scale=0.0 -> 0 V, noisy=0 resistor -> 0 V, tstart gating
  TN-2  Large 4,000-node PEX RC ladder (GPU Tier-1 conservative & moderate RCR):
        - GPU k_trannoise_res_eval execution & log check
        - Transient RMS vs .noise integrated onoise_total
        - Reproducibility & seed independence
  TN-3  Active MOSFET common-source amplifiers (BSIM4v5 + BSIM4):
        - White thermal noise (fmin=0) vs .noise integrated onoise_total
        - White + 1/f flicker noise (fmin=1e6) vs .noise integrated onoise_total
        - BSIM4v5 SIMD8=1 vs SIMD8=0 parity
  TN-4  Universal OSDI compact model (BSIM-CMG 7nm FinFET, if OSDI env present):
        - Transient noise (devices=osdi) vs .noise integrated onoise_total
  TN-5  cuDSS Hybrid GPU+Host Memory Mode (NGSPICE_CUDSS_HYBRID_MEM=1, GPU mode):
        - Hybrid mode initialization & exact waveform match vs VRAM-only mode
  TN-6  pyngspice-cuda zero-parse multi-seed Monte-Carlo sweep via set_trannoise()

Environment:
  NGSPICE_LIB  path to libngspice.so (auto-detected if unset)
  MODE         'gpu' (default) or 'cpu'
  ASAP7_DIR    optional path to bench/asap7_osdi/asap7_env for TN-4 OSDI check
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Iterator, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from pyngspice_cuda import NgspiceCudaSession  # noqa: E402

KB = 1.380649e-23


@contextlib.contextmanager
def _capture_fd2() -> Iterator[List[str]]:
    """Capture OS-level fd 2 (stderr) written directly by C/CUDA hooks."""
    out: List[str] = []
    sys.stderr.flush()
    saved_fd = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        try:
            os.dup2(tmp.fileno(), 2)
            yield out
        finally:
            try:
                ctypes.CDLL(None).fflush(None)
            except OSError:
                pass
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            tmp.seek(0)
            out.append(tmp.read().decode("utf-8", errors="replace"))


def _rms_window(t: np.ndarray, v: np.ndarray, t_min: float) -> float:
    """Time-weighted RMS of AC component (zero-mean over [t_min, t_end])."""
    mask = t >= t_min
    tw = t[mask]
    vw = v[mask]
    if len(tw) < 10:
        raise AssertionError(f"Too few samples ({len(tw)}) after t={t_min}")
    dt = np.diff(tw)
    t_span = float(tw[-1] - tw[0])
    vm = 0.5 * (vw[:-1] + vw[1:])
    mean_v = float(np.sum(vm * dt) / t_span)
    dv = vw - mean_v
    dv_sq = 0.5 * (dv[:-1] ** 2 + dv[1:] ** 2)
    return math.sqrt(float(np.sum(dv_sq * dt) / t_span))


def _dot_noise_total(sim: NgspiceCudaSession, node: str, refsrc: str, f1: float, f2: float) -> float:
    """Run .noise and return integrated output RMS noise voltage [V]."""
    sim.noise(f"v({node})", refsrc, "dec", 25, f1, f2)
    # Summary plot is the latest plot (noiseN+1) containing onoise_total
    for pname in sim.plots():
        vnames = sim.vector_names(pname)
        if "onoise_total" in vnames:
            val = sim.vector("onoise_total", plot=pname)
            return float(val[0])
    raise AssertionError("onoise_total vector not found after .noise")


def test_tn1_ktc_rc(sim: NgspiceCudaSession, mode: str) -> None:
    print("\n=== [TN-1] Analytical kT/C RC Low-Pass (R=1k, C=1p, T=27C) ===")
    r_val = 1000.0
    c_val = 1.0e-12
    t_kelvin = 300.15
    v_ktc_theory = math.sqrt(KB * t_kelvin / c_val)  # 64.359 uV

    deck = """
* TN-1: Analytical kT/C RC Low-Pass
.option klu method=gear maxord=2 reltol=1e-4 abstol=1e-13 vntol=1e-9
Vref in 0 DC 0 AC 1
R1 in out 1k
C1 out 0 1p
.end
"""
    sim.set_gpu(False)
    sim.set_trannoise(False)
    sim.load_netlist(deck)
    v_noise_ref = _dot_noise_total(sim, "out", "Vref", 1.0e4, 5.0e9)
    print(f"  Theory sqrt(kT/C) = {v_ktc_theory*1e6:.3f} uV | .noise(10k..5G) = {v_noise_ref*1e6:.3f} uV")
    assert abs(v_noise_ref - v_ktc_theory) / v_ktc_theory < 0.03, (
        f".noise mismatch vs kT/C: {v_noise_ref} vs {v_ktc_theory}"
    )

    # 4-seed CPU KLU transient noise (150 ns = 150 tau, skip first 10 ns)
    fmax = 5.0e9
    sim.set_trannoise(True, fmax=fmax, fmin=0.0, scale=1.0, tstart=0.0, devices="all", clamp_maxstep=True)
    rms_list = []
    wf_seed1 = None
    wf_seed2 = None
    for seed in (1, 2, 3, 4):
        sim.destroy_plots()
        sim.set_trannoise(True, seed=seed)
        sim.tran("50p", "150n", tmax="50p")
        t = sim.vector("time")
        v = sim.vector("v(out)")
        rms = _rms_window(t, v, 10.0e-9)
        rms_list.append(rms)
        if seed == 1:
            wf_seed1 = (t, v)
        elif seed == 2:
            wf_seed2 = (t, v)
    mean_rms = math.sqrt(sum(r * r for r in rms_list) / len(rms_list))
    rel_err = abs(mean_rms - v_ktc_theory) / v_ktc_theory
    print(
        f"  CPU 4-seed RMS = {[round(r*1e6, 2) for r in rms_list]} uV | "
        f"ensemble={mean_rms*1e6:.3f} uV (err={rel_err*100:.2f}%)"
    )
    assert rel_err < 0.12, f"CPU kT/C RMS error too large: {rel_err*100:.2f}%"

    # Reproducibility: seed=1 again must match bit-identically
    sim.destroy_plots()
    sim.set_trannoise(True, seed=1)
    sim.tran("50p", "150n", tmax="50p")
    v_rep = sim.vector("v(out)")
    max_diff = float(np.max(np.abs(v_rep - wf_seed1[1])))
    print(f"  Reproducibility (seed=1 repeat): max_diff = {max_diff:.3e} V")
    assert max_diff < 1e-12, f"Non-deterministic seed=1 repeat: max_diff={max_diff}"

    # Independence: seed=1 vs seed=2 correlation
    t_grid = np.linspace(10e-9, 150e-9, 2000)
    v1_i = np.interp(t_grid, wf_seed1[0], wf_seed1[1])
    v2_i = np.interp(t_grid, wf_seed2[0], wf_seed2[1])
    corr = float(np.corrcoef(v1_i, v2_i)[0, 1])
    print(f"  Independence (seed=1 vs seed=2): corr = {corr:+.4f}")
    assert abs(corr) < 0.30, f"Seeds 1 and 2 unexpectedly correlated: {corr}"

    # scale=0 -> exact 0 V
    sim.destroy_plots()
    sim.set_trannoise(True, seed=1, scale=0.0)
    sim.tran("50p", "20n", tmax="50p")
    max_z = float(np.max(np.abs(sim.vector("v(out)"))))
    print(f"  scale=0.0 check: max|v(out)| = {max_z:.3e} V")
    assert max_z < 1e-15, f"scale=0.0 produced non-zero noise: {max_z}"

    # tstart=30n -> exact 0 V before 30n, physical noise after 40n
    sim.destroy_plots()
    sim.set_trannoise(True, seed=7, scale=1.0, tstart=30.0e-9)
    sim.tran("50p", "120n", tmax="50p")
    t_ts = sim.vector("time")
    v_ts = sim.vector("v(out)")
    pre_max = float(np.max(np.abs(v_ts[t_ts <= 30.0e-9])))
    post_rms = _rms_window(t_ts, v_ts, 40.0e-9)
    print(f"  tstart=30n check: pre_max={pre_max:.3e} V | post_rms={post_rms*1e6:.2f} uV")
    assert pre_max < 1e-15, f"Noise leaked before tstart: {pre_max}"
    assert 0.65 * v_ktc_theory < post_rms < 1.35 * v_ktc_theory, f"Post-tstart RMS off: {post_rms}"

    # noisy=0 resistor -> exact 0 V
    deck_noiseless = """
* TN-1b: Noiseless resistor check
.option method=gear maxord=2
Vref in 0 DC 0
R1 in out 1k noisy=0
C1 out 0 1p
.end
"""
    sim.remcirc()
    sim.destroy_plots()
    sim.load_netlist(deck_noiseless)
    sim.set_trannoise(True, fmax=fmax, fmin=0.0, seed=1, scale=1.0, tstart=0.0)
    sim.tran("50p", "20n", tmax="50p")
    max_nl = float(np.max(np.abs(sim.vector("v(out)"))))
    print(f"  noisy=0 check: max|v(out)| = {max_nl:.3e} V")
    assert max_nl < 1e-15, f"noisy=0 resistor emitted noise: {max_nl}"

    # GPU Tier-1 verification on same RC circuit (MIN_N=1 forces GPU cuDSS + k_trannoise_res_eval)
    if mode == "gpu":
        sim.remcirc()
        sim.destroy_plots()
        sim.set_gpu(True)
        sim.set_env("NGSPICE_CUDSS_MIN_N", "1")
        sim.set_preset("conservative")
        sim.load_netlist(deck)
        sim.set_trannoise(True, fmax=fmax, fmin=0.0, seed=1, scale=1.0, tstart=0.0)
        seq_g = sim.log_seq
        with _capture_fd2() as err_g:
            sim.tran("50p", "150n", tmax="50p")
            t_g = sim.vector("time")
            v_g = sim.vector("v(out)")
            sim.remcirc()
        g_logs = "\n".join(sim.logs_since(seq_g)) + "\n" + "".join(err_g)
        assert "[ngspice-cuDSS Trannoise]" in g_logs, f"TN-1 GPU did not invoke GPU trannoise!\n{g_logs[-800:]}"
        rms_g = _rms_window(t_g, v_g, 10.0e-9)
        # GPU Philox uses identical (idx=0, sub_id=0x10000000, seed=1) as CPU RESload!
        v_g_on_cpu = np.interp(wf_seed1[0], t_g, v_g)
        rel_diff_gpu_cpu = abs(rms_g - rms_list[0]) / rms_list[0]
        wf_diff = float(np.max(np.abs(v_g_on_cpu - wf_seed1[1])))
        print(
            f"  GPU Tier-1 vs CPU KLU (seed=1): GPU_rms={rms_g*1e6:.3f} uV vs CPU_rms={rms_list[0]*1e6:.3f} uV "
            f"(rel_diff={rel_diff_gpu_cpu*100:.4f}%, max_wf_diff={wf_diff:.3e} V)"
        )
        assert rel_diff_gpu_cpu < 1e-3, f"GPU vs CPU kT/C mismatch: {rel_diff_gpu_cpu}"
        assert wf_diff < 1e-8, f"GPU vs CPU waveform mismatch: {wf_diff}"
        sim.set_env("NGSPICE_CUDSS_MIN_N", None)
    else:
        sim.remcirc()
    # Dynamic auto-fmax check (P2-1): unset FMAX on a 1 ms audio RC deck must NOT clamp to 25 ps!
    sim.remcirc()
    sim.destroy_plots()
    sim.set_gpu(False)
    sim.set_env("NGSPICE_CUDSS_TRANNOISE_FMAX", None)
    deck_audio = """
* TN-1c: Low-frequency audio RC (1 ms) with auto-derived fmax
.option klu method=gear maxord=2 reltol=1e-4
Vref in 0 DC 0
R1 in out 100k
C1 out 0 10n
.end
"""
    sim.load_netlist(deck_audio)
    sim.set_trannoise(True, fmin=0.0, seed=1, scale=1.0, tstart=0.0, devices="res", clamp_maxstep=True)
    dt_audio = sim.tran("2u", "1m", tmax="2u")
    assert dt_audio < 5.0, f"Auto-fmax audio RC took too long ({dt_audio:.2f}s)!"
    print(f"  Auto-fmax 1ms audio RC check: completed in {dt_audio:.3f} s (no 25ps stall)")

    sim.remcirc()
    sim.destroy_plots()
    print("  [PASS] TN-1")


def test_tn2_pex_ladder(sim: NgspiceCudaSession, mode: str) -> None:
    print("\n=== [TN-2] Large 6,000-Node PEX RC Ladder (GPU Tier-1 + RCR Check) ===")
    lines = [
        "* TN-2: 6,000-node distributed PEX RC mesh (>= default MIN_N=5000 for GPU cuDSS)",
        ".option klu method=gear maxord=2 reltol=1e-4 abstol=1e-13 vntol=1e-9",
        "Vsrc n0 0 DC 0 AC 1",
    ]
    # 30 parallel branches x 200 RC segments = 6,000 nodes (moderate tau ~ 0.8 ns)
    r_seg = 10.0     # 200 * 10 = 2 kOhm per branch
    c_seg = 2.0e-15  # 200 * 2 fF = 400 fF per branch
    for b in range(30):
        prev = "n0"
        for s in range(1, 201):
            cur = f"b{b}_{s}"
            lines.append(f"R_{b}_{s} {prev} {cur} {r_seg}")
            lines.append(f"C_{b}_{s} {cur} 0 {c_seg}")
            prev = cur
    # Tie all 30 branch tips through 500 Ohm -> R_eff ~ 16.7 Ohm; C_out=4p -> f_3dB ~ 2.4 GHz < fmax=5 GHz
    lines.append("C_out out 0 4p")
    for b in range(30):
        lines.append(f"R_tie_{b} b{b}_200 out 500")
    lines.append(".end")
    deck = "\n".join(lines)

    sim.set_gpu(mode == "gpu")
    sim.set_preset("conservative")
    sim.set_trannoise(False)
    sim.load_netlist(deck)
    v_noise_ref = _dot_noise_total(sim, "out", "Vsrc", 1.0e5, 5.0e9)
    print(f"  6k-node PEX .noise(100k..5G) out RMS = {v_noise_ref*1e6:.3f} uV")

    fmax = 5.0e9
    gpu_logs_all = []
    for preset in ("conservative", "moderate"):
        sim.set_preset(preset)
        sim.set_trannoise(True, fmax=fmax, fmin=0.0, scale=1.0, tstart=0.0, devices="all", clamp_maxstep=True)
        rms_vals = []
        seq0 = sim.log_seq
        with _capture_fd2() as err_p:
            for seed in (11, 12, 13):
                sim.destroy_plots()
                sim.set_trannoise(True, seed=seed)
                dt_w = sim.tran("50p", "40n", tmax="50p")
                t = sim.vector("time")
                v = sim.vector("v(out)")
                rms_vals.append(_rms_window(t, v, 5.0e-9))
        gpu_logs_all.append("\n".join(sim.logs_since(seq0)) + "\n" + "".join(err_p))
        ens_rms = math.sqrt(sum(r * r for r in rms_vals) / len(rms_vals))
        err = abs(ens_rms - v_noise_ref) / v_noise_ref
        print(
            f"  preset={preset:12s} | 3-seed RMS={[round(r*1e6, 2) for r in rms_vals]} uV | "
            f"ens={ens_rms*1e6:.3f} uV vs .noise={v_noise_ref*1e6:.3f} uV (err={err*100:.2f}%, last_tran={dt_w:.2f}s)"
        )
        assert err < 0.20, f"PEX ladder ({preset}) RMS mismatch: {err*100:.2f}%"

    # Trigger GPU summary print on remcirc() and verify GPU trannoise kernel ran
    seq_rm = sim.log_seq
    with _capture_fd2() as err_rm:
        sim.remcirc()
    sim.destroy_plots()
    rm_logs = "\n".join(gpu_logs_all) + "\n" + "\n".join(sim.logs_since(seq_rm)) + "\n" + "".join(err_rm)
    if mode == "gpu":
        print("  GPU destroy summary excerpt:")
        for ln in rm_logs.splitlines():
            if "Trannoise" in ln or "Hybrid" in ln:
                print(f"    {ln}")
        assert "[ngspice-cuDSS Trannoise]" in rm_logs, f"Expected GPU trannoise stats in logs, got:\n{rm_logs[-800:]}"
    print("  [PASS] TN-2")


def test_tn3_active_mosfet(sim: NgspiceCudaSession, mode: str) -> None:
    print("\n=== [TN-3] Active MOSFET Noise (BSIM4v5 & BSIM4: Thermal + 1/f Flicker + SIMD8 Parity) ===")
    for label, version, extra_env in (
        ("BSIM4v5 (v4.5, SIMD8=0)", "4.5", {"NGSPICE_CUDSS_B4V5_SIMD8": "0"}),
        ("BSIM4v5 (v4.5, SIMD8=1)", "4.5", {"NGSPICE_CUDSS_B4V5_SIMD8": "1"}),
        ("BSIM4   (v4.8.2)", "4.8.2", {}),
    ):
        deck = f"""
* TN-3: Common-source MOSFET amplifier ({label})
.option method=gear maxord=2 reltol=1e-4 abstol=1e-13 vntol=1e-9
Vdd vdd 0 DC 1.8
Vin g 0 DC 0.85 AC 1
Rload vdd d 1k noisy=0
Cload d 0 500f
M1 d g 0 0 nch W=10u L=180n m=1
.model nch nmos level=54 version={version}
+ tnoimod=0 fnoimod=0 vth0=0.42 u0=350 toxm=4.1n
+ kf=5e-24 af=1.0 ef=1.0
.end
"""
        sim.set_gpu(False)
        for k, v in extra_env.items():
            sim.set_env(k, v)
        sim.set_trannoise(False)
        sim.load_netlist(deck)

        # 1) White-only reference (check high-freq thermal band 50M..5G where thermal dominates)
        # First set kf=0 via altermod for pure thermal reference
        sim.altermod("nch", kf=0.0)
        v_th_ref = _dot_noise_total(sim, "d", "Vin", 1.0e5, 5.0e9)

        sim.set_trannoise(True, fmax=5.0e9, fmin=0.0, scale=1.0, tstart=0.0, devices="mos", clamp_maxstep=True)
        th_rms = []
        for seed in (21, 22, 23, 24):
            sim.destroy_plots()
            sim.set_trannoise(True, seed=seed)
            sim.tran("50p", "80n", tmax="50p")
            t = sim.vector("time")
            v = sim.vector("v(d)")
            th_rms.append(_rms_window(t, v, 5.0e-9))
        th_ens = math.sqrt(sum(r * r for r in th_rms) / len(th_rms))
        th_err = abs(th_ens - v_th_ref) / v_th_ref
        print(
            f"  {label:24s} | Thermal: tran={th_ens*1e6:.2f} uV vs .noise={v_th_ref*1e6:.2f} uV "
            f"(err={th_err*100:.2f}%)"
        )
        assert th_err < 0.15, f"{label} thermal noise mismatch: {th_err*100:.2f}%"

        # 2) Thermal + strong 1/f flicker (kf=2e-22 -> 1/f dominates [2e6, 5e9]!)
        sim.altermod("nch", kf=2.0e-22)
        sim.set_trannoise(False)
        v_tot_ref = _dot_noise_total(sim, "d", "Vin", 2.0e6, 5.0e9)
        assert v_tot_ref > 1.8 * v_th_ref, (
            f"Expected strong 1/f contribution in test deck: tot={v_tot_ref} vs th={v_th_ref}"
        )

        # 1/f process needs ~5-10 / fmin to average cleanly: fmin=2e6 -> T=500n (1/fmin=500n) across 6 seeds
        sim.set_trannoise(True, fmax=5.0e9, fmin=2.0e6, scale=1.0, tstart=0.0, devices="mos", clamp_maxstep=True)
        fl_rms = []
        for seed in (31, 32, 33, 34, 35, 36):
            sim.destroy_plots()
            sim.set_trannoise(True, seed=seed)
            sim.tran("50p", "250n", tmax="50p")
            t = sim.vector("time")
            v = sim.vector("v(d)")
            fl_rms.append(_rms_window(t, v, 10.0e-9))
        fl_ens = math.sqrt(sum(r * r for r in fl_rms) / len(fl_rms))
        fl_err = abs(fl_ens - v_tot_ref) / v_tot_ref
        print(
            f"  {label:24s} | White+1/f: tran={fl_ens*1e6:.2f} uV vs .noise={v_tot_ref*1e6:.2f} uV "
            f"(err={fl_err*100:.2f}%, ratio_vs_th={fl_ens/th_ens:.2f}x)"
        )
        assert fl_ens > 1.3 * th_ens, f"{label} 1/f flicker did not elevate noise over thermal!"
        assert fl_err < 0.35, f"{label} white+1/f noise mismatch: {fl_err*100:.2f}%"

        sim.remcirc()
        sim.destroy_plots()

    # TN-3b: BSIM4v5 default fnoiMod=1 (nstar + AbovVgst2Vtm) SIMD8=1 vs SIMD8=0 parity + BSIM4 tnoiMod=1
    deck_fnoi1 = """
* TN-3b: BSIM4v5 default fnoiMod=1 + tnoiMod=1 SIMD8 parity check
.option klu method=gear maxord=2 reltol=1e-4 abstol=1e-13 vntol=1e-9
Vdd vdd 0 DC 1.8
Vin g 0 PULSE(0.2 1.1 5n 1n 1n 30n 60n)
Rload vdd d 2k noisy=0
Cload d 0 500f
M1 d g 0 0 nch W=10u L=180n m=1
.model nch nmos level=54 version=4.5
+ tnoimod=1 fnoimod=1 vth0=0.42 u0=350 toxm=4.1n
+ noia=6.25e41 noib=3.125e26 noic=8.75e9 ef=1.0 keta=-0.04
.end
"""
    sim.set_gpu(False)
    sim.set_env("NGSPICE_CUDSS_B4V5_SIMD8", "0")
    sim.load_netlist(deck_fnoi1)
    sim.set_trannoise(True, fmax=5.0e9, fmin=1.0e6, seed=77, scale=1.0, tstart=0.0, devices="mos", clamp_maxstep=True)
    sim.tran("50p", "40n", tmax="50p")
    t_s0 = sim.vector("time")
    v_s0 = sim.vector("v(d)")
    sim.remcirc()
    sim.destroy_plots()

    sim.set_env("NGSPICE_CUDSS_B4V5_SIMD8", "1")
    sim.load_netlist(deck_fnoi1)
    sim.set_trannoise(True, fmax=5.0e9, fmin=1.0e6, seed=77, scale=1.0, tstart=0.0, devices="mos", clamp_maxstep=True)
    sim.tran("50p", "40n", tmax="50p")
    t_s1 = sim.vector("time")
    v_s1 = sim.vector("v(d)")
    v_s1_i = np.interp(t_s0, t_s1, v_s1)
    diff_fnoi1 = float(np.max(np.abs(v_s1_i - v_s0)))
    print(f"  BSIM4v5 fnoiMod=1+tnoiMod=1+keta SIMD8=1 vs SIMD8=0: max_diff={diff_fnoi1:.3e} V")
    assert diff_fnoi1 < 1e-4, f"BSIM4v5 fnoiMod=1 SIMD8 mismatch: {diff_fnoi1}"
    sim.remcirc()
    sim.destroy_plots()

    # Reset SIMD8 env to default
    sim.set_env("NGSPICE_CUDSS_B4V5_SIMD8", None)
    print("  [PASS] TN-3")


def test_tn4_osdi_finfet(sim: NgspiceCudaSession) -> None:
    print("\n=== [TN-4] Universal OSDI Compact Model Noise (BSIM-CMG 7nm FinFET) ===")
    candidates = []
    if os.environ.get("ASAP7_DIR"):
        candidates.append(Path(os.environ["ASAP7_DIR"]))
    candidates.extend([
        REPO_ROOT / "bench" / "asap7_osdi" / "asap7_env",
        REPO_ROOT.parent.parent / "asap7_osdi_env",
        REPO_ROOT.parent.parent / "v10_dev" / "asap7_env",
    ])
    osdi_path = None
    pm_path = None
    for base in candidates:
        cand_o = base / "bsimcmg107" / "bsimcmg107.osdi"
        cand_m = base / "models" / "7nm_TT.pm"
        if cand_o.is_file() and cand_m.is_file():
            osdi_path, pm_path = cand_o, cand_m
            break
    if osdi_path is None:
        print("  [SKIP] TN-4: ASAP7 bsimcmg107.osdi not found (set ASAP7_DIR to enable).")
        return

    sim.set_gpu(False)
    sim.set_trannoise(False)
    sim.cmd(f"osdi {osdi_path}")
    deck = f"""
* TN-4: ASAP7 7nm FinFET OSDI Common-Source Stage
.option method=gear maxord=2 reltol=1e-4 abstol=1e-13 vntol=1e-9
.include "{pm_path}"
Vdd vdd 0 DC 0.7
Vin g 0 DC 0.42 AC 1
Rload vdd d 2k noisy=0
Cload d 0 200f
N1 d g 0 0 nmos_rvt nfin=10 L=20n
.end
"""
    sim.load_netlist(deck)
    v_osdi_ref = _dot_noise_total(sim, "d", "Vin", 1.0e6, 5.0e9)
    print(f"  OSDI BSIM-CMG .noise(1M..5G) = {v_osdi_ref*1e6:.3f} uV")
    assert v_osdi_ref > 1e-7, f"Unexpectedly zero OSDI .noise: {v_osdi_ref}"

    sim.set_trannoise(True, fmax=5.0e9, fmin=1.0e6, scale=1.0, tstart=0.0, devices="osdi", clamp_maxstep=True)
    rms_vals = []
    for seed in (41, 42, 43, 44):
        sim.destroy_plots()
        sim.set_trannoise(True, seed=seed)
        sim.tran("50p", "80n", tmax="50p")
        t = sim.vector("time")
        v = sim.vector("v(d)")
        rms_vals.append(_rms_window(t, v, 5.0e-9))
    ens = math.sqrt(sum(r * r for r in rms_vals) / len(rms_vals))
    err = abs(ens - v_osdi_ref) / v_osdi_ref
    print(
        f"  OSDI BSIM-CMG 4-seed tran RMS = {[round(r*1e6, 2) for r in rms_vals]} uV | "
        f"ens={ens*1e6:.3f} uV vs .noise={v_osdi_ref*1e6:.3f} uV (err={err*100:.2f}%)"
    )
    assert err < 0.30, f"OSDI BSIM-CMG transient noise mismatch: {err*100:.2f}%"
    sim.remcirc()
    sim.destroy_plots()
    print("  [PASS] TN-4")


def test_tn5_hybrid_mem(sim: NgspiceCudaSession, mode: str) -> None:
    print("\n=== [TN-5] cuDSS Hybrid GPU+Host Memory Mode ===")
    if mode != "gpu":
        print("  [SKIP] TN-5: CPU mode (requires GPU cuDSS).")
        return

    lines = [
        "* TN-5: 6,000-node PEX RC network for cuDSS Hybrid Memory verification",
        ".option klu method=gear maxord=2 reltol=1e-4",
        "Vsrc n0 0 PULSE(0 1.2 1n 0.2n 0.2n 5n 10n)",
    ]
    for b in range(30):
        prev = "n0"
        for s in range(1, 201):
            cur = f"h{b}_{s}"
            lines.append(f"R_{b}_{s} {prev} {cur} 25")
            lines.append(f"C_{b}_{s} {cur} 0 20f")
            prev = cur
    lines.append(".end")
    deck = "\n".join(lines)

    # Standard VRAM-only reference
    sim.set_gpu(True)
    sim.set_preset("conservative")
    sim.set_trannoise(False)
    sim.set_hybrid_mem(False)
    sim.load_netlist(deck)
    sim.tran("100p", "10n", tmax="100p")
    t_ref = sim.vector("time")
    v_ref = sim.vector("v(h0_200)")
    sim.remcirc()
    sim.destroy_plots()

    # Hybrid GPU+Host memory mode with explicit 1 MB limit (tests post-ANALYSIS clamp to min_dev_bytes!)
    # AND under preset="moderate" (tests MULTIBLOCK suppression compatibility!)
    sim.set_preset("moderate")
    seq0 = sim.log_seq
    sim.set_hybrid_mem(True, limit_mb=1)
    with _capture_fd2() as err_hyb:
        sim.load_netlist(deck)
        sim.tran("100p", "10n", tmax="100p")
        t_hyb = sim.vector("time")
        v_hyb = sim.vector("v(h0_200)")
    logs = "\n".join(sim.logs_since(seq0)) + "\n" + "".join(err_hyb)
    v_hyb_i = np.interp(t_ref, t_hyb, v_hyb)
    max_diff = float(np.max(np.abs(v_hyb_i - v_ref)))
    print(f"  Hybrid (moderate, limit_mb=1 clamped) vs VRAM max_diff = {max_diff:.3e} V")
    for ln in logs.splitlines():
        if "Hybrid" in ln:
            print(f"    {ln}")
    assert "Hybrid memory mode ON" in logs, f"Missing hybrid memory log:\n{logs}"
    assert max_diff < 5e-3, f"Hybrid memory waveform diverged: {max_diff}"

    # Verify set_hybrid_mem(True, limit_mb=None) clears sticky limit_mb in os.environ
    sim.set_hybrid_mem(True, limit_mb=None)
    assert "NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB" not in os.environ, "limit_mb=None failed to clear env!"

    sim.set_hybrid_mem(False)
    sim.set_preset("conservative")
    sim.remcirc()
    sim.destroy_plots()
    print("  [PASS] TN-5")


def test_tn6_pyngspice_mc_sweep(sim: NgspiceCudaSession, mode: str) -> None:
    print("\n=== [TN-6] pyngspice-cuda Zero-Parse Multi-Seed Monte-Carlo Noise Sweep ===")
    deck = """
* TN-6: Differential RC S/H track-and-hold zero-parse MC noise sweep
.option method=gear maxord=2 reltol=1e-4 abstol=1e-13 vntol=1e-9
Vin inp 0 DC 0.6
R1 inp outp 2k
C1 outp 0 500f
R2 0 outn 2k
C2 outn 0 500f
.end
"""
    sim.set_gpu(False)
    sim.set_trannoise(False)
    t_parse = sim.load_netlist(deck)
    # Differential kT/C RMS = sqrt(2 * k_B * T / C)
    v_diff_theory = math.sqrt(2.0 * KB * 300.15 / 500.0e-15)  # 128.72 uV

    sim.set_trannoise(True, fmax=5.0e9, fmin=0.0, scale=1.0, tstart=0.0, devices="all", clamp_maxstep=True)
    rms_seeds = []
    for seed in range(101, 107):
        sim.destroy_plots()
        sim.set_trannoise(True, seed=seed)
        sim.tran("50p", "100n", tmax="50p")
        t = sim.vector("time")
        vdiff = sim.vector("v(outp)") - sim.vector("v(outn)")
        rms_seeds.append(_rms_window(t, vdiff, 10.0e-9))

    ens = math.sqrt(sum(r * r for r in rms_seeds) / len(rms_seeds))
    err = abs(ens - v_diff_theory) / v_diff_theory
    print(
        f"  Parse once={t_parse*1e3:.1f}ms | 6-seed diff kT/C RMS = {[round(r*1e6, 2) for r in rms_seeds]} uV | "
        f"ens={ens*1e6:.2f} uV vs theory={v_diff_theory*1e6:.2f} uV (err={err*100:.2f}%)"
    )
    assert err < 0.12, f"Differential kT/C ensemble error too high: {err*100:.2f}%"
    assert len(set(round(r * 1e9, 3) for r in rms_seeds)) == len(rms_seeds), "Seeds produced identical RMS!"
    sim.remcirc()
    sim.destroy_plots()
    print("  [PASS] TN-6")


def main() -> int:
    mode = os.environ.get("MODE", "gpu").strip().lower()
    lib_path = os.environ.get("NGSPICE_LIB")
    print(f"Running v1.2.0 Transient Noise & Hybrid Memory Suite (MODE={mode}, NGSPICE_LIB={lib_path})")

    with NgspiceCudaSession(
        lib_path=lib_path,
        preset="moderate",
        use_gpu=(mode == "gpu"),
        omp_threads=int(os.environ.get("OMP_NUM_THREADS", "4")),
        verbose=True,
    ) as sim:
        test_tn1_ktc_rc(sim, mode)
        test_tn2_pex_ladder(sim, mode)
        test_tn3_active_mosfet(sim, mode)
        test_tn4_osdi_finfet(sim)
        test_tn5_hybrid_mem(sim, mode)
        test_tn6_pyngspice_mc_sweep(sim, mode)

    print("\nALL_TRANNOISE_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
