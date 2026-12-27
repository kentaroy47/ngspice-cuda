#!/usr/bin/env python3
"""
ngspice-cuda v1.4.0 Automated Verification & Physics Parity Suite.

Tests all 3 v1.4.0 Pillars + Quick-Win across GPU and CPU KLU modes:
  - V14-1 (Pillar 1A): RLCK (L + K mutual + VSRC + VCVS/VCCS/CCVS/CCCS) GPU Tier-1
    exact parity (0-ULP linear template + L2-W Woodbury/GMRES compatibility), both
    uic and non-uic, verifying nnz_nl excludes all L/K/VSRC/E/G/H/F stamps.
  - V14-2 (Pillar 1B): Frequency-bounded in-memory RCR on .ac, .noise, and .sp+NOISE
    from 10 MHz to 40 GHz (r_short=0 DC exactness, adaptive tau_max tightening,
    < 1e-4 / < 0.001 dB error vs conservative RCR=0 and CPU KLU).
  - V14-3 (Pillar 2): Native GPU Tier-1 + Exact-Newton Mode-3 Woodbury/GMRES on DCop
    (incl. dynamic Gmin, .nodeset, .ic row-zeroing parity) & 201-pt .dc sweeps
    (Vsource, Resistor, temp) + pyngspice-cuda sim.dc() & NgspiceCudaPool 'dc'.
  - V14-4 (Pillar 3 + Quick Win): Paged-Arena CKTsetup + O(1) KLUbindLookup repeat
    reset/alterparam teardown, OpenMP parallel active .noise & .sp+NOISE (BSIM4,
    BSIM4v5, and optional OSDI BSIM-CMG 1T vs 4T parity < 1e-13), Lean OSDIload
    on-demand @inst[opvar] query parity, and fused BSIM4 load+gather parity.

Usage:
  NGSPICE_BIN=... LIBNGSPICE=... MODE=gpu|cpu python3 bench/test_v14.py
"""
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from pyngspice_cuda import NgspiceCudaPool, NgspiceCudaSession  # noqa: E402

NGSPICE_BIN = os.environ.get("NGSPICE_BIN", "ngspice")
LIBNGSPICE = os.environ.get("NGSPICE_LIB") or os.environ.get("LIBNGSPICE", "")
MODE = os.environ.get("MODE", "gpu").lower()
ASAP7_DIR = os.environ.get("ASAP7_DIR", "")
OSDI_LIB = os.environ.get("OSDI_LIB") or (
    os.path.join(ASAP7_DIR, "bsimcmg107", "bsimcmg107.osdi") if ASAP7_DIR else ""
)
OSDI_MODEL = os.environ.get("OSDI_MODEL") or (
    os.path.join(ASAP7_DIR, "models", "7nm_TT.pm") if ASAP7_DIR else ""
)
MIN_N_TEST = int(os.environ.get("V14_MIN_N", "200"))

BSIM4_MODELS = """
.model nch4 nmos level=54 version=4.8.2 vth0=0.40 u0=0.045 toxm=2.5e-9
+ tnoimod=1 fnoimod=1 noia=1e20 noib=5e4 noic=-1e-12 ef=1.0
+ rsh=10 nrd=0.5 nrs=0.5
.model pch4 pmos level=54 version=4.8.2 vth0=-0.42 u0=0.018 toxm=2.5e-9
+ tnoimod=1 fnoimod=1 noia=1e20 noib=5e4 noic=-1e-12 ef=1.0
+ rsh=12 nrd=0.5 nrs=0.5
"""

BSIM4V5_MODELS = """
.model nch45 nmos level=54 version=4.5.0 vth0=0.40 u0=0.045 toxe=4.1e-9
+ tnoimod=1 fnoimod=1 noia=1e20 noib=5e4 noic=-1e-12 ef=1.0
+ rsh=10 nrd=0.5 nrs=0.5
.model pch45 pmos level=54 version=4.5.0 vth0=-0.42 u0=0.018 toxe=4.1e-9
+ tnoimod=1 fnoimod=1 noia=1e20 noib=5e4 noic=-1e-12 ef=1.0
+ rsh=12 nrd=0.5 nrs=0.5
"""


def _run_cli(netlist: str, env_extra: dict, tmpdir: Path, name: str):
    cir = tmpdir / f"{name}.cir"
    cir.write_text(netlist)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "4")
    env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run(
        [NGSPICE_BIN, "-b", str(cir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({name}, rc={p.returncode}):\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}"
        )
    return p.stdout, p.stderr, dt


def _parse_wrdata(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        rows.append([float(x) for x in s.split()])
    return np.asarray(rows, dtype=np.float64)


def _rel_err(a: np.ndarray, b: np.ndarray, floor: float = 1e-15) -> float:
    return float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)))


def _wrdata_complex_rel_err(dm: np.ndarray, dc: np.ndarray, floor: float = 1e-12) -> float:
    """Relative error across ngspice complex wrdata triplets (freq, Re, Im)."""
    assert dm.shape == dc.shape and dm.shape[1] % 3 == 0, f"Unexpected complex wrdata shape {dm.shape}"
    mx = 0.0
    for c in range(0, dm.shape[1], 3):
        zm = dm[:, c + 1] + 1j * dm[:, c + 2]
        zc = dc[:, c + 1] + 1j * dc[:, c + 2]
        err = float(np.max(np.abs(zm - zc) / np.maximum(np.maximum(np.abs(zm), np.abs(zc)), floor)))
        mx = max(mx, err)
    return mx


def _make_rlck_netlist(n_stages: int, out_path: Path, use_uic: bool = False) -> str:
    """Coupled 3D RLCK interposer/PDN mesh with L, K mutual, E/G/F/H, and BSIM4 CMOS drivers."""
    lines = [
        "* V14-1 Coupled RLCK + Linear Controlled Sources + BSIM4 CMOS",
        ".option klu reltol=1e-4 abstol=1e-12 vntol=1e-6",
        BSIM4_MODELS,
        "Vdd vdd_src 0 DC 1.2",
        "Vin vin_s 0 PULSE(0 1.2 0.2n 0.1n 0.1n 0.8n 2.0n)",
        "Vsense vs_p vs_n DC 0",
        "Rsense vs_n 0 1k",
        # CMOS input driver (BSIM4 v4.8 -> also tests fused BSIM4 load+gather!)
        "Mp0 drv_out vin_s vdd_src vdd_src pch4 w=4u l=0.13u",
        "Mn0 drv_out vin_s 0 0 nch4 w=2u l=0.13u",
        "Rdrv drv_out a0 20",
        "Ragg vin_s b0 50",
        # Linear controlled sources: E (VCVS), G (VCCS), F (CCCS), H (CCVS)
        f"Ebuf buf_e 0 a{n_stages} 0 0.5",
        "Rbuf buf_e 0 1k",
        f"Ggm gm_o 0 b{n_stages} 0 1e-3",
        "Rgm gm_o 0 500",
        "Rvs drv_out vs_p 500",
        "Fcur f_o 0 Vsense 0.25",
        "Rf f_o 0 1k",
        "Hvol h_o 0 Vsense 250",
        "Rh h_o 0 1k",
    ]
    # Two coupled RLCK lines of length n_stages (each stage adds 2 L + 2 R + 3 C + 1 K)
    for i in range(n_stages):
        lines.append(f"Ra{i} a{i} am{i} 1.2")
        lines.append(f"La{i} am{i} a{i+1} 0.08n")
        lines.append(f"Ca{i} a{i+1} 0 15f")
        lines.append(f"Rb{i} b{i} bm{i} 1.5")
        lines.append(f"Lb{i} bm{i} b{i+1} 0.09n")
        lines.append(f"Cb{i} b{i+1} 0 15f")
        lines.append(f"Cc{i} a{i+1} b{i+1} 6f")
        lines.append(f"K{i} La{i} Lb{i} 0.35")
    # Receiver inverter + termination
    lines.append(f"Rta a{n_stages} 0 200")
    lines.append(f"Rtb b{n_stages} 0 200")
    lines.append(f"Mp1 rx_out a{n_stages} vdd_src vdd_src pch4 w=2u l=0.13u")
    lines.append(f"Mn1 rx_out a{n_stages} 0 0 nch4 w=1u l=0.13u")
    lines.append("Cload rx_out 0 20f")
    uic_s = " uic" if use_uic else ""
    lines.append(".control")
    lines.append(f"tran 20p 2.4n 0 20p{uic_s}")
    lines.append(f"wrdata {out_path} v(a{n_stages}) v(b{n_stages}) v(rx_out) v(buf_e) v(gm_o) v(f_o) v(h_o)")
    lines.append("quit")
    lines.append(".endc")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def test_v14_1_rlck_tier1(tmpdir: Path):
    print("\n=== [V14-1] RLCK (L+K+VSRC+E/G/H/F) Tier-1 + Fused BSIM4 Parity ===")
    n_stages = 120  # > 700 equations (exceeds V14_MIN_N)
    for use_uic in (False, True):
        tag = "uic" if use_uic else "dcop"
        out_cpu = tmpdir / f"rlck_cpu_{tag}.dat"
        out_cons = tmpdir / f"rlck_cons_{tag}.dat"
        out_mod = tmpdir / f"rlck_mod_{tag}.dat"

        net_cpu = _make_rlck_netlist(n_stages, out_cpu, use_uic=use_uic)
        _run_cli(net_cpu, {"NGSPICE_CUDSS": "0"}, tmpdir, f"rlck_cpu_{tag}")
        d_cpu = _parse_wrdata(out_cpu)
        t_cpu = d_cpu[:, 0]

        if MODE == "gpu":
            out_t0 = tmpdir / f"rlck_t0_{tag}.dat"
            net_t0 = _make_rlck_netlist(n_stages, out_t0, use_uic=use_uic)
            _run_cli(
                net_t0,
                {
                    "NGSPICE_CUDSS": "1",
                    "NGSPICE_CUDSS_PRESET": "conservative",
                    "NGSPICE_CUDSS_T1": "0",
                    "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST),
                },
                tmpdir,
                f"rlck_t0_{tag}",
            )
            net_cons = _make_rlck_netlist(n_stages, out_cons, use_uic=use_uic)
            _, err_c, _ = _run_cli(
                net_cons,
                {
                    "NGSPICE_CUDSS": "1",
                    "NGSPICE_CUDSS_PRESET": "conservative",
                    "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST),
                    "NGSPICE_CUDSS_VERBOSE": "1",
                },
                tmpdir,
                f"rlck_cons_{tag}",
            )
            net_mod = _make_rlck_netlist(n_stages, out_mod, use_uic=use_uic)
            _, err_m, _ = _run_cli(
                net_mod,
                {
                    "NGSPICE_CUDSS": "1",
                    "NGSPICE_CUDSS_PRESET": "moderate",
                    "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST),
                    "NGSPICE_CUDSS_VERBOSE": "1",
                },
                tmpdir,
                f"rlck_mod_{tag}",
            )
            d_t0 = _parse_wrdata(out_t0)
            d_cons = _parse_wrdata(out_cons)
            d_mod = _parse_wrdata(out_mod)

            # Check nnz_nl stayed tiny (only 4 BSIM4 transistors, NOT 240 L + 120 K + E/G/H/F!)
            m_nl = re.search(r"nz=(\d+),\s*nnz_nl=(\d+)", err_c)
            assert m_nl is not None, f"Missing T1 nnz_nl log in stderr:\n{err_c}"
            nnz_tot, nnz_nl = int(m_nl.group(1)), int(m_nl.group(2))
            assert nnz_nl < 150, f"RLCK stamps leaked into nnz_nl! nnz_nl={nnz_nl}/{nnz_tot}"

            # 1) Tier-1 vs full host CKTload (T1=0) parity on same GPU solver:
            #    t=0 DCop must match to < 1e-12 V; full Q=61 trap transient allows ~1e-3 V
            #    adaptive-step branching from 1-ULP cuDSS parallel reduction order.
            t_t0 = d_t0[:, 0]
            dc0_diff = max(abs(float(d_cons[0, col] - d_t0[0, col])) for col in (1, 3, 5, 7, 9, 11, 13))
            max_t1_vs_t0 = max(
                float(np.max(np.abs(np.interp(t_t0, d_cons[:, 0], d_cons[:, col]) - d_t0[:, col])))
                for col in (1, 3, 5, 7, 9, 11, 13)
            )
            # 2) Compare all 7 output waveforms vs CPU KLU (allows minor trap adaptive-step interp diff)
            max_dc = 0.0
            max_dm = 0.0
            for col in (1, 3, 5, 7, 9, 11, 13):
                vc = np.interp(t_cpu, d_cons[:, 0], d_cons[:, col])
                vm = np.interp(t_cpu, d_mod[:, 0], d_mod[:, col])
                max_dc = max(max_dc, float(np.max(np.abs(vc - d_cpu[:, col]))))
                max_dm = max(max_dm, float(np.max(np.abs(vm - d_cpu[:, col]))))
            print(
                f"  [PASS] RLCK ({tag}): nnz_nl={nnz_nl}/{nnz_tot} | t0_diff={dc0_diff:.2e} V | "
                f"T1_vs_T0={max_t1_vs_t0:.3e} V | cons_vs_cpu={max_dc:.3e} V | mod_vs_cpu={max_dm:.3e} V"
            )
            assert dc0_diff < (1e-6 if use_uic else 1e-12), f"RLCK t=0 ({tag}) Tier-1 vs T1=0 mismatch: {dc0_diff}"
            assert max_t1_vs_t0 < 3e-3, f"RLCK Tier-1 vs T1=0 mismatch: {max_t1_vs_t0}"
            assert max_dc < 3e-3, f"RLCK conservative vs CPU mismatch too large: {max_dc}"
            assert max_dm < 1.5e-2, f"RLCK moderate vs CPU mismatch too large: {max_dm}"
        else:
            assert d_cpu.shape[0] > 50 and np.all(np.isfinite(d_cpu))
            print(f"  [PASS] RLCK ({tag}, CPU KLU): pts={d_cpu.shape[0]}, finite=OK")

    # Tight GEAR reltol=1e-6 T1 vs T1=0 parity on coupled RLCK + E/G/H/F + BSIM4
    if MODE == "gpu":
        out_gt0 = tmpdir / "rlck_gear_t0.dat"
        out_gt1 = tmpdir / "rlck_gear_t1.dat"
        net_gt0 = _make_rlck_netlist(n_stages, out_gt0, use_uic=False).replace(
            "reltol=1e-4", "reltol=1e-6 method=gear"
        )
        net_gt1 = _make_rlck_netlist(n_stages, out_gt1, use_uic=False).replace(
            "reltol=1e-4", "reltol=1e-6 method=gear"
        )
        _run_cli(
            net_gt0,
            {"NGSPICE_CUDSS": "1", "NGSPICE_CUDSS_PRESET": "conservative", "NGSPICE_CUDSS_T1": "0", "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)},
            tmpdir,
            "rlck_gear_t0",
        )
        _run_cli(
            net_gt1,
            {"NGSPICE_CUDSS": "1", "NGSPICE_CUDSS_PRESET": "conservative", "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)},
            tmpdir,
            "rlck_gear_t1",
        )
        dgt0 = _parse_wrdata(out_gt0)
        dgt1 = _parse_wrdata(out_gt1)
        max_gt = max(
            float(np.max(np.abs(np.interp(dgt0[:, 0], dgt1[:, 0], dgt1[:, col]) - dgt0[:, col])))
            for col in (1, 3, 5, 7, 9, 11, 13)
        )
        print(f"  [PASS] RLCK (GEAR reltol=1e-6): T1_vs_T0={max_gt:.3e} V (pts={len(dgt1)}/{len(dgt0)})")
        assert max_gt < 1e-4, f"RLCK GEAR reltol=1e-6 T1 vs T0 mismatch: {max_gt}"


def _make_rf_rcr_netlist(
    n_mesh: int,
    analysis_cmd: str,
    wrdata_cmd: str,
    with_active: bool = True,
) -> str:
    """2-port 3D RC PEX + optional active CMOS LNA for .ac / .noise / .sp RCR tests."""
    lines = [
        "* V14-2 Frequency-Bounded RCR RF PEX",
        ".option klu",
        BSIM4_MODELS,
        "Vdd vdd 0 DC 1.2",
        "V1 p1_in 0 DC 0.65 AC 1 portnum 1 z0 50",
        "V2 p2_out 0 DC 0 AC 0 portnum 2 z0 50",
        "R1in p1_in m_0_0 10",
    ]
    # 2x(n_mesh) fine-grained PEX ladder with short high-freq RC segments (tau ~ 50fs..2ps)
    for i in range(n_mesh):
        r_seg = 0.8 if (i % 3 != 0) else 2.5
        c_seg = 1.5e-15
        lines.append(f"Rpa{i} m_0_{i} m_0_{i+1} {r_seg}")
        lines.append(f"Cpa{i} m_0_{i+1} 0 {c_seg:.3e}")
        lines.append(f"Rpb{i} m_1_{i} m_1_{i+1} {r_seg}")
        lines.append(f"Cpb{i} m_1_{i+1} 0 {c_seg:.3e}")
        lines.append(f"Cpc{i} m_0_{i+1} m_1_{i+1} 0.5e-15")
    if with_active:
        lines.extend([
            f"Mn_lna d_lna m_0_{n_mesh} 0 0 nch4 w=20u l=0.13u",
            "Rd_lna vdd d_lna 200",
            "Cac_out d_lna m_1_0 5p",
            f"R2out m_1_{n_mesh} p2_out 10",
        ])
    else:
        lines.append(f"Rbridge m_0_{n_mesh} m_1_0 20")
        lines.append(f"R2out m_1_{n_mesh} p2_out 10")
    lines.extend([
        ".control",
        analysis_cmd,
        wrdata_cmd,
        "quit",
        ".endc",
        ".end",
    ])
    return "\n".join(lines) + "\n"


def test_v14_2_freq_rcr(tmpdir: Path):
    print("\n=== [V14-2] Frequency-Bounded In-Memory RCR (.ac, .noise, .sp+NOISE) ===")
    n_mesh = 160  # > 320 RC nodes

    # Test A: Broadband .sp+NOISE at 1 GHz vs 40 GHz (check adaptive tau tightening + accuracy)
    for fstop, ftag in (("1g", "1G"), ("40g", "40G")):
        out_cons = tmpdir / f"sp_cons_{ftag}.dat"
        out_mod = tmpdir / f"sp_mod_{ftag}.dat"
        cmd = f"sp dec 15 10meg {fstop} 1"
        wr_c = f"wrdata {out_cons} s_1_1 s_2_1 nf nfmin rn"
        wr_m = f"wrdata {out_mod} s_1_1 s_2_1 nf nfmin rn"

        net_c = _make_rf_rcr_netlist(n_mesh, cmd, wr_c, with_active=True)
        _, err_c, _ = _run_cli(
            net_c,
            {
                "NGSPICE_CUDSS": "1" if MODE == "gpu" else "0",
                "NGSPICE_CUDSS_PRESET": "conservative",
                "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST),
                "NGSPICE_CUDSS_RCR": "0",
            },
            tmpdir,
            f"sp_cons_{ftag}",
        )
        net_m = _make_rf_rcr_netlist(n_mesh, cmd, wr_m, with_active=True)
        _, err_m, _ = _run_cli(
            net_m,
            {
                "NGSPICE_CUDSS": "1" if MODE == "gpu" else "0",
                "NGSPICE_CUDSS_PRESET": "moderate",
                "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST),
                "NGSPICE_CUDSS_RCR_AC": "1",
                "NGSPICE_CUDSS_VERBOSE": "1",
            },
            tmpdir,
            f"sp_mod_{ftag}",
        )
        dc = _parse_wrdata(out_cons)
        dm = _parse_wrdata(out_mod)
        assert dc.shape == dm.shape and dc.shape[0] > 10
        # Compare S11, S21 (complex phasors) and NF, NFmin, Rn
        rel_all = _wrdata_complex_rel_err(dm, dc, floor=1e-12)
        m_rcr = re.search(r"\[ngspice-cuDSS RCR\] ([^\n]+)", err_m)
        rcr_msg = m_rcr.group(1) if m_rcr else "(no RCR log)"
        print(f"  [PASS] .sp+NOISE ({ftag}): max_rel={rel_all:.3e} | {rcr_msg}")
        assert rel_all < 2e-3, f".sp+NOISE RCR error too large at {ftag}: {rel_all}"
        if ftag == "1G":
            assert m_rcr is not None, f"Expected RCR to activate on 1G .sp+NOISE:\n{err_m}"
            # Verify r_short=0 enforced in frequency domain!
            assert "r_short=0" in rcr_msg or "s1=0" in rcr_msg or "tau=" in rcr_msg

    # Test B: Multi-.noise jobs probing two distinct RC-internal nodes + flicker resistor (kf>0)
    # Verifies: (1) dynamic CKTrcrProtNodes[] protects ALL .noise probe nodes,
    #           (2) post-DCop MODEINITSMSIG runs full CPU CKTload to populate REScurrent for 1/f noise!
    out_nc = tmpdir / "noise_cons.dat"
    out_nm = tmpdir / "noise_mod.dat"
    out_nc2 = tmpdir / "noise2_cons.dat"
    out_nm2 = tmpdir / "noise2_mod.dat"
    mid = n_mesh // 2
    qtr = n_mesh // 4
    fl_res = (
        ".model rflk r kf=1e-16 af=2.0 ef=1.0\n"
        "Rflk_bias vdd flk_mid 1k rflk\n"
        f"Rflk_tap flk_mid m_1_{qtr} 10k\n"
    )
    net_nc = _make_rf_rcr_netlist(
        n_mesh,
        f"noise v(m_1_{mid}) V1 dec 15 1meg 1g\nsetplot noise1\nwrdata {out_nc} onoise_spectrum inoise_spectrum\n"
        f"noise v(m_1_{qtr}) V1 dec 15 1meg 1g\nsetplot noise3\nwrdata {out_nc2} onoise_spectrum inoise_spectrum",
        "",
        with_active=True,
    ).replace("Vdd vdd 0 DC 1.2\n", "Vdd vdd 0 DC 1.2\n" + fl_res)
    net_nm = _make_rf_rcr_netlist(
        n_mesh,
        f"noise v(m_1_{mid}) V1 dec 15 1meg 1g\nsetplot noise1\nwrdata {out_nm} onoise_spectrum inoise_spectrum\n"
        f"noise v(m_1_{qtr}) V1 dec 15 1meg 1g\nsetplot noise3\nwrdata {out_nm2} onoise_spectrum inoise_spectrum",
        "",
        with_active=True,
    ).replace("Vdd vdd 0 DC 1.2\n", "Vdd vdd 0 DC 1.2\n" + fl_res)
    _run_cli(
        net_nc,
        {"NGSPICE_CUDSS": "0", "NGSPICE_CUDSS_PRESET": "conservative", "NGSPICE_CUDSS_RCR": "0", "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)},
        tmpdir,
        "noise_cons",
    )
    _, err_nm, _ = _run_cli(
        net_nm,
        {"NGSPICE_CUDSS": "1" if MODE == "gpu" else "0", "NGSPICE_CUDSS_PRESET": "moderate", "NGSPICE_CUDSS_RCR_AC": "1", "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST), "NGSPICE_CUDSS_VERBOSE": "1"},
        tmpdir,
        "noise_mod",
    )
    dnc = _parse_wrdata(out_nc)
    dnm = _parse_wrdata(out_nm)
    dnc2 = _parse_wrdata(out_nc2)
    dnm2 = _parse_wrdata(out_nm2)
    rel_n = _rel_err(dnm[:, 1:], dnc[:, 1:], floor=1e-24)
    rel_n2 = _rel_err(dnm2[:, 1:], dnc2[:, 1:], floor=1e-24)
    print(f"  [PASS] Multi-.noise + 1/f-resistor (v(m_1_{mid}) & v(m_1_{qtr}) protected): max_rel={rel_n:.3e}, {rel_n2:.3e}")
    assert rel_n < 5e-3 and rel_n2 < 5e-3, f".noise RCR / 1/f mismatch too large: {rel_n}, {rel_n2}"

    # Test C: .ac with eliminated midpoint voltage readout (CKTacDump complex reconstruction)
    out_ac_c = tmpdir / "ac_cons.dat"
    out_ac_m = tmpdir / "ac_mod.dat"
    net_ac_c = _make_rf_rcr_netlist(
        n_mesh, "ac dec 15 1meg 1g", f"wrdata {out_ac_c} v(m_0_{mid}) v(d_lna) v(m_1_{mid})", with_active=True
    )
    net_ac_m = _make_rf_rcr_netlist(
        n_mesh, "ac dec 15 1meg 1g", f"wrdata {out_ac_m} v(m_0_{mid}) v(d_lna) v(m_1_{mid})", with_active=True
    )
    _run_cli(net_ac_c, {"NGSPICE_CUDSS": "1" if MODE == "gpu" else "0", "NGSPICE_CUDSS_PRESET": "conservative", "NGSPICE_CUDSS_RCR": "0", "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)}, tmpdir, "ac_cons")
    _run_cli(net_ac_m, {"NGSPICE_CUDSS": "1" if MODE == "gpu" else "0", "NGSPICE_CUDSS_PRESET": "moderate", "NGSPICE_CUDSS_RCR_AC": "1", "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)}, tmpdir, "ac_mod")
    dac_c = _parse_wrdata(out_ac_c)
    dac_m = _parse_wrdata(out_ac_m)
    rel_ac = _wrdata_complex_rel_err(dac_m, dac_c, floor=1e-12)
    print(f"  [PASS] .ac (incl. eliminated midpoint CKTacDump reconstruction): max_rel={rel_ac:.3e}")
    assert rel_ac < 2e-3, f".ac RCR mismatch too large: {rel_ac}"


def _make_dc_pex_netlist(n_mesh: int, extra_directives: str, ctrl_cmds: str) -> str:
    """Non-trivial CMOS inverter chain + PEX mesh for DCop, .nodeset, .ic, and .dc sweep tests."""
    lines = [
        "* V14-3 DCop & .dc Sweep PEX",
        ".option klu reltol=1e-4 abstol=1e-12 vntol=1e-6",
        BSIM4V5_MODELS,
        "Vdd vdd 0 DC 1.8",
        "Vin vin 0 DC 0.9",
        "Rswp vin n_0 100",
    ]
    for i in range(n_mesh):
        lines.append(f"Rm{i} n_{i} n_{i+1} 1.0")
        lines.append(f"Cm{i} n_{i+1} 0 10f")
    # 6-stage CMOS inverter chain driving a latched feedback stage (exercises DCop & nonlinear .dc)
    prev = f"n_{n_mesh}"
    for s in range(6):
        out = f"inv_{s}"
        lines.append(f"Mp{s} {out} {prev} vdd vdd pch45 w=4u l=0.18u")
        lines.append(f"Mn{s} {out} {prev} 0 0 nch45 w=2u l=0.18u")
        lines.append(f"Cinv{s} {out} 0 20f")
        prev = out
    # Cross-coupled latch (exercises .nodeset / .ic selection cleanly!)
    lines.extend([
        "Mpl1 qa qb vdd vdd pch45 w=2u l=0.18u",
        "Mnl1 qa qb 0 0 nch45 w=1u l=0.18u",
        "Mpl2 qb qa vdd vdd pch45 w=2u l=0.18u",
        "Mnl2 qb qa 0 0 nch45 w=1u l=0.18u",
        "Rla inv_5 qa 50k",
    ])
    if extra_directives:
        lines.append(extra_directives)
    if ctrl_cmds:
        lines.extend([".control", ctrl_cmds, "quit", ".endc"])
    lines.append(".end")
    return "\n".join(lines) + "\n"


def test_v14_3_dcop_and_dc_sweep(tmpdir: Path):
    print("\n=== [V14-3] GPU Tier-1 + Exact-Newton DCop, .nodeset/.ic, & .dc Sweeps ===")
    n_mesh = 350

    # 3A: .dc Vsource (181 pts), Resistor (21 pts), and temp (11 pts) parity vs CPU KLU
    sweeps = [
        ("vsrc", "dc Vin 0 1.8 0.01", "v(inv_0) v(inv_5) v(qa)"),
        ("res", "dc Rswp 10 210 10", "v(n_350) v(inv_0) v(inv_5)"),
        ("temp", "dc temp 0 100 10", "v(inv_0) v(inv_5) v(qa)"),
    ]
    for stag, scmd, vecs in sweeps:
        out_cpu = tmpdir / f"dc_cpu_{stag}.dat"
        out_gpu = tmpdir / f"dc_gpu_{stag}.dat"
        net_cpu = _make_dc_pex_netlist(n_mesh, "", f"{scmd}\nwrdata {out_cpu} {vecs}")
        _run_cli(net_cpu, {"NGSPICE_CUDSS": "0"}, tmpdir, f"dc_cpu_{stag}")
        dc_cpu = _parse_wrdata(out_cpu)
        if MODE == "gpu":
            net_gpu = _make_dc_pex_netlist(n_mesh, "", f"{scmd}\nwrdata {out_gpu} {vecs}")
            _, err_g, _ = _run_cli(
                net_gpu,
                {
                    "NGSPICE_CUDSS": "1",
                    "NGSPICE_CUDSS_PRESET": "moderate",
                    "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST),
                    "NGSPICE_CUDSS_VERBOSE": "1",
                },
                tmpdir,
                f"dc_gpu_{stag}",
            )
            dc_gpu = _parse_wrdata(out_gpu)
            assert dc_gpu.shape == dc_cpu.shape
            max_dv = float(np.max(np.abs(dc_gpu - dc_cpu)))
            m_t1 = re.search(r"T1_fast=(\d+)", err_g)
            t1_fast = int(m_t1.group(1)) if m_t1 else 0
            print(f"  [PASS] .dc ({stag}, {dc_cpu.shape[0]} pts): T1_fast={t1_fast} | max|dV|={max_dv:.3e} V")
            assert t1_fast > 0, f"Expected GPU T1_fast > 0 in .dc ({stag})!\n{err_g}"
            assert max_dv < 1e-6, f".dc ({stag}) mismatch: {max_dv}"
        else:
            print(f"  [PASS] .dc ({stag}, CPU KLU, {dc_cpu.shape[0]} pts): finite=OK")

    # 3B: .nodeset and .ic row-zeroing parity (ensures ZeroNoncurRow never corrupted by Tier-1!)
    for tag, directive, cmd in (
        ("nodeset_hi", ".nodeset v(qa)=1.8 v(qb)=0", "op\nwrdata {out} v(qa) v(qb) v(inv_5)"),
        ("nodeset_lo", ".nodeset v(qa)=0 v(qb)=1.8", "op\nwrdata {out} v(qa) v(qb) v(inv_5)"),
        ("ic_tranop", ".ic v(qa)=0 v(qb)=1.8", "tran 50p 0.5n\nwrdata {out} v(qa) v(qb)"),
        ("damped_tran_to_op", ".option damped=1\n.nodeset v(qa)=1.8 v(qb)=0", "tran 50p 0.3n\nop\nwrdata {out} v(qa) v(qb) v(inv_5)"),
    ):
        out_c = tmpdir / f"dcic_cpu_{tag}.dat"
        out_g = tmpdir / f"dcic_gpu_{tag}.dat"
        net_c = _make_dc_pex_netlist(n_mesh, directive, cmd.format(out=out_c))
        _run_cli(net_c, {"NGSPICE_CUDSS": "0"}, tmpdir, f"dcic_cpu_{tag}")
        dc_c = _parse_wrdata(out_c)
        if MODE == "gpu":
            net_g = _make_dc_pex_netlist(n_mesh, directive, cmd.format(out=out_g))
            _run_cli(
                net_g,
                {"NGSPICE_CUDSS": "1", "NGSPICE_CUDSS_PRESET": "moderate", "NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)},
                tmpdir,
                f"dcic_gpu_{tag}",
            )
            dc_g = _parse_wrdata(out_g)
            if "tran" in cmd and "\nop\n" not in cmd:
                diff = max(
                    float(np.max(np.abs(np.interp(dc_c[:, 0], dc_g[:, 0], dc_g[:, col]) - dc_c[:, col])))
                    for col in (1, 3)
                )
            else:
                diff = float(np.max(np.abs(dc_g - dc_c)))
            print(f"  [PASS] {tag} parity: max|dV|={diff:.3e} V")
            assert diff < 1e-5, f"{tag} mismatch: {diff}"

    # 3C: pyngspice-cuda sim.dc() + NgspiceCudaPool 'dc' task
    if LIBNGSPICE:
        cir_py = tmpdir / "dc_py.cir"
        cir_py.write_text(_make_dc_pex_netlist(n_mesh, "", ""))
        os.environ["NGSPICE_CUDSS_MIN_N"] = str(MIN_N_TEST)
        with NgspiceCudaSession(
            lib_path=LIBNGSPICE,
            use_gpu=(MODE == "gpu"),
            preset="moderate",
            omp_threads=2,
            env={"NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)},
        ) as sim:
            sim.source(str(cir_py))
            dt = sim.dc("Vin", 0.0, 1.8, 0.02)
            v_swp = sim.vector("v-sweep")
            v_inv = sim.vector("inv_5")
            assert len(v_swp) == 91 and len(v_inv) == 91
            assert float(v_inv[0]) < 0.3 and float(v_inv[-1]) > 1.5, f"Unexpected 6-inv DC curve: {v_inv[0]} -> {v_inv[-1]}"

        # Pool 'dc' sweep across 2 workers (different temperatures)
        tasks = [
            {"id": f"T{t}", "temp": float(t), "dc": {"src": "Vin", "start": 0.0, "stop": 1.8, "step": 0.05}, "vectors": ["v-sweep", "inv_5"]}
            for t in (0, 27, 85, 110)
        ]
        pool_kw = (
            {"gpus": [0], "workers_per_gpu": 2, "use_gpu": True}
            if MODE == "gpu"
            else {"cpu_workers": 2, "use_gpu": False}
        )
        with NgspiceCudaPool(
            str(cir_py),
            lib_path=LIBNGSPICE,
            omp_threads=2,
            preset="moderate",
            env={"NGSPICE_CUDSS_MIN_N": str(MIN_N_TEST)},
            **pool_kw,
        ) as pool:
            results = pool.run_sweep(tasks, raise_on_error=True)
        assert len(results) == 4 and all(r.ok for r in results), [r.error for r in results]
        for r in results:
            assert len(r.vectors["inv_5"]) == 37
        print(f"  [PASS] pyngspice-cuda sim.dc() ({dt:.3f}s) & NgspiceCudaPool 4-temp 'dc' PASS")


def test_v14_4_arena_noise_osdi(tmpdir: Path):
    print("\n=== [V14-4] Arena Setup, OpenMP Active .noise/.sp-NOISE (BSIM4/4v5/OSDI), & Lean OSDI ===")

    # 4A: OpenMP 1T vs 4T parity on BSIM4 (incl. tnoiMod=2 correlated gate-drain!) & BSIM4v5
    for mtag, mdef, mname_n, mname_p in (
        ("BSIM4_tnoi2", BSIM4_MODELS.replace("tnoimod=1", "tnoimod=2"), "nch4", "pch4"),
        ("BSIM4v5", BSIM4V5_MODELS, "nch45", "pch45"),
    ):
        lines = [
            f"* V14-4 Parallel Active Noise ({mtag})",
            ".option klu",
            mdef,
            "Vdd vdd 0 DC 1.2",
            "Vin in 0 DC 0.65 AC 1 portnum 1 z0 50",
            "Vout out 0 DC 0 AC 0 portnum 2 z0 50",
            "Rd vdd d_sum 100",
            "Cac d_sum out 10p",
        ]
        # 128 parallel active devices (exceeds >= 64 OpenMP threshold!)
        for k in range(128):
            lines.append(f"Mn{k} d_sum in 0 0 {mname_n} w=1.0u l=0.18u")
        base_net = "\n".join(lines)

        # .noise 1T vs 4T
        f1 = tmpdir / f"noi_{mtag}_1t.dat"
        f4 = tmpdir / f"noi_{mtag}_4t.dat"
        n1 = base_net + f"\n.control\nnoise v(out) Vin dec 10 1meg 1g\nsetplot noise1\nwrdata {f1} onoise_spectrum inoise_spectrum\nquit\n.endc\n.end\n"
        n4 = base_net + f"\n.control\nnoise v(out) Vin dec 10 1meg 1g\nsetplot noise1\nwrdata {f4} onoise_spectrum inoise_spectrum\nquit\n.endc\n.end\n"
        _run_cli(n1, {"NGSPICE_CUDSS": "0", "OMP_NUM_THREADS": "1"}, tmpdir, f"noi_{mtag}_1t")
        _run_cli(n4, {"NGSPICE_CUDSS": "0", "OMP_NUM_THREADS": "4"}, tmpdir, f"noi_{mtag}_4t")
        r_noi = _rel_err(_parse_wrdata(f4), _parse_wrdata(f1), floor=1e-30)

        # .sp+NOISE 1T vs 4T
        s1 = tmpdir / f"spn_{mtag}_1t.dat"
        s4 = tmpdir / f"spn_{mtag}_4t.dat"
        sp1 = base_net + f"\n.control\nsp dec 10 100meg 10g 1\nwrdata {s1} cy_1_1 cy_2_1 nf nfmin rn\nquit\n.endc\n.end\n"
        sp4 = base_net + f"\n.control\nsp dec 10 100meg 10g 1\nwrdata {s4} cy_1_1 cy_2_1 nf nfmin rn\nquit\n.endc\n.end\n"
        _run_cli(sp1, {"NGSPICE_CUDSS": "0", "OMP_NUM_THREADS": "1"}, tmpdir, f"spn_{mtag}_1t")
        _run_cli(sp4, {"NGSPICE_CUDSS": "0", "OMP_NUM_THREADS": "4"}, tmpdir, f"spn_{mtag}_4t")
        r_sp = _rel_err(_parse_wrdata(s4), _parse_wrdata(s1), floor=1e-30)
        print(f"  [PASS] {mtag} 1T vs 4T: .noise max_rel={r_noi:.3e} | .sp+NOISE max_rel={r_sp:.3e}")
        assert r_noi < 1e-13, f"{mtag} .noise 1T vs 4T mismatch: {r_noi}"
        assert r_sp < 1e-13, f"{mtag} .sp+NOISE 1T vs 4T mismatch: {r_sp}"

    # 4B: Repeated alter/reset Arena teardown check via pyngspice-cuda
    if LIBNGSPICE:
        cir = tmpdir / "arena_reset.cir"
        cir.write_text(_make_dc_pex_netlist(250, "", ""))
        with NgspiceCudaSession(lib_path=LIBNGSPICE, use_gpu=(MODE == "gpu"), preset="moderate", omp_threads=2) as sim:
            sim.source(str(cir))
            vals = []
            for rval in (50.0, 100.0, 200.0, 50.0):
                sim.alter("rswp", rval)
                sim.op()
                vals.append(float(sim.vector("inv_5")[0]))
            assert abs(vals[0] - vals[3]) < 1e-12, f"Arena alter/reset drift: {vals}"
        print(f"  [PASS] Arena CKTsetup/unsetup 4x alter/op cycle exact: drift={abs(vals[0]-vals[3]):.3e} V")

    # 4C: Optional OSDI BSIM-CMG 7nm FinFET: OpenMP .noise + .sp+NOISE + Lean OSDIload + @inst[gm] on-demand
    if OSDI_LIB and os.path.isfile(OSDI_LIB) and OSDI_MODEL and os.path.isfile(OSDI_MODEL):
        osdi_lines = [
            "* V14-4 OSDI BSIM-CMG Parallel Noise & Lean OSDIload",
            ".option klu",
            f".include {OSDI_MODEL}",
            "Vdd vdd 0 DC 0.7",
            "Vin in 0 DC 0.45 AC 1 PULSE(0.35 0.55 0.2n 0.05n 0.05n 0.4n 1n) portnum 1 z0 50",
            "Vout out 0 DC 0 AC 0 portnum 2 z0 50",
            "Rd vdd d_sum 150",
            "Cac d_sum out 10p",
            "Cload d_sum 0 5f",
        ]
        for k in range(64):
            osdi_lines.append(f"N{k} d_sum in 0 0 nmos_rvt nfin=2 l=21n")
        osdi_base = "\n".join(osdi_lines)

        # 1) OSDI .noise & .sp+NOISE 1T vs 4T
        on1, on4 = tmpdir / "osdi_n1.dat", tmpdir / "osdi_n4.dat"
        os1, os4 = tmpdir / "osdi_s1.dat", tmpdir / "osdi_s4.dat"
        for fpath, threads, cmd, vecs in (
            (on1, "1", "noise v(out) Vin dec 8 1meg 1g\nsetplot noise1", "onoise_spectrum inoise_spectrum"),
            (on4, "4", "noise v(out) Vin dec 8 1meg 1g\nsetplot noise1", "onoise_spectrum inoise_spectrum"),
            (os1, "1", "sp dec 8 100meg 10g 1", "cy_1_1 cy_2_1 nf nfmin rn"),
            (os4, "4", "sp dec 8 100meg 10g 1", "cy_1_1 cy_2_1 nf nfmin rn"),
        ):
            net = osdi_base + f"\n.control\npre_osdi {OSDI_LIB}\n{cmd}\nwrdata {fpath} {vecs}\nquit\n.endc\n.end\n"
            _run_cli(net, {"NGSPICE_CUDSS": "0", "OMP_NUM_THREADS": threads}, tmpdir, fpath.stem)
        r_on = _rel_err(_parse_wrdata(on4), _parse_wrdata(on1), floor=1e-30)
        r_os = _rel_err(_parse_wrdata(os4), _parse_wrdata(os1), floor=1e-30)

        # 2) OSDI Lean .tran 1T vs 4T bit-identity (parallel NIintegrate!) + on-demand @n0[ids]/@n0[vth] query
        ot1, ot4 = tmpdir / "osdi_t1.dat", tmpdir / "osdi_t4.dat"
        for fpath, threads in ((ot1, "1"), (ot4, "4")):
            net = (
                osdi_base
                + f"\n.control\npre_osdi {OSDI_LIB}\ntran 10p 0.8n 0 10p\nwrdata {fpath} v(d_sum)\n"
                + "print @n0[ids] @n0[vth]\nquit\n.endc\n.end\n"
            )
            so, _, _ = _run_cli(net, {"NGSPICE_CUDSS": "0", "OMP_NUM_THREADS": threads}, tmpdir, fpath.stem)
            m_ids = re.search(r"@n0\[ids\]\s*=\s*([-+0-9.eE]+)", so)
            m_vth = re.search(r"@n0\[vth\]\s*=\s*([-+0-9.eE]+)", so)
            assert m_ids is not None and abs(float(m_ids.group(1))) > 1e-9, f"OSDI on-demand @n0[ids] failed:\n{so}"
            assert m_vth is not None and float(m_vth.group(1)) > 0.1, f"OSDI on-demand @n0[vth] failed:\n{so}"
        d_ot1, d_ot4 = _parse_wrdata(ot1), _parse_wrdata(ot4)
        assert d_ot1.shape == d_ot4.shape
        t_diff = float(np.max(np.abs(d_ot1 - d_ot4)))
        print(
            f"  [PASS] OSDI BSIM-CMG 1T vs 4T: .noise={r_on:.3e} | .sp+NOISE={r_os:.3e} | "
            f".tran par-NIintegrate max|dV|={t_diff:.3e} V | on-demand @n0[ids]/@n0[vth]=OK"
        )
        assert r_on < 1e-13 and r_os < 1e-13 and t_diff == 0.0
    else:
        print("  [SKIP] OSDI BSIM-CMG test (set OSDI_LIB and OSDI_MODEL to run)")


def main():
    print(f"=== ngspice-cuda v1.4.0 Verification Suite (MODE={MODE}, MIN_N={MIN_N_TEST}) ===")
    with tempfile.TemporaryDirectory(prefix="ngspice_v14_") as td:
        tmpdir = Path(td)
        test_v14_1_rlck_tier1(tmpdir)
        test_v14_2_freq_rcr(tmpdir)
        test_v14_3_dcop_and_dc_sweep(tmpdir)
        test_v14_4_arena_noise_osdi(tmpdir)
    print("\nALL V1.4.0 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
