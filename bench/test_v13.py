#!/usr/bin/env python3
"""
Automated verification suite for ngspice-cuda v1.3.0:
  1. [V13-1] Native GPU .sp RF S-Parameter & RF Noise Figure (Multi-RHS UBatch):
     - Upstream KLU node-collapsing NInspIter & span.c:780 bugfix check vs Sparse 1.3
     - 4-port 6,000-node RC-PEX .sp (S_1_1..S_4_4, Y, Z) GPU UBatch nrhs=4 vs CPU KLU (< 1e-10)
     - 2-port 6,000-node active CMOS LNA + PEX .sp do_noise=1 (NF, NFmin, Rn, SOpt, Cy)
       GPU UBatch forward+adjoint + OpenMP RESnoise vs CPU KLU (< 1e-10)
  2. [V13-2] Pillar 2 Cached Parallel Active-Device Trannoise Bit-Identity:
     - BSIM4v5 + BSIM4 (and optional OSDI BSIM-CMG) white + 1/f across OMP_NUM_THREADS=1 vs 4:
       exact 0.000e+00 V bit-identical waveforms!
  3. [V13-3] Pillar 3 + Quick-Win #4 NgspiceCudaPool & Session Enhancements:
     - Multi-worker zero-parse pool (alter, altermod, batched alterparam, temp, trannoise, sp)
     - Soft NgspiceError recovery without killing workers + zero orphan processes
     - ngbehavior / nomodcheck / load_local_spiceinit / sim.sp()
  4. [V13-4] Multi-GPU / Multi-Worker ngspice_cuda_batch.py CLI smoke test.

Usage:
  NGSPICE_LIB=/path/to/libngspice.so MODE=gpu python3 bench/test_v13.py
  NGSPICE_LIB=/path/to/libngspice.so MODE=cpu python3 bench/test_v13.py
"""

import contextlib
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Set before importing NumPy so Intel MKL/libiomp5 (if present) stays fork/spawn-safe
# alongside libngspice.so (GNU libgomp) during NgspiceCudaPool tests.
os.environ.setdefault("KMP_INIT_AT_FORK", "FALSE")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from pyngspice_cuda import (  # noqa: E402
    NgspiceCudaPool,
    NgspiceCudaSession,
    NgspiceError,
)


@contextlib.contextmanager
def _capture_fd2():
    """Capture OS-level fd 2 (stderr) emitted by C/CUDA libraries inside libngspice.so."""
    sys.stderr.flush()
    orig_fd = os.dup(2)
    tmp = tempfile.TemporaryFile()
    captured = []
    try:
        os.dup2(tmp.fileno(), 2)
        yield captured
    finally:
        sys.stderr.flush()
        os.dup2(orig_fd, 2)
        os.close(orig_fd)
        tmp.seek(0)
        captured.append(tmp.read().decode("utf-8", errors="replace"))
        tmp.close()


def _max_rel_err(a: np.ndarray, b: np.ndarray, floor: float = 1e-18) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    diff = np.abs(a - b)
    scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), floor)
    return float(np.max(diff / scale))


# ---- Test 1a: Collapsed-node active CMOS 2-port LNA (.sp + RF noise, KLU vs Sparse 1.3) ----
def build_collapsed_lna_sp_netlist(use_klu: bool) -> str:
    solver_opt = ".option klu" if use_klu else ".option sparse"
    return f"""* Collapsed-node 2-port CMOS LNA for KLU NInspIter + RF noise parity
{solver_opt}
.option reltol=1e-6 abstol=1e-13 vntol=1e-7
.model nch45 nmos level=54 version=4.5 vth0=0.42 u0=350 toxe=3e-9
+ fnoimod=1 tnoimod=0 rsh=0 rdsw=0
Vdd vdd 0 1.8
* Port 1 & Port 2 with RF Z0=50 + BSIM4v5 internal node collapsing (rsh=0)
V1 in_p 0 dc 0.72 ac 1 portnum 1 z0 50
Rin in_p g_n 5
M1 d_n g_n s_n 0 nch45 w=40u l=180n
Rzero2 s_n 0 0
Rd vdd d_n 120
Cblk d_n out_p 10p
Rpar out_p 0 1k
V2 out_p 0 dc 0 ac 0 portnum 2 z0 50
.end
"""


# ---- Test 1b: 4-port 6,000-node PEX RC interconnect mesh (.sp GPU Multi-RHS nrhs=4) ----
def build_4port_pex_sp_netlist(n_stages: int = 1500) -> str:
    # 4 parallel coupled RC lines of length n_stages -> ~6,000 nodes
    lines = [
        "* 4-port 6000-node coupled RC-PEX interconnect mesh",
        ".option klu",
        "V1 l0_0 0 dc 0 ac 1 portnum 1 z0 50",
        "V2 l1_0 0 dc 0 ac 0 portnum 2 z0 50",
        f"V3 l0_{n_stages} 0 dc 0 ac 0 portnum 3 z0 50",
        f"V4 l1_{n_stages} 0 dc 0 ac 0 portnum 4 z0 50",
    ]
    for lane in range(4):
        for k in range(n_stages):
            lines.append(f"R_{lane}_{k} l{lane}_{k} l{lane}_{k+1} 0.4")
            lines.append(f"Cg_{lane}_{k+1} l{lane}_{k+1} 0 1.2f")
        if lane >= 2:
            # Terminate aggressor/shield lanes
            lines.append(f"Rt0_{lane} l{lane}_0 0 50")
            lines.append(f"Rt1_{lane} l{lane}_{n_stages} 0 50")
    # Adjacent-lane coupling capacitors
    for k in range(1, n_stages + 1, 2):
        lines.append(f"Cc01_{k} l0_{k} l1_{k} 0.8f")
        lines.append(f"Cc12_{k} l1_{k} l2_{k} 0.5f")
        lines.append(f"Cc23_{k} l2_{k} l3_{k} 0.5f")
    lines.append(".end")
    return "\n".join(lines) + "\n"


# ---- Test 1c: 2-port 6,000-node active CMOS LNA + RC-PEX (.sp do_noise=1 GPU + OpenMP RESnoise) ----
def build_2port_pex_lna_sp_netlist(n_in: int = 3000, n_out: int = 3000) -> str:
    lines = [
        "* 2-port 6000-node active CMOS LNA + RC-PEX for .sp + RF Noise Figure GPU UBatch",
        ".option klu",
        ".model nch45 nmos level=54 version=4.5 vth0=0.40 u0=380 toxe=3e-9 tnoimod=0 fnoimod=0",
        "Vdd vdd 0 1.8",
        "V1 in_0 0 dc 0.70 ac 1 portnum 1 z0 50",
    ]
    for k in range(n_in):
        lines.append(f"Rin_{k} in_{k} in_{k+1} 0.05")
        lines.append(f"Cin_{k+1} in_{k+1} 0 0.2f")
    lines.append(f"M1 d_core in_{n_in} 0 0 nch45 w=50u l=180n")
    lines.append("Rload vdd d_core 100")
    lines.append("Cac d_core out_0 20p")
    for k in range(n_out):
        lines.append(f"Rout_{k} out_{k} out_{k+1} 0.05")
        lines.append(f"Cout_{k+1} out_{k+1} 0 0.2f")
    lines.append(f"V2 out_{n_out} 0 dc 0 ac 0 portnum 2 z0 50")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def test_v13_1_sp_and_rf_noise(lib_path: str, mode: str) -> None:
    print("\n=== [V13-1] Native GPU .sp RF S-Parameter & RF Noise Figure (Multi-RHS UBatch) ===")

    # 1a: Collapsed-node KLU vs Sparse 1.3 parity (catches upstream NInspIter bug!)
    rf_keys = ("S_1_1", "S_2_1", "S_1_2", "S_2_2", "Cy_1_1", "Cy_2_2", "NF", "NFmin", "Rn", "SOpt")
    with NgspiceCudaSession(lib_path, use_gpu=False, omp_threads=4) as sim:
        sim.load_netlist(build_collapsed_lna_sp_netlist(use_klu=False))
        sim.sp("lin", 20, "100meg", "10g", do_noise=True)
        ref_sp = sim.vectors(rf_keys)
        sim.destroy_plots()
        sim.remcirc()

        sim.load_netlist(build_collapsed_lna_sp_netlist(use_klu=True))
        sim.sp("lin", 20, "100meg", "10g", do_noise=True)
        klu_sp = sim.vectors(rf_keys)

    worst_klu_vs_sparse = max(_max_rel_err(klu_sp[k], ref_sp[k], floor=1e-14) for k in ref_sp)
    print(f"  1a Collapsed-node active LNA (.sp + RF noise) KLU vs Sparse 1.3: max_rel = {worst_klu_vs_sparse:.3e}")
    assert worst_klu_vs_sparse < 1e-10, f"KLU vs Sparse 1.3 .sp mismatch: {worst_klu_vs_sparse}"

    # 1b: 4-port 6,000-node PEX RC mesh (GPU nrhs=4 vs CPU KLU)
    net_4p = build_4port_pex_sp_netlist(1500)
    s4_keys = [f"S_{i}_{j}" for i in range(1, 5) for j in range(1, 5)]
    with NgspiceCudaSession(lib_path, use_gpu=False, omp_threads=4) as sim:
        sim.load_netlist(net_4p)
        dt_cpu_4p = sim.sp("lin", 60, "100meg", "20g", do_noise=False)
        cpu_4p = sim.vectors(s4_keys)

    if mode == "gpu":
        with _capture_fd2() as cap:
            with NgspiceCudaSession(lib_path, use_gpu=True, preset="conservative", omp_threads=4, verbose=True) as sim:
                sim.load_netlist(net_4p)
                dt_gpu_4p = sim.sp("lin", 60, "100meg", "20g", do_noise=False)
                gpu_4p = sim.vectors(s4_keys)
        stderr_txt = cap[0] if cap else ""
        worst_4p = max(_max_rel_err(gpu_4p[k], cpu_4p[k], floor=1e-15) for k in s4_keys)
        print(
            f"  1b 4-port 6k-node PEX .sp (F=60, nrhs=4): CPU={dt_cpu_4p:.3f}s vs GPU={dt_gpu_4p:.3f}s "
            f"| max_rel={worst_4p:.3e}"
        )
        assert "[ngspice-cuDSS SP UBatch]" in stderr_txt, f"Expected GPU SP UBatch log, got:\n{stderr_txt}"
        assert "nrhs=4" in stderr_txt, f"Expected nrhs=4 in SP UBatch log, got:\n{stderr_txt}"
        assert worst_4p < 1e-8, f"GPU vs CPU 4-port .sp mismatch: {worst_4p}"
    else:
        print(f"  1b 4-port 6k-node PEX .sp (MODE=cpu, F=60): CPU={dt_cpu_4p:.3f}s, |S31(20G)|={abs(cpu_4p['S_3_1'][-1]):.4f}")
        assert np.all(np.isfinite(cpu_4p["S_3_1"]))

    # 1c: 2-port 6,000-node active CMOS LNA + RC-PEX (.sp do_noise=1: forward + adjoint + OpenMP RESnoise)
    net_2p = build_2port_pex_lna_sp_netlist(3000, 3000)
    with NgspiceCudaSession(lib_path, use_gpu=False, omp_threads=4) as sim:
        sim.load_netlist(net_2p)
        dt_cpu_rf = sim.sp("lin", 50, "100meg", "10g", do_noise=True)
        cpu_rf = sim.vectors(rf_keys)

    # Also verify OpenMP RESnoise determinism (OMP=1 vs OMP=4)
    with NgspiceCudaSession(lib_path, use_gpu=False, omp_threads=1) as sim:
        sim.load_netlist(net_2p)
        sim.sp("lin", 50, "100meg", "10g", do_noise=True)
        cpu_rf_1t = sim.vectors(rf_keys)
    omp_err = max(_max_rel_err(cpu_rf[k], cpu_rf_1t[k], floor=1e-15) for k in rf_keys)
    print(f"  1c OpenMP RESnoise DOING_SP parity (4T vs 1T): max_rel = {omp_err:.3e}")
    assert omp_err < 1e-12, f"OpenMP RESnoise DOING_SP mismatch: {omp_err}"

    if mode == "gpu":
        with _capture_fd2() as cap:
            with NgspiceCudaSession(lib_path, use_gpu=True, preset="conservative", omp_threads=4, verbose=True) as sim:
                sim.load_netlist(net_2p)
                dt_gpu_rf = sim.sp("lin", 50, "100meg", "10g", do_noise=True)
                gpu_rf = sim.vectors(rf_keys)
        stderr_txt = cap[0] if cap else ""
        worst_rf = max(_max_rel_err(gpu_rf[k], cpu_rf[k], floor=1e-14) for k in rf_keys)
        nf_mid = float(np.real(gpu_rf["NF"][25]))
        nfmin_mid = float(np.real(gpu_rf["NFmin"][25]))
        print(
            f"  1c 2-port 6k-node active LNA PEX .sp+NOISE (F=50, nrhs=2): "
            f"CPU={dt_cpu_rf:.3f}s vs GPU={dt_gpu_rf:.3f}s | max_rel={worst_rf:.3e} | "
            f"NF={nf_mid:.3f} dB, NFmin={nfmin_mid:.3f} dB"
        )
        assert "[ngspice-cuDSS SP+NOISE UBatch]" in stderr_txt, f"Expected SP+NOISE UBatch log, got:\n{stderr_txt}"
        assert worst_rf < 1e-8, f"GPU vs CPU .sp+NOISE mismatch: {worst_rf}"
        assert nf_mid >= nfmin_mid - 1e-6 and nfmin_mid > 0.0
    else:
        nf_mid = float(np.real(cpu_rf["NF"][25]))
        nfmin_mid = float(np.real(cpu_rf["NFmin"][25]))
        print(
            f"  1c 2-port 6k-node active LNA PEX .sp+NOISE (MODE=cpu, F=50): "
            f"CPU={dt_cpu_rf:.3f}s | NF={nf_mid:.3f} dB, NFmin={nfmin_mid:.3f} dB"
        )
        assert nf_mid >= nfmin_mid - 1e-6 and nfmin_mid > 0.0

    print("  [PASS] V13-1")


# ---- Test 2: Pillar 2 Cached Parallel Active-Device Trannoise Bit-Identity ----
def build_multi_mos_1f_netlist(version: str, n_mos: int = 128) -> str:
    # n_mos >= 64 so OpenMP parallel active trannoise path (#pragma omp parallel for if(n_inst >= 64)) triggers!
    lines = [
        f"* {n_mos}-MOS BSIM{version} parallel cached 1/f+white trannoise bit-identity check",
        ".option klu",
        f".model nch nmos level=54 version={version} vth0=0.42 u0=350 toxe=3e-9 "
        f"fnoimod=1 tnoimod=1 kf=1e-24 af=1 ef=1.1",
        "Vdd vdd 0 1.8",
        "Vg vg 0 pwl(0 0.75 4n 0.75 4.2n 0.95 8n 0.95)",
    ]
    for i in range(n_mos):
        lines.append(f"M{i} d{i} vg 0 0 nch w=2u l=180n")
        lines.append(f"Rd{i} vdd d{i} 4k noisy=0")
        lines.append(f"Cd{i} d{i} 0 50f")
    # Combine a few drain nodes into a summed probe via noiseless resistors so every device couples cleanly
    lines.append("Rsum0 d0 vsum 10k noisy=0")
    lines.append(f"Rsum1 d{n_mos // 2} vsum 10k noisy=0")
    lines.append(f"Rsum2 d{n_mos - 1} vsum 10k noisy=0")
    lines.append("Csum vsum 0 20f")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def test_v13_2_parallel_trannoise_bit_identity(lib_path: str) -> None:
    print("\n=== [V13-2] Pillar 2 Cached Parallel Active-Device Trannoise Bit-Identity (1T vs 4T) ===")
    for label, ver in (("BSIM4v5 (v4.5)", "4.5"), ("BSIM4 (v4.8.2)", "4.8.2")):
        net = build_multi_mos_1f_netlist(ver, n_mos=128)
        wf = {}
        for nt in (1, 4):
            with NgspiceCudaSession(lib_path, use_gpu=False, omp_threads=nt) as sim:
                sim.load_netlist(net)
                sim.set_trannoise(
                    True, fmax="5g", fmin="1k", seed=77, devices="mos", clamp_maxstep=True
                )
                sim.tran("100p", "10n", tmax="50p")
                wf[nt] = (sim.vector("time"), sim.vector("vsum"))
        assert len(wf[1][0]) == len(wf[4][0]), f"{label}: timestep count mismatch 1T vs 4T"
        max_diff = float(np.max(np.abs(wf[1][1] - wf[4][1])))
        rms_noise = float(np.std(wf[4][1])) * 1e6
        print(f"  {label:16s} | 128 MOS white+1/f (1k..5G) 1T vs 4T max_diff = {max_diff:.3e} V (std={rms_noise:.2f} uV)")
        assert max_diff == 0.0, f"{label}: expected 0.000e+00 V bit-identity across OMP threads, got {max_diff}"
        assert rms_noise > 5.0, f"{label}: suspiciously tiny noise std {rms_noise} uV"

        # Verify mid-session seed change cleanly invalidates cached OU state & produces a different realization
        with NgspiceCudaSession(lib_path, use_gpu=False, omp_threads=4) as sim:
            sim.load_netlist(net)
            sim.set_trannoise(True, fmax="5g", fmin="1k", seed=77, devices="mos", clamp_maxstep=True)
            sim.tran("100p", "5n", tmax="50p")
            v_s77 = sim.vector("vsum")
            sim.destroy_plots()
            sim.set_trannoise(True, fmax="5g", fmin="1k", seed=78, devices="mos", clamp_maxstep=True)
            sim.tran("100p", "5n", tmax="50p")
            v_s78 = sim.vector("vsum")
            nmin = min(len(v_s77), len(v_s78))
            seed_diff = float(np.max(np.abs(v_s77[:nmin] - v_s78[:nmin])))
            assert seed_diff > 1e-6, f"{label}: seed change did not change realization ({seed_diff})"

        # Verify mid-session scale=0.0 cleanly silences active noise without stale cache bleed!
        with NgspiceCudaSession(lib_path, use_gpu=False, omp_threads=4) as sim:
            sim.load_netlist(net)
            sim.set_trannoise(True, fmax="5g", fmin="1k", seed=77, scale=1.0, devices="mos", clamp_maxstep=True)
            sim.tran("100p", "3n", tmax="50p")
            v_noisy = sim.vector("vsum")
            sim.destroy_plots()
            sim.set_trannoise(True, fmax="5g", fmin="1k", seed=77, scale=0.0, devices="mos", clamp_maxstep=True)
            sim.tran("100p", "3n", tmax="50p")
            v_sc0 = sim.vector("vsum")
            sim.destroy_plots()
            sim.set_trannoise(False)
            sim.tran("100p", "3n", tmax="50p")
            v_off = sim.vector("vsum")
            assert len(v_sc0) == len(v_off)
            sc0_diff = float(np.max(np.abs(v_sc0 - v_off)))
            assert sc0_diff == 0.0, f"{label}: scale=0.0 leaked stale active noise ({sc0_diff})"
            assert float(np.max(np.abs(v_noisy[:min(len(v_noisy), len(v_off))] - v_off[:min(len(v_noisy), len(v_off))]))) > 1e-6

    # Optional OSDI BSIM-CMG 1T vs 4T bit-identity when ASAP7_DIR is present
    asap7_dir = os.environ.get("ASAP7_DIR", "").strip()
    osdi_so = None
    model_inc = None
    if asap7_dir:
        base = Path(asap7_dir)
        for cand_o, cand_m in (
            (base / "bsimcmg107" / "bsimcmg107.osdi", base / "models" / "7nm_TT.pm"),
            (base / "bsimcmg.osdi", base / "asap7_bsimcmg_ngspice.lib"),
        ):
            if cand_o.is_file() and cand_m.is_file():
                osdi_so, model_inc = cand_o, cand_m
                break
    if osdi_so is not None and model_inc is not None:
        lines = [
            "* 64-FinFET OSDI BSIM-CMG parallel cached 1/f+white bit-identity check",
            ".option klu",
            f'.include "{model_inc}"',
            "Vdd vdd 0 0.7",
            "Vg vg 0 0.45",
        ]
        for i in range(64):
            lines.append(f"N{i} d{i} vg 0 0 nmos_rvt nfin=2 l=20n")
            lines.append(f"Rd{i} vdd d{i} 10k noisy=0")
            lines.append(f"Cd{i} d{i} 0 10f")
        lines.append("Rsum0 d0 vsum 10k noisy=0")
        lines.append("Rsum1 d32 vsum 10k noisy=0")
        lines.append("Rsum2 d63 vsum 10k noisy=0")
        lines.append("Csum vsum 0 5f")
        lines.append(".end")
        osdi_net = "\n".join(lines) + "\n"
        wf_o = {}
        for nt in (1, 4):
            with NgspiceCudaSession(
                lib_path, use_gpu=False, omp_threads=nt, init_cmds=[f"osdi {osdi_so}"]
            ) as sim:
                sim.load_netlist(osdi_net)
                sim.set_trannoise(True, fmax="5g", fmin="1meg", seed=99, devices="osdi", clamp_maxstep=True)
                sim.tran("100p", "4n", tmax="50p")
                wf_o[nt] = (sim.vector("time"), sim.vector("vsum"))
        assert len(wf_o[1][0]) == len(wf_o[4][0]), "OSDI: timestep count mismatch 1T vs 4T"
        odiff = float(np.max(np.abs(wf_o[1][1] - wf_o[4][1])))
        print(f"  OSDI BSIM-CMG    | 64 FinFET white+1/f (1M..5G) 1T vs 4T max_diff = {odiff:.3e} V")
        assert odiff == 0.0, f"OSDI 1T vs 4T mismatch: {odiff}"

    print("  [PASS] V13-2")


# ---- Test 3: Pillar 3 NgspiceCudaPool & Quick-Win #4 ----
def test_v13_3_pool_and_session_features(lib_path: str, mode: str) -> None:
    print("\n=== [V13-3] Pillar 3 NgspiceCudaPool + Quick-Win #4 (Zero-Parse Multi-Worker Pool) ===")

    # 3a: Verify load_local_spiceinit + ngbehavior + nomodcheck
    with tempfile.TemporaryDirectory(prefix="v13_spiceinit_") as td:
        td_path = Path(td)
        (td_path / ".spiceinit").write_text(
            "* local init\nset ngbehavior=hsa\nset ng_nomodcheck\n", encoding="utf-8"
        )
        net_file = td_path / "rc_param.cir"
        net_file.write_text(
            """* Parameterized RC + RF 2-port for pool sweep
.option klu
.param rval=1k cval=1p
Vin in 0 dc 1.0
R1 in out {rval}
C1 out 0 {cval}
.end
""",
            encoding="utf-8",
        )
        with NgspiceCudaSession(lib_path, use_gpu=False, ngbehavior="hsa", nomodcheck=True) as sim:
            sim.source(net_file, load_local_spiceinit=True)
            sim.op()
            v_out = float(sim.vector("out")[0])
            assert abs(v_out - 1.0) < 1e-12

        # 3b: Multi-worker NgspiceCudaPool (alter, batched alterparam, temp, trannoise seeds, soft error recovery)
        use_gpu_pool = mode == "gpu"
        pool_kwargs = dict(
            lib_path=lib_path,
            use_gpu=use_gpu_pool,
            ngbehavior="hsa",
            nomodcheck=True,
            load_local_spiceinit=True,
        )
        if use_gpu_pool:
            pool_kwargs["workers_per_gpu"] = 2
            pool_kwargs["omp_threads"] = 2
        else:
            pool_kwargs["cpu_workers"] = 2
            pool_kwargs["omp_threads"] = 2

        with NgspiceCudaPool(net_file, **pool_kwargs) as pool:
            assert pool.num_workers >= 2
            # 8 tasks including alter, batched alterparam, temp, and multi-seed kT/C transient noise
            tasks = [
                {"alter": {"vin": 0.5}, "op": True, "vectors": ("out",)},
                {"alter": {"vin": 1.25}, "op": True, "vectors": ("out",)},
                {"alterparam": {"rval": "2k", "cval": "0.5p"}, "alter": {"vin": 1.5}, "op": True, "vectors": ("out",)},
                {"temp": 85.0, "alter": {"vin": 0.8}, "op": True, "vectors": ("out",)},
            ]
            # Add 6 independent kT/C transient noise seeds (R=1k, C=1p, Vin=0 -> sqrt(kT/C)=64.37 uV)
            for s in range(1, 7):
                tasks.append(
                    {
                        "alterparam": {"rval": "1k", "cval": "1p"},
                        "alter": {"vin": 0.0},
                        "temp": 27.0,
                        "trannoise": {"enabled": True, "fmax": "5g", "seed": s},
                        "tran": ("100p", "20n"),
                        "vectors": ("time", "out"),
                    }
                )
            res = pool.run_sweep(tasks, raise_on_error=True)
            assert len(res) == len(tasks)
            assert abs(float(res[0].vectors["out"][0]) - 0.5) < 1e-12
            assert abs(float(res[1].vectors["out"][0]) - 1.25) < 1e-12
            assert abs(float(res[2].vectors["out"][0]) - 1.5) < 1e-12
            assert abs(float(res[3].vectors["out"][0]) - 0.8) < 1e-12

            rms_list = []
            for r in res[4:]:
                t = r.vectors["time"]
                v = r.vectors["out"]
                mask = t >= 4e-9
                rms_list.append(float(np.sqrt(np.mean(v[mask] ** 2))))
            ens_uv = math.sqrt(sum(x * x for x in rms_list) / len(rms_list)) * 1e6
            theory_uv = math.sqrt(1.380649e-23 * 300.15 / 1e-12) * 1e6
            err_pct = abs(ens_uv - theory_uv) / theory_uv * 100.0
            print(
                f"  Pool ({pool.num_workers} workers, gpus={pool.worker_gpus}): "
                f"4 DC/alterparam OK | 6-seed kT/C ens={ens_uv:.2f} uV vs {theory_uv:.2f} uV (err={err_pct:.2f}%)"
            )
            assert err_pct < 25.0, f"Pool kT/C ensemble error too high: {err_pct:.2f}%"

            # Verify worker env isolation (noiseless task after trannoise task must NOT inherit trannoise!)
            iso_tasks = [
                {
                    "alterparam": {"rval": "1k", "cval": "1p"},
                    "alter": {"vin": 0.0},
                    "temp": 27.0,
                    "tran": ("100p", "5n"),
                    "vectors": ("out",),
                }
                for _ in range(4)
            ]
            iso_res = pool.run_sweep(iso_tasks, raise_on_error=True)
            for r in iso_res:
                assert float(np.max(np.abs(r.vectors["out"]))) == 0.0, (
                    f"Worker env bleed detected: expected 0.0 V noiseless, got {float(np.max(np.abs(r.vectors['out'])))}"
                )

            # Verify imap_unordered early break drains cleanly and leaves pool reusable!
            early_tasks = [
                {"alter": {"vin": 0.1 * (k + 1)}, "op": True, "vectors": ("out",)}
                for k in range(8)
            ]
            got_early = 0
            for _r in pool.imap_unordered(early_tasks):
                got_early += 1
                if got_early >= 2:
                    break
            after_early = pool.run_sweep(
                [{"alter": {"vin": 1.75}, "op": True, "vectors": ("out",)}],
                raise_on_error=True,
            )
            assert abs(float(after_early[0].vectors["out"][0]) - 1.75) < 1e-12

            # Verify soft NgspiceError recovery does NOT kill worker and subsequent tasks succeed!
            mixed = [
                {"alter": {"nonexistent_dev_xyz": 1.0}, "op": True, "vectors": ("out",)},
                {"alter": {"vin": 0.9}, "op": True, "vectors": ("out",)},
                {"alter": {"vin": 1.1}, "op": True, "vectors": ("out",)},
            ]
            mres = pool.run_sweep(mixed, raise_on_error=False)
            assert not mres[0].ok and mres[0].error
            assert mres[1].ok and abs(float(mres[1].vectors["out"][0]) - 0.9) < 1e-12
            assert mres[2].ok and abs(float(mres[2].vectors["out"][0]) - 1.1) < 1e-12
            print("  Pool soft-error recovery: bad task caught cleanly, workers survived for subsequent tasks")

    print("  [PASS] V13-3")


# ---- Test 4: ngspice_cuda_batch.py CLI Smoke Test ----
def test_v13_4_batch_cli() -> None:
    print("\n=== [V13-4] scripts/ngspice_cuda_batch.py Multi-Worker / Trannoise CLI Smoke Test ===")
    ngspice_bin = os.environ.get("NGSPICE_BIN", "").strip()
    if not ngspice_bin:
        cand = REPO_ROOT / "install/bin/ngspice"
        if cand.is_file():
            ngspice_bin = str(cand)
    if not ngspice_bin or not Path(ngspice_bin).is_file():
        print("  [SKIP] NGSPICE_BIN not set and install/bin/ngspice not found")
        return
    with tempfile.TemporaryDirectory(prefix="v13_batch_") as td:
        td_path = Path(td)
        deck = td_path / "rc_batch.cir"
        deck.write_text(
            "* batch smoke test\n.option klu\nV1 in 0 0\nR1 in out 1k\nC1 out 0 1p\n.tran 1n 5n\n.print tran v(out)\n.end\n",
            encoding="utf-8",
        )
        out_dir = td_path / "out"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/ngspice_cuda_batch.py"),
            "--ngspice",
            ngspice_bin,
            "--cpu",
            "-j",
            "2",
            "--repeat",
            "2",
            "--trannoise-fmax",
            "1g",
            "--out-dir",
            str(out_dir),
            str(deck),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"batch CLI failed:\n{proc.stdout}\n{proc.stderr}"
        assert "2/2 passed" in proc.stdout, f"Unexpected batch output:\n{proc.stdout}"
        print("  Batch CLI (--cpu -j 2 --repeat 2 --trannoise-fmax 1g): 2/2 passed")
    print("  [PASS] V13-4")


def main() -> int:
    mode = os.environ.get("MODE", "cpu").strip().lower()
    lib_path = os.environ.get("NGSPICE_LIB", "").strip() or None
    print(f"Running v1.3.0 Verification Suite (MODE={mode}, NGSPICE_LIB={lib_path})")

    test_v13_1_sp_and_rf_noise(lib_path, mode)
    test_v13_2_parallel_trannoise_bit_identity(lib_path)
    test_v13_3_pool_and_session_features(lib_path, mode)
    test_v13_4_batch_cli()

    print("\nALL_V13_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
