#!/usr/bin/env python3
"""Automated verification & in-process sweep test for pyngspice-cuda (libngspice.so).

Runs cleanly in both GPU mode (MODE=gpu, default) and non-CUDA CPU mode (MODE=cpu).
Verifies:
  1. In-memory netlist load (`load_netlist`), `.op`, zero-parse `alter` & multi-kwarg `altermod`
  2. Direct complex128 `.ac` & `.noise` readback + genuine GPU cuDSS vs CPU KLU parity
     (verifies GPU path actually executes on GPU and CPU path stays on CPU)
  3. Dynamic in-process preset switch (`conservative` -> `moderate`) WITHOUT netlist re-parse
     (and preserving `alter` state), plus `source()` on a path containing spaces
  4. In-process `Vdd` corner sweep via `alter` (zero re-parse) on RC-PEX transient
  5. Clean `remcirc()` -> reload lifecycle, silent-error detection, and sequential session reuse
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from pyngspice_cuda import NgspiceCudaSession, NgspiceError  # noqa: E402


@contextlib.contextmanager
def _capture_fd2() -> Iterator[List[str]]:
    """Capture OS-level fd 2 (stderr) written by C libraries like cudss_klu_hook.h."""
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
            try:
                os.fsync(2)
            except OSError:
                pass
            os.dup2(saved_fd, 2)
            os.close(saved_fd)
            tmp.seek(0)
            out.append(tmp.read().decode("utf-8", errors="replace"))


def main() -> None:
    mode = os.environ.get("MODE", "gpu").lower()
    use_gpu = mode == "gpu"
    lib_path = os.environ.get("NGSPICE_LIB")

    print(f"=== pyngspice-cuda Verification Suite (MODE={mode}) ===")
    with NgspiceCudaSession(
        lib_path=lib_path,
        preset="moderate",
        use_gpu=use_gpu,
        omp_threads=int(os.environ.get("OMP_NUM_THREADS", "4")),
        verbose=use_gpu,
    ) as sim:
        print(f"Loaded: {sim.lib_path}")

        # ------------------------------------------------------------------
        # 1. In-memory load_netlist + .op + alter + multi-kwarg altermod
        # ------------------------------------------------------------------
        sim.load_netlist(
            """
            * In-memory divider & resistor model alter/altermod test
            .model rmod r rsh=100 tc1=0.0
            Vdd vdd 0 1.8
            R1 vdd out 1k
            R2 out 0 rmod l=10u w=1u
            .option klu
            .end
            """
        )
        sim.op()
        v0 = float(sim.vector("v(out)")[0])
        assert abs(v0 - 0.9) < 1e-12, f"Expected 0.9 V, got {v0}"

        # Sweep R1 in-memory (zero re-parse!)
        for r1_val in (500.0, 2000.0, 9000.0):
            sim.alter("r1", r1_val)
            sim.op()
            v_got = float(sim.vector("v(out)")[0])
            v_exp = 1.8 * 1000.0 / (r1_val + 1000.0)
            assert abs(v_got - v_exp) < 1e-12, f"R1={r1_val}: got {v_got}, exp {v_exp}"

        # Multi-kwarg altermod: both rsh AND tc1 must take effect at temp=77C (+50C)
        sim.alter("r1", 1000.0)
        sim.altermod("rmod", rsh=200.0, tc1=0.01)
        sim.set_temp(77.0)  # dT = 50 C -> R2 = 200 * 10 * (1 + 0.01 * 50) = 3000 Ohm
        sim.op()
        v_mod = float(sim.vector("v(out)")[0])
        v_mod_exp = 1.8 * 3000.0 / (1000.0 + 3000.0)
        assert abs(v_mod - v_mod_exp) < 1e-10, f"Multi-kwarg altermod failed: got {v_mod}, exp {v_mod_exp}"

        # Verify silent error detection on invalid device name
        try:
            sim.alter("no_such_dev", 123.0)
            raise AssertionError("Expected NgspiceError for nonexistent device")
        except NgspiceError:
            pass

        print("  [PASS] 1/5 In-memory load_netlist + .op + zero-parse alter & multi-kwarg altermod")
        sim.remcirc()
        sim.destroy_plots()

        # ------------------------------------------------------------------
        # 2. Complex128 .ac & .noise readback + genuine GPU vs CPU parity
        # ------------------------------------------------------------------
        ac_lines = [
            "* Complex AC & Noise readback test",
            "Vin in 0 dc 0 ac 1",
            "Vam in in_c 0",
        ]
        for i in range(150):
            src = "in_c" if i == 0 else f"n{i - 1}"
            ac_lines.append(f"R{i} {src} n{i} 50")
            ac_lines.append(f"C{i} n{i} 0 10f")
        ac_lines.extend(["Rload n149 0 10k", ".option klu", ".end"])

        sim.set_env("NGSPICE_CUDSS_MIN_N", "50")
        sim.set_gpu(False)
        sim.load_netlist(ac_lines)
        seq_cpu = sim.log_seq
        with _capture_fd2() as err_cpu:
            sim.ac("dec", 10, "1k", "1g")
            f_cpu = sim.vector("frequency")
            ac_cpu = sim.vector("v(n149)")
            assert np.iscomplexobj(ac_cpu) and len(ac_cpu) == len(f_cpu) and len(ac_cpu) > 40
            sim.noise("v(n149)", "Vin", "dec", 10, "1k", "1g")
            nz_cpu = sim.vector("onoise_spectrum", plot=sim.latest_noise_spectrum_plot())
        assert len(nz_cpu) == len(f_cpu)
        cpu_logs = "\n".join(sim.logs_since(seq_cpu)) + "\n" + "".join(err_cpu)
        assert "[ngspice-cuDSS" not in cpu_logs, f"CPU run unexpectedly invoked cuDSS:\n{cpu_logs}"

        if use_gpu:
            # Flip GPU ON in-process WITHOUT re-parsing the netlist! (conservative = exact lossless UBatch)
            sim.set_preset("conservative")
            sim.set_gpu(True)
            seq_gpu = sim.log_seq
            with _capture_fd2() as err_gpu:
                sim.ac("dec", 10, "1k", "1g")
                ac_gpu = sim.vector("v(n149)")
                sim.noise("v(n149)", "Vin", "dec", 10, "1k", "1g")
                nz_gpu = sim.vector("onoise_spectrum", plot=sim.latest_noise_spectrum_plot())
            sim.set_preset("moderate")
            gpu_logs = "\n".join(sim.logs_since(seq_gpu)) + "\n" + "".join(err_gpu)
            # Verify GPU cuDSS actually executed (not silently fallen back to CPU KLU)
            assert "[ngspice-cuDSS AC UBatch]" in gpu_logs and "[ngspice-cuDSS NOISE UBatch]" in gpu_logs, (
                f"GPU AC/Noise run did not log cuDSS UBatch activation!\nLogs:\n{gpu_logs[-800:]}"
            )
            rel_ac = float(np.max(np.abs(ac_cpu - ac_gpu) / np.maximum(np.abs(ac_cpu), 1e-30)))
            rel_nz = float(np.max(np.abs(nz_cpu - nz_gpu) / np.maximum(np.abs(nz_cpu), 1e-30)))
            assert rel_ac < 1e-8 and rel_nz < 1e-8, f"AC/NZ diff: {rel_ac}, {rel_nz}"
            print(f"  [PASS] 2/5 Genuine GPU cuDSS vs CPU KLU .ac & .noise (ac={rel_ac:.2e}, nz={rel_nz:.2e})")
        else:
            print(f"  [PASS] 2/5 Direct complex128 .ac & .noise readback ({len(ac_cpu)} pts, CPU KLU)")

        sim.remcirc()
        sim.destroy_plots()
        sim.set_env("NGSPICE_CUDSS_MIN_N", None)

        # ------------------------------------------------------------------
        # 3. Dynamic in-process preset switch + RC-PEX transient sweep
        #    (also tests source() on a path containing spaces!)
        # ------------------------------------------------------------------
        preset_name = "medium" if use_gpu else "schematic"
        with tempfile.TemporaryDirectory(prefix="pyngspice test ") as tmpd:
            deck = Path(tmpd) / f"pex {preset_name}.cir"
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "bench/gen_pex_bench.py"), "--preset", preset_name, "--out", str(deck)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            raw_lines = deck.read_text().splitlines()
            clean_lines = []
            in_ctrl = False
            out_last_node = "out_0"
            for ln in raw_lines:
                lo = ln.strip().lower()
                if lo.startswith(".control"):
                    in_ctrl = True
                    continue
                if lo.startswith(".endc"):
                    in_ctrl = False
                    continue
                if not in_ctrl:
                    if lo.startswith(".save"):
                        m = re.findall(r"v\((out_\d+)\)", ln, re.I)
                        if m:
                            out_last_node = m[-1]
                    clean_lines.append(ln)
            clean_deck = Path(tmpd) / f"pex {preset_name} py.cir"
            clean_deck.write_text("\n".join(clean_lines) + "\n")

            if use_gpu:
                sim.set_gpu(True)
                sim.set_preset("conservative")
                t_src = sim.source(clean_deck)
                seq_cons = sim.log_seq
                with _capture_fd2() as err_cons:
                    t_cons = sim.tran("20p", "1.8n", tmax="20p")
                cons_logs = "\n".join(sim.logs_since(seq_cons)) + "\n" + "".join(err_cons)
                assert "preset=conservative" in cons_logs, f"Expected preset=conservative in logs:\n{cons_logs[-800:]}"
                t_c = sim.vector("time")
                v_c = sim.vector(f"v({out_last_node})")

                # Switch preset in-process from conservative -> moderate with ZERO re-parse!
                sim.set_preset("moderate")
                seq_mod = sim.log_seq
                with _capture_fd2() as err_mod:
                    t_mod1 = sim.tran("20p", "1.8n", tmax="20p")
                mod_logs = "\n".join(sim.logs_since(seq_mod)) + "\n" + "".join(err_mod)
                assert "preset=moderate" in mod_logs, f"Expected preset=moderate in logs:\n{mod_logs[-800:]}"
                t_m1 = sim.vector("time")
                v_m1 = sim.vector(f"v({out_last_node})")

                tg = np.linspace(0.0, 1.8e-9, 1000)
                rms_cm = float(np.sqrt(np.mean((np.interp(tg, t_c, v_c) - np.interp(tg, t_m1, v_m1)) ** 2)) * 1e3)
                assert rms_cm < 10.0, f"conservative vs moderate RMS too large: {rms_cm:.3f} mV"
                print(
                    f"  [PASS] 3/5 Dynamic zero-parse preset switch (source={t_src:.2f}s, "
                    f"cons={t_cons:.2f}s -> mod={t_mod1:.2f}s, RMS={rms_cm:.3f} mV)"
                )

                # 4. In-process Vdd PWL corner sweep via alter (ZERO re-parse!)
                sim.destroy_plots()
                vdd_results = []
                for vdd in (1.62, 1.80, 1.98):
                    sim.alter("vdd", pwl=f"[ 0 0 0.5n {vdd:.3f} ]")
                    dt_sw = sim.tran("20p", "1.8n", tmax="20p")
                    v_vec = sim.vector(f"v({out_last_node})")
                    vdd_results.append((vdd, dt_sw, float(np.max(v_vec)), float(v_vec[-1])))
                    sim.destroy_plots()
                assert vdd_results[0][2] < vdd_results[1][2] < vdd_results[2][2], f"Unexpected peaks: {vdd_results}"
                print(
                    "  [PASS] 4/5 In-process Vdd corner sweep (zero re-parse): "
                    + ", ".join(f"Vdd={v:.2f}V->{dt:.2f}s(peak={pk:.3f}V)" for v, dt, pk, _ in vdd_results)
                )
            else:
                sim.set_gpu(False)
                t_src = sim.source(clean_deck)
                t_tr1 = sim.tran("20p", "1.8n", tmax="20p")
                v1_pk = float(np.max(sim.vector(f"v({out_last_node})")))
                sim.alter("vdd", pwl="[ 0 0 0.5n 1.500 ]")
                t_tr2 = sim.tran("20p", "1.8n", tmax="20p")
                v2_pk = float(np.max(sim.vector(f"v({out_last_node})")))
                assert v2_pk < v1_pk - 0.15, f"Expected Vdd drop: {v1_pk} vs {v2_pk}"
                print(
                    f"  [PASS] 3-4/5 In-process schematic tran + alter sweep (CPU KLU: "
                    f"src={t_src:.2f}s, tr1={t_tr1:.2f}s pk={v1_pk:.3f}V -> tr2={t_tr2:.2f}s pk={v2_pk:.3f}V)"
                )

    # ------------------------------------------------------------------
    # 5. Sequential session re-entry in the same process (single ngSpice_Init)
    # ------------------------------------------------------------------
    with NgspiceCudaSession(lib_path=lib_path, use_gpu=use_gpu, verbose=False) as sim2:
        sim2.load_netlist(
            """
            * Reload & sequential session lifecycle check
            V1 in 0 dc 1.2
            R1 in out 2k
            R2 out 0 4k
            .option klu
            .end
            """
        )
        sim2.op()
        v_rel = float(sim2.vector("v(out)")[0])
        assert abs(v_rel - 0.8) < 1e-12
        print(f"  [PASS] 5/5 Sequential session re-entry & remcirc lifecycle clean (v_out={v_rel:.4f} V)")

    print(f"=== ALL pyngspice-cuda TESTS PASSED (MODE={mode}) ===")


if __name__ == "__main__":
    main()
