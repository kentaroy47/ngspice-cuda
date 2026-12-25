#!/usr/bin/env python3
"""
ngspice_cuda_batch.py — Run multiple PVT corners / Monte Carlo seeds concurrently on 1 GPU.

Why multi-process on 1 GPU instead of lockstep GPU batching?
  In transient (.tran) SPICE, different PVT corners diverge in adaptive timesteps and
  Newton-Krylov refactor counts. Running B=2..4 independent ngspice-cuda workers on 1 GPU
  preserves 100% of per-corner adaptive timesteps, Chord-Newton, and Tier L2-K GMRES skips
  while overlapping CPU CKTload with GPU cuDSS kernels (up to 2.3x higher 1-GPU throughput
  on medium-fill ADC PEX circuits without requiring root or a custom IPC daemon).

Example:
  python3 scripts/ngspice_cuda_batch.py --ngspice /path/to/ngspice --jobs 4 \\
      --preset moderate corner_tt.cir corner_ff.cir corner_ss.cir corner_sf.cir
"""

import argparse
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def run_one(idx: int, netlist: Path, ngspice: str, preset: str, omp_threads: int,
            out_dir: Path, jit_cache: Path, extra_args: list) -> dict:
    job_dir = out_dir / f"job_{idx:03d}_{netlist.stem}"
    job_dir.mkdir(parents=True, exist_ok=True)
    log_path = job_dir / "ngspice.log"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["NGSPICE_CUDSS"] = "1"
    env["NGSPICE_CUDSS_PRESET"] = preset
    env["NGSPICE_CUDSS_JIT_CACHE"] = str(jit_cache)

    cmd = [ngspice, "-b", str(netlist.resolve())] + extra_args
    t0 = time.monotonic()
    with open(log_path, "w") as lf:
        proc = subprocess.run(cmd, cwd=str(job_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = time.monotonic() - t0
    return {
        "idx": idx,
        "netlist": str(netlist),
        "rc": proc.returncode,
        "wall_s": dt,
        "log": str(log_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run multiple ngspice-cuda transient netlists concurrently on 1 GPU."
    )
    ap.add_argument("netlists", nargs="+", help="SPICE netlist files (.cir / .sp)")
    ap.add_argument("--ngspice", default="ngspice", help="Path to ngspice-cuda binary")
    ap.add_argument("-j", "--jobs", type=int, default=4,
                    help="Concurrent workers on 1 GPU (recommended: 2-4, default: 4)")
    ap.add_argument("--omp-threads", type=int, default=0,
                    help="OMP_NUM_THREADS per worker (0 = auto floor(nproc / jobs))")
    ap.add_argument("--preset", choices=["conservative", "moderate", "liberal"],
                    default="moderate", help="NGSPICE_CUDSS_PRESET (default: moderate)")
    ap.add_argument("--out-dir", default="batch_out",
                    help="Output directory for isolated per-job working dirs & logs")
    ap.add_argument("--jit-cache", default="",
                    help="Shared cuDSS JIT cache directory (default: <out-dir>/.cudss_jit)")
    ap.add_argument("--extra-args", default="",
                    help="Optional extra flags passed to ngspice (quoted string)")
    args = ap.parse_args()

    jobs = max(1, args.jobs)
    ncpu = os.cpu_count() or 4
    omp = args.omp_threads if args.omp_threads > 0 else max(1, ncpu // jobs)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env_jit = os.environ.get("NGSPICE_CUDSS_JIT_CACHE", "").strip()
    if args.jit_cache:
        jit_cache = Path(args.jit_cache).resolve()
    elif env_jit:
        jit_cache = Path(env_jit).resolve()
    else:
        jit_cache = out_dir / ".cudss_jit"
    jit_cache.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(args.extra_args) if args.extra_args else []

    netlists = [Path(p) for p in args.netlists]
    for nl in netlists:
        if not nl.is_file():
            print(f"ERROR: netlist not found: {nl}", file=sys.stderr)
            return 2

    print(f"[ngspice-cuda batch] {len(netlists)} jobs | concurrency={jobs} | "
          f"OMP_NUM_THREADS={omp}/job | preset={args.preset} | out={out_dir}")
    t_all0 = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [
            pool.submit(run_one, i, nl, args.ngspice, args.preset, omp, out_dir, jit_cache, extra)
            for i, nl in enumerate(netlists)
        ]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            status = "OK" if r["rc"] == 0 else f"FAIL(rc={r['rc']})"
            print(f"  [{r['idx']:03d}] {status:10s} {r['wall_s']:7.2f}s  {r['netlist']}  (log: {r['log']})")

    t_all = time.monotonic() - t_all0
    n_fail = sum(1 for r in results if r["rc"] != 0)
    print(f"[ngspice-cuda batch] Done: {len(results) - n_fail}/{len(results)} passed | "
          f"total_wall={t_all:.2f}s ({t_all / len(results):.2f} s/job, {len(results) / max(t_all, 1e-9):.2f} jobs/s)")
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
