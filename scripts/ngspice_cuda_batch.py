#!/usr/bin/env python3
"""
ngspice_cuda_batch.py — Run PVT corners / Monte-Carlo noise seeds across 1 or more GPUs.

Why multi-process across GPUs instead of lockstep GPU batching?
  In transient (.tran) SPICE, different PVT corners and noise realizations diverge in
  adaptive timesteps and Newton-Krylov refactor counts. Running independent ngspice-cuda
  workers across 1..G GPUs (with 1..4 workers per GPU) preserves 100% of per-corner
  adaptive timesteps, Chord-Newton, Woodbury, and Tier L2-K GMRES skips while achieving
  near-linear multi-GPU scaling and intra-GPU CPU/GPU overlap.

  Tip: For sweeping a single large PEX netlist across many temperatures/seeds with ZERO
  repeated netlist parsing, prefer `NgspiceCudaPool` in `pyngspice_cuda`.

Examples:
  # 4 corners on 1 GPU (backward-compatible default):
  python3 scripts/ngspice_cuda_batch.py --ngspice /path/to/ngspice --jobs 4 \\
      --preset moderate corner_tt.cir corner_ff.cir corner_ss.cir corner_sf.cir

  # 12-seed transient-noise Monte Carlo across 3 GPUs (GPUs 1, 2, 3, 2 workers/GPU):
  python3 scripts/ngspice_cuda_batch.py --ngspice /path/to/ngspice \\
      --gpus 1,2,3 --workers-per-gpu 2 --repeat 12 \\
      --trannoise-fmax 5g --trannoise-fmin 1meg dsm_pex.cir
"""

import argparse
import os
import queue
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple


def _parse_cvd_tokens(raw: str) -> List[str]:
    """Parse CUDA_VISIBLE_DEVICES matching libcudart semantics (stops at '-1')."""
    tokens: List[str] = []
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        if t == "-1":
            break
        tokens.append(t)
    return tokens


def detect_gpus(gpus_arg: str, cpu_mode: bool) -> List[str]:
    if cpu_mode:
        return []
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    parent_tokens: Optional[List[str]] = _parse_cvd_tokens(cvd) if cvd is not None else None

    if gpus_arg and gpus_arg.lower() != "auto":
        req = [tok.strip() for tok in gpus_arg.split(",") if tok.strip()]
        if parent_tokens is not None:
            if not parent_tokens:
                return []
            if all(tok in parent_tokens for tok in req):
                return req
            resolved: List[str] = []
            for tok in req:
                try:
                    idx = int(tok)
                except ValueError:
                    raise SystemExit(
                        f"ERROR: --gpus token {tok!r} is outside CUDA_VISIBLE_DEVICES={parent_tokens!r}"
                    )
                if idx < 0 or idx >= len(parent_tokens):
                    raise SystemExit(
                        f"ERROR: --gpus logical index {idx} out of range for CUDA_VISIBLE_DEVICES={parent_tokens!r}"
                    )
                resolved.append(parent_tokens[idx])
            return resolved
        return req

    if parent_tokens is not None:
        return list(parent_tokens)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="replace")
        found = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if found:
            return found
    except Exception:
        pass
    return []


def run_one(
    idx: int,
    netlist: Path,
    seed: Optional[int],
    slot_queue: "queue.Queue[Tuple[Optional[str], int]]",
    ngspice: str,
    preset: str,
    omp_threads: int,
    out_dir: Path,
    jit_cache: Path,
    extra_args: list,
    trannoise_fmax: str,
    trannoise_fmin: str,
    trannoise_devices: str,
) -> dict:
    gpu_tok, slot_id = slot_queue.get()
    try:
        suffix = f"_s{seed}" if seed is not None else ""
        job_dir = out_dir / f"job_{idx:03d}_{netlist.stem}{suffix}"
        job_dir.mkdir(parents=True, exist_ok=True)
        log_path = job_dir / "ngspice.log"

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(omp_threads)
        env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        env["OPENBLAS_NUM_THREADS"] = "1"
        if gpu_tok is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu_tok
            env["NGSPICE_CUDSS"] = "1"
            env["NGSPICE_CUDSS_DEVICE"] = "0"
        else:
            env["NGSPICE_CUDSS"] = "0"
        env["NGSPICE_CUDSS_PRESET"] = preset
        env["NGSPICE_CUDSS_JIT_CACHE"] = str(jit_cache)

        if trannoise_fmax or seed is not None:
            env["NGSPICE_CUDSS_TRANNOISE"] = "1"
            if trannoise_fmax:
                env["NGSPICE_CUDSS_TRANNOISE_FMAX"] = trannoise_fmax
            if trannoise_fmin:
                env["NGSPICE_CUDSS_TRANNOISE_FMIN"] = trannoise_fmin
            if trannoise_devices:
                env["NGSPICE_CUDSS_TRANNOISE_DEVICES"] = trannoise_devices
            if seed is not None:
                env["NGSPICE_CUDSS_TRANNOISE_SEED"] = str(seed)

        cmd = [ngspice, "-b", str(netlist.resolve())] + extra_args
        t0 = time.monotonic()
        with open(log_path, "w") as lf:
            proc = subprocess.run(cmd, cwd=str(job_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.monotonic() - t0
        return {
            "idx": idx,
            "netlist": str(netlist),
            "seed": seed,
            "gpu": gpu_tok if gpu_tok is not None else "cpu",
            "slot": slot_id,
            "rc": proc.returncode,
            "wall_s": dt,
            "log": str(log_path),
        }
    finally:
        slot_queue.put((gpu_tok, slot_id))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run multiple ngspice-cuda transient netlists concurrently across 1 or more GPUs."
    )
    ap.add_argument("netlists", nargs="+", help="SPICE netlist files (.cir / .sp)")
    ap.add_argument("--ngspice", default="ngspice", help="Path to ngspice-cuda binary")
    ap.add_argument("-j", "--jobs", type=int, default=4,
                    help="Total concurrent workers when --gpus/--workers-per-gpu are not set (default: 4)")
    ap.add_argument("--gpus", default="",
                    help="Comma-separated GPU IDs (e.g. '0,1,2,3' or '1,2') or 'auto' (default: single GPU)")
    ap.add_argument("--workers-per-gpu", type=int, default=0,
                    help="Concurrent workers per GPU (default: 1 when --gpus is set, else --jobs on 1 GPU)")
    ap.add_argument("--cpu", action="store_true",
                    help="Run all workers in CPU KLU mode (NGSPICE_CUDSS=0)")
    ap.add_argument("--omp-threads", type=int, default=0,
                    help="OMP_NUM_THREADS per worker (0 = auto floor(nproc / total_workers))")
    ap.add_argument("--preset", choices=["conservative", "moderate", "liberal"],
                    default="moderate", help="NGSPICE_CUDSS_PRESET (default: moderate)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="Repeat each netlist N times (increments trannoise seed when --trannoise* is set)")
    ap.add_argument("--trannoise", action="store_true",
                    help="Enable NGSPICE_CUDSS_TRANNOISE=1 (auto-fmax unless --trannoise-fmax is set)")
    ap.add_argument("--trannoise-fmax", default="",
                    help="Enable NGSPICE_CUDSS_TRANNOISE=1 with this fmax (e.g. '5g')")
    ap.add_argument("--trannoise-fmin", default="",
                    help="Optional 1/f flicker lower cutoff fmin (e.g. '1meg')")
    ap.add_argument("--trannoise-seed-base", type=int, default=1,
                    help="Starting RNG seed for transient noise runs (default: 1)")
    ap.add_argument("--trannoise-devices", default="",
                    help="Optional NGSPICE_CUDSS_TRANNOISE_DEVICES subset (all|res|mos|osdi)")
    ap.add_argument("--out-dir", default="batch_out",
                    help="Output directory for isolated per-job working dirs & logs")
    ap.add_argument("--jit-cache", default="",
                    help="Shared cuDSS JIT cache directory (default: <out-dir>/.cudss_jit)")
    ap.add_argument("--extra-args", default="",
                    help="Optional extra flags passed to ngspice (quoted string)")
    args = ap.parse_args()

    slot_queue: "queue.Queue[Tuple[Optional[str], int]]" = queue.Queue()
    if args.cpu:
        total_workers = max(1, args.jobs)
        for s in range(total_workers):
            slot_queue.put((None, s))
        gpu_desc = "cpu"
    elif args.gpus:
        gpu_list = detect_gpus(args.gpus, cpu_mode=False)
        if not gpu_list:
            print("ERROR: No GPUs detected for --gpus.", file=sys.stderr)
            return 2
        wpg = args.workers_per_gpu if args.workers_per_gpu > 0 else 1
        for gtok in gpu_list:
            for s in range(wpg):
                slot_queue.put((gtok, s))
        total_workers = len(gpu_list) * wpg
        gpu_desc = f"gpus={','.join(gpu_list)} ({wpg}/gpu)"
    else:
        gpu_list = detect_gpus("auto", cpu_mode=False)
        total_workers = max(1, args.workers_per_gpu if args.workers_per_gpu > 0 else args.jobs)
        if gpu_list:
            gtok = gpu_list[0]
            for s in range(total_workers):
                slot_queue.put((gtok, s))
            gpu_desc = f"gpu={gtok} ({total_workers}/gpu)"
        else:
            for s in range(total_workers):
                slot_queue.put((None, s))
            gpu_desc = f"cpu ({total_workers} workers; no visible GPU)"

    ncpu = os.cpu_count() or 4
    omp = args.omp_threads if args.omp_threads > 0 else max(1, ncpu // total_workers)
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

    repeat = max(1, int(args.repeat))
    enable_tn = bool(args.trannoise or args.trannoise_fmax or args.trannoise_fmin)
    work_items: List[Tuple[int, Path, Optional[int]]] = []
    idx = 0
    for nl in netlists:
        for r in range(repeat):
            seed = (args.trannoise_seed_base + idx) if enable_tn else None
            work_items.append((idx, nl, seed))
            idx += 1

    print(
        f"[ngspice-cuda batch] {len(work_items)} jobs | {gpu_desc} | concurrency={total_workers} | "
        f"OMP_NUM_THREADS={omp}/job | preset={args.preset} | out={out_dir}"
    )
    t_all0 = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=total_workers) as pool:
        futs = [
            pool.submit(
                run_one,
                i,
                nl,
                seed,
                slot_queue,
                args.ngspice,
                args.preset,
                omp,
                out_dir,
                jit_cache,
                extra,
                args.trannoise_fmax,
                args.trannoise_fmin,
                args.trannoise_devices,
            )
            for (i, nl, seed) in work_items
        ]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            status = "OK" if r["rc"] == 0 else f"FAIL(rc={r['rc']})"
            s_tag = f" seed={r['seed']}" if r["seed"] is not None else ""
            print(
                f"  [{r['idx']:03d}] {status:10s} gpu={r['gpu']:4s} {r['wall_s']:7.2f}s{s_tag}  "
                f"{r['netlist']}  (log: {r['log']})"
            )

    t_all = time.monotonic() - t_all0
    n_fail = sum(1 for r in results if r["rc"] != 0)
    print(
        f"[ngspice-cuda batch] Done: {len(results) - n_fail}/{len(results)} passed | "
        f"total_wall={t_all:.2f}s ({t_all / len(results):.2f} s/job, {len(results) / max(t_all, 1e-9):.2f} jobs/s)"
    )
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
