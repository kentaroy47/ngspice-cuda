#!/usr/bin/env python3
"""Compare two ngspice wrdata waveform files (CPU KLU vs GPU cuDSS) on a common time grid."""
import argparse
import sys
import numpy as np


def load_wrdata(path):
    raw = np.loadtxt(path)
    if raw.ndim == 1:
        raw = raw[None, :]
    ncols = raw.shape[1] // 2
    t = raw[:, 0]
    keep = np.r_[True, np.diff(t) > 0]
    t = t[keep]
    vals = [raw[keep, 2 * i + 1] for i in range(ncols)]
    return t, vals


def main():
    ap = argparse.ArgumentParser(description="Verify waveform agreement between CPU KLU and GPU cuDSS.")
    ap.add_argument("ref_dat", help="Reference wrdata file (CPU KLU)")
    ap.add_argument("gpu_dat", help="Target wrdata file (GPU cuDSS)")
    ap.add_argument("--names", nargs="*", default=None, help="Signal names")
    ap.add_argument("--dt", type=float, default=0.5e-9, help="Uniform comparison grid step [s]")
    ap.add_argument("--tol-rms", type=float, default=1e-3, help="Pass threshold for worst RMS error [V]")
    args = ap.parse_args()

    t1, v1 = load_wrdata(args.ref_dat)
    t2, v2 = load_wrdata(args.gpu_dat)
    n_sig = min(len(v1), len(v2))
    t_end = min(t1[-1], t2[-1])
    t_grid = np.arange(0.0, t_end, args.dt)

    names = args.names if args.names and len(args.names) >= n_sig else [f"sig{i}" for i in range(n_sig)]
    worst_max = 0.0
    worst_rms = 0.0
    print(f"Comparing {n_sig} waveforms over [0, {t_end*1e9:.2f} ns] ({len(t_grid)} grid pts):")
    for i in range(n_sig):
        y1 = np.interp(t_grid, t1, v1[i])
        y2 = np.interp(t_grid, t2, v2[i])
        diff = np.abs(y1 - y2)
        mx = float(np.max(diff))
        rms = float(np.sqrt(np.mean(diff ** 2)))
        worst_max = max(worst_max, mx)
        worst_rms = max(worst_rms, rms)
        print(f"  {names[i]:12s} | max|dV| = {mx:.3e} V | RMS = {rms:.3e} V | end: ref={y1[-1]:.6f} V, gpu={y2[-1]:.6f} V")

    print(f"SUMMARY: worst max|dV| = {worst_max:.3e} V, worst RMS = {worst_rms:.3e} V")
    if worst_rms > args.tol_rms:
        print(f"FAIL: worst RMS {worst_rms:.3e} V exceeds tolerance {args.tol_rms:.3e} V")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
