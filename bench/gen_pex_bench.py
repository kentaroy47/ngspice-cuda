#!/usr/bin/env python3
"""Generate self-contained, PDK-free CMOS + Post-Layout RC Parasitic Mesh SPICE decks
for reproducible benchmarking of ngspice-cuda (CPU KLU vs GPU cuDSS).

Presets illustrate the honest performance boundary of GPU sparse LU:
  - schematic (~1.2k eqs): Pre-layout CMOS chain (lumped C only). Stays on CPU KLU by
                           default (NGSPICE_CUDSS_MIN_N=5000); GPU adds overhead if forced.
  - medium    (~14k eqs) : Block-level R+C+CC PEX mesh (~40k R, ~40k C). Moderate GPU gain.
  - large     (~36k eqs) : Full-block ADC R+C+CC PEX scale (~110k R, ~110k C). Large GPU gain.
  - xlarge    (~60k eqs) : Large DSM / multi-block R+C+CC PEX scale (~180k R, ~180k C).
"""
import argparse
import random


PRESETS = {
    "schematic": dict(n_stages=64,  mesh_x=0,   mesh_y=0,  rails=0, tstop="6.0n", tstep="0.2n"),
    "medium":    dict(n_stages=16,  mesh_x=64,  mesh_y=54, rails=4, tstop="2.0n", tstep="0.1n"),
    "large":     dict(n_stages=16,  mesh_x=84,  mesh_y=70, rails=6, tstop="1.8n", tstep="0.1n"),
    "xlarge":    dict(n_stages=24,  mesh_x=108, mesh_y=92, rails=6, tstop="1.8n", tstep="0.1n"),
}


def generate_deck(n_stages, mesh_x, mesh_y, rails, tstop, tstep, seed=42):
    rng = random.Random(seed)
    lines = []
    mode_str = "Pre-Layout Schematic" if rails == 0 else f"Post-Layout RC-PEX ({mesh_x}x{mesh_y}x{rails} mesh)"
    lines.append(f"* Reproducible CMOS Benchmark - {mode_str} (stages={n_stages})")
    lines.append("* Self-contained built-in BSIM4 (level=54) models - zero external PDK required.")
    lines.append("")
    lines.append(".model nch_pex nmos level=54 version=4.8.2 vth0=0.42 toxe=3.2e-9 u0=0.045")
    lines.append("+ cgso=2.0e-10 cgdo=2.0e-10 rsh=2.0 rbodymod=1 rbpb=50 rbpd=50 rbps=50 rbdb=50 rbsb=50")
    lines.append(".model pch_pex pmos level=54 version=4.8.2 vth0=-0.44 toxe=3.2e-9 u0=0.015")
    lines.append("+ cgso=2.0e-10 cgdo=2.0e-10 rsh=3.0 rbodymod=1 rbpb=60 rbpd=60 rbps=60 rbdb=60 rbsb=60")
    lines.append("")
    lines.append("Vdd vdd_src 0 PWL(0 0 0.5n 1.8)")
    lines.append("Vss vss_src 0 DC 0")
    lines.append("Vclk clk_src 0 PULSE(0 1.8 0.8n 100p 100p 2.0n 5n)")
    lines.append("")

    r_idx = 0
    c_idx = 0

    # 1. Optional multi-layer Power/Ground + Interconnect RC+CC parasitic grid
    if rails > 0 and mesh_x > 0 and mesh_y > 0:
        for layer in range(rails):
            prefix = f"g{layer}"
            src_node = "vdd_src" if (layer % 2 == 0) else "vss_src"
            r_anchor = 0.05
            for y in range(mesh_y):
                for x in range(mesh_x):
                    u = f"{prefix}_{x}_{y}"
                    if (x == 0 or x == mesh_x - 1) and (y % 4 == 0):
                        lines.append(f"R{r_idx} {src_node} {u} {r_anchor:.4g}"); r_idx += 1
                    if x + 1 < mesh_x:
                        v = f"{prefix}_{x+1}_{y}"
                        lines.append(f"R{r_idx} {u} {v} {rng.uniform(0.2, 8.0):.4g}"); r_idx += 1
                    if y + 1 < mesh_y:
                        v = f"{prefix}_{x}_{y+1}"
                        lines.append(f"R{r_idx} {u} {v} {rng.uniform(0.5, 15.0):.4g}"); r_idx += 1
                    # Ground parasitic cap
                    lines.append(f"C{c_idx} {u} 0 {rng.uniform(0.5, 5.0):.4g}f"); c_idx += 1
                    # Inter-layer + diagonal lateral coupling caps (CC)
                    if layer + 1 < rails:
                        w = f"g{layer+1}_{x}_{y}"
                        lines.append(f"C{c_idx} {u} {w} {rng.uniform(0.3, 4.0):.4g}f"); c_idx += 1
                        if (x + 1 < mesh_x) and ((x + y) % 2 == 0):
                            wd = f"g{layer+1}_{x+1}_{y}"
                            lines.append(f"C{c_idx} {u} {wd} {rng.uniform(0.1, 1.5):.4g}f"); c_idx += 1

    # 2. Active CMOS switching stages (coupled into the RC mesh when rails > 0)
    m_idx = 0
    sig_nodes = []
    for s in range(n_stages):
        in_node = "clk_src" if s == 0 else sig_nodes[-1]
        prev = in_node
        if rails > 0:
            for seg in range(5):
                nxt = f"sig_{s}_t{seg}"
                lines.append(f"R{r_idx} {prev} {nxt} {rng.uniform(2.0, 45.0):.4g}"); r_idx += 1
                lines.append(f"C{c_idx} {nxt} 0 {rng.uniform(0.4, 3.5):.4g}f"); c_idx += 1
                if s > 0 and seg in (1, 3):
                    nb = f"sig_{s-1}_t{seg}"
                    lines.append(f"C{c_idx} {nxt} {nb} {rng.uniform(0.2, 2.5):.4g}f"); c_idx += 1
                gx = (s * 7 + seg * 3) % mesh_x
                gy = (s * 5 + seg * 2) % mesh_y
                lines.append(f"C{c_idx} {nxt} g0_{gx}_{gy} {rng.uniform(0.1, 1.0):.4g}f"); c_idx += 1
                prev = nxt
            vx = (s * 3) % mesh_x
            vy = (s * 2) % mesh_y
            vdd_tap = f"g0_{vx}_{vy}"
            vss_tap = f"g1_{vx}_{vy}"
        else:
            vdd_tap = "vdd_src"
            vss_tap = "vss_src"

        out_node = f"out_{s}"
        sig_nodes.append(out_node)
        w_n = rng.uniform(0.8, 4.0)
        w_p = w_n * 2.0
        for _ in range(2):
            lines.append(f"M{m_idx} {out_node} {prev} {vss_tap} {vss_tap} nch_pex W={w_n:.2f}u L=0.15u"); m_idx += 1
            lines.append(f"M{m_idx} {out_node} {prev} {vdd_tap} {vdd_tap} pch_pex W={w_p:.2f}u L=0.15u"); m_idx += 1
        lines.append(f"C{c_idx} {out_node} {vss_tap} {rng.uniform(2.0, 10.0):.4g}f"); c_idx += 1

    # Feedback coupling bus across mesh for PEX presets
    if rails > 0:
        for k in range(0, n_stages, 8):
            gx = (k * 5) % mesh_x
            gy = (k * 3) % mesh_y
            lines.append(f"C{c_idx} {sig_nodes[-1]} g{rails-1}_{gx}_{gy} 1.5f"); c_idx += 1

    lines.append("")
    lines.append(".option klu rshunt=1e12 reltol=1e-4 method=gear")
    lines.append(f".save v(clk_src) v(out_0) v(out_{n_stages//2}) v(out_{n_stages-1})")
    lines.append(".control")
    lines.append("set num_threads=8")
    lines.append(f"tran {tstep} {tstop}")
    lines.append(f"wrdata pex_bench_out.dat v(clk_src) v(out_0) v(out_{n_stages//2}) v(out_{n_stages-1})")
    lines.append("rusage all")
    lines.append("acct")
    lines.append("quit")
    lines.append(".endc")
    lines.append(".end")
    return "\n".join(lines) + "\n", dict(mos=m_idx, r=r_idx, c=c_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS.keys(), default="large")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = PRESETS[args.preset]
    text, stats = generate_deck(**cfg)
    with open(args.out, "w") as f:
        f.write(text)
    print(f"Generated {args.out} ({args.preset}): MOS={stats['mos']}, R={stats['r']}, C={stats['c']}")


if __name__ == "__main__":
    main()
