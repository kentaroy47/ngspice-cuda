#!/usr/bin/env python3
"""Generate open-source, reproducible ASAP7 7nm FinFET (BSIM-CMG 107 OSDI)
Mixed-Signal Post-Layout RC+CC PEX SPICE benchmarks for ngspice-cuda.

Architecture (100% open-source, zero proprietary PDK/IP):
  - Open ASAP7 r1p7 7nm FinFET models (nmos/pmos rvt, lvt, sram; Lg=20nm, VDD=0.70V)
    loaded dynamically via ngspice OSDI (bsimcmg107.osdi compiled by OpenVAF-Reloaded).
  - Multi-layer 7nm BEOL RC+CC parasitic power/ground & signal interconnect mesh
    with realistic 7nm Cu/Ru wire resistances (5-90 ohm/seg) and dense ground +
    lateral/inter-layer coupling capacitances (C_cc).
  - Embedded 7nm FinFET differential StrongARM dynamic comparators (nmos_lvt/pmos_lvt)
    resolving a +/-5 mV differential input around Vcm=0.40V, plus segmented FinFET
    switch/buffer chains (nmos_rvt/pmos_rvt + nmos_sram/pmos_sram) coupled into the mesh.

Presets (matching bench/gen_pex_bench.py):
  - schematic (~209 eqs) : Pre-layout 7nm FinFET comparators + buffers (zero RC mesh).
                           Demonstrates honest CPU KLU preference for small circuits.
  - small     (~6.6k eqs): Small-block 7nm RC+CC PEX mesh (~13k R, ~14k C+CC).
  - medium    (~14k eqs) : Block-level 7nm RC+CC PEX mesh (~27k R, ~30k C+CC).
  - large     (~36k eqs) : Full-block mixed-signal 7nm RC+CC PEX (~70k R, ~80k C+CC).
  - xlarge    (~60k eqs) : Multi-block 7nm FinFET RC+CC PEX (~118k R, ~134k C+CC).
"""
import argparse
import os
import random


PRESETS = {
    "schematic": dict(n_cmp=2,  n_stages=16, mesh_x=0,   mesh_y=0,  rails=0, tstop="1.5n", tstep="20p"),
    "small":     dict(n_cmp=4,  n_stages=16, mesh_x=44,  mesh_y=36, rails=4, tstop="1.5n", tstep="50p"),
    "medium":    dict(n_cmp=4,  n_stages=16, mesh_x=64,  mesh_y=54, rails=4, tstop="1.5n", tstep="50p"),
    "large":     dict(n_cmp=8,  n_stages=24, mesh_x=84,  mesh_y=70, rails=6, tstop="1.5n", tstep="50p"),
    "xlarge":    dict(n_cmp=12, n_stages=32, mesh_x=108, mesh_y=92, rails=6, tstop="1.5n", tstep="50p"),
}


def generate_deck(osdi_path, lib_path, corner, n_cmp, n_stages, mesh_x, mesh_y, rails, tstop, tstep, seed=42):
    rng = random.Random(seed)
    lines = []
    mode_str = "Pre-Layout Schematic" if rails == 0 else f"Post-Layout 7nm RC+CC PEX ({mesh_x}x{mesh_y}x{rails} mesh)"
    lines.append(f"* Open-Source ASAP7 7nm FinFET (BSIM-CMG 107 OSDI) Benchmark - {mode_str}")
    lines.append(f"* Comparators={n_cmp}, Buffer/Switch Stages={n_stages}, VDD=0.70V, Lg=20nm")
    lines.append(f'.lib "{lib_path}" {corner}')
    lines.append(".temp 27")
    lines.append("")

    # Reusable 7nm FinFET StrongARM dynamic comparator subcircuit (11 FinFETs, LVT)
    lines.extend([
        "* Differential 7nm FinFET StrongARM Dynamic Comparator (LVT, Lg=20nm)",
        ".subckt asap7_strongarm clk inp inn outp outn vdd vss",
        "Ntail  ntail clk  vss vss nmos_lvt l=20n nfin=8",
        "Nin_p  nfn   inp  ntail vss nmos_lvt l=20n nfin=6",
        "Nin_n  nfp   inn  ntail vss nmos_lvt l=20n nfin=6",
        "Nlat_n1 outn outp nfn vss nmos_lvt l=20n nfin=4",
        "Nlat_n2 outp outn nfp vss nmos_lvt l=20n nfin=4",
        "Nlat_p1 outn outp vdd vdd pmos_lvt l=20n nfin=4",
        "Nlat_p2 outp outn vdd vdd pmos_lvt l=20n nfin=4",
        "Nrst_1  nfn  clk  vdd vdd pmos_lvt l=20n nfin=3",
        "Nrst_2  nfp  clk  vdd vdd pmos_lvt l=20n nfin=3",
        "Nrst_3  outn clk  vdd vdd pmos_lvt l=20n nfin=3",
        "Nrst_4  outp clk  vdd vdd pmos_lvt l=20n nfin=3",
        "* Realistic 7nm local interconnect / junction capacitances on internal comparator nodes",
        "Cntail  ntail vss 0.5f",
        "Cnfn    nfn   vss 0.5f",
        "Cnfp    nfp   vss 0.5f",
        ".ends asap7_strongarm",
        "",
    ])

    # Clean DC supply + uic (precharges StrongARM cleanly with zero metastable ramp), 1-cycle clock, +/-5 mV diff input
    lines.extend([
        "Vdd  vdd_src 0 DC 0.70",
        "Vss  vss_src 0 DC 0.00",
        "Vclk clk_src 0 PULSE(0 0.70 0.30n 40p 40p 0.65n 2.0n)",
        "Vinp inp_src 0 DC 0.405",
        "Vinn inn_src 0 DC 0.395",
        "",
    ])

    r_idx = 0
    c_idx = 0
    n_idx = 0

    # 1. Multi-layer 7nm BEOL Power/Ground + Interconnect RC+CC parasitic grid
    if rails > 0 and mesh_x > 0 and mesh_y > 0:
        for layer in range(rails):
            prefix = f"g{layer}"
            src_node = "vdd_src" if (layer % 2 == 0) else "vss_src"
            # Perimeter power-ring anchors (avoids artificial hub fill-in) + realistic PDN mesh resistance
            r_anchor = 0.05
            for y in range(mesh_y):
                for x in range(mesh_x):
                    u = f"{prefix}_{x}_{y}"
                    if (x == 0 or x == mesh_x - 1) and (y % 4 == 0):
                        lines.append(f"R{r_idx} {src_node} {u} {r_anchor:.4g}"); r_idx += 1
                    if x + 1 < mesh_x:
                        v = f"{prefix}_{x+1}_{y}"
                        lines.append(f"R{r_idx} {u} {v} {rng.uniform(0.2, 6.0):.4g}"); r_idx += 1
                    if y + 1 < mesh_y:
                        v = f"{prefix}_{x}_{y+1}"
                        lines.append(f"R{r_idx} {u} {v} {rng.uniform(0.5, 10.0):.4g}"); r_idx += 1
                    # Ground capacitance (aF..fF scale for 7nm BEOL)
                    lines.append(f"C{c_idx} {u} 0 {rng.uniform(0.15, 1.50):.4g}f"); c_idx += 1
                    # Inter-layer + diagonal lateral coupling capacitance (CC)
                    if layer + 1 < rails:
                        w = f"g{layer+1}_{x}_{y}"
                        lines.append(f"C{c_idx} {u} {w} {rng.uniform(0.10, 1.20):.4g}f"); c_idx += 1
                        if (x + 1 < mesh_x) and ((x + y) % 2 == 0):
                            wd = f"g{layer+1}_{x+1}_{y}"
                            lines.append(f"C{c_idx} {u} {wd} {rng.uniform(0.05, 0.60):.4g}f"); c_idx += 1

    # 2. Embedded 7nm FinFET Differential StrongARM Comparators
    cmp_mos = 0
    for k in range(n_cmp):
        if rails > 0:
            vx = (k * 9 + 5) % mesh_x
            vy = (k * 7 + 4) % mesh_y
            vdd_tap = f"g0_{vx}_{vy}"
            vss_tap = f"g1_{vx}_{vy}"
            # Segmented RC clock feed into comparator
            cnode = f"cmp{k}_clk"
            lines.append(f"R{r_idx} clk_src {cnode} {rng.uniform(8.0, 35.0):.4g}"); r_idx += 1
            lines.append(f"C{c_idx} {cnode} {vss_tap} {rng.uniform(0.3, 1.2):.4g}f"); c_idx += 1
            # Local differential input RC + cross-coupling
            ip_loc = f"cmp{k}_ip"
            in_loc = f"cmp{k}_in"
            lines.append(f"R{r_idx} inp_src {ip_loc} {rng.uniform(10.0, 30.0):.4g}"); r_idx += 1
            lines.append(f"R{r_idx} inn_src {in_loc} {rng.uniform(10.0, 30.0):.4g}"); r_idx += 1
            lines.append(f"C{c_idx} {ip_loc} {in_loc} 0.4f"); c_idx += 1
        else:
            vdd_tap = "vdd_src"
            vss_tap = "vss_src"
            cnode = "clk_src"
            ip_loc = "inp_src"
            in_loc = "inn_src"

        op = f"cmp{k}_p"
        on = f"cmp{k}_n"
        # Alternate polarity on odd comparators to exercise both decision branches
        if k % 2 == 0:
            lines.append(f"Xcmp{k} {cnode} {ip_loc} {in_loc} {op} {on} {vdd_tap} {vss_tap} asap7_strongarm")
        else:
            lines.append(f"Xcmp{k} {cnode} {in_loc} {ip_loc} {op} {on} {vdd_tap} {vss_tap} asap7_strongarm")
        cmp_mos += 11
        lines.append(f"C{c_idx} {op} {vss_tap} 2.0f"); c_idx += 1
        lines.append(f"C{c_idx} {on} {vss_tap} 2.0f"); c_idx += 1

    # 3. Active 7nm FinFET Buffer/Switch Chain (RVT + SRAM high-Vt) coupled into RC+CC mesh
    sig_nodes = []
    for s in range(n_stages):
        in_node = "clk_src" if s == 0 else sig_nodes[-1]
        prev = in_node
        if rails > 0:
            for seg in range(5):
                nxt = f"sig_{s}_t{seg}"
                lines.append(f"R{r_idx} {prev} {nxt} {rng.uniform(10.0, 85.0):.4g}"); r_idx += 1
                lines.append(f"C{c_idx} {nxt} 0 {rng.uniform(0.15, 1.20):.4g}f"); c_idx += 1
                if s > 0 and seg in (1, 3):
                    nb = f"sig_{s-1}_t{seg}"
                    lines.append(f"C{c_idx} {nxt} {nb} {rng.uniform(0.10, 0.90):.4g}f"); c_idx += 1
                gx = (s * 7 + seg * 3) % mesh_x
                gy = (s * 5 + seg * 2) % mesh_y
                lines.append(f"C{c_idx} {nxt} g0_{gx}_{gy} {rng.uniform(0.05, 0.50):.4g}f"); c_idx += 1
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
        nfin_n = rng.randint(2, 6)
        nfin_p = max(2, int(round(nfin_n * 1.15)))
        # Mix RVT and SRAM (high-Vt) flavors to exercise multiple BSIM-CMG model cards
        flav = "rvt" if (s % 4 != 3) else "sram"
        for _ in range(2):
            lines.append(f"Nn{n_idx} {out_node} {prev} {vss_tap} {vss_tap} nmos_{flav} l=20n nfin={nfin_n}"); n_idx += 1
            lines.append(f"Np{n_idx} {out_node} {prev} {vdd_tap} {vdd_tap} pmos_{flav} l=20n nfin={nfin_p}"); n_idx += 1
        lines.append(f"C{c_idx} {out_node} {vss_tap} {rng.uniform(0.8, 3.0):.4g}f"); c_idx += 1

    # Feedback coupling bus across mesh for PEX presets
    if rails > 0:
        for k in range(0, n_stages, 8):
            gx = (k * 5) % mesh_x
            gy = (k * 3) % mesh_y
            lines.append(f"C{c_idx} {sig_nodes[-1]} g{rails-1}_{gx}_{gy} 0.6f"); c_idx += 1

    lines.extend([
        "",
        ".option klu rshunt=1e12 gmin=1e-12 reltol=1e-4 vntol=1e-6 abstol=1e-12 method=gear",
        f".save v(clk_src) v(cmp0_p) v(cmp0_n) v(out_0) v(out_{n_stages//2}) v(out_{n_stages-1})",
        ".control",
        f"pre_osdi {osdi_path}",
        "set num_threads=4",
        f"tran {tstep} {tstop} uic",
        f"wrdata asap7_pex_out.dat v(clk_src) v(cmp0_p) v(cmp0_n) v(out_0) v(out_{n_stages//2}) v(out_{n_stages-1})",
        "rusage all",
        "acct",
        "quit",
        ".endc",
        ".end",
    ])
    total_mos = cmp_mos + n_idx
    return "\n".join(lines) + "\n", dict(finfets=total_mos, comparators=n_cmp, r=r_idx, c=c_idx)


def main():
    ap = argparse.ArgumentParser(description="Generate ASAP7 7nm FinFET OSDI RC+CC PEX benchmark deck.")
    ap.add_argument("--preset", choices=PRESETS.keys(), default="large")
    ap.add_argument("--asap7-dir", required=True, help="Directory created by setup_asap7_osdi.sh")
    ap.add_argument("--corner", choices=["tt", "ff", "ss"], default="tt")
    ap.add_argument("--out", required=True, help="Output SPICE deck path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    asap7_dir = os.path.abspath(args.asap7_dir)
    osdi_path = os.path.join(asap7_dir, "bsimcmg107", "bsimcmg107.osdi")
    lib_path = os.path.join(asap7_dir, "models", "asap7_osdi.lib")
    if not os.path.isfile(osdi_path) or not os.path.isfile(lib_path):
        raise SystemExit(f"ERROR: ASAP7 OSDI files missing under {asap7_dir}. Run setup_asap7_osdi.sh first.")

    cfg = PRESETS[args.preset]
    text, stats = generate_deck(osdi_path=osdi_path, lib_path=lib_path, corner=args.corner, seed=args.seed, **cfg)
    with open(args.out, "w") as f:
        f.write(text)
    print(
        f"Generated {args.out} ({args.preset}, corner={args.corner}): "
        f"FinFETs={stats['finfets']} (StrongARM={stats['comparators']}), R={stats['r']}, C={stats['c']}"
    )


if __name__ == "__main__":
    main()
