#!/usr/bin/env python3
"""Generate a synthetic PDK-free RC-PEX (G, C) MNA matrix binary (.gcbin)
for bench_cudss_noise_complex.cu (Phase 2 Complex Uniform-Batch .noise preview).
"""
import argparse
import random
import struct


def build_synthetic_gc(nx=80, ny=70, layers=6, seed=42):
    rng = random.Random(seed)
    n = nx * ny * layers
    rows = [dict() for _ in range(n)]

    def nid(l, x, y):
        return (l * ny + y) * nx + x

    def stamp(g_or_c, u, v, val):
        # 0 = G, 1 = C
        for a, b, sgn in ((u, u, 1.0), (v, v, 1.0), (u, v, -1.0), (v, u, -1.0)):
            if a < 0 or b < 0:
                continue
            cur = rows[a].get(b, [0.0, 0.0])
            cur[g_or_c] += sgn * val
            rows[a][b] = cur

    noise_p, noise_q, noise_st, noise_sf = [], [], [], []
    kB_T4 = 4.0 * 1.380649e-23 * 300.15

    for l in range(layers):
        for y in range(ny):
            for x in range(nx):
                u = nid(l, x, y)
                # Anchor rail nodes & ground capacitance
                g_gnd = 1e-6 if ((x == 0 or x == nx - 1) and (y % 4 == 0)) else 1e-12
                c_gnd = rng.uniform(0.5e-15, 5.0e-15)
                cur = rows[u].get(u, [0.0, 0.0])
                cur[0] += g_gnd
                cur[1] += c_gnd
                rows[u][u] = cur

                if x + 1 < nx:
                    v = nid(l, x + 1, y)
                    r = rng.uniform(0.5, 20.0)
                    g = 1.0 / r
                    stamp(0, u, v, g)
                    noise_p.append(u); noise_q.append(v)
                    noise_st.append(kB_T4 * g); noise_sf.append(0.0)
                if y + 1 < ny:
                    v = nid(l, x, y + 1)
                    r = rng.uniform(1.0, 30.0)
                    g = 1.0 / r
                    stamp(0, u, v, g)
                    noise_p.append(u); noise_q.append(v)
                    noise_st.append(kB_T4 * g); noise_sf.append(0.0)
                if l + 1 < layers:
                    w = nid(l + 1, x, y)
                    cc = rng.uniform(0.3e-15, 4.0e-15)
                    stamp(1, u, w, cc)

    # Add synthetic active MOSFET transconductance + flicker noise sources
    for k in range(0, n - 1, max(1, n // 2000)):
        u = k
        v = (k + nx + 1) % n
        gm = rng.uniform(1e-4, 2e-3)
        cur = rows[v].get(u, [0.0, 0.0])
        cur[0] += gm
        rows[v][u] = cur
        noise_p.append(v); noise_q.append(-1)
        noise_st.append(kB_T4 * 0.67 * gm)
        noise_sf.append(1e-22 * gm * gm)

    indptr = [0]
    indices, g_vals, c_vals = [], [], []
    for i in range(n):
        cols = sorted(rows[i].keys())
        for j in cols:
            g, c = rows[i][j]
            indices.append(j)
            g_vals.append(g)
            c_vals.append(c)
        indptr.append(len(indices))

    return dict(
        n=n, nnz=len(indices), n_noise=len(noise_p),
        in_node=0, out_p=n - 1, out_n=-1,
        indptr=indptr, indices=indices, g_vals=g_vals, c_vals=c_vals,
        noise_p=noise_p, noise_q=noise_q, noise_st=noise_st, noise_sf=noise_sf,
    )


def write_gcbin(path, m):
    with open(path, "wb") as f:
        f.write(struct.pack("6i", m["n"], m["nnz"], m["n_noise"], m["in_node"], m["out_p"], m["out_n"]))
        f.write(struct.pack(f"{len(m['indptr'])}i", *m["indptr"]))
        f.write(struct.pack(f"{m['nnz']}i", *m["indices"]))
        f.write(struct.pack(f"{m['nnz']}d", *m["g_vals"]))
        f.write(struct.pack(f"{m['nnz']}d", *m["c_vals"]))
        f.write(struct.pack(f"{m['n_noise']}i", *m["noise_p"]))
        f.write(struct.pack(f"{m['n_noise']}i", *m["noise_q"]))
        f.write(struct.pack(f"{m['n_noise']}d", *m["noise_st"]))
        f.write(struct.pack(f"{m['n_noise']}d", *m["noise_sf"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=80)
    ap.add_argument("--ny", type=int, default=70)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--out", default="synthetic_rc_pex.gcbin")
    args = ap.parse_args()
    m = build_synthetic_gc(args.nx, args.ny, args.layers)
    write_gcbin(args.out, m)
    print(f"Wrote {args.out}: N={m['n']:,}, nnz={m['nnz']:,}, noise_sources={m['n_noise']:,}")


if __name__ == "__main__":
    main()
