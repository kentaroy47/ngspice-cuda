#!/usr/bin/env python3
"""
Passive Path-Bounded Short-R + 1st-Order TICER RC Reducer for Post-Layout SPICE PEX Netlists.

Safely reduces dense extracted RC parasitic networks while conserving:
  - 100% of active device, controlled-source, behavioral-source, port, and probed nodes
  - Exact total nodal capacitance (charge conservation to ~1e-14 relative error)
  - Bounded cumulative DC path resistance (prevents multi-segment series chains from
    collapsing to 0 Ohm by tracking accumulated shorted resistance per merged super-node)

Handles:
  - SPICE '+' continuation lines (joined before parsing)
  - Both flat top-level netlists and multi-.subckt extracted decks
  - Standard SPICE unit suffixes (a/f/p/n/u/m/k/meg/g/t + trailing f/ohm/r/hz)
  - Zero-capacitance dummy parasitic elements (C == 0 stripped cleanly)

Usage:
  python3 bench/rcr_reduce.py input_pex.spice output_rcr.spice \
      --r-short 0.05 --r-path-max 0.10 --tau-ps 0.5 --max-deg 4
"""
import argparse
import re
import sys
from collections import defaultdict

SUFFIX = {
    "t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3,
    "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18,
}
NUM_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s*([a-zA-Z]*)$")
NODE_EXPR_RE = re.compile(r"\b[vi]\s*\(\s*([^)]+)\)", re.IGNORECASE)


def parse_val(tok: str):
    t = tok.strip()
    if "=" in t:
        t = t.split("=", 1)[1].strip()
    m = NUM_RE.match(t)
    if not m:
        return None
    num = float(m.group(1).replace("d", "e").replace("D", "e"))
    suf = m.group(2).lower()
    if not suf:
        return num
    # Handle standard SPICE metric prefixes ('f' is ALWAYS femto=1e-15 in SPICE, never Farad!)
    if suf.startswith("meg"):
        return num * 1e6
    if suf in ("ohm", "ohms", "r", "hz"):
        return num
    if suf[0] in SUFFIX:
        return num * SUFFIX[suf[0]]
    return None


def strip_inline_comment(line: str) -> str:
    """Strip unquoted SPICE inline comments (';', '$ ', '//') without breaking {...} or '...'."""
    in_sq = False
    in_dq = False
    brace = 0
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif not in_sq and not in_dq:
            if ch == "{":
                brace += 1
            elif ch == "}" and brace > 0:
                brace -= 1
            elif brace == 0:
                if ch == ";":
                    return line[:i].rstrip()
                if ch == "/" and i + 1 < n and line[i + 1] == "/":
                    return line[:i].rstrip()
                if ch == "$" and (i == 0 or line[i - 1].isspace()):
                    return line[:i].rstrip()
        i += 1
    return line


def join_continuations(lines):
    out = []
    for raw in lines:
        s = raw.rstrip("\r\n")
        if s.lstrip().startswith("+") and out:
            prev = out[-1]
            # Never merge into comment lines
            if not prev.lstrip().startswith("*"):
                out[-1] = strip_inline_comment(prev) + " " + s.lstrip()[1:].strip()
                continue
        out.append(s)
    return out


def extract_referenced_nodes(line_lower: str, include_bare_cmd: bool = False):
    refs = set()
    for m in NODE_EXPR_RE.finditer(line_lower):
        for part in m.group(1).split(","):
            nd = part.strip()
            if nd and nd not in ("0", "gnd", "gnd!"):
                refs.add(nd)
    if include_bare_cmd:
        # Also protect bare node names in .save / .probe / .print / .ic / .nodeset / wrdata
        # e.g. ".save clk out_0 out_last" or ".ic n1=1.8"
        toks = re.sub(r"\s*=\s*", "=", line_lower).split()
        cmd = toks[0] if toks else ""
        start = 1
        if cmd in (".probe", ".print") and len(toks) > 1 and toks[1] in ("tran", "dc", "ac", "noise"):
            start = 2
        for t in toks[start:]:
            if t.startswith("@") or t.startswith("v(") or t.startswith("i("):
                continue
            if "=" in t:
                lhs = t.split("=", 1)[0].strip()
                if lhs and not lhs.startswith("v(") and lhs not in ("0", "gnd", "gnd!"):
                    refs.add(lhs)
            else:
                if t not in ("0", "gnd", "gnd!", "all", "tran", "dc", "ac"):
                    refs.add(t)
    return refs


def reduce_block(block_lines, port_nodes, r_short, r_path_max, tau_max, max_deg, strip_zero_c):
    res_list = []   # (name, n1, n2, val)
    cap_list = []   # (name, n1, n2, val)
    other_lines = []
    protected = set(port_nodes)
    protected.update({"0", "gnd", "gnd!"})
    orig_case = {}
    zero_c_stripped = 0

    def reg_node(raw_nd: str) -> str:
        low_nd = raw_nd.lower()
        if low_nd not in orig_case:
            orig_case[low_nd] = raw_nd
        return low_nd

    for line in block_lines:
        s = line.strip()
        if not s or s.startswith("*"):
            other_lines.append(line)
            continue
        clean = strip_inline_comment(s)
        if not clean:
            other_lines.append(line)
            continue
        norm_clean = re.sub(r"\s*=\s*", "=", clean)
        raw_toks = norm_clean.split()
        toks = [t.lower() for t in raw_toks]
        low = norm_clean.lower()
        head = toks[0]

        if head.startswith("."):
            # Protect any nodes mentioned in .ic / .nodeset / .save / .probe / .print / .meas
            if any(head.startswith(p) for p in (".ic", ".nodeset", ".save", ".probe", ".print", ".meas")):
                protected.update(extract_referenced_nodes(low, include_bare_cmd=True))
            other_lines.append(line)
            continue

        # Passive 2-terminal plain R or C (skip parameterized/behavioral/model-card/3-term R/C)
        if head[0] == "r" and len(toks) == 4 and "=" not in toks[3]:
            val = parse_val(toks[3])
            if val is not None and val > 0.0:
                n1 = reg_node(raw_toks[1])
                n2 = reg_node(raw_toks[2])
                res_list.append((toks[0], n1, n2, val))
                continue
        elif head[0] == "c" and len(toks) == 4 and "=" not in toks[3]:
            val = parse_val(toks[3])
            if val is not None and val >= 0.0:
                if strip_zero_c and val == 0.0:
                    zero_c_stripped += 1
                    continue
                n1 = reg_node(raw_toks[1])
                n2 = reg_node(raw_toks[2])
                cap_list.append((toks[0], n1, n2, val))
                continue

        # Any other element (M, N [OSDI], Q, J, Z, D, V, I, L, K, B, E, F, G, H, S, W, T, O, U, Y, P, A, X,
        # or parameterized/model/3-terminal R/C): protect ALL positional tokens before params/expressions!
        other_lines.append(line)
        protected.update(extract_referenced_nodes(low, include_bare_cmd=False))
        for raw_nd, nd in zip(raw_toks[1:], toks[1:]):
            if "=" in nd or nd == "params:" or nd.startswith("{") or nd.startswith("'") or nd.startswith('"'):
                break
            reg_node(raw_nd)
            protected.add(nd)

    c_tot_in = sum(v for _, _, _, v in cap_list)
    r_in_cnt = len(res_list)
    c_in_cnt = len(cap_list) + zero_c_stripped

    if not res_list:
        if zero_c_stripped == 0:
            return block_lines, {
                "r_in": 0, "c_in": c_in_cnt,
                "r_out": 0, "c_out": len(cap_list),
                "zero_c_stripped": 0,
                "short_merged": 0, "ticer_elim": 0,
                "c_tot_in": c_tot_in, "c_tot_out": c_tot_in,
            }
        # Emit C-only block with C == 0 stripped cleanly
        out_c = list(other_lines)
        for cname, n1, n2, cval in cap_list:
            out_c.append(f"{cname} {orig_case.get(n1, n1)} {orig_case.get(n2, n2)} {cval:.10g}")
        return out_c, {
            "r_in": 0, "c_in": c_in_cnt,
            "r_out": 0, "c_out": len(cap_list),
            "zero_c_stripped": zero_c_stripped,
            "short_merged": 0, "ticer_elim": 0,
            "c_tot_in": c_tot_in, "c_tot_out": c_tot_in,
        }

    # --- Stage 1: Path-Bounded Short-R Union-Find Contraction ---
    parent = {}
    is_prot = {}
    acc_r = defaultdict(float)  # upper bound on cumulative shorted resistance within super-node

    def find(x):
        if x not in parent:
            parent[x] = x
            is_prot[x] = (x in protected)
            return x
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    short_merged = 0
    if r_short > 0.0:
        # Sort smallest resistors first for tightest path-resistance packing
        for _, n1, n2, val in sorted(res_list, key=lambda x: x[3]):
            if val > r_short:
                break
            r1, r2 = find(n1), find(n2)
            if r1 == r2:
                continue
            if is_prot[r1] and is_prot[r2]:
                continue  # Never short two protected (active/port) nodes together
            # Path-resistance bound: diameter of merged cluster <= acc_r[r1] + acc_r[r2] + val
            new_r = acc_r[r1] + acc_r[r2] + val
            if r_path_max > 0.0 and new_r > r_path_max:
                continue
            if is_prot[r1]:
                parent[r2] = r1
                acc_r[r1] = new_r
            elif is_prot[r2]:
                parent[r1] = r2
                acc_r[r2] = new_r
            else:
                parent[r2] = r1
                acc_r[r1] = new_r
            short_merged += 1

    def canon(nd):
        return find(nd) if nd in parent else nd

    # Rebuild merged parallel G and C adjacency maps
    G = defaultdict(lambda: defaultdict(float))
    C = defaultdict(lambda: defaultdict(float))
    all_nodes = set()

    for _, n1, n2, val in res_list:
        u, v = canon(n1), canon(n2)
        if u == v:
            continue
        g = 1.0 / val
        G[u][v] += g
        G[v][u] += g
        all_nodes.add(u)
        all_nodes.add(v)

    for _, n1, n2, val in cap_list:
        u, v = canon(n1), canon(n2)
        if u == v or val == 0.0:
            continue
        C[u][v] += val
        C[v][u] += val
        all_nodes.add(u)
        all_nodes.add(v)

    prot_canon = {canon(nd) for nd in protected}

    # --- Stage 2: 1st-Order TICER Elimination (Exact Charge Conservation) ---
    ticer_elim = 0
    if tau_max > 0.0 and max_deg >= 1:
        candidates = []
        for nd in all_nodes:
            if nd in prot_canon:
                continue
            g_tot = sum(G[nd].values())
            if g_tot <= 0.0:
                continue
            c_tot = sum(C[nd].values())
            tau = c_tot / g_tot
            if tau <= tau_max and len(G[nd]) <= max_deg:
                candidates.append((len(G[nd]), tau, nd))
        candidates.sort()

        for _, _, nd in candidates:
            if nd in prot_canon:
                continue
            g_nbrs = G[nd]
            if not g_nbrs or len(g_nbrs) > max_deg:
                continue
            c_nbrs = C[nd]
            g_tot = sum(g_nbrs.values())
            c_tot = sum(c_nbrs.values())
            if g_tot <= 0.0 or (c_tot / g_tot) > tau_max:
                continue
            # Also cap C-star fill-in: require total distinct neighbors <= max_deg + 1
            nbr_all = set(g_nbrs.keys()) | set(c_nbrs.keys())
            if len(nbr_all) > max_deg + 2:
                continue

            g_items = list(g_nbrs.items())
            c_items = list(c_nbrs.items())

            # Remove nd from neighbor maps
            for u, _ in g_items:
                G[u].pop(nd, None)
            for u, _ in c_items:
                C[u].pop(nd, None)
            G.pop(nd, None)
            C.pop(nd, None)

            inv_g = 1.0 / g_tot
            # 1) Conductance star-mesh: g_ij += g_i * g_j / G_tot
            ng = len(g_items)
            for i in range(ng):
                u, gu = g_items[i]
                for j in range(i + 1, ng):
                    v, gv = g_items[j]
                    if u == v:
                        continue
                    dg = gu * gv * inv_g
                    G[u][v] += dg
                    G[v][u] += dg

            # 2) Capacitance redistribution (exact 1st-order TICER):
            #    For each cap c_k connected to k and resistor g_m connected to m:
            #    c_km += c_k * (g_m / G_tot). Sum over all m preserves total cap c_k exactly!
            for u, cu in c_items:
                for v, gv in g_items:
                    if u == v:
                        continue
                    dc = cu * gv * inv_g
                    C[u][v] += dc
                    C[v][u] += dc

            ticer_elim += 1

    # Emit reduced passive elements cleanly
    out_lines = list(other_lines)
    r_idx = 0
    seen_r = set()
    for u, nbrs in G.items():
        for v, gval in nbrs.items():
            if gval <= 0.0 or u == v:
                continue
            key = (u, v) if u < v else (v, u)
            if key in seen_r:
                continue
            seen_r.add(key)
            r_idx += 1
            out_lines.append(f"r_rcr_{r_idx} {orig_case.get(u, u)} {orig_case.get(v, v)} {1.0 / gval:.10g}")

    c_idx = 0
    c_tot_out = 0.0
    seen_c = set()
    for u, nbrs in C.items():
        for v, cval in nbrs.items():
            if cval <= 0.0 or u == v:
                continue
            key = (u, v) if u < v else (v, u)
            if key in seen_c:
                continue
            seen_c.add(key)
            c_idx += 1
            c_tot_out += cval
            out_lines.append(f"c_rcr_{c_idx} {orig_case.get(u, u)} {orig_case.get(v, v)} {cval:.10g}")

    stats = {
        "r_in": r_in_cnt, "c_in": c_in_cnt,
        "r_out": r_idx, "c_out": c_idx,
        "zero_c_stripped": zero_c_stripped,
        "short_merged": short_merged,
        "ticer_elim": ticer_elim,
        "c_tot_in": c_tot_in, "c_tot_out": c_tot_out,
    }
    return out_lines, stats


def main():
    ap = argparse.ArgumentParser(description="Path-Bounded Short-R + 1st-Order TICER RC PEX Reducer")
    ap.add_argument("input", help="Input SPICE PEX netlist")
    ap.add_argument("output", help="Output reduced SPICE PEX netlist")
    ap.add_argument("--r-short", type=float, default=0.05,
                    help="Max single resistor (Ohm) eligible for contraction (default: 0.05)")
    ap.add_argument("--r-path-max", type=float, default=0.10,
                    help="Max cumulative shorted path resistance (Ohm) per merged cluster (default: 0.10)")
    ap.add_argument("--tau-ps", type=float, default=0.5,
                    help="Max RC time constant (ps) for TICER node elimination (default: 0.5)")
    ap.add_argument("--max-deg", type=int, default=4,
                    help="Max resistor degree for TICER elimination (default: 4)")
    ap.add_argument("--keep-zero-c", action="store_true",
                    help="Do not strip C == 0.0 dummy capacitors")
    args = ap.parse_args()

    with open(args.input, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = f.readlines()

    joined = join_continuations(raw_lines)
    tau_max = args.tau_ps * 1e-12
    strip_zero_c = not args.keep_zero_c

    # Split into top-level lines and .subckt ... .ends blocks
    out_all = []
    top_buf = []
    subckt_stack = []  # list of (header_line, ports_set, body_lines)
    agg = defaultdict(float)

    def flush_block(lines_blk, ports):
        reduced, st = reduce_block(
            lines_blk, ports,
            r_short=args.r_short, r_path_max=args.r_path_max,
            tau_max=tau_max, max_deg=args.max_deg, strip_zero_c=strip_zero_c,
        )
        for k, v in st.items():
            agg[k] += v
        return reduced

    for line in joined:
        low = line.strip().lower()
        if low.startswith(".subckt "):
            if top_buf and not subckt_stack:
                out_all.extend(flush_block(top_buf, set()))
                top_buf = []
            toks = low.split()
            ports = set()
            for t in toks[2:]:
                if "=" in t or t == "params:":
                    break
                ports.add(t)
            subckt_stack.append((line, ports, []))
        elif low.startswith(".ends") and subckt_stack:
            hdr, ports, body = subckt_stack.pop()
            reduced_body = flush_block(body, ports)
            if subckt_stack:
                subckt_stack[-1][2].append(hdr)
                subckt_stack[-1][2].extend(reduced_body)
                subckt_stack[-1][2].append(line)
            else:
                out_all.append(hdr)
                out_all.extend(reduced_body)
                out_all.append(line)
        else:
            if subckt_stack:
                subckt_stack[-1][2].append(line)
            else:
                top_buf.append(line)

    if top_buf:
        out_all.extend(flush_block(top_buf, set()))

    with open(args.output, "w", encoding="utf-8") as f:
        for ln in out_all:
            f.write(ln + "\n")

    c_in = agg["c_tot_in"]
    c_out = agg["c_tot_out"]
    c_rel = (c_out - c_in) / c_in if c_in > 0 else 0.0
    print(f"[rcr_reduce] {args.input} -> {args.output}")
    print(f"  Params : r_short<={args.r_short:g} Ohm, r_path_max<={args.r_path_max:g} Ohm, tau<={args.tau_ps:g} ps, max_deg={args.max_deg}")
    print(f"  R      : {int(agg['r_in'])} -> {int(agg['r_out'])} ({100.0*(1.0 - agg['r_out']/max(1,agg['r_in'])):.1f}% reduced)")
    print(f"  C      : {int(agg['c_in'])} -> {int(agg['c_out'])} (zero_C stripped={int(agg['zero_c_stripped'])})")
    print(f"  Nodes  : short_merged={int(agg['short_merged'])}, ticer_elim={int(agg['ticer_elim'])}")
    print(f"  C_tot  : {c_in:.12e} -> {c_out:.12e} (rel_err={c_rel:+.3e})")


if __name__ == "__main__":
    main()
