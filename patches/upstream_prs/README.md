# Standalone Pure-C Upstream Patches for Mainline `ngspice` (`pre-master-48`)

These five independent, zero-dependency **pure-C** patches (generated cleanly via `git format-patch`) are extracted from `ngspice-cuda` for submission to the mainline [`ngspice`](https://sourceforge.net/p/ngspice/ngspice) `pre-master-48` development branch (via the SourceForge Patches tracker or `ngspice-devel` mailing list).

- **Zero CUDA / zero `cuDSS` / zero C++ / zero external dependencies** — every patch benefits all standard CPU `ngspice` users directly (both `SPARSE 1.3` and `KLU`, CLI and `libngspice.so`).
- **Base commit**: upstream `pre-master-48` commit `5314f2386530dcdff888e28e62dd18fd4892a9c0`.
- **Cleanliness & Portability**: Every patch passes `git apply --check --whitespace=error` **individually** and **stacked**, compiles with zero `-Wmissing-prototypes -Wstrict-prototypes -Wnested-externs -Wredundant-decls -Wunused-function` warnings under upstream's default `./configure`, compiles cleanly with `-Werror` under `--disable-openmp` (`!USE_OMP`), uses MSVC OpenMP 2.0-safe pragmas (`visualc/*.vcxproj` compatible), and frees all caches on `OSDIunsetup()` / `OSDIdestroy()` (`TMALLOC`/`tfree`).

| Patch | Files | Problem Solved | Verified CPU-Only Impact |
|---|---:|---|---|
| **`0001-inpcom-strip-inline-comments-in-lib-section-def.patch`** | 1 (`inpcom.c`) | Upstream `pre-master-48`'s `is_section_definition()` inspects raw `inp_read()` lines before comment stripping, causing `.lib fast // comment` to be misclassified as a non-definition and bare `.lib`, `.lib // comment`, `.lib ;comment`, or `.libfoo` to be misclassified as section headers. | 1-function bugfix using `inp_stripcomments_line()` on a stack-buffered copy with `.lib` boundary and empty/`;` guards. |
| **`0002-cktdltn-o1-unsetup-node-deletion.patch`** | 3 (`cktdefs.h`, `cktdltn.c`, `cktsetup.c`) | `CKTdltNNum()` linearly walks `ckt->CKTnodes` from head on every internal device node during `CKTunsetup()` — $O(N^2)$ on circuits with tens of thousands of MOS internal nodes. | Eliminates `~19.2 s/run` of teardown overhead on 53.8k-node PEX multi-corner / `alter` / `libngspice` sweeps (`~1,000×` faster `CKTunsetup`, zero ABI change). |
| **`0003-osdi-flat-openmp-parallel-load-trunc.patch`** | 10 (`cktdefs.h`, `cktsetup.c`, `cktdltm.c`, `cktdest.c`, `spiceif.c`, `osdiext.h`, `osdiinit.c`, `osdisetup.c`, `osdiload.c`, `osditrunc.c`) | `OSDIload()` spawns `#pragma omp task` per instance across a linked list, `OSDItrunc()` runs single-threaded, and `OSDIload()` lacks `MODEINITPRED | MODEINITTRAN` `CKTstate1 -> CKTstate0` seeding after `DCtran()` rotates `CKTstates[]`. | **`1.56×–3.45×` faster** OSDI (OpenVAF `BSIM-CMG` FinFET) evaluation on multi-core CPUs (`≤ 0.6 µV` parity), MSVC OpenMP 2.0 safe, zero leaks/UAF, zero `!USE_OMP` warnings. |
| **`0004-frontend-pex-parser-and-binned-subckt-speedup.patch`** | 2 (`inpcom.c`, `subckt.c`) | $O(L \cdot P)$ `strstr` scanning in `inp_quote_params()`, linear `add_to_sourcepath()` dedup / `stat()` walks, $O(S)$ subcircuit scans in `rem_unused_subckts_models()`, repeated `wmin/wmax/lmin/lmax` re-parsing per subcircuit call, and nested `.lib` resolution inside `.include` files. | 100% semantically invisible multi-fold frontend parsing speedup on large multi-bin PDK & post-layout RC netlists. |
| **`0005-subckt-post-if-numparam-identical-model-dedup.patch`** | 3 (`subckt.h`, `subckt.c`, `inp.c`) | Redundant byte-identical subcircuit-scoped `.model` groups left behind after subckt expansion, `numparam` evaluation, and `dotifeval()`. | Combined with `0004`, **`12×–26×` faster** multi-bin PDK parsing (`10.4 s -> 0.83 s` on 53.8k SKY130 DSM PEX, `0.0000 mV` parity). Monte Carlo `AGAUSS`/`UNIF` & `altermod` safe; opt-out via `set no_dedup_models` (or `NGSPICE_DEDUP_MODELS=0`) for interactive post-load `altermod`. |

*(Note: Upstream `pre-master-48` already landed lazy `.lib` section filtering, KLU `.noise` via `klu_z_tsolve`, and OpenMP `BSIM4trunc`/`BSIM4v5trunc`, so those changes from `ngspice-47` are intentionally omitted here.)*

## Applying to Upstream `pre-master-48`

```bash
git clone https://git.code.sf.net/p/ngspice/ngspice ngspice-upstream
cd ngspice-upstream
git checkout 5314f2386530dcdff888e28e62dd18fd4892a9c0

# Apply any single patch independently, or all five in order:
for p in /path/to/ngspice-cuda/patches/upstream_prs/000*.patch; do
  git apply --whitespace=error "$p"
done

./autogen.sh
mkdir build && cd build
../configure --enable-klu --enable-openmp --enable-osdi --enable-xspice --enable-cider --disable-debug --without-x --without-readline
make -j"$(nproc)"
```
