# Changelog

All notable changes to `ngspice-cuda` are documented in this file.

## [1.0.0] — 2026-12-26 (Production Release)

### Added & Improved
- **10×–41× Faster PDK Netlist Loader & Multi-Bin Parser (`inpcom.c`, `subckt.c`, `inp.c`)**:
  - **Lazy `.lib` Section `.include` Expansion**: Defers `.include` resolution inside `.lib <section> ... .endl` blocks until the requested section is actually referenced (with ngspice-exact `inp_stripcomments_line` comment/quote handling and line-1 `+` continuation stitching), eliminating ~19× redundant corner file reads on multi-corner PDKs (`70.8 s -> 1.7 s` netlist load on 53.8k-node SKY130 DSM PEX, `41×` faster).
  - **O(1) `inp_quote_params()` Hash Tokenizer & `sourcepath` Fast-Path**: Replaces $O(L \cdot P)$ `strstr` scanning with a single-pass `NGHASHPTR` tokenizer, deduplicates `add_to_sourcepath` in $O(1)$, skips plain numeric R/C lines in `comment_out_unused_subckt_models`, and fast-paths POSIX `stat()` while strictly preserving stock `CWD > user-sourcepath > dir` precedence.
  - **Post-`.if`/Post-`numparam` Multi-Bin `.model` Group Deduplication**: Pre-parses binned subcircuit model bounds (`inp_deckcopy_binned`) and deduplicates byte-identical subcircuit `.model` groups after both `numparam` evaluation and `dotifeval()` (`.if`/`.elseif`/`.else`), slashing SKY130 parse time `12.7×–26×` (`10.4 s -> 0.82 s` on DSM, `6.0 s -> 0.24 s` on SAR) with `0.0000 mV` waveform difference. Automatically preserves Monte Carlo `AGAUSS`/`UNIF` mismatch models and auto-disables on `altermod` (or `NGSPICE_CUDSS_DEDUP_MODELS=0`).
- **2.2×–3.5× Faster OSDI / FinFET Device Evaluation (`osdiload.c`, `osditrunc.c`, `cktload.c`)**:
  - Replaces linked-list `#pragma omp task` overhead in `OSDIload`/`OSDItrunc` with generation-keyed cached flat arrays under `#pragma omp parallel for`, cutting OSDI load time `1.56×–3.45×` and end-to-end transient time `7%–20%` across ASAP7 7nm FinFET (`BSIM-CMG 107.0`) PEX benchmarks with `<= 0.6 µV` parity.
  - Seeds per-instance `descr->num_states` directly on `MODEINITPRED` in `OSDIload`, eliminating redundant multi-MB `CKTstate1 -> CKTstate0` copies when `L0_gpucap` is active.
- **Transient Solver Polish (`niiter.c`, `klusmp.c`, `spiceif.c`, `cktdltm.c`)**:
  - Avoids unnecessary exact-Newton escalation on `fetlim`/`pnjlim`-limited intermediate NR iterations (`-24.8%` on SKY130 DSM `conservative` with `0.0001 mV` mean RMS; convergence remains strictly gated by `CKTnoncon == 0`, `NIconvTest`, and GPU KCL residual).
  - Compact non-RCR RHS zeroing (`CUDSS_zero_rhs_nodes`) in `klusmp.c`, cutting `SMPluFac` time ~20% on collapsed PEX matrices.
  - Complete cache-generation invalidation in `if_setparam_model()` and `CKTdltMod()`.
- **Self-Contained Automated Test Suite (`bench/run_v1_tests.sh`) & Fresh 1-GPU 256-Cycle Unmodified SAR FFTs**:
  - Ships Zero-PDK automated verification covering lazy `.lib`, `.if`/`.else` dedup, `altermod`, RCR physics, `.ac`/`.noise` UBatch, `stop -> alter -> resume`, and all three accuracy presets.
  - Fresh continuous 1-GPU unmodified 256-cycle FFTs on both 11-bit SAR PEX designs beat 16-thread commercial SPICE with zero external netlist scripts.

## [0.9.0] — 2026-12-26
- Setup-time in-memory DC-exact Elmore-bounded passive RCR condensation (`cudss_rcr.h`, `NGSPICE_CUDSS_RCR=1`) with dual cumulative Elmore guards (`cseg` + degree-1 open-stub `tail_tau`), non-mutating output voltage reconstruction, full `CKTunsetup` restoration, and automatic disable on `.ac`/`.noise`/`.dc`/`.op`/`.tf`/`.pz`/`stop`/`@r[i]`/`@c[i]`/`savecurrents`.
- `R`-adaptive `ag0_tol` / `L2-K` rescue gating, `O(n + nz)` KLU matrix compaction, and charge-safe `BSIM4v5` chunk bypass (`NGSPICE_BSIM4_BYPASS=1`).

## [0.8.0] — 2026-12-26
- Tier L2-W cached incremental partial-row Sherman-Morrison-Woodbury GPU solver (`NGSPICE_CUDSS_WOODBURY=1`) with multi-RHS basis caching and exact full-$N$ KCL verification.
- Zero-copy `DCtran`-scoped pinned `(CKTrhs, CKTrhsOld)` DMA and auto-recovered `CUDSS_PIVOT_NONE` + `CUDSS_FACTORIZATION_ALG_MULTIBLOCK` (`nz >= 180k`).

## [0.7.0] — 2026-12-25
- Tier L2-K row-weighted matrix-free stale-LU Right-GMRES (`NGSPICE_CUDSS_GMRES=1`) with online `R_est = T_refac / T_solve` self-adaptive gating.
- Auto `ND_NLEVELS=11` (`15k <= N < 45k`), `NIpred` deduplication, and 1-GPU concurrent multi-corner runner (`scripts/ngspice_cuda_batch.py`).

## [0.6.0] — 2026-12-25
- Native integrated GPU `.ac` & `.noise` (`CUDA_C_64F` Uniform-Batch) with 2-endpoint affine probe, VRAM-safe auto-chunking, and upstream KLU `.noise`/`rshunt` fixes.
- Unified accuracy presets (`NGSPICE_CUDSS_PRESET=conservative | moderate | liberal`).

## [0.5.0] – [0.5.1] — 2026-12-25
- Step-weighted + drift-weighted Chord-Newton (`L2-B`), zero-copy double-buffered GPU solve + fused GPU `NIconvTest` (`L2-C`), single-region fused `CKTload` + `mos_gather`, and DASSL/IDA `LTE_BAND=1.50`.

## [0.4.0] – [0.4.1] — 2026-12-25
- Fixed-point LTE controller (`SMART_LTE`), Lagrange Gear-2 predictor (`GEAR_PRED`), SPICE-relative GPU KCL-residual Chord-Newton (`CHORD=2`), `C==0` stripping, global monotonic cache generation (`ngspice_ckt_cache_gen`), stock non-CUDA build support, runtime-CPUID AVX-512 dispatch, and ASAP7 7nm OSDI benchmark suite.

## [0.3.0] — 2026-12-24
- Tier L0 GPU-resident linear capacitors & `CAPtrunc`, parallel CSR MOS gather, Tier L1-B2 8-wide AVX-512 FP64 `BSIM4v5` engine (`b4v5_simd8.cpp`), and initial `L2-A` Chord-Newton + `PIVOT_NONE`.

## [0.2.0] — 2026-12-24
- Tier-1 GPU pre-stamped linear passive templates (`d_Ax_G`, `d_Ax_C`), fused async single-stream `Factor + Solve`, and million-node PEX validation (`1.31M` equations in `4.6 GB` VRAM).

## [0.1.0] — 2026-12-24
- Initial zero-copy FP64 CUDA `cuDSS` drop-in backend for `ngspice-47` (`CSC -> CSR(A^T)` + `CUDSS_SOLVE_MODE_TRANSPOSE`, MC64 nonsymmetric matching, `MIN_N=5000` automatic threshold).
