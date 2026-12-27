/*
 * cudss_klu_hook.h (Tier-1 Upgraded Edition)
 * Zero-copy GPU cuDSS 1.0 backend hooked into NGspice-47 KLU SMP wrapper.
 *
 * Includes Tier-1 Zero-Accuracy-Loss Accelerations (toggled via NGSPICE_CUDSS_T1=1|0):
 *   - T1-1: Pre-stamped GPU linear templates (d_Ax_Gconst + ag0 * d_Ax_Clin) + compact
 *           nonlinear delta upload (h_Ax_NL -> d_Ax_NL, ~15% of nnz) + GPU assembly kernel.
 *   - T1-3: Fused Async Single-Stream Factor+Solve (1 cudaStreamSynchronize per NR iter,
 *           overlapping CPU RHS gather with GPU refactorization, with automatic NaN/Inf
 *           full-pivoting recovery).
 *
 * Environment variables:
 *   NGSPICE_CUDSS=1|0             Enable/disable GPU cuDSS (default: 1)
 *   NGSPICE_CUDSS_T1=1|0          Enable/disable Tier-1 patches (default: 1)
 *   NGSPICE_CUDSS_ASYNC=1|0       Enable/disable T1-3 async fused factor+solve (default: 1 when T1=1)
 *   NGSPICE_CUDSS_MIN_N=<int>     Min matrix N to offload to GPU (default: 5000)
 *   NGSPICE_CUDSS_ALG=default|amd|nd  Reordering algorithm (default: default [ND])
 *   NGSPICE_CUDSS_IR=<int>        Iterative refinement steps (default: 0)
 *   NGSPICE_CUDSS_STATIC_EPS=1|0  Static pivot epsilon 1e-15 (default: 1)
 *   NGSPICE_CUDSS_RESMIN=<ohm>    Min resistor guard for extracted metal stubs (default: 1e-3 when GPU active, 0=off)
 *   NGSPICE_CUDSS_VERBOSE=1|0     Print init & summary stats (default: 1)
 *   NGSPICE_CUDSS_JIT_CACHE=<p>   Optional cuDSS JIT cache directory
 */

#ifndef NGSPICE_CUDSS_KLU_HOOK_H
#define NGSPICE_CUDSS_KLU_HOOK_H

#ifdef NGSPICE_CUDSS

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef USE_OMP
#include <omp.h>
#endif
#include <cuda_runtime.h>
#include <cudss.h>

/* Defined in cudss_t1_kernels.cu */
extern int cudss_t1_preassemble_linear_gpu(
    double *d_Ax,
    const double *d_Gconst,
    const double *d_Clin,
    double ag0,
    int nz,
    cudaStream_t stream);

extern int cudss_t1_scatter_nl_and_gmin_gpu(
    double *d_Ax,
    const int *d_nl_idx,
    const double *d_Ax_NL,
    double *d_Ax_NL_fac,
    int nnz_nl,
    const int *d_diag_idx,
    int n_diag,
    double gmin,
    cudaStream_t stream);

extern int cudss_t1_assemble_matrix_gpu(
    double *d_Ax,
    const double *d_Gconst,
    const double *d_Clin,
    double ag0,
    const int *d_nl_idx,
    const double *d_Ax_NL,
    double *d_Ax_NL_fac,
    int nz,
    int nnz_nl,
    const int *d_diag_idx,
    int n_diag,
    double gmin,
    cudaStream_t stream);

extern int cudss_t1_cap_compute_rhs_gpu(
    double *d_b_C,
    double * const *d_q_nodal,
    const double *d_i_nodal_1,
    int is_gear,
    int order,
    const double *ag,
    int n,
    cudaStream_t stream);

extern int cudss_t1_vec_add_inplace_gpu(
    double *d_dst,
    const double *d_src,
    int n,
    cudaStream_t stream);

extern int cudss_t1_vec_add2_inplace_gpu(
    double *d_dst,
    const double *d_src1,
    const double *d_src2,
    int n,
    cudaStream_t stream);

extern int cudss_t1_trannoise_res_eval_gpu(
    int n,
    int n_res,
    const int *d_pos,
    const int *d_neg,
    const unsigned int *d_id,
    const double *d_sigma,
    double *d_b_TN,
    double t,
    double tstart,
    double dt_noise,
    unsigned long long seed,
    cudaStream_t stream);

extern int cudss_t1_cap_commit_step_gpu(
    const int *d_Ap,
    const int *d_Ai,
    const double *d_Ax_Clin,
    const unsigned char *d_is_volt,
    const double *d_x,
    const double *d_b_C,
    double *d_q_nodal_0,
    double *d_i_nodal_0,
    int n,
    int n_caps,
    const int *d_cap_pos,
    const int *d_cap_neg,
    const double *d_cap_val,
    double * const *d_cap_q,
    double *d_cap_c_0,
    const double *d_cap_c_1,
    int is_gear,
    int order,
    const double *ag,
    cudaStream_t stream);

extern int cudss_t1_cap_trunc_gpu(
    int n_caps,
    double * const *d_cap_q,
    const double *d_cap_c_0,
    const double *d_cap_c_1,
    int is_gear,
    int order,
    double delta,
    const double *delta_old,
    double abstol,
    double reltol,
    double chgtol,
    double trtol,
    int smart_lte,
    double init_ts,
    double *d_block_min,
    int max_blocks,
    double *d_out_min,
    cudaStream_t stream);

extern int cudss_t1_chord_rhs_correct_oob_gpu(
    double *d_b_out,
    const double *d_b_in,
    const int *d_nl_csr_row,
    const int *d_nl_csr_col,
    const int *d_nl_csr_nlk,
    const double *d_Ax_NL_fac,
    const double *d_Ax_NL_cur,
    const double *d_x_prev,
    const int *d_Ap,
    const int *d_Ai,
    const double *d_Ax_Clin,
    double dag0,
    int n,
    cudaStream_t stream);

extern int cudss_t1_chord_res_infnorm_gpu(
    const int *d_nl_csr_row,
    const int *d_nl_csr_col,
    const int *d_nl_csr_nlk,
    const double *d_Ax_NL_fac,
    const double *d_Ax_NL_cur,
    const double *d_x,
    const double *d_x_prev,
    const int *d_Ap,
    const int *d_Ai,
    const double *d_Ax_Clin,
    const unsigned char *d_is_volt,
    double dag0,
    double ag0_cur,
    double abstol,
    double reltol,
    double vntol,
    int check_conv,
    int n,
    const double *d_p_dx,
    const short *d_w_row_slot,
    const double *d_w_val,
    const int *d_w_singular,
    double bad_thresh,
    int *d_res_bad_rows,
    int *d_res_bad_cnt,
    int max_bad_rows,
    double *d_v0,
    double *d_tol,
    double *d_block_res,
    double *d_block_dv,
    double *d_block_nc,
    double *d_block_b2,
    int max_blocks,
    double *d_out_stats,
    cudaStream_t stream);

extern int cudss_t1_woodbury_clear_slots_gpu(
    int n,
    int r_old,
    const int *d_bank_rows,
    short *d_row_slot,
    cudaStream_t stream);

extern int cudss_t1_woodbury_prepare_mrhs_gpu(
    int n,
    int r_old,
    int k_new,
    int B,
    const int *d_new_rows,
    int *d_bank_rows,
    short *d_row_slot,
    const double *d_b_chord,
    double *d_B_mrhs,
    cudaStream_t stream);

extern int cudss_t1_woodbury_apply_gpu(
    int n,
    int r,
    const int *d_bank_rows,
    const int *d_nl_csr_row,
    const int *d_nl_csr_col,
    const int *d_nl_csr_nlk,
    const double *d_Ax_NL_fac,
    const double *d_Ax_NL_cur,
    const int *d_Ap,
    const int *d_Ai,
    const double *d_Ax_Clin,
    double dag0_cur_minus_fac,
    const double *d_Y,
    const double *d_x1,
    const double *d_x_prev,
    double *d_M,
    double *d_u,
    double *d_w_val,
    int *d_w_singular,
    double *d_x_out,
    cudaStream_t stream);

extern int cudss_t1_gmres_scale_and_unscale_gpu(
    int n,
    double inv_norm,
    const double *d_src,
    double *d_v_dst,
    const double *d_tol,
    double *d_rhs,
    cudaStream_t stream);

extern int cudss_t1_gmres_arnoldi_cgs2_gpu(
    int n,
    int n_vecs,
    const int *d_nl_csr_row,
    const int *d_nl_csr_col,
    const int *d_nl_csr_nlk,
    const double *d_Ax_NL_fac,
    const double *d_Ax_NL_cur,
    const int *d_Ap,
    const int *d_Ai,
    const double *d_Ax_Clin,
    double dag0_cur_minus_fac,
    const double *d_tol,
    const double *d_V,
    const double *d_zj,
    double *d_w,
    double *d_dots_blk,
    int max_blocks,
    double *d_h1,
    double *d_h2,
    double *d_htot,
    cudaStream_t stream);

extern int cudss_t1_gmres_update_x_gpu(
    int n,
    int m,
    double *d_x,
    const double *d_Z,
    const double *d_V,
    const double *d_tol,
    double *d_p_dx,
    const double *y,
    cudaStream_t stream);

extern int cudss_t1_niconv_gpu(
    const double *d_x,
    const double *d_x_prev,
    const unsigned char *d_is_volt,
    double abstol,
    double reltol,
    double vntol,
    int check_conv,
    int n,
    double *d_block_nc,
    int max_blocks,
    double *d_out_stats,
    cudaStream_t stream);

extern int cudss_t1_build_complex_affine_batch_gpu(
    const double *d_A0,
    const double *d_D,
    const double *d_omega,
    double *d_Y,
    int nz,
    int B,
    cudaStream_t stream);

extern int cudss_t1_broadcast_complex_batch_gpu(
    double *d_buf,
    size_t stride_dbl,
    int B,
    cudaStream_t stream);

typedef struct sCudssKluCtx {
    int enabled;
    int analyzed;
    int has_factored;
    int n;
    int nz;
    int64_t lu_nnz;

    cudssConfig_t config;
    cudssData_t data;
    cudssMatrix_t matA;
    cudssMatrix_t matB;
    cudssMatrix_t matX;

    int *d_Ap;
    int *d_Ai;
    double *d_Ax;
    double *d_b;
    double *d_x;
    double *d_x_prev;          /* double-buffered [n] previous iterate V_k on GPU (zero-copy iter>=2!) */
    int d_x_prev_ready;        /* 1 when d_x holds last solve solution matching next CUDSS_chord_vprev */
    double *d_niconv_bnc;      /* [niconv_blocks] GPU NIconvTest + isfinite block reduction */
    double *d_chord_stats;     /* [4]: max_res, max_dv, niconv_flag (0=ok, 1=noncon, 2=NaN), beta2 */
    double *h_chord_stats;     /* [4] pinned host */
    int niconv_blocks;
    int gpu_niconv_en;

    double *reg_Ax;
    double *reg_Interm;
    double *reg_rhs0;          /* pinned CKTrhs for zero-copy direct DMA */
    double *reg_rhs1;          /* pinned CKTrhsOld for zero-copy direct DMA */

    /* Tier-1 (T1-1) GPU Linear-Template + Compact Nonlinear Delta buffers */
    int t1_gpu_ready;
    int nnz_nl;
    int nnz_nl_other;
    int n_diag;
    int *h_nl_idx;        /* host sorted unique CSC indices for non-RES/CAP devices */
    unsigned char *h_nl_is_other; /* [nnz_nl] 1 if stamped by non-MOS NL device (bit 1 of IsNL) */
    int *h_nl_other_csc;  /* [nnz_nl_other] CSC indices for non-MOS NL devices */
    double *h_Ax_NL;      /* pinned host compact nonlinear values [nnz_nl] */
    double *d_Ax_Gconst;  /* device static RES + rshunt template [nz] */
    double *d_Ax_Clin;    /* device static CAP C-matrix template [nz] */
    int *d_nl_idx;        /* device unique nonlinear CSC indices [nnz_nl] */
    double *d_Ax_NL;      /* device compact nonlinear values [nnz_nl] */
    int *d_diag_idx;      /* device CSC diagonal indices [n_diag] for Gmin */

    /* Tier L0-B: Lock-free parallel CSR-target MOS gather directly into h_Ax_NL + CKTrhs */
    int mos_gather_ready;
    int mos_gather_has_b4v5;
    int mos_gather_has_b4;
    int t1_h_ax_nl_ready;
    int *mat_row_ptr;          /* [nnz_nl + 1] */
    const double **mat_src_ptr;/* [n_mat_terms] */
    int n_mat_terms;
    int n_rhs_nodes;
    int *rhs_nodes;            /* [n_rhs_nodes] */
    int *rhs_row_ptr;          /* [n_rhs_nodes + 1] */
    const double **rhs_src_ptr;/* [n_rhs_terms] */
    int n_rhs_terms;

    /* Temporary collector used only during 1-time MOS gather construction */
    int *col_csc_to_nl;
    int *col_mat_tgt;
    const double **col_mat_src;
    int col_mat_cnt;
    int col_mat_cap;
    int *col_rhs_tgt;
    const double **col_rhs_src;
    int col_rhs_cnt;
    int col_rhs_cap;
    int col_max_rhs;

    /* Tier L0-C: GPU Linear-RC pre-assembly overlapped with CPU MOS evaluation */
    int t1_lin_preassembled;
    double t1_preassembled_ag0;

    /* Tier L0-A: GPU-resident Linear Capacitor RHS + CAPtrunc buffers */
    int gpucap_ready;
    int n_caps;
    int gpucap_trunc_blocks;
    int *h_cap_pos;         /* matrix 0-based index (-1 for ground) [n_caps] */
    int *h_cap_neg;         /* matrix 0-based index (-1 for ground) [n_caps] */
    int *h_cap_qidx;        /* CKTstate index here->CAPqcap [n_caps] */
    double *h_cap_m;        /* parallel multiplier CAPm [n_caps] */
    int *d_cap_pos;         /* device [n_caps] */
    int *d_cap_neg;         /* device [n_caps] */
    double *d_cap_val;      /* device CAPcapac (without m) [n_caps] */
    double *d_b_C;          /* device precomputed nodal cap RHS [n] */
    double *d_q_nodal[8];   /* device ring buffer nodal cap charges [n] */
    double *d_i_nodal[2];   /* device ring buffer nodal cap currents [n] */
    double *d_cap_q[8];     /* device ring buffer per-cap charges [n_caps] */
    double *d_cap_c[2];     /* device ring buffer per-cap currents [n_caps] */
    double *d_trunc_bmin;   /* device block partial mins [gpucap_trunc_blocks] */
    double *d_trunc_out;    /* device 1 double final min */
    double *h_trunc_out;    /* pinned host 1 double final min */
    long long n_gpucap_rhs;
    long long n_gpucap_commit;
    long long n_gpucap_trunc;

    /* v1.2.0: GPU Stateless Philox4x32-10 Transient Noise (Linear PEX Resistors) */
    int tn_ready;
    int n_tn_res;
    int *d_tn_r_pos;        /* matrix 0-based index (-1 for ground) [n_tn_res] */
    int *d_tn_r_neg;        /* matrix 0-based index (-1 for ground) [n_tn_res] */
    unsigned int *d_tn_r_id;/* original CPU resistor index [n_tn_res] for bit-exact stream parity */
    double *d_tn_r_sigma;   /* scale * sqrt(4*kB*T*G*fmax) [n_tn_res] */
    double *d_b_TN;         /* device cached nodal noise RHS [n] for current CKTtime */
    int tn_cache_valid;
    double tn_last_time;
    double tn_last_tstart;
    double tn_last_dt;
    unsigned long long tn_last_seed;
    long long n_tn_evals;

    /* Tier-1 (T1-3) Fused Async Factor+Solve state */
    int t1_async_fused;
    int pending_async_refac;
    int need_reanalyze;

    /* Tier L2-A: GPU Exact-Residual Adaptive Chord-Newton (Lazy cuDSS Refactorization) */
    int chord_mode;            /* 0=off, 1=MODEINITFLOAT only, 2=also MODEINITPRED */
    int chord_ready;
    int chord_fac_valid;
    int pending_chord_solve;
    int chord_streak;
    int chord_max_streak;
    int chord_max_iterno;
    int chord_force_refac;
    int chord_last_was_chord;
    int gather_omp_min;
    int pivot_type;
    double chord_jtol;
    double chord_jfloor;
    double chord_dtol;         /* Tier L2-B: diagonal-scaled perturbation tol |dA| <= dtol * D_row */
    double chord_vtol;         /* Tier L2-B: iter>=2 step-weighted KCL tol |dA|*|dV_iter| <= vtol (A) */
    double chord_vtol1;        /* Tier L2-B: iter==1 (PRED) drift-weighted KCL tol |dA|*|V-V_fac| <= vtol1 (A) */
    double chord_stall_res;    /* Tier L2-B: immediate refactor threshold on single-step max_res */
    double chord_it1_res;      /* v0.9: rescue threshold on iterno==1 bad predictor step (0=off) */
    double chord_rtol;
    double chord_ag0_tol;
    int    chord_ag0_tol_user; /* v0.9: 1 if user explicitly set NGSPICE_CUDSS_CHORD_AG0TOL */
    double chord_ag0_fac;
    double chord_gmin_fac;
    double chord_cur_ag0;
    double chord_cur_gmin;
    double chord_prev_dv;
    double chord_prev_res;
    int chord_j_precomp_valid; /* 1 when mos_gather fused the parallel n_jbad count */
    int chord_j_precomp_nbad;  /* exact count (capped at k_bad+1) of jtol/vtol violations */
    int chord_res_blocks;
    int *d_nl_csr_row;         /* [n + 1] */
    int *d_nl_csr_col;         /* [nnz_nl] */
    int *d_nl_csr_nlk;         /* [nnz_nl] */
    double *d_Ax_NL_fac;       /* [nnz_nl] factored nonlinear snapshot on GPU */
    double *h_Ax_NL_fac;       /* [nnz_nl] factored nonlinear snapshot on host */
    double *h_nl_gdiag;        /* [nnz_nl] |Gconst_diag[row(k)]| for diagonal-scaled Chord */
    double *h_nl_cdiag;        /* [nnz_nl] |Clin_diag[row(k)]| for diagonal-scaled Chord */
    int *h_nl_col_old;         /* [nnz_nl] 1-based CKTrhsOld column index for activity gating */
    double *h_v_fac;           /* [max_old + 1] voltage snapshot at last refactor */
    double *h_v_prev_iter;     /* [max_old + 1] voltage snapshot at previous NR iteration */
    double *h_v_next_iter;     /* [max_old + 1] scratch for race-free parallel active-col copy */
    int *h_nl_act_cols;        /* [n_nl_act_cols] unique 1-based active columns for vtol */
    int n_nl_act_cols;
    int h_v_fac_size;
    int h_v_prev_iter_valid;
    double *h_x_prev;          /* [n] pinned host buffer for V_k (only needed on iter==1) */
    double *d_chord_bres;      /* [chord_res_blocks] */
    double *d_chord_bdv;       /* [chord_res_blocks] */
    double *d_chord_bb2;       /* [chord_res_blocks] beta^2 partial sums for GMRES */
    unsigned char *d_is_volt;  /* [n] 1 for SP_VOLTAGE (KCL), 0 for SP_CURRENT (KVL) */
    long long n_chord_skip;
    long long n_chord_res_fail;
    long long n_chord_refac_jtol;
    long long n_chord_refac_ag0;
    long long n_chord_refac_stall;
    long long n_chord_refac_streak;

    /* Tier L2-K: Matrix-Free Stale-LU Preconditioned Row-Weighted Right-GMRES(m <= 6) */
    int gmres_en;
    int gmres_ready;
    int gmres_exact_mode;      /* 1 in conservative (chord_mode==0 && gmres_en>0): rtol=1e-3 */
    int gmres_max_user;        /* >0 overrides auto R-scaled m_max; -1 = 0 extra solves (in-place fallback only) */
    int gmres_k_bad_user;      /* >=0 overrides auto R-scaled n_jbad sparsity gate (-1 = auto) */
    int gmres_bypass_en;       /* -1=auto (R>=7.0), 0=off, 1=force on */
    int gmres_blocks;          /* <= 256 reduction blocks for Arnoldi dot products */
    int gmres_cum_extra;       /* 2-competitive ski-rental extra solve accumulator since last refac */
    int gmres_prev_m;          /* extra solves used on previous Krylov iteration */
    int pending_gmres_reason;  /* 0=none, 1=chord(+rescue), 2=jtol_bypass, 3=exact_newton */
    int preset_id;
    double gmres_exact_rtol;   /* default 0.01 (100x tighter than SPICE KCL tolerance) */
    double gmres_stall_ratio;  /* default 0.70 (contraction abort) */
    double ema_refac_ms;
    double ema_solve_ms;
    int cal_pending_type;      /* 0=none, 1=refac, 2=solve */
    cudaEvent_t ev_cal0, ev_cal1;
    double *d_gmres_V;         /* [7 * n] orthonormal basis */
    double *d_gmres_Z;         /* [6 * n] preconditioned directions */
    double *d_gmres_tol;       /* [n] fixed row tolerance W^-1 = diag(tol) */
    double *d_gmres_rhs;       /* [n] scratch RHS so ctx->d_b stays untouched */
    double *d_gmres_w;         /* [n] Arnoldi work vector */
    double *d_gmres_dots_blk;  /* [6 * gmres_blocks] */
    double *d_gmres_h1;        /* [8] */
    double *d_gmres_h2;        /* [8] */
    double *d_gmres_htot;      /* [8] */
    double *h_gmres_htot;      /* [8] pinned host */
    long long n_gmres_calls;
    long long n_gmres_ok;
    long long n_gmres_fallback;
    long long n_gmres_solves;
    long long n_gmres_rescue;
    long long n_gmres_rescue_ok;
    long long n_gmres_jtol_bypass;
    long long n_gmres_bypass_ok;
    long long n_gmres_exact_m0;

    /* Tier L2-W: Cached Incremental Partial-Row Sherman-Morrison-Woodbury */
    int l2w_en;
    int l2w_ready;
    int l2w_r_cap_alloc;       /* max allocated bank cols (<= 64) */
    int l2w_b_max_alloc;       /* max allocated Multi-RHS batch width (<= 48) */
    int l2w_rcap_user;         /* optional user override NGSPICE_CUDSS_WOODBURY_RCAP */
    int l2w_kmax_user;         /* optional user override NGSPICE_CUDSS_WOODBURY_KMAX */
    int l2w_r_bank;            /* current active bank size [0..l2w_r_cap_alloc] */
    uint32_t l2w_bank_gen;     /* generation counter for O(1) host bank clear */
    uint32_t l2w_iter_gen;     /* generation counter for O(1) host row dedup */
    double l2w_cum_extra_eq;   /* 2-competitive ski-rental extra-solve cost accumulator */
    int l2w_pending_mode;      /* 0=none, 1=cached_Y (k_new==0), 2=mrhs_grow (k_new>0) */
    int l2w_pending_knew;
    int l2w_pending_bucket;
    int l2w_precomp_valid;
    int l2w_precomp_knew;
    int l2w_precomp_krun;
    int *h_nl_row;             /* [nnz_nl] 0-based matrix row index per NL slot */
    uint32_t *h_w_bank_gen;    /* [n] */
    uint32_t *h_w_iter_gen;    /* [n] */
    uint32_t *h_w_run_gen;     /* [n] */
    int *h_w_new_rows;         /* [64] pinned host */
    int *h_w_run_rows;         /* [64] host runner-up rows */
    int *h_res_bad_rows;       /* [24] pinned host post-solve bad rows */
    double *d_Y;               /* [(l2w_r_cap_alloc + l2w_b_max_alloc) * n] COL_MAJOR */
    double *d_B_mrhs;          /* [l2w_b_max_alloc * n] COL_MAJOR */
    double *d_w_x1;            /* [n] preserved x_1 = P^{-1} b_chord */
    int *d_w_bank_rows;        /* [64] */
    int *d_w_new_rows;         /* [64] */
    short *d_w_row_slot;       /* [n] -1 if not in bank, else 0..r_bank-1 */
    double *d_w_M;             /* [64 * 64] */
    double *d_w_u;             /* [64] */
    double *d_w_val;           /* [64] */
    int *d_w_singular;         /* [1] */
    int *d_res_bad_rows;       /* [24] */
    int *d_res_bad_cnt;        /* [1] */
    cudssMatrix_t matB_mrhs[8];
    cudssMatrix_t matX_mrhs[8];
    long long n_l2w_calls;
    long long n_l2w_ok;
    long long n_l2w_cached;
    long long n_l2w_mrhs;
    long long n_l2w_expand;
    long long n_l2w_expand_ok;
    long long n_l2w_fallback;
    long long n_l2w_rows_added;
    int l2w_max_bank;
    int fac_alg_user;
    int static_eps_user;

    int verbose;
    int profile_gpu;
    int ir_steps;
    int check_res;
    int match_alg;
    int force_nonsym_match;
    int use_transpose_solve;
    cudssReorderingAlg_t reord_alg;

    cudaEvent_t ev_t0, ev_t1, ev_t2, ev_t3, ev_t4, ev_t5;
    double prof_asm_ms;
    double prof_refac_ms;
    double prof_b_ms;
    double prof_solve_ms;
    double prof_d2h_ms;
    long long prof_iters;

    long long n_analysis;
    long long n_factor;
    long long n_refactor;
    long long n_t1_fast_refac;
    long long n_solve;
    long long n_singular;
} CudssKluCtx;

/* Process-wide cuDSS handle + stream */
static cudssHandle_t g_cudss_handle = NULL;
static cudaStream_t g_cudss_stream = NULL;
static int g_cudss_global_init_done = 0;
static int g_cudss_global_ok = 0;

static int cudss_env_int(const char *name, int def_val)
{
    const char *v = getenv(name);
    if (!v || !*v) return def_val;
    return atoi(v);
}

static double cudss_env_double(const char *name, double def_val)
{
    const char *v = getenv(name);
    if (!v || !*v) return def_val;
    return atof(v);
}

static int cudss_ensure_global_init(int verbose)
{
    /* Always honor runtime NGSPICE_CUDSS=0 toggle dynamically (essential for
     * libngspice.so / pyngspice-cuda) without permanently latching GPU off. */
    if (!cudss_env_int("NGSPICE_CUDSS", 1))
        return 0;

    if (g_cudss_global_init_done)
        return g_cudss_global_ok;
    g_cudss_global_init_done = 1;

    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess || dev_count <= 0) {
        if (verbose)
            fprintf(stderr, "[ngspice-cuDSS] No CUDA GPU detected (%s); falling back to CPU KLU.\n",
                    cudaGetErrorString(ce));
        g_cudss_global_ok = 0;
        return 0;
    }

    int dev_id = cudss_env_int("NGSPICE_CUDSS_DEVICE", 0);
    if (dev_id < 0 || dev_id >= dev_count) dev_id = 0;
    if (cudaSetDevice(dev_id) != cudaSuccess) {
        g_cudss_global_ok = 0;
        return 0;
    }
    if (cudaStreamCreate(&g_cudss_stream) != cudaSuccess) {
        g_cudss_global_ok = 0;
        return 0;
    }
    if (cudssCreate(&g_cudss_handle) != CUDSS_STATUS_SUCCESS) {
        cudaStreamDestroy(g_cudss_stream);
        g_cudss_stream = NULL;
        g_cudss_global_ok = 0;
        return 0;
    }
    cudssSetStream(g_cudss_handle, g_cudss_stream);

    const char *jit_dir = getenv("NGSPICE_CUDSS_JIT_CACHE");
    if (jit_dir && *jit_dir) {
        cudssSetJitCacheDir(g_cudss_handle, jit_dir);
    }

    if (verbose) {
        struct cudaDeviceProp prop;
        int maj = 0, min = 0, pat = 0;
        cudaGetDeviceProperties(&prop, dev_id);
        cudssGetProperty(MAJOR_VERSION, &maj);
        cudssGetProperty(MINOR_VERSION, &min);
        cudssGetProperty(PATCH_LEVEL, &pat);
        fprintf(stderr, "[ngspice-cuDSS] Initialized on GPU %d: %s (SM %d.%d) | cuDSS %d.%d.%d | T1=%d\n",
                dev_id, prop.name, prop.major, prop.minor, maj, min, pat, ngspice_cudss_t1_enabled());
    }

    g_cudss_global_ok = 1;
    return 1;
}

static void cudss_klu_free_gpucap_buffers(CudssKluCtx *ctx)
{
    if (!ctx) return;
    if (ctx->d_cap_pos)    { cudaFree(ctx->d_cap_pos);    ctx->d_cap_pos = NULL; }
    if (ctx->d_cap_neg)    { cudaFree(ctx->d_cap_neg);    ctx->d_cap_neg = NULL; }
    if (ctx->d_cap_val)    { cudaFree(ctx->d_cap_val);    ctx->d_cap_val = NULL; }
    if (ctx->d_b_C)        { cudaFree(ctx->d_b_C);        ctx->d_b_C = NULL; }
    for (int i = 0; i < 8; ++i) {
        if (ctx->d_q_nodal[i]) { cudaFree(ctx->d_q_nodal[i]); ctx->d_q_nodal[i] = NULL; }
        if (ctx->d_cap_q[i])   { cudaFree(ctx->d_cap_q[i]);   ctx->d_cap_q[i] = NULL; }
    }
    for (int i = 0; i < 2; ++i) {
        if (ctx->d_i_nodal[i]) { cudaFree(ctx->d_i_nodal[i]); ctx->d_i_nodal[i] = NULL; }
        if (ctx->d_cap_c[i])   { cudaFree(ctx->d_cap_c[i]);   ctx->d_cap_c[i] = NULL; }
    }
    if (ctx->d_trunc_bmin) { cudaFree(ctx->d_trunc_bmin); ctx->d_trunc_bmin = NULL; }
    if (ctx->d_trunc_out)  { cudaFree(ctx->d_trunc_out);  ctx->d_trunc_out = NULL; }
    if (ctx->h_trunc_out)  { cudaFreeHost(ctx->h_trunc_out); ctx->h_trunc_out = NULL; }
    if (ctx->h_cap_pos)    { free(ctx->h_cap_pos);        ctx->h_cap_pos = NULL; }
    if (ctx->h_cap_neg)    { free(ctx->h_cap_neg);        ctx->h_cap_neg = NULL; }
    if (ctx->h_cap_qidx)   { free(ctx->h_cap_qidx);       ctx->h_cap_qidx = NULL; }
    if (ctx->h_cap_m)      { free(ctx->h_cap_m);          ctx->h_cap_m = NULL; }
    ctx->gpucap_ready = 0;
    ctx->n_caps = 0;
    ctx->gpucap_trunc_blocks = 0;
}

static void cudss_klu_free_mos_gather(CudssKluCtx *ctx)
{
    if (!ctx) return;
    free(ctx->mat_row_ptr);  ctx->mat_row_ptr = NULL;
    free(ctx->mat_src_ptr);  ctx->mat_src_ptr = NULL;
    free(ctx->rhs_nodes);    ctx->rhs_nodes = NULL;
    free(ctx->rhs_row_ptr);  ctx->rhs_row_ptr = NULL;
    free(ctx->rhs_src_ptr);  ctx->rhs_src_ptr = NULL;
    free(ctx->col_csc_to_nl); ctx->col_csc_to_nl = NULL;
    free(ctx->col_mat_tgt);  ctx->col_mat_tgt = NULL;
    free(ctx->col_mat_src);  ctx->col_mat_src = NULL;
    free(ctx->col_rhs_tgt);  ctx->col_rhs_tgt = NULL;
    free(ctx->col_rhs_src);  ctx->col_rhs_src = NULL;
    ctx->mos_gather_ready = 0;
    ctx->mos_gather_has_b4v5 = 0;
    ctx->mos_gather_has_b4 = 0;
    ctx->t1_h_ax_nl_ready = 0;
    ctx->n_mat_terms = 0;
    ctx->n_rhs_nodes = 0;
    ctx->n_rhs_terms = 0;
    ctx->col_mat_cnt = ctx->col_mat_cap = 0;
    ctx->col_rhs_cnt = ctx->col_rhs_cap = 0;
}

static void cudss_klu_free_gmres_buffers(CudssKluCtx *ctx)
{
    if (!ctx) return;
    if (ctx->d_gmres_V)        { cudaFree(ctx->d_gmres_V);        ctx->d_gmres_V = NULL; }
    if (ctx->d_gmres_Z)        { cudaFree(ctx->d_gmres_Z);        ctx->d_gmres_Z = NULL; }
    if (ctx->d_gmres_tol)      { cudaFree(ctx->d_gmres_tol);      ctx->d_gmres_tol = NULL; }
    if (ctx->d_gmres_w)        { cudaFree(ctx->d_gmres_w);        ctx->d_gmres_w = NULL; }
    if (ctx->d_gmres_dots_blk) { cudaFree(ctx->d_gmres_dots_blk); ctx->d_gmres_dots_blk = NULL; }
    if (ctx->d_gmres_h1)       { cudaFree(ctx->d_gmres_h1);       ctx->d_gmres_h1 = NULL; }
    if (ctx->d_gmres_h2)       { cudaFree(ctx->d_gmres_h2);       ctx->d_gmres_h2 = NULL; }
    if (ctx->d_gmres_htot)     { cudaFree(ctx->d_gmres_htot);     ctx->d_gmres_htot = NULL; }
    if (ctx->h_gmres_htot)     { cudaFreeHost(ctx->h_gmres_htot); ctx->h_gmres_htot = NULL; }
    ctx->gmres_ready = 0;
}

static void cudss_klu_free_l2w_buffers(CudssKluCtx *ctx)
{
    if (!ctx) return;
    for (int bi = 0; bi < 8; ++bi) {
        if (ctx->matB_mrhs[bi]) { cudssMatrixDestroy(ctx->matB_mrhs[bi]); ctx->matB_mrhs[bi] = NULL; }
        if (ctx->matX_mrhs[bi]) { cudssMatrixDestroy(ctx->matX_mrhs[bi]); ctx->matX_mrhs[bi] = NULL; }
    }
    if (ctx->d_Y)            { cudaFree(ctx->d_Y);            ctx->d_Y = NULL; }
    if (ctx->d_B_mrhs)       { cudaFree(ctx->d_B_mrhs);       ctx->d_B_mrhs = NULL; }
    if (ctx->d_w_x1)         { cudaFree(ctx->d_w_x1);         ctx->d_w_x1 = NULL; }
    if (ctx->d_w_bank_rows)  { cudaFree(ctx->d_w_bank_rows);  ctx->d_w_bank_rows = NULL; }
    if (ctx->d_w_new_rows)   { cudaFree(ctx->d_w_new_rows);   ctx->d_w_new_rows = NULL; }
    if (ctx->d_w_row_slot)   { cudaFree(ctx->d_w_row_slot);   ctx->d_w_row_slot = NULL; }
    if (ctx->d_w_M)          { cudaFree(ctx->d_w_M);          ctx->d_w_M = NULL; }
    if (ctx->d_w_u)          { cudaFree(ctx->d_w_u);          ctx->d_w_u = NULL; }
    if (ctx->d_w_val)        { cudaFree(ctx->d_w_val);        ctx->d_w_val = NULL; }
    if (ctx->d_w_singular)   { cudaFree(ctx->d_w_singular);   ctx->d_w_singular = NULL; }
    if (ctx->d_res_bad_rows) { cudaFree(ctx->d_res_bad_rows); ctx->d_res_bad_rows = NULL; }
    if (ctx->d_res_bad_cnt)  { cudaFree(ctx->d_res_bad_cnt);  ctx->d_res_bad_cnt = NULL; }
    if (ctx->h_w_new_rows)   { cudaFreeHost(ctx->h_w_new_rows);   ctx->h_w_new_rows = NULL; }
    if (ctx->h_res_bad_rows) { cudaFreeHost(ctx->h_res_bad_rows); ctx->h_res_bad_rows = NULL; }
    if (ctx->h_nl_row)       { free(ctx->h_nl_row);       ctx->h_nl_row = NULL; }
    if (ctx->h_w_bank_gen)   { free(ctx->h_w_bank_gen);   ctx->h_w_bank_gen = NULL; }
    if (ctx->h_w_iter_gen)   { free(ctx->h_w_iter_gen);   ctx->h_w_iter_gen = NULL; }
    if (ctx->h_w_run_gen)    { free(ctx->h_w_run_gen);    ctx->h_w_run_gen = NULL; }
    if (ctx->h_w_run_rows)   { free(ctx->h_w_run_rows);   ctx->h_w_run_rows = NULL; }
    ctx->l2w_ready = 0;
    ctx->l2w_r_bank = 0;
    ctx->l2w_cum_extra_eq = 0.0;
    ctx->l2w_pending_mode = 0;
    ctx->l2w_pending_knew = 0;
    ctx->l2w_pending_bucket = -1;
    ctx->l2w_precomp_valid = 0;
}

static void cudss_klu_free_trannoise_buffers(CudssKluCtx *ctx)
{
    if (!ctx) return;
    if (ctx->d_tn_r_pos)   { cudaFree(ctx->d_tn_r_pos);   ctx->d_tn_r_pos = NULL; }
    if (ctx->d_tn_r_neg)   { cudaFree(ctx->d_tn_r_neg);   ctx->d_tn_r_neg = NULL; }
    if (ctx->d_tn_r_id)    { cudaFree(ctx->d_tn_r_id);    ctx->d_tn_r_id = NULL; }
    if (ctx->d_tn_r_sigma) { cudaFree(ctx->d_tn_r_sigma); ctx->d_tn_r_sigma = NULL; }
    if (ctx->d_b_TN)       { cudaFree(ctx->d_b_TN);       ctx->d_b_TN = NULL; }
    ctx->tn_ready = 0;
    ctx->n_tn_res = 0;
    ctx->tn_cache_valid = 0;
}

static void cudss_klu_free_t1_buffers(CudssKluCtx *ctx)
{
    if (!ctx) return;
    cudss_klu_free_gpucap_buffers(ctx);
    cudss_klu_free_trannoise_buffers(ctx);
    cudss_klu_free_mos_gather(ctx);
    cudss_klu_free_gmres_buffers(ctx);
    cudss_klu_free_l2w_buffers(ctx);
    if (ctx->d_Ax_Gconst) { cudaFree(ctx->d_Ax_Gconst); ctx->d_Ax_Gconst = NULL; }
    if (ctx->d_Ax_Clin)   { cudaFree(ctx->d_Ax_Clin);   ctx->d_Ax_Clin = NULL; }
    if (ctx->d_nl_idx)    { cudaFree(ctx->d_nl_idx);    ctx->d_nl_idx = NULL; }
    if (ctx->d_Ax_NL)     { cudaFree(ctx->d_Ax_NL);     ctx->d_Ax_NL = NULL; }
    if (ctx->d_diag_idx)  { cudaFree(ctx->d_diag_idx);  ctx->d_diag_idx = NULL; }
    if (ctx->h_Ax_NL)     { cudaFreeHost(ctx->h_Ax_NL); ctx->h_Ax_NL = NULL; }
    if (ctx->h_nl_idx)    { free(ctx->h_nl_idx);        ctx->h_nl_idx = NULL; }
    if (ctx->h_nl_is_other)  { free(ctx->h_nl_is_other);  ctx->h_nl_is_other = NULL; }
    if (ctx->h_nl_other_csc) { free(ctx->h_nl_other_csc); ctx->h_nl_other_csc = NULL; }
    if (ctx->d_nl_csr_row)   { cudaFree(ctx->d_nl_csr_row); ctx->d_nl_csr_row = NULL; }
    if (ctx->d_nl_csr_col)   { cudaFree(ctx->d_nl_csr_col); ctx->d_nl_csr_col = NULL; }
    if (ctx->d_nl_csr_nlk)   { cudaFree(ctx->d_nl_csr_nlk); ctx->d_nl_csr_nlk = NULL; }
    if (ctx->d_Ax_NL_fac)    { cudaFree(ctx->d_Ax_NL_fac);  ctx->d_Ax_NL_fac = NULL; }
    if (ctx->h_Ax_NL_fac)    { cudaFreeHost(ctx->h_Ax_NL_fac); ctx->h_Ax_NL_fac = NULL; }
    if (ctx->h_nl_gdiag)     { free(ctx->h_nl_gdiag);       ctx->h_nl_gdiag = NULL; }
    if (ctx->h_nl_cdiag)     { free(ctx->h_nl_cdiag);       ctx->h_nl_cdiag = NULL; }
    if (ctx->h_nl_col_old)   { free(ctx->h_nl_col_old);     ctx->h_nl_col_old = NULL; }
    if (ctx->h_v_fac)        { free(ctx->h_v_fac);          ctx->h_v_fac = NULL; }
    if (ctx->h_v_prev_iter)  { free(ctx->h_v_prev_iter);    ctx->h_v_prev_iter = NULL; }
    if (ctx->h_v_next_iter)  { free(ctx->h_v_next_iter);    ctx->h_v_next_iter = NULL; }
    if (ctx->h_nl_act_cols)  { free(ctx->h_nl_act_cols);    ctx->h_nl_act_cols = NULL; }
    ctx->n_nl_act_cols = 0;
    ctx->h_v_fac_size = 0;
    ctx->h_v_prev_iter_valid = 0;
    if (ctx->h_x_prev)       { cudaFreeHost(ctx->h_x_prev); ctx->h_x_prev = NULL; }
    if (ctx->d_chord_bres)   { cudaFree(ctx->d_chord_bres); ctx->d_chord_bres = NULL; }
    if (ctx->d_chord_bdv)    { cudaFree(ctx->d_chord_bdv);  ctx->d_chord_bdv = NULL; }
    if (ctx->d_chord_bb2)    { cudaFree(ctx->d_chord_bb2);  ctx->d_chord_bb2 = NULL; }
    if (ctx->d_gmres_rhs)    { cudaFree(ctx->d_gmres_rhs);  ctx->d_gmres_rhs = NULL; }
    if (ctx->d_is_volt)      { cudaFree(ctx->d_is_volt);    ctx->d_is_volt = NULL; }
    ctx->chord_j_precomp_valid = 0;
    ctx->chord_j_precomp_nbad = 0;
    ctx->d_x_prev_ready = 0;
    ctx->chord_res_blocks = 0;
    ctx->chord_ready = 0;
    ctx->gmres_ready = 0;
    ctx->gmres_cum_extra = 0;
    ctx->gmres_prev_m = 0;
    ctx->pending_gmres_reason = 0;
    ctx->chord_fac_valid = 0;
    ctx->pending_chord_solve = 0;
    ctx->t1_gpu_ready = 0;
    ctx->nnz_nl = 0;
    ctx->nnz_nl_other = 0;
    ctx->n_diag = 0;
    ctx->t1_lin_preassembled = 0;
}

static double cudss_gmres_est_ratio(const CudssKluCtx *ctx)
{
    double r;
    if (ctx->ema_refac_ms > 0.0 && ctx->ema_solve_ms > 0.0) {
        r = ctx->ema_refac_ms / (ctx->ema_solve_ms + 0.015);
    } else {
        r = 2.5 + (double) ctx->lu_nnz / 300000.0;
    }
    if (r < 2.0) r = 2.0;
    if (r > 30.0) r = 30.0;
    return r;
}

static int cudss_gmres_k_bad_limit(const CudssKluCtx *ctx)
{
    if (ctx->gmres_k_bad_user >= 0) {
        return (ctx->gmres_k_bad_user > 1000000) ? 1000000 : ctx->gmres_k_bad_user;
    }
    double r = cudss_gmres_est_ratio(ctx);
    /* Break-even math: jtol-bypass requires R >= 7.0 (high-fill PEX / DSM);
     * for low-R circuits (R < 7, e.g. SAR lu=460k-740k), keep k_bad=0 so global
     * switching goes straight to fast async Refactor without wasted fallback solves! */
    if (ctx->gmres_bypass_en == 0 || (ctx->gmres_bypass_en < 0 && r < 7.0)) {
        return 0;
    }
    double mult = (r >= 14.0) ? 60.0 : ((ctx->preset_id >= 2) ? 32.0 : 28.0);
    int lim = (int) (mult * r);
    if (r >= 10.0 && ctx->nnz_nl <= 4096 && lim < ctx->nnz_nl) {
        /* High-fill passive PEX with compact active block: let Krylov cover full NL block */
        lim = ctx->nnz_nl;
    }
    if (lim < 64) lim = 64;
    if (lim > 2048) lim = 2048;
    return lim;
}

static int cudss_gmres_m_max(const CudssKluCtx *ctx, int is_rescue)
{
    if (ctx->gmres_max_user < 0) return 0; /* -1: skip GMRES loop, direct in-place fallback only */
    if (ctx->gmres_max_user > 0) {
        int u = ctx->gmres_max_user;
        if (u > 6) u = 6;
        return u;
    }
    double r = cudss_gmres_est_ratio(ctx);
    /* v0.9: For R < 6.0 (e.g. low-fill SAR), m=2 GMRES rescue has ~40% fail rate and is
     * net-negative vs direct zero-CKTload In-Place GPU Refactor+Solve; return 0 for direct polish. */
    if (is_rescue && r < 6.0) return 0;
    double frac = is_rescue ? 0.55 : 0.45;
    int m = (int) floor(frac * r);
    if (m < 1) m = 1;
    if (r >= 14.0) {
        if (m > 6) m = 6;
    } else {
        if (m > 5) m = 5;
    }
    return m;
}

static const int k_l2w_buckets[8] = { 2, 4, 8, 12, 16, 24, 32, 48 };

static int cudss_l2w_pick_bucket(const CudssKluCtx *ctx, int nrhs)
{
    if (!ctx || !ctx->l2w_ready || nrhs <= 1) return -1;
    for (int b = 0; b < 8; ++b) {
        if (k_l2w_buckets[b] > ctx->l2w_b_max_alloc) break;
        if (k_l2w_buckets[b] >= nrhs && ctx->matB_mrhs[b] && ctx->matX_mrhs[b]) return b;
    }
    return -1;
}

static int cudss_l2w_r_cap(const CudssKluCtx *ctx)
{
    if (!ctx || !ctx->l2w_ready || ctx->l2w_en <= 0) return 0;
    if (ctx->l2w_rcap_user > 0) {
        int u = ctx->l2w_rcap_user;
        return (u > ctx->l2w_r_cap_alloc) ? ctx->l2w_r_cap_alloc : u;
    }
    double r = cudss_gmres_est_ratio(ctx);
    if (r < 2.2) return 0;
    int cap = (r < 3.5) ? 24 : ((r < 8.0) ? 32 : 48);
    if (cap > ctx->l2w_r_cap_alloc) cap = ctx->l2w_r_cap_alloc;
    return cap;
}

static int cudss_l2w_k_new_max(const CudssKluCtx *ctx, int is_exact)
{
    if (!ctx || !ctx->l2w_ready || ctx->l2w_en <= 0) return 0;
    if (ctx->l2w_kmax_user > 0) {
        int u = ctx->l2w_kmax_user;
        int lim = ctx->l2w_b_max_alloc - 1;
        return (u > lim) ? lim : u;
    }
    double r = cudss_gmres_est_ratio(ctx);
    int km = 0;
    if (r < 2.2) return 0;
    else if (r < 3.5) km = is_exact ? 3 : 7;
    else if (r < 6.5) km = is_exact ? 7 : 11;
    else if (r < 11.0) km = 15;
    else km = 23;
    if (km > ctx->l2w_b_max_alloc - 1) km = ctx->l2w_b_max_alloc - 1;
    return km;
}

static double cudss_l2w_bucket_extra_eq(int B)
{
    if (B <= 1) return 0.10;
    if (B <= 2) return 0.25;
    if (B <= 4) return 0.45;
    if (B <= 8) return 0.90;
    if (B <= 12) return 1.35;
    if (B <= 16) return 1.85;
    if (B <= 24) return 2.55;
    if (B <= 32) return 3.40;
    return 5.00;
}

static void cudss_l2w_reset_bank(CudssKluCtx *ctx)
{
    if (!ctx || !ctx->l2w_ready) return;
    if (ctx->l2w_r_bank > 0 && ctx->d_w_bank_rows && ctx->d_w_row_slot) {
        cudss_t1_woodbury_clear_slots_gpu(ctx->n, ctx->l2w_r_bank, ctx->d_w_bank_rows, ctx->d_w_row_slot, g_cudss_stream);
    }
    ctx->l2w_r_bank = 0;
    ctx->l2w_cum_extra_eq = 0.0;
    ctx->l2w_bank_gen++;
    if (ctx->l2w_bank_gen == 0) {
        if (ctx->h_w_bank_gen) memset(ctx->h_w_bank_gen, 0, (size_t) ctx->n * sizeof(uint32_t));
        ctx->l2w_bank_gen = 1;
    }
}

static uint32_t cudss_l2w_next_iter_gen(CudssKluCtx *ctx)
{
    ctx->l2w_iter_gen++;
    if (ctx->l2w_iter_gen == 0) {
        if (ctx->h_w_iter_gen) memset(ctx->h_w_iter_gen, 0, (size_t) ctx->n * sizeof(uint32_t));
        if (ctx->h_w_run_gen)  memset(ctx->h_w_run_gen,  0, (size_t) ctx->n * sizeof(uint32_t));
        ctx->l2w_iter_gen = 1;
    }
    return ctx->l2w_iter_gen;
}

static void cudss_klu_destroy(KLUmatrix *km)
{
    if (!km || !km->CUDSSctx)
        return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;

    if (ctx->verbose) {
        fprintf(stderr,
                "[ngspice-cuDSS] Destroy: N=%d, nnz=%d, lu_nnz=%lld | "
                "analysis=%lld, factor=%lld, refactor=%lld (T1_fast=%lld), solve=%lld, singular=%lld | "
                "T1_async=%d, nnz_nl=%d (%.1f%%), L0_gpucap=(caps=%d, rhs=%lld, commit=%lld, trunc=%lld)\n",
                ctx->n, ctx->nz, (long long) ctx->lu_nnz,
                ctx->n_analysis, ctx->n_factor, ctx->n_refactor, ctx->n_t1_fast_refac,
                ctx->n_solve, ctx->n_singular, ctx->t1_async_fused, ctx->nnz_nl,
                ctx->nz > 0 ? 100.0 * (double) ctx->nnz_nl / (double) ctx->nz : 0.0,
                ctx->n_caps, ctx->n_gpucap_rhs, ctx->n_gpucap_commit, ctx->n_gpucap_trunc);
        if (ctx->chord_mode > 0 || ctx->gmres_en > 0) {
            long long tot_tr = ctx->n_refactor + ctx->n_chord_skip;
            fprintf(stderr,
                    "[ngspice-cuDSS L2-A Chord] mode=%d | skipped=%lld/%lld (%.1f%%) | res_gate_hits=%lld | "
                    "refac_triggers=(jtol=%lld, ag0=%lld, stall=%lld, streak=%lld)\n",
                    ctx->chord_mode, ctx->n_chord_skip, tot_tr,
                    tot_tr > 0 ? 100.0 * (double) ctx->n_chord_skip / (double) tot_tr : 0.0,
                    ctx->n_chord_res_fail,
                    ctx->n_chord_refac_jtol, ctx->n_chord_refac_ag0,
                    ctx->n_chord_refac_stall, ctx->n_chord_refac_streak);
        }
        if (ctx->gmres_en > 0) {
            fprintf(stderr,
                    "[ngspice-cuDSS L2-K GMRES] exact=%d | calls=%lld, ok=%lld (%.1f%%), fallback=%lld | "
                    "extra_solves=%lld (avg=%.2f) | rescue=%lld/%lld, bypass=%lld/%lld, exact_m0=%lld | R_est=%.2fx\n",
                    ctx->gmres_exact_mode, ctx->n_gmres_calls, ctx->n_gmres_ok,
                    ctx->n_gmres_calls > 0 ? 100.0 * (double) ctx->n_gmres_ok / (double) ctx->n_gmres_calls : 0.0,
                    ctx->n_gmres_fallback, ctx->n_gmres_solves,
                    ctx->n_gmres_calls > 0 ? (double) ctx->n_gmres_solves / (double) ctx->n_gmres_calls : 0.0,
                    ctx->n_gmres_rescue_ok, ctx->n_gmres_rescue,
                    ctx->n_gmres_bypass_ok, ctx->n_gmres_jtol_bypass,
                    ctx->n_gmres_exact_m0,
                    cudss_gmres_est_ratio(ctx));
        }
        if (ctx->l2w_en > 0 && ctx->l2w_ready) {
            fprintf(stderr,
                    "[ngspice-cuDSS L2-W Woodbury] calls=%lld (cached=%lld, mrhs=%lld), ok=%lld (%.1f%%), "
                    "expand=%lld/%lld, fallback=%lld | rows_added=%lld (max_bank=%d) | R_est=%.2fx\n",
                    ctx->n_l2w_calls, ctx->n_l2w_cached, ctx->n_l2w_mrhs,
                    ctx->n_l2w_ok,
                    ctx->n_l2w_calls > 0 ? 100.0 * (double) ctx->n_l2w_ok / (double) ctx->n_l2w_calls : 0.0,
                    ctx->n_l2w_expand_ok, ctx->n_l2w_expand,
                    ctx->n_l2w_fallback, ctx->n_l2w_rows_added, ctx->l2w_max_bank,
                    cudss_gmres_est_ratio(ctx));
        }
    }
    if (ctx->n_tn_evals > 0 && ctx->verbose) {
        fprintf(stderr,
                "[ngspice-cuDSS Trannoise] GPU PEX resistors=%d, timepoint_evals=%lld\n",
                ctx->n_tn_res, ctx->n_tn_evals);
    }
    if (ctx->profile_gpu && ctx->prof_iters > 0) {
        double n_it = (double) ctx->prof_iters;
        double tot_ms = ctx->prof_asm_ms + ctx->prof_refac_ms + ctx->prof_b_ms + ctx->prof_solve_ms + ctx->prof_d2h_ms;
        fprintf(stderr,
                "[ngspice-cuDSS GPU Profile] iters=%lld | total_gpu=%.2fs (%.3f ms/it): "
                "asm=%.2fs (%.3fms) | refac=%.2fs (%.3fms, %.1f%%) | H2Db=%.2fs (%.3fms) | "
                "solve=%.2fs (%.3fms, %.1f%%) | D2Hx=%.2fs (%.3fms)\n",
                ctx->prof_iters, tot_ms * 1e-3, tot_ms / n_it,
                ctx->prof_asm_ms * 1e-3, ctx->prof_asm_ms / n_it,
                ctx->prof_refac_ms * 1e-3, ctx->prof_refac_ms / n_it, 100.0 * ctx->prof_refac_ms / (tot_ms > 0 ? tot_ms : 1.0),
                ctx->prof_b_ms * 1e-3, ctx->prof_b_ms / n_it,
                ctx->prof_solve_ms * 1e-3, ctx->prof_solve_ms / n_it, 100.0 * ctx->prof_solve_ms / (tot_ms > 0 ? tot_ms : 1.0),
                ctx->prof_d2h_ms * 1e-3, ctx->prof_d2h_ms / n_it);
    }

    if (g_cudss_stream)
        cudaStreamSynchronize(g_cudss_stream);

    if (ctx->ev_t0) cudaEventDestroy(ctx->ev_t0);
    if (ctx->ev_t1) cudaEventDestroy(ctx->ev_t1);
    if (ctx->ev_t2) cudaEventDestroy(ctx->ev_t2);
    if (ctx->ev_t3) cudaEventDestroy(ctx->ev_t3);
    if (ctx->ev_t4) cudaEventDestroy(ctx->ev_t4);
    if (ctx->ev_t5) cudaEventDestroy(ctx->ev_t5);
    if (ctx->ev_cal0) cudaEventDestroy(ctx->ev_cal0);
    if (ctx->ev_cal1) cudaEventDestroy(ctx->ev_cal1);

    cudss_klu_free_t1_buffers(ctx);

    if (ctx->matA) cudssMatrixDestroy(ctx->matA);
    if (ctx->matB) cudssMatrixDestroy(ctx->matB);
    if (ctx->matX) cudssMatrixDestroy(ctx->matX);
    if (ctx->data && g_cudss_handle) cudssDataDestroy(g_cudss_handle, ctx->data);
    if (ctx->config) cudssConfigDestroy(ctx->config);

    if (ctx->d_Ap) cudaFree(ctx->d_Ap);
    if (ctx->d_Ai) cudaFree(ctx->d_Ai);
    if (ctx->d_Ax) cudaFree(ctx->d_Ax);
    if (ctx->d_b)  cudaFree(ctx->d_b);
    if (ctx->d_x)  cudaFree(ctx->d_x);
    if (ctx->d_x_prev) cudaFree(ctx->d_x_prev);
    if (ctx->d_niconv_bnc) cudaFree(ctx->d_niconv_bnc);
    if (ctx->d_chord_stats) cudaFree(ctx->d_chord_stats);
    if (ctx->h_chord_stats) cudaFreeHost(ctx->h_chord_stats);

    if (ctx->reg_Ax) cudaHostUnregister(ctx->reg_Ax);
    if (ctx->reg_Interm) cudaHostUnregister(ctx->reg_Interm);
    if (ctx->reg_rhs0) cudaHostUnregister(ctx->reg_rhs0);
    if (ctx->reg_rhs1) cudaHostUnregister(ctx->reg_rhs1);

    free(ctx);
    km->CUDSSctx = NULL;
}

static int cudss_klu_analyze(KLUmatrix *km)
{
    int verbose = cudss_env_int("NGSPICE_CUDSS_VERBOSE", 1);
    int min_n   = cudss_env_int("NGSPICE_CUDSS_MIN_N", 5000);

    if (!km || km->KLUmatrixN == 0 || km->KLUmatrixNZ == 0)
        return -1;
    if (!cudss_env_int("NGSPICE_CUDSS", 1) || (int) km->KLUmatrixN < min_n) {
        if (km->CUDSSctx != NULL)
            cudss_klu_destroy(km);
        return -1;
    }
    if (km->CUDSSctx != NULL) {
        CudssKluCtx *existing = (CudssKluCtx *) km->CUDSSctx;
        if (existing->analyzed) return 0;
        cudss_klu_destroy(km);
    }
    if (!cudss_ensure_global_init(verbose))
        return -1;

    CudssKluCtx *ctx = (CudssKluCtx *) calloc(1, sizeof(CudssKluCtx));
    if (!ctx) return -1;

    ctx->n = (int) km->KLUmatrixN;
    ctx->nz = (int) km->KLUmatrixNZ;
    ctx->verbose = verbose;
    ctx->profile_gpu = cudss_env_int("NGSPICE_CUDSS_PROFILE", 0);
    ctx->ir_steps = cudss_env_int("NGSPICE_CUDSS_IR", 0);
    ctx->check_res = cudss_env_int("NGSPICE_CUDSS_CHECK_RES", 0);
    ctx->match_alg = cudss_env_int("NGSPICE_CUDSS_MATCH", -1);
    ctx->force_nonsym_match = cudss_env_int("NGSPICE_CUDSS_FORCE_MATCH", 1);
    ctx->use_transpose_solve = cudss_env_int("NGSPICE_CUDSS_TRANSPOSE", 1);
    ctx->t1_async_fused = (ngspice_cudss_t1_enabled() && !ctx->check_res)
                          ? cudss_env_int("NGSPICE_CUDSS_ASYNC", 1)
                          : 0;
    const int preset = ngspice_cudss_preset();
    ctx->preset_id = preset;
    ctx->chord_mode = (ngspice_cudss_t1_enabled() && !ctx->check_res && ctx->ir_steps == 0)
                      ? cudss_env_int("NGSPICE_CUDSS_CHORD", (preset == 0) ? 0 : 2)
                      : 0;
    if (ctx->chord_mode < 0) ctx->chord_mode = 0;
    if (ctx->chord_mode > 2) ctx->chord_mode = 2;
    ctx->gmres_en   = (ngspice_cudss_t1_enabled() && !ctx->check_res && ctx->ir_steps == 0)
                      ? cudss_env_int("NGSPICE_CUDSS_GMRES", 1)
                      : 0;
    ctx->l2w_en     = (ngspice_cudss_t1_enabled() && !ctx->check_res && ctx->ir_steps == 0)
                      ? cudss_env_int("NGSPICE_CUDSS_WOODBURY", 1)
                      : 0;
    ctx->l2w_rcap_user     = cudss_env_int("NGSPICE_CUDSS_WOODBURY_RCAP", 0);
    ctx->l2w_kmax_user     = cudss_env_int("NGSPICE_CUDSS_WOODBURY_KMAX", 0);
    ctx->gmres_exact_mode  = (ctx->chord_mode == 0 && (ctx->gmres_en > 0 || ctx->l2w_en > 0)) ? 1 : 0;
    ctx->gmres_max_user    = cudss_env_int("NGSPICE_CUDSS_GMRES_MAX", 0);
    ctx->gmres_k_bad_user  = cudss_env_int("NGSPICE_CUDSS_GMRES_KBAD", -1);
    ctx->gmres_bypass_en   = cudss_env_int("NGSPICE_CUDSS_GMRES_BYPASS", -1);
    ctx->gmres_exact_rtol  = cudss_env_double("NGSPICE_CUDSS_GMRES_EXACT_RTOL", 0.01);
    if (ctx->gmres_exact_rtol <= 0.0) ctx->gmres_exact_rtol = 0.01;
    ctx->gmres_stall_ratio = cudss_env_double("NGSPICE_CUDSS_GMRES_STALL", 0.70);
    ctx->chord_jtol       = cudss_env_double("NGSPICE_CUDSS_CHORD_JTOL", (preset >= 2) ? 0.80 : 0.60);
    ctx->chord_jfloor     = cudss_env_double("NGSPICE_CUDSS_CHORD_JFLOOR", 3.0e-5);
    ctx->chord_dtol       = cudss_env_double("NGSPICE_CUDSS_CHORD_DTOL", 0.0);
    ctx->chord_vtol       = cudss_env_double("NGSPICE_CUDSS_CHORD_VTOL", (preset >= 2) ? 5.0e-7 : 1.0e-7);
    ctx->chord_vtol1      = cudss_env_double("NGSPICE_CUDSS_CHORD_VTOL1", (preset >= 2) ? 5.0e-8 : 1.0e-8);
    ctx->chord_stall_res  = cudss_env_double("NGSPICE_CUDSS_CHORD_STALL_RES", 100.0);
    ctx->chord_it1_res    = cudss_env_double("NGSPICE_CUDSS_CHORD_IT1_RES", 0.0);
    ctx->chord_rtol       = cudss_env_double("NGSPICE_CUDSS_CHORD_RTOL", 1.0);
    {
        const char *ag_env = getenv("NGSPICE_CUDSS_CHORD_AG0TOL");
        ctx->chord_ag0_tol_user = (ag_env && ag_env[0] != '\0') ? 1 : 0;
        ctx->chord_ag0_tol = ctx->chord_ag0_tol_user ? atof(ag_env) : ((preset >= 2) ? 0.80 : 0.50);
    }
    ctx->chord_max_streak = cudss_env_int("NGSPICE_CUDSS_CHORD_MAX",
                                          (ctx->l2w_en > 0) ? ((preset >= 2) ? 28 : 24) : ((preset >= 2) ? 16 : 12));
    ctx->chord_max_iterno = cudss_env_int("NGSPICE_CUDSS_CHORD_MAXIT", 8);
    ctx->gather_omp_min   = cudss_env_int("NGSPICE_T1_GATHER_OMP_MIN", 32768);
    ctx->gpu_niconv_en    = cudss_env_int("NGSPICE_CUDSS_GPU_NICONV", 1);
    ctx->chord_prev_dv    = 1.0e30;
    ctx->chord_prev_res   = 1.0e30;

    ctx->reord_alg = CUDSS_REORDERING_ALG_DEFAULT;
    const char *alg_env = getenv("NGSPICE_CUDSS_ALG");
    if (alg_env) {
        if (strcmp(alg_env, "amd") == 0 || strcmp(alg_env, "AMD") == 0)
            ctx->reord_alg = CUDSS_REORDERING_ALG_AMD;
        else if (strcmp(alg_env, "nd") == 0 || strcmp(alg_env, "ND") == 0)
            ctx->reord_alg = CUDSS_REORDERING_ALG_NESTED_DISSECTION;
        else if (strcmp(alg_env, "btf") == 0 || strcmp(alg_env, "BTF") == 0)
            ctx->reord_alg = CUDSS_REORDERING_ALG_BTF_COLAMD;
        else if (strcmp(alg_env, "colamd") == 0 || strcmp(alg_env, "COLAMD") == 0)
            ctx->reord_alg = CUDSS_REORDERING_ALG_COLAMD;
    }

    if (cudssConfigCreate(&ctx->config) != CUDSS_STATUS_SUCCESS ||
        cudssDataCreate(g_cudss_handle, &ctx->data) != CUDSS_STATUS_SUCCESS) {
        km->CUDSSctx = ctx;
        cudss_klu_destroy(km);
        return -1;
    }

    cudssConfigSet(ctx->config, CUDSS_CONFIG_REORDERING_ALG, &ctx->reord_alg, sizeof(ctx->reord_alg));
    if (ctx->match_alg >= 0) {
        cudssMatchingAlg_t malg = (cudssMatchingAlg_t) ctx->match_alg;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_MATCHING_ALG, &malg, sizeof(malg));
    }
    if (ctx->force_nonsym_match >= 0) {
        int fm = ctx->force_nonsym_match;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_FORCE_NONSYMMETRIC_MATCHING, &fm, sizeof(fm));
    }
    if (ctx->use_transpose_solve) {
        cudssSolveMode_t smode = CUDSS_SOLVE_MODE_TRANSPOSE;
        if (cudssConfigSet(ctx->config, CUDSS_CONFIG_SOLVE_MODE, &smode, sizeof(smode)) != CUDSS_STATUS_SUCCESS) {
            km->CUDSSctx = ctx;
            cudss_klu_destroy(km);
            return -1;
        }
    }
    if (ctx->ir_steps > 0) {
        cudssConfigSet(ctx->config, CUDSS_CONFIG_IR_N_STEPS, &ctx->ir_steps, sizeof(ctx->ir_steps));
    }
    int piv_type_env = cudss_env_int("NGSPICE_CUDSS_PIVOT_TYPE", -1);
    ctx->pivot_type = (piv_type_env >= 0) ? piv_type_env : ((preset >= 1) ? 1 : 0);
    if (ctx->pivot_type > 0 || piv_type_env >= 0) {
        cudssPivotType_t pt = (cudssPivotType_t) ctx->pivot_type;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_TYPE, &pt, sizeof(pt));
    }
    /* When PIVOT_NONE (1) is active, default STATIC_EPS=0 so near-zero unpivoted diagonals
     * trigger our automatic CUDSS_PIVOT_AUTO recovery latch instead of silent 1e-15 clamping. */
    ctx->static_eps_user = cudss_env_int("NGSPICE_CUDSS_STATIC_EPS", -1);
    if ((ctx->static_eps_user >= 0) ? ctx->static_eps_user : ((ctx->pivot_type == 1) ? 0 : 1)) {
        cudssPivotEpsilonAlg_t ealg = CUDSS_PIVOT_EPSILON_ALG_STATIC;
        double eps = 1e-15;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON_ALG, &ealg, sizeof(ealg));
        cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON, &eps, sizeof(eps));
    }
    if (cudss_env_int("NGSPICE_CUDSS_DET", 0)) {
        int det = 1;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_DETERMINISTIC_MODE, &det, sizeof(det));
    }
    int sp_env = cudss_env_int("NGSPICE_CUDSS_SUPERPANELS", -1);
    if (sp_env >= 0) {
        cudssConfigSet(ctx->config, CUDSS_CONFIG_USE_SUPERPANELS, &sp_env, sizeof(sp_env));
    }
    int nd_lvl = -1;
    {
        const char *nd_env = getenv("NGSPICE_CUDSS_ND_LEVELS");
        if (nd_env && nd_env[0] != '\0' &&
            strcmp(nd_env, "auto") != 0 && strcmp(nd_env, "AUTO") != 0) {
            nd_lvl = atoi(nd_env);
        }
    }
    if (nd_lvl < 0 &&
        (ctx->reord_alg == CUDSS_REORDERING_ALG_DEFAULT ||
         ctx->reord_alg == CUDSS_REORDERING_ALG_NESTED_DISSECTION) &&
        ctx->n >= 15000 && ctx->n <= 100000) {
        /* Empirically optimal ND depth: 11 for 15k-45k (avoids 9-row leaf over-partitioning), 12 for 45k-100k */
        nd_lvl = (ctx->n < 45000) ? 11 : 12;
    }
    if (nd_lvl > 0) {
        cudssConfigSet(ctx->config, CUDSS_CONFIG_ND_NLEVELS, &nd_lvl, sizeof(nd_lvl));
    }
    int hyb_exec = cudss_env_int("NGSPICE_CUDSS_HYBRID_EXEC", 0);
    if (hyb_exec > 0) {
        cudssConfigSet(ctx->config, CUDSS_CONFIG_HYBRID_EXECUTE_MODE, &hyb_exec, sizeof(hyb_exec));
    }
    int hyb_mem = cudss_env_int("NGSPICE_CUDSS_HYBRID_MEM", 0);
    long long hyb_mb = (long long) cudss_env_int("NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB", 0);
    if (hyb_mem > 0) {
        int hyb_mode = 1;
        /* cuDSS 1.0 Hybrid Memory Mode requires compatible reordering (DEFAULT/AMD/ND, not COLAMD/BTF_COLAMD) */
        if (ctx->reord_alg == CUDSS_REORDERING_ALG_COLAMD ||
            ctx->reord_alg == CUDSS_REORDERING_ALG_BTF_COLAMD) {
            ctx->reord_alg = CUDSS_REORDERING_ALG_DEFAULT;
            cudssConfigSet(ctx->config, CUDSS_CONFIG_REORDERING_ALG, &ctx->reord_alg, sizeof(ctx->reord_alg));
            if (verbose)
                fprintf(stderr, "[ngspice-cuDSS] Hybrid memory mode: overriding COLAMD reordering -> DEFAULT.\n");
        }
        if (cudssConfigSet(ctx->config, CUDSS_CONFIG_HYBRID_MEMORY_MODE, &hyb_mode, sizeof(hyb_mode)) != CUDSS_STATUS_SUCCESS) {
            if (verbose)
                fprintf(stderr, "[ngspice-cuDSS] Warning: CUDSS_CONFIG_HYBRID_MEMORY_MODE rejected by cuDSS.\n");
            hyb_mem = 0;
        }
    }
    int host_nt = cudss_env_int("NGSPICE_CUDSS_HOST_NTHREADS", 0);
    if (host_nt > 0) {
        cudssConfigSet(ctx->config, CUDSS_CONFIG_HOST_NTHREADS, &host_nt, sizeof(host_nt));
    }
    int fac_alg_env = cudss_env_int("NGSPICE_CUDSS_FAC_ALG", -1);
    ctx->fac_alg_user = fac_alg_env;
    /* MULTIBLOCK cuts refactor time by ~3-13% on medium/high-fill PEX (nz >= 180k) with PIVOT_NONE,
     * while smaller sparse matrices (nz < 180k) stay faster on cuDSS DEFAULT factorization.
     * Note: cuDSS 1.0 forbids HYBRID_MEMORY_MODE + MULTIBLOCK, so suppress MULTIBLOCK when hyb_mem > 0. */
    int fac_alg_sel = (fac_alg_env >= 0) ? fac_alg_env
                                         : ((hyb_mem <= 0 && ctx->pivot_type == 1 && ctx->nz >= 180000) ? (int) CUDSS_FACTORIZATION_ALG_MULTIBLOCK : -1);
    if (hyb_mem > 0 && fac_alg_sel == (int) CUDSS_FACTORIZATION_ALG_MULTIBLOCK) {
        if (verbose)
            fprintf(stderr, "[ngspice-cuDSS] Hybrid memory mode: overriding MULTIBLOCK factorization -> DEFAULT.\n");
        fac_alg_sel = -1;
    }
    if (fac_alg_sel >= 0) {
        cudssFactorizationAlg_t falg = (cudssFactorizationAlg_t) fac_alg_sel;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_FACTORIZATION_ALG, &falg, sizeof(falg));
    }
    int sol_alg_env = cudss_env_int("NGSPICE_CUDSS_SOLVE_ALG", -1);
    if (sol_alg_env >= 0) {
        cudssSolveAlg_t salg = (cudssSolveAlg_t) sol_alg_env;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_SOLVE_ALG, &salg, sizeof(salg));
    }
    int nd_ubf = cudss_env_int("NGSPICE_CUDSS_ND_UBFACTOR", -1);
    if (nd_ubf > 0) {
        cudssConfigSet(ctx->config, CUDSS_CONFIG_ND_UBFACTOR, &nd_ubf, sizeof(nd_ubf));
    }
    int dc_env = cudss_env_int("NGSPICE_CUDSS_DOWNCAST", 0);
    if (dc_env > 0) {
        cudssDowncastFactorsMode_t dcm = (cudssDowncastFactorsMode_t) dc_env;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_DOWNCAST_FACTORS, &dcm, sizeof(dcm));
    }
    int emul_bits = cudss_env_int("NGSPICE_CUDSS_EMUL_BITS", 0);
    if (emul_bits > 0) {
        cudssConfigSet(ctx->config, CUDSS_CONFIG_EMULATION_MANTISSA_BIT_COUNT, &emul_bits, sizeof(emul_bits));
    }
    if (ctx->profile_gpu) {
        cudaEventCreate(&ctx->ev_t0);
        cudaEventCreate(&ctx->ev_t1);
        cudaEventCreate(&ctx->ev_t2);
        cudaEventCreate(&ctx->ev_t3);
        cudaEventCreate(&ctx->ev_t4);
        cudaEventCreate(&ctx->ev_t5);
    }
    if (ctx->gmres_en > 0 || ctx->l2w_en > 0) {
        cudaEventCreate(&ctx->ev_cal0);
        cudaEventCreate(&ctx->ev_cal1);
    }

    int nc_blocks = (ctx->n + 255) / 256;
    if (nc_blocks > 1024) nc_blocks = 1024;
    if (nc_blocks < 1) nc_blocks = 1;
    ctx->niconv_blocks = nc_blocks;

    if (cudaMalloc((void **) &ctx->d_Ap, (size_t) (ctx->n + 1) * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_Ai, (size_t) ctx->nz * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_Ax, (size_t) ctx->nz * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_b,  (size_t) ctx->n * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_x,  (size_t) ctx->n * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_x_prev, (size_t) ctx->n * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_niconv_bnc, (size_t) nc_blocks * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_chord_stats, 5 * sizeof(double)) != cudaSuccess ||
        cudaMallocHost((void **) &ctx->h_chord_stats, 5 * sizeof(double)) != cudaSuccess) {
        km->CUDSSctx = ctx;
        cudss_klu_destroy(km);
        return -1;
    }

    if (cudaHostRegister(km->KLUmatrixAx, (size_t) ctx->nz * sizeof(double), cudaHostRegisterDefault) == cudaSuccess)
        ctx->reg_Ax = km->KLUmatrixAx;
    if (cudaHostRegister(km->KLUmatrixIntermediate, (size_t) ctx->n * sizeof(double), cudaHostRegisterDefault) == cudaSuccess)
        ctx->reg_Interm = km->KLUmatrixIntermediate;

    /* Upload static CSC (Ap, Ai) AND initial Ax values for MC64 matching during ANALYSIS */
    cudaMemcpyAsync(ctx->d_Ap, km->KLUmatrixAp, (size_t) (ctx->n + 1) * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_Ai, km->KLUmatrixAi, (size_t) ctx->nz * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_Ax, km->KLUmatrixAx, (size_t) ctx->nz * sizeof(double), cudaMemcpyHostToDevice, g_cudss_stream);

    if (cudssMatrixCreateCsr(&ctx->matA, ctx->n, ctx->n, ctx->nz,
                             ctx->d_Ap, NULL, ctx->d_Ai, ctx->d_Ax,
                             CUDA_R_32I, CUDA_R_32I, CUDA_R_64F,
                             CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO) != CUDSS_STATUS_SUCCESS ||
        cudssMatrixCreateDn(&ctx->matB, ctx->n, 1, ctx->n, ctx->d_b, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS ||
        cudssMatrixCreateDn(&ctx->matX, ctx->n, 1, ctx->n, ctx->d_x, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS) {
        km->CUDSSctx = ctx;
        cudss_klu_destroy(km);
        return -1;
    }

    cudssStatus_t st = cudssExecute(g_cudss_handle, CUDSS_PHASE_ANALYSIS,
                                    ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
    cudaStreamSynchronize(g_cudss_stream);
    if (st != CUDSS_STATUS_SUCCESS) {
        if (verbose)
            fprintf(stderr, "[ngspice-cuDSS] ANALYSIS failed (st=%d); falling back to CPU KLU.\n", (int) st);
        km->CUDSSctx = ctx;
        cudss_klu_destroy(km);
        return -1;
    }

    size_t sw = 0;
    cudssDataGet(g_cudss_handle, ctx->data, CUDSS_DATA_LU_NNZ, &ctx->lu_nnz, sizeof(ctx->lu_nnz), &sw);
    /* Set CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT AFTER ANALYSIS so we can clamp to >= min_dev_bytes */
    int64_t min_dev_bytes = 0;
    if (hyb_mem > 0) {
        size_t sw_hm = 0;
        cudssDataGet(g_cudss_handle, ctx->data, CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN,
                     &min_dev_bytes, sizeof(min_dev_bytes), &sw_hm);
        if (hyb_mb > 0) {
            int64_t hyb_bytes = (int64_t) hyb_mb * 1024LL * 1024LL;
            if (min_dev_bytes > 0 && hyb_bytes < min_dev_bytes) {
                if (verbose) {
                    fprintf(stderr,
                            "[ngspice-cuDSS] Hybrid VRAM limit %.1f MB < required min %.1f MB; clamping to %.1f MB.\n",
                            (double) hyb_bytes / (1024.0 * 1024.0),
                            (double) min_dev_bytes / (1024.0 * 1024.0),
                            (double) min_dev_bytes / (1024.0 * 1024.0));
                }
                hyb_bytes = min_dev_bytes;
            }
            cudssConfigSet(ctx->config, CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT, &hyb_bytes, sizeof(hyb_bytes));
        }
    }
    ctx->enabled = 1;
    ctx->analyzed = 1;
    ctx->has_factored = 0;
    ctx->n_analysis = 1;
    km->CUDSSctx = ctx;

    if (verbose) {
        fprintf(stderr,
                "[ngspice-cuDSS] Active (zero-copy CSC->CSR(A^T)+TRANSPOSE, preset=%s): "
                "N=%d, nnz(A)=%d, nnz(L+U)=%lld (fill=%.2fx), alg=%d, IR=%d, pinned=(%d,%d), T1_async=%d, chord=%d, gmres=%d, woodbury=%d, piv=%d\n",
                ngspice_cudss_preset_name(preset),
                ctx->n, ctx->nz, (long long) ctx->lu_nnz,
                (double) ctx->lu_nnz / (double) ctx->nz,
                (int) ctx->reord_alg, ctx->ir_steps,
                ctx->reg_Ax != NULL, ctx->reg_Interm != NULL, ctx->t1_async_fused,
                ctx->chord_mode, ctx->gmres_en, ctx->l2w_en, ctx->pivot_type);
        if (hyb_mem > 0) {
            fprintf(stderr,
                    "[ngspice-cuDSS] Hybrid memory mode ON (min device VRAM = %.1f MB)\n",
                    (double) min_dev_bytes / (1024.0 * 1024.0));
        }
    }
    return 0;
}

/*
 * T1-1: Upload static Gconst (RES + rshunt) and Clin (CAP) templates and build compact
 * nonlinear CSC index list from km->KLUmatrixIsNL[].
 */
static int cudss_klu_t1_setup_templates_impl(KLUmatrix *km, const double *gconst_ax, const double *clin_ax)
{
    if (!km || !km->CUDSSctx || !km->KLUmatrixIsNL)
        return -1;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;

    if (g_cudss_stream)
        cudaStreamSynchronize(g_cudss_stream);
    cudss_klu_free_t1_buffers(ctx);

    int nz = ctx->nz;
    int nnz_nl = 0;
    int nnz_nl_other = 0;
    for (int i = 0; i < nz; ++i) {
        if (km->KLUmatrixIsNL[i]) {
            nnz_nl++;
            if (km->KLUmatrixIsNL[i] & 2) nnz_nl_other++;
        }
    }

    int *h_nl = (int *) malloc((size_t) (nnz_nl > 0 ? nnz_nl : 1) * sizeof(int));
    unsigned char *h_is_other = (unsigned char *) malloc((size_t) (nnz_nl > 0 ? nnz_nl : 1));
    int *h_other_csc = (int *) malloc((size_t) (nnz_nl_other > 0 ? nnz_nl_other : 1) * sizeof(int));
    if (!h_nl || !h_is_other || !h_other_csc) {
        free(h_nl); free(h_is_other); free(h_other_csc);
        return -1;
    }
    int k = 0, ko = 0;
    for (int i = 0; i < nz; ++i) {
        if (km->KLUmatrixIsNL[i]) {
            h_nl[k] = i;
            if (km->KLUmatrixIsNL[i] & 2) {
                h_is_other[k] = 1;
                h_other_csc[ko++] = i;
            } else {
                h_is_other[k] = 0;
            }
            k++;
        }
    }

    /* Build diagonal index list for GPU Gmin application when needed */
    int n_diag = 0;
    int *h_diag = (int *) malloc((size_t) (ctx->n > 0 ? ctx->n : 1) * sizeof(int));
    if (!h_diag) { free(h_nl); free(h_is_other); free(h_other_csc); return -1; }
    if (km->KLUmatrixDiag && km->KLUmatrixAx) {
        for (int i = 0; i < ctx->n; ++i) {
            if (km->KLUmatrixDiag[i] != NULL) {
                ptrdiff_t idx = km->KLUmatrixDiag[i] - km->KLUmatrixAx;
                if (idx >= 0 && idx < nz)
                    h_diag[n_diag++] = (int) idx;
            }
        }
    }

    if (cudaMalloc((void **) &ctx->d_Ax_Gconst, (size_t) nz * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_Ax_Clin,   (size_t) nz * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_nl_idx,    (size_t) (nnz_nl > 0 ? nnz_nl : 1) * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_Ax_NL,     (size_t) (nnz_nl > 0 ? nnz_nl : 1) * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_diag_idx,  (size_t) (n_diag > 0 ? n_diag : 1) * sizeof(int)) != cudaSuccess ||
        cudaMallocHost((void **) &ctx->h_Ax_NL, (size_t) (nnz_nl > 0 ? nnz_nl : 1) * sizeof(double)) != cudaSuccess) {
        free(h_nl);
        free(h_is_other);
        free(h_other_csc);
        free(h_diag);
        cudss_klu_free_t1_buffers(ctx);
        return -1;
    }

    ctx->h_nl_idx = h_nl;
    ctx->h_nl_is_other = h_is_other;
    ctx->h_nl_other_csc = h_other_csc;
    ctx->nnz_nl = nnz_nl;
    ctx->nnz_nl_other = nnz_nl_other;
    ctx->n_diag = n_diag;

    cudaMemcpyAsync(ctx->d_Ax_Gconst, gconst_ax, (size_t) nz * sizeof(double), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_Ax_Clin,   clin_ax,   (size_t) nz * sizeof(double), cudaMemcpyHostToDevice, g_cudss_stream);
    if (nnz_nl > 0)
        cudaMemcpyAsync(ctx->d_nl_idx, h_nl, (size_t) nnz_nl * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream);
    if (n_diag > 0)
        cudaMemcpyAsync(ctx->d_diag_idx, h_diag, (size_t) n_diag * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaStreamSynchronize(g_cudss_stream);
    free(h_diag);

    ctx->t1_gpu_ready = 1;

    /* Tier L2-A/B/K/W: Build deterministic row-sorted CSR + diagonal dominance + GMRES + Woodbury tables */
    if ((ctx->chord_mode > 0 || ctx->gmres_en > 0 || ctx->l2w_en > 0) && nnz_nl > 0) {
        const int n = ctx->n;
        const int *Ap = km->KLUmatrixAp;
        const int *Ai = km->KLUmatrixAi;
        int *row_cnt = (int *) calloc((size_t) (n + 1), sizeof(int));
        int *nl_row  = (int *) malloc((size_t) nnz_nl * sizeof(int));
        int *nl_col  = (int *) malloc((size_t) nnz_nl * sizeof(int));
        int *csr_col = (int *) malloc((size_t) nnz_nl * sizeof(int));
        int *csr_nlk = (int *) malloc((size_t) nnz_nl * sizeof(int));
        int *row_cur = (int *) malloc((size_t) (n > 0 ? n : 1) * sizeof(int));
        double *row_gdiag = (double *) calloc((size_t) (n > 0 ? n : 1), sizeof(double));
        double *row_cdiag = (double *) calloc((size_t) (n > 0 ? n : 1), sizeof(double));
        if (row_cnt && nl_row && nl_col && csr_col && csr_nlk && row_cur && row_gdiag && row_cdiag) {
            if (km->KLUmatrixDiag && km->KLUmatrixAx) {
                for (int r = 0; r < n; ++r) {
                    if (km->KLUmatrixDiag[r] != NULL) {
                        ptrdiff_t idx = km->KLUmatrixDiag[r] - km->KLUmatrixAx;
                        if (idx >= 0 && idx < nz) {
                            row_gdiag[r] = fabs(gconst_ax[idx]);
                            row_cdiag[r] = fabs(clin_ax[idx]);
                        }
                    }
                }
            }
            int k_ptr = 0;
            for (int col = 0; col < n && k_ptr < nnz_nl; ++col) {
                int p_end = Ap[col + 1];
                while (k_ptr < nnz_nl && h_nl[k_ptr] < p_end) {
                    int r = Ai[h_nl[k_ptr]];
                    nl_row[k_ptr] = r;
                    nl_col[k_ptr] = col;
                    row_cnt[r + 1]++;
                    k_ptr++;
                }
            }
            for (int r = 0; r < n; ++r) {
                row_cnt[r + 1] += row_cnt[r];
                row_cur[r] = row_cnt[r];
            }
            for (int kk = 0; kk < nnz_nl; ++kk) {
                int r = nl_row[kk];
                int dst = row_cur[r]++;
                csr_col[dst] = nl_col[kk];
                csr_nlk[dst] = kk;
            }
            int max_old = n;
            if (!km->CUDSS_t1_ident_map && km->KLUmatrixNodeCollapsingNewToOld) {
                for (int r = 0; r < n; ++r) {
                    int ov = (int) km->KLUmatrixNodeCollapsingNewToOld[r + 1];
                    if (ov > max_old) max_old = ov;
                }
            }
            int cblocks = ctx->niconv_blocks;
            ctx->chord_res_blocks = cblocks;
            if (cudaMalloc((void **) &ctx->d_nl_csr_row, (size_t) (n + 1) * sizeof(int)) == cudaSuccess &&
                cudaMalloc((void **) &ctx->d_nl_csr_col, (size_t) nnz_nl * sizeof(int)) == cudaSuccess &&
                cudaMalloc((void **) &ctx->d_nl_csr_nlk, (size_t) nnz_nl * sizeof(int)) == cudaSuccess &&
                cudaMalloc((void **) &ctx->d_Ax_NL_fac,  (size_t) nnz_nl * sizeof(double)) == cudaSuccess &&
                cudaMalloc((void **) &ctx->d_chord_bres, (size_t) cblocks * sizeof(double)) == cudaSuccess &&
                cudaMalloc((void **) &ctx->d_chord_bdv,  (size_t) cblocks * sizeof(double)) == cudaSuccess &&
                cudaMalloc((void **) &ctx->d_chord_bb2,  (size_t) cblocks * sizeof(double)) == cudaSuccess &&
                cudaMalloc((void **) &ctx->d_gmres_rhs,  (size_t) n * sizeof(double)) == cudaSuccess &&
                cudaMallocHost((void **) &ctx->h_x_prev, (size_t) n * sizeof(double)) == cudaSuccess &&
                cudaMallocHost((void **) &ctx->h_Ax_NL_fac, (size_t) nnz_nl * sizeof(double)) == cudaSuccess &&
                (ctx->h_nl_gdiag   = (double *) malloc((size_t) nnz_nl * sizeof(double))) != NULL &&
                (ctx->h_nl_cdiag   = (double *) malloc((size_t) nnz_nl * sizeof(double))) != NULL &&
                (ctx->h_nl_col_old = (int *)    malloc((size_t) nnz_nl * sizeof(int)))    != NULL &&
                (ctx->h_v_fac      = (double *) calloc((size_t) (max_old + 1), sizeof(double))) != NULL &&
                (ctx->h_v_prev_iter = (double *) calloc((size_t) (max_old + 1), sizeof(double))) != NULL &&
                (ctx->h_v_next_iter = (double *) calloc((size_t) (max_old + 1), sizeof(double))) != NULL) {
                ctx->h_v_fac_size = max_old;
                ctx->h_v_prev_iter_valid = 0;
                unsigned char *col_seen = (unsigned char *) calloc((size_t) (max_old + 1), 1);
                int n_act_c = 0;
                for (int kk = 0; kk < nnz_nl; ++kk) {
                    int r = nl_row[kk];
                    int c = nl_col[kk];
                    int co = km->CUDSS_t1_ident_map
                             ? (c + 1)
                             : (int) km->KLUmatrixNodeCollapsingNewToOld[c + 1];
                    ctx->h_nl_gdiag[kk] = row_gdiag[r];
                    ctx->h_nl_cdiag[kk] = row_cdiag[r];
                    ctx->h_nl_col_old[kk] = co;
                    if (col_seen && co > 0 && co <= max_old && !col_seen[co]) {
                        col_seen[co] = 1;
                        n_act_c++;
                    }
                }
                if (col_seen && n_act_c > 0) {
                    ctx->h_nl_act_cols = (int *) malloc((size_t) n_act_c * sizeof(int));
                    if (ctx->h_nl_act_cols) {
                        int ai = 0;
                        for (int co = 1; co <= max_old; ++co) {
                            if (col_seen[co]) ctx->h_nl_act_cols[ai++] = co;
                        }
                        ctx->n_nl_act_cols = n_act_c;
                    }
                }
                free(col_seen);
                cudaMemcpyAsync(ctx->d_nl_csr_row, row_cnt, (size_t) (n + 1) * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream);
                cudaMemcpyAsync(ctx->d_nl_csr_col, csr_col, (size_t) nnz_nl * sizeof(int),  cudaMemcpyHostToDevice, g_cudss_stream);
                cudaMemcpyAsync(ctx->d_nl_csr_nlk, csr_nlk, (size_t) nnz_nl * sizeof(int),  cudaMemcpyHostToDevice, g_cudss_stream);
                cudaStreamSynchronize(g_cudss_stream);
                ctx->chord_ready = 1;
                ctx->chord_fac_valid = 0;

                if (ctx->gmres_en > 0) {
                    int gblocks = (n + 255) / 256;
                    if (gblocks > 256) gblocks = 256;
                    if (gblocks < 1) gblocks = 1;
                    ctx->gmres_blocks = gblocks;
                    if (cudaMalloc((void **) &ctx->d_gmres_V,        (size_t) 7 * (size_t) n * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_gmres_Z,        (size_t) 6 * (size_t) n * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_gmres_tol,      (size_t) n * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_gmres_w,        (size_t) n * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_gmres_dots_blk, (size_t) 6 * (size_t) gblocks * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_gmres_h1,       8 * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_gmres_h2,       8 * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_gmres_htot,     8 * sizeof(double)) == cudaSuccess &&
                        cudaMallocHost((void **) &ctx->h_gmres_htot, 8 * sizeof(double)) == cudaSuccess) {
                        ctx->gmres_ready = 1;
                    } else {
                        (void) cudaGetLastError();
                        cudss_klu_free_gmres_buffers(ctx);
                    }
                }
                if (ctx->l2w_en > 0 && n <= 500000) {
                    int r_cap_a = (n > 250000) ? 32 : 64;
                    int b_max_a = (n > 250000) ? 32 : 48;
                    ctx->l2w_r_cap_alloc = r_cap_a;
                    ctx->l2w_b_max_alloc = b_max_a;
                    size_t y_cols = (size_t) (r_cap_a + b_max_a);
                    if ((ctx->h_nl_row     = (int *)      malloc((size_t) nnz_nl * sizeof(int))) != NULL &&
                        (ctx->h_w_bank_gen = (uint32_t *) calloc((size_t) n, sizeof(uint32_t))) != NULL &&
                        (ctx->h_w_iter_gen = (uint32_t *) calloc((size_t) n, sizeof(uint32_t))) != NULL &&
                        (ctx->h_w_run_gen  = (uint32_t *) calloc((size_t) n, sizeof(uint32_t))) != NULL &&
                        (ctx->h_w_run_rows = (int *)      malloc(64 * sizeof(int))) != NULL &&
                        cudaMallocHost((void **) &ctx->h_w_new_rows,   64 * sizeof(int)) == cudaSuccess &&
                        cudaMallocHost((void **) &ctx->h_res_bad_rows, 24 * sizeof(int)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_Y,            y_cols * (size_t) n * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_B_mrhs,       (size_t) b_max_a * (size_t) n * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_x1,         (size_t) n * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_bank_rows,  64 * sizeof(int)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_new_rows,   64 * sizeof(int)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_row_slot,   (size_t) n * sizeof(short)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_M,          64 * 64 * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_u,          64 * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_val,        64 * sizeof(double)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_w_singular,   sizeof(int)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_res_bad_rows, 24 * sizeof(int)) == cudaSuccess &&
                        cudaMalloc((void **) &ctx->d_res_bad_cnt,  sizeof(int)) == cudaSuccess) {
                        memcpy(ctx->h_nl_row, nl_row, (size_t) nnz_nl * sizeof(int));
                        /* 0xFF bytes give -1 on every element of d_w_bank_rows and d_w_row_slot! */
                        cudaMemsetAsync(ctx->d_w_bank_rows, 0xFF, 64 * sizeof(int), g_cudss_stream);
                        cudaMemsetAsync(ctx->d_w_row_slot,  0xFF, (size_t) n * sizeof(short), g_cudss_stream);
                        cudaMemsetAsync(ctx->d_res_bad_cnt, 0, sizeof(int), g_cudss_stream);
                        cudaMemsetAsync(ctx->d_w_singular,  0, sizeof(int), g_cudss_stream);
                        int desc_ok = 1;
                        for (int bi = 0; bi < 8; ++bi) {
                            int B = k_l2w_buckets[bi];
                            if (B > b_max_a) break;
                            if (cudssMatrixCreateDn(&ctx->matB_mrhs[bi], n, B, n, ctx->d_B_mrhs,
                                                    CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS ||
                                cudssMatrixCreateDn(&ctx->matX_mrhs[bi], n, B, n, ctx->d_Y,
                                                    CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS) {
                                desc_ok = 0;
                                break;
                            }
                        }
                        cudaStreamSynchronize(g_cudss_stream);
                        if (desc_ok) {
                            ctx->l2w_bank_gen = 1;
                            ctx->l2w_iter_gen = 1;
                            ctx->l2w_r_bank   = 0;
                            ctx->l2w_cum_extra_eq = 0.0;
                            ctx->l2w_ready    = 1;
                        }
                    }
                    if (!ctx->l2w_ready) {
                        (void) cudaGetLastError();
                        cudss_klu_free_l2w_buffers(ctx);
                    }
                }
                if (ctx->verbose) {
                    fprintf(stderr,
                            "[ngspice-cuDSS L2-A/K/W] Chord=%d, GMRES=%d, Woodbury=%d (cap=%d, Bmax=%d) (exact=%d, rtol=%.1e) | "
                            "jtol=%.2f, vtol=%.1e, jfloor=%.1e, ag0_tol=%.2f, max_streak=%d\n",
                            ctx->chord_mode, ctx->gmres_ready, ctx->l2w_ready,
                            ctx->l2w_r_cap_alloc, ctx->l2w_b_max_alloc,
                            ctx->gmres_exact_mode,
                            ctx->gmres_exact_mode ? ctx->gmres_exact_rtol : ctx->chord_rtol,
                            ctx->chord_jtol, ctx->chord_vtol,
                            ctx->chord_jfloor, ctx->chord_ag0_tol, ctx->chord_max_streak);
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        free(row_cnt); free(nl_row); free(nl_col); free(csr_col); free(csr_nlk); free(row_cur);
        free(row_gdiag); free(row_cdiag);
    }

    if (ctx->verbose) {
        fprintf(stderr,
                "[ngspice-cuDSS T1-1] Templates uploaded: nz=%d, nnz_nl=%d (%.1f%% -> %.1f KB H2D/iter vs %.1f KB full), n_diag=%d\n",
                nz, nnz_nl, 100.0 * (double) nnz_nl / (double) nz,
                (double) nnz_nl * 8.0 / 1024.0, (double) nz * 8.0 / 1024.0, n_diag);
    }
    return 0;
}

/* =========================================================================
 * Tier L0-A: GPU Linear Capacitor RHS & GPU CAPtrunc implementation
 * ========================================================================= */

static int cudss_klu_t1_gpucap_setup_impl(
    KLUmatrix *km, int n_caps, const int *pos, const int *neg,
    const int *qcap, const double *capac, const double *m_arr)
{
    if (!km || !km->CUDSSctx || n_caps <= 0 || !pos || !neg || !qcap || !capac || !m_arr)
        return -1;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->t1_gpu_ready) return -1;

    if (g_cudss_stream)
        cudaStreamSynchronize(g_cudss_stream);
    cudss_klu_free_gpucap_buffers(ctx);

    const int n = ctx->n;

    /* Map old CKT node numbers to 0-based matrix indices (-1 for ground/collapsed).
     * Compute true max_old from KLUmatrixNodeCollapsingNewToOld (KLUmatrixNrhs == n+1 can be < max_old!). */
    int *old2new = NULL;
    int max_old = n;
    if (!km->CUDSS_t1_ident_map) {
        for (int i = 0; i < n; ++i) {
            int old_nd = (int) km->KLUmatrixNodeCollapsingNewToOld[i + 1];
            if (old_nd > max_old) max_old = old_nd;
        }
        old2new = (int *) calloc((size_t) (max_old + 1), sizeof(int));
        if (!old2new) return -1;
        for (int i = 0; i < n; ++i) {
            int old_nd = (int) km->KLUmatrixNodeCollapsingNewToOld[i + 1];
            if (old_nd > 0 && old_nd <= max_old) {
                old2new[old_nd] = i + 1;
            }
        }
    }

    ctx->h_cap_pos  = (int *) malloc((size_t) n_caps * sizeof(int));
    ctx->h_cap_neg  = (int *) malloc((size_t) n_caps * sizeof(int));
    ctx->h_cap_qidx = (int *) malloc((size_t) n_caps * sizeof(int));
    ctx->h_cap_m    = (double *) malloc((size_t) n_caps * sizeof(double));
    if (!ctx->h_cap_pos || !ctx->h_cap_neg || !ctx->h_cap_qidx || !ctx->h_cap_m) {
        free(old2new);
        cudss_klu_free_gpucap_buffers(ctx);
        return -1;
    }

    for (int k = 0; k < n_caps; ++k) {
        int po = pos[k];
        int no = neg[k];
        int pm = km->CUDSS_t1_ident_map ? (po - 1) : ((po > 0 && po <= max_old) ? (old2new[po] - 1) : -1);
        int nm = km->CUDSS_t1_ident_map ? (no - 1) : ((no > 0 && no <= max_old) ? (old2new[no] - 1) : -1);
        if (pm < 0 || pm >= n) pm = -1;
        if (nm < 0 || nm >= n) nm = -1;
        ctx->h_cap_pos[k]  = pm;
        ctx->h_cap_neg[k]  = nm;
        ctx->h_cap_qidx[k] = qcap[k];
        ctx->h_cap_m[k]    = m_arr[k];
    }
    free(old2new);

    int max_blocks = (n_caps + 255) / 256;
    if (max_blocks > 1024) max_blocks = 1024;
    if (max_blocks < 1) max_blocks = 1;
    ctx->gpucap_trunc_blocks = max_blocks;

    int alloc_err = 0;
    if (cudaMalloc((void **) &ctx->d_cap_pos, (size_t) n_caps * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_cap_neg, (size_t) n_caps * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_cap_val, (size_t) n_caps * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_b_C,     (size_t) n * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_trunc_bmin, (size_t) max_blocks * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_trunc_out, sizeof(double)) != cudaSuccess ||
        cudaMallocHost((void **) &ctx->h_trunc_out, sizeof(double)) != cudaSuccess) {
        alloc_err = 1;
    }
    for (int i = 0; !alloc_err && i < 8; ++i) {
        if (cudaMalloc((void **) &ctx->d_q_nodal[i], (size_t) n * sizeof(double)) != cudaSuccess ||
            cudaMalloc((void **) &ctx->d_cap_q[i],   (size_t) n_caps * sizeof(double)) != cudaSuccess) {
            alloc_err = 1;
        }
    }
    for (int i = 0; !alloc_err && i < 2; ++i) {
        if (cudaMalloc((void **) &ctx->d_i_nodal[i], (size_t) n * sizeof(double)) != cudaSuccess ||
            cudaMalloc((void **) &ctx->d_cap_c[i],   (size_t) n_caps * sizeof(double)) != cudaSuccess) {
            alloc_err = 1;
        }
    }
    if (alloc_err) {
        cudss_klu_free_gpucap_buffers(ctx);
        return -1;
    }

    cudaMemcpyAsync(ctx->d_cap_pos, ctx->h_cap_pos, (size_t) n_caps * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_cap_neg, ctx->h_cap_neg, (size_t) n_caps * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_cap_val, capac,          (size_t) n_caps * sizeof(double), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemsetAsync(ctx->d_b_C, 0, (size_t) n * sizeof(double), g_cudss_stream);
    for (int i = 0; i < 8; ++i) {
        cudaMemsetAsync(ctx->d_q_nodal[i], 0, (size_t) n * sizeof(double), g_cudss_stream);
        cudaMemsetAsync(ctx->d_cap_q[i],   0, (size_t) n_caps * sizeof(double), g_cudss_stream);
    }
    for (int i = 0; i < 2; ++i) {
        cudaMemsetAsync(ctx->d_i_nodal[i], 0, (size_t) n * sizeof(double), g_cudss_stream);
        cudaMemsetAsync(ctx->d_cap_c[i],   0, (size_t) n_caps * sizeof(double), g_cudss_stream);
    }
    cudaStreamSynchronize(g_cudss_stream);

    ctx->n_caps = n_caps;
    ctx->gpucap_ready = 1;
    if (ctx->verbose) {
        double vram_mb = (double) (8 * (n + n_caps) + 2 * (n + n_caps) + n + n_caps) * 8.0 / (1024.0 * 1024.0);
        fprintf(stderr,
                "[ngspice-cuDSS L0-A] GPU Linear-Cap RHS & CAPtrunc active: n_caps=%d, VRAM=%.2f MB\n",
                n_caps, vram_mb);
    }
    return 0;
}

static int cudss_klu_t1_gpucap_seed_impl(KLUmatrix *km, double * const *ckt_states, int max_order)
{
    if (!km || !km->CUDSSctx || !ckt_states) return -1;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready || ctx->n_caps <= 0) return -1;

    const int n = ctx->n;
    const int n_caps = ctx->n_caps;
    int n_hist = max_order + 1;
    if (n_hist < 3) n_hist = 3;
    if (n_hist > 7) n_hist = 7;

    double *tmp_cap   = (double *) malloc((size_t) n_caps * sizeof(double));
    double *tmp_nodal = (double *) malloc((size_t) n * sizeof(double));
    if (!tmp_cap || !tmp_nodal) {
        free(tmp_cap);
        free(tmp_nodal);
        return -1;
    }

    const int *pos = ctx->h_cap_pos;
    const int *neg = ctx->h_cap_neg;
    const int *qidx = ctx->h_cap_qidx;
    const double *m_arr = ctx->h_cap_m;

    for (int m = 1; m <= n_hist; ++m) {
        const double *st = ckt_states[m];
        if (st != NULL) {
            memset(tmp_nodal, 0, (size_t) n * sizeof(double));
            for (int k = 0; k < n_caps; ++k) {
                double qv = st[qidx[k]];
                tmp_cap[k] = qv;
                double mq = m_arr[k] * qv;
                int p = pos[k];
                int ng = neg[k];
                if (p >= 0) tmp_nodal[p] += mq;
                if (ng >= 0) tmp_nodal[ng] -= mq;
            }
            cudaMemcpy(ctx->d_cap_q[m],   tmp_cap,   (size_t) n_caps * sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(ctx->d_q_nodal[m], tmp_nodal, (size_t) n * sizeof(double),      cudaMemcpyHostToDevice);
        } else {
            cudaMemsetAsync(ctx->d_cap_q[m],   0, (size_t) n_caps * sizeof(double), g_cudss_stream);
            cudaMemsetAsync(ctx->d_q_nodal[m], 0, (size_t) n * sizeof(double),      g_cudss_stream);
        }
    }

    /* Seed ccap[1] and i_nodal[1] (needed by TRAPEZOIDAL order 2 and CKTterr) */
    if (ckt_states[1] != NULL) {
        const double *st1 = ckt_states[1];
        memset(tmp_nodal, 0, (size_t) n * sizeof(double));
        for (int k = 0; k < n_caps; ++k) {
            double cv = st1[qidx[k] + 1];
            tmp_cap[k] = cv;
            double mc = m_arr[k] * cv;
            int p = pos[k];
            int ng = neg[k];
            if (p >= 0) tmp_nodal[p] += mc;
            if (ng >= 0) tmp_nodal[ng] -= mc;
        }
        cudaMemcpy(ctx->d_cap_c[1],   tmp_cap,   (size_t) n_caps * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(ctx->d_i_nodal[1], tmp_nodal, (size_t) n * sizeof(double),      cudaMemcpyHostToDevice);
    } else {
        cudaMemsetAsync(ctx->d_cap_c[1],   0, (size_t) n_caps * sizeof(double), g_cudss_stream);
        cudaMemsetAsync(ctx->d_i_nodal[1], 0, (size_t) n * sizeof(double),      g_cudss_stream);
    }

    cudaStreamSynchronize(g_cudss_stream);
    free(tmp_cap);
    free(tmp_nodal);
    return 0;
}

static void cudss_klu_t1_gpucap_sync_to_host_impl(KLUmatrix *km, double * const *ckt_states, int max_order)
{
    if (!km || !km->CUDSSctx || !ckt_states) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready || ctx->n_caps <= 0) return;

    const int n_caps = ctx->n_caps;
    int n_hist = max_order + 1;
    if (n_hist < 3) n_hist = 3;
    if (n_hist > 7) n_hist = 7;

    double *tmp_cap = (double *) malloc((size_t) n_caps * sizeof(double));
    if (!tmp_cap) return;
    const int *qidx = ctx->h_cap_qidx;

    cudaStreamSynchronize(g_cudss_stream);
    for (int m = 0; m <= n_hist; ++m) {
        double *st = ckt_states[m];
        if (st != NULL && ctx->d_cap_q[m] != NULL) {
            if (cudaMemcpy(tmp_cap, ctx->d_cap_q[m], (size_t) n_caps * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess) {
                for (int k = 0; k < n_caps; ++k) st[qidx[k]] = tmp_cap[k];
            }
        }
    }
    for (int m = 0; m <= 1; ++m) {
        double *st = ckt_states[m];
        if (st != NULL && ctx->d_cap_c[m] != NULL) {
            if (cudaMemcpy(tmp_cap, ctx->d_cap_c[m], (size_t) n_caps * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess) {
                for (int k = 0; k < n_caps; ++k) st[qidx[k] + 1] = tmp_cap[k];
            }
        }
    }
    free(tmp_cap);
}

static int cudss_klu_t1_trannoise_res_setup_impl(
    KLUmatrix *km, int n_res, const int *pos_old, const int *neg_old, const double *sigma)
{
    if (!km || !km->CUDSSctx) return -1;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    cudss_klu_free_trannoise_buffers(ctx);
    if (n_res <= 0 || !pos_old || !neg_old || !sigma) return 0;

    int *h_pos = (int *) malloc((size_t) n_res * sizeof(int));
    int *h_neg = (int *) malloc((size_t) n_res * sizeof(int));
    unsigned int *h_id = (unsigned int *) malloc((size_t) n_res * sizeof(unsigned int));
    double *h_sig = (double *) malloc((size_t) n_res * sizeof(double));
    if (!h_pos || !h_neg || !h_id || !h_sig) {
        free(h_pos); free(h_neg); free(h_id); free(h_sig);
        return -1;
    }

    int *old2new = NULL;
    int max_old = ctx->n;
    const int ident = km->CUDSS_t1_ident_map;
    if (!ident && km->KLUmatrixNodeCollapsingNewToOld) {
        for (int i = 0; i < ctx->n; ++i) {
            int old_nd = (int) km->KLUmatrixNodeCollapsingNewToOld[i + 1];
            if (old_nd > max_old) max_old = old_nd;
        }
        old2new = (int *) calloc((size_t) (max_old + 1), sizeof(int));
        if (!old2new) {
            free(h_pos); free(h_neg); free(h_id); free(h_sig);
            return -1;
        }
        for (int i = 0; i < ctx->n; ++i) {
            int old_nd = (int) km->KLUmatrixNodeCollapsingNewToOld[i + 1];
            if (old_nd > 0 && old_nd <= max_old) {
                old2new[old_nd] = i + 1;
            }
        }
    }

    int kept = 0;
    for (int k = 0; k < n_res; ++k) {
        double s = sigma[k];
        if (s <= 0.0) continue;
        int po = pos_old[k];
        int no = neg_old[k];
        int pm = ident ? (po - 1) : ((old2new && po > 0 && po <= max_old) ? (old2new[po] - 1) : (po - 1));
        int nm = ident ? (no - 1) : ((old2new && no > 0 && no <= max_old) ? (old2new[no] - 1) : (no - 1));
        if (pm < 0 || pm >= ctx->n) pm = -1;
        if (nm < 0 || nm >= ctx->n) nm = -1;
        if (pm == nm) continue;
        h_pos[kept] = pm;
        h_neg[kept] = nm;
        h_id[kept]  = (unsigned int) k;
        h_sig[kept] = s;
        kept++;
    }
    free(old2new);

    if (kept <= 0) {
        free(h_pos); free(h_neg); free(h_id); free(h_sig);
        return 0;
    }

    if (cudaMalloc((void **) &ctx->d_tn_r_pos,   (size_t) kept * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_tn_r_neg,   (size_t) kept * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_tn_r_id,    (size_t) kept * sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_tn_r_sigma, (size_t) kept * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_b_TN,       (size_t) ctx->n * sizeof(double)) != cudaSuccess) {
        cudss_klu_free_trannoise_buffers(ctx);
        free(h_pos); free(h_neg); free(h_id); free(h_sig);
        return -1;
    }

    cudaMemcpyAsync(ctx->d_tn_r_pos,   h_pos, (size_t) kept * sizeof(int),          cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_tn_r_neg,   h_neg, (size_t) kept * sizeof(int),          cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_tn_r_id,    h_id,  (size_t) kept * sizeof(unsigned int), cudaMemcpyHostToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_tn_r_sigma, h_sig, (size_t) kept * sizeof(double),       cudaMemcpyHostToDevice, g_cudss_stream);
    cudaStreamSynchronize(g_cudss_stream);
    free(h_pos); free(h_neg); free(h_id); free(h_sig);

    ctx->n_tn_res = kept;
    ctx->tn_ready = 1;
    ctx->tn_cache_valid = 0;
    return 0;
}

static void cudss_klu_t1_trannoise_res_eval_impl(
    KLUmatrix *km, double t, double tstart, double dt_noise, unsigned long long seed)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->tn_ready || ctx->n_tn_res <= 0 || !ctx->d_b_TN) return;
    if (ctx->tn_cache_valid &&
        ctx->tn_last_time == t &&
        ctx->tn_last_tstart == tstart &&
        ctx->tn_last_dt == dt_noise &&
        ctx->tn_last_seed == seed) {
        return; /* Already evaluated in VRAM for this exact timepoint across NR iterations! */
    }
    if (cudss_t1_trannoise_res_eval_gpu(
            ctx->n, ctx->n_tn_res, ctx->d_tn_r_pos, ctx->d_tn_r_neg, ctx->d_tn_r_id, ctx->d_tn_r_sigma,
            ctx->d_b_TN, t, tstart, dt_noise, seed, g_cudss_stream) == 0) {
        ctx->tn_cache_valid = 1;
        ctx->tn_last_time   = t;
        ctx->tn_last_tstart = tstart;
        ctx->tn_last_dt     = dt_noise;
        ctx->tn_last_seed   = seed;
        ctx->n_tn_evals++;
    }
}

static void cudss_klu_t1_gpucap_compute_rhs_impl(KLUmatrix *km, int is_gear, int order, const double *ag)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready) return;
    cudss_t1_cap_compute_rhs_gpu(
        ctx->d_b_C, ctx->d_q_nodal, ctx->d_i_nodal[1],
        is_gear, order, ag, ctx->n, g_cudss_stream);
    ctx->n_gpucap_rhs++;
}

static void cudss_klu_t1_gpucap_commit_step_impl(KLUmatrix *km, int is_gear, int order, const double *ag)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready) return;
    cudss_t1_cap_commit_step_gpu(
        ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin, ctx->d_is_volt, ctx->d_x, ctx->d_b_C,
        ctx->d_q_nodal[0], ctx->d_i_nodal[0], ctx->n,
        ctx->n_caps, ctx->d_cap_pos, ctx->d_cap_neg, ctx->d_cap_val,
        ctx->d_cap_q, ctx->d_cap_c[0], ctx->d_cap_c[1],
        is_gear, order, ag, g_cudss_stream);
    ctx->n_gpucap_commit++;
}

static void cudss_klu_t1_gpucap_firsttime_dup_impl(KLUmatrix *km)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready) return;
    size_t nb_n = (size_t) ctx->n * sizeof(double);
    size_t nb_c = (size_t) ctx->n_caps * sizeof(double);
    cudaMemcpyAsync(ctx->d_q_nodal[2], ctx->d_q_nodal[1], nb_n, cudaMemcpyDeviceToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_q_nodal[3], ctx->d_q_nodal[1], nb_n, cudaMemcpyDeviceToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_cap_q[2],   ctx->d_cap_q[1],   nb_c, cudaMemcpyDeviceToDevice, g_cudss_stream);
    cudaMemcpyAsync(ctx->d_cap_q[3],   ctx->d_cap_q[1],   nb_c, cudaMemcpyDeviceToDevice, g_cudss_stream);
}

static void cudss_klu_t1_gpucap_rotate_impl(KLUmatrix *km, int max_order)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready) return;
    int top = max_order + 1;
    if (top < 2) top = 2;
    if (top > 7) top = 7;

    double *tmp_qn = ctx->d_q_nodal[top];
    double *tmp_qc = ctx->d_cap_q[top];
    for (int i = top - 1; i >= 0; --i) {
        ctx->d_q_nodal[i + 1] = ctx->d_q_nodal[i];
        ctx->d_cap_q[i + 1]   = ctx->d_cap_q[i];
    }
    ctx->d_q_nodal[0] = tmp_qn;
    ctx->d_cap_q[0]   = tmp_qc;

    double *tmp_in = ctx->d_i_nodal[1];
    ctx->d_i_nodal[1] = ctx->d_i_nodal[0];
    ctx->d_i_nodal[0] = tmp_in;

    double *tmp_cc = ctx->d_cap_c[1];
    ctx->d_cap_c[1] = ctx->d_cap_c[0];
    ctx->d_cap_c[0] = tmp_cc;
}

static void cudss_klu_t1_gpucap_trunc_impl(
    KLUmatrix *km, int is_gear, int order, double delta, const double *delta_old,
    double abstol, double reltol, double chgtol, double trtol, int smart_lte, double *timeStep)
{
    if (!km || !km->CUDSSctx || !timeStep) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready || ctx->n_caps <= 0) return;

    cudss_t1_cap_trunc_gpu(
        ctx->n_caps, ctx->d_cap_q, ctx->d_cap_c[0], ctx->d_cap_c[1],
        is_gear, order, delta, delta_old,
        abstol, reltol, chgtol, trtol, smart_lte, *timeStep,
        ctx->d_trunc_bmin, ctx->gpucap_trunc_blocks, ctx->d_trunc_out,
        g_cudss_stream);
    cudaMemcpyAsync(ctx->h_trunc_out, ctx->d_trunc_out, sizeof(double),
                    cudaMemcpyDeviceToHost, g_cudss_stream);
    cudaStreamSynchronize(g_cudss_stream);
    if (*ctx->h_trunc_out < *timeStep) {
        *timeStep = *ctx->h_trunc_out;
    }
    ctx->n_gpucap_trunc++;
}

static double cudss_klu_t1_gpucap_read_ccap_impl(KLUmatrix *km, int cap_idx)
{
    if (!km || !km->CUDSSctx || cap_idx < 0) return 0.0;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->gpucap_ready || cap_idx >= ctx->n_caps) return 0.0;
    double val = 0.0;
    cudaMemcpyAsync(&val, ctx->d_cap_c[0] + cap_idx, sizeof(double),
                    cudaMemcpyDeviceToHost, g_cudss_stream);
    cudaStreamSynchronize(g_cudss_stream);
    return val;
}

static void cudss_klu_t1_zero_nl_impl(KLUmatrix *km)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->t1_gpu_ready) return;
    double * __restrict__ ax = km->KLUmatrixAx;
    ctx->t1_h_ax_nl_ready = 0;
    if (ctx->mos_gather_ready) {
        /* Tier L0-B: Only zero the tiny subset of CSC slots stamped by non-MOS NL devices! */
        const int * __restrict__ other_csc = ctx->h_nl_other_csc;
        const int n_other = ctx->nnz_nl_other;
#ifdef USE_OMP
#pragma omp parallel for if(n_other >= 8192) schedule(static)
#endif
        for (int k = 0; k < n_other; ++k) {
            ax[other_csc[k]] = 0.0;
        }
    } else {
        const int * __restrict__ nl_idx = ctx->h_nl_idx;
        const int nnz_nl = ctx->nnz_nl;
#ifdef USE_OMP
#pragma omp parallel for if(nnz_nl >= 8192) schedule(static)
#endif
        for (int k = 0; k < nnz_nl; ++k) {
            ax[nl_idx[k]] = 0.0;
        }
    }
}

/* =========================================================================
 * Tier L0-B: Lock-free parallel CSR-target MOS gather + L0-C GPU overlap
 * ========================================================================= */

static int cudss_klu_t1_mos_gather_begin_impl(KLUmatrix *km, int max_rhs_node)
{
    if (!km || !km->CUDSSctx) return -1;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->t1_gpu_ready) return -1;
    cudss_klu_free_mos_gather(ctx);

    ctx->col_csc_to_nl = (int *) malloc((size_t) (ctx->nz > 0 ? ctx->nz : 1) * sizeof(int));
    if (!ctx->col_csc_to_nl) return -1;
    for (int i = 0; i < ctx->nz; ++i) ctx->col_csc_to_nl[i] = -1;
    for (int k = 0; k < ctx->nnz_nl; ++k) ctx->col_csc_to_nl[ctx->h_nl_idx[k]] = k;

    ctx->col_mat_cap = 65536;
    ctx->col_mat_cnt = 0;
    ctx->col_mat_tgt = (int *) malloc((size_t) ctx->col_mat_cap * sizeof(int));
    ctx->col_mat_src = (const double **) malloc((size_t) ctx->col_mat_cap * sizeof(const double *));

    ctx->col_rhs_cap = 16384;
    ctx->col_rhs_cnt = 0;
    ctx->col_rhs_tgt = (int *) malloc((size_t) ctx->col_rhs_cap * sizeof(int));
    ctx->col_rhs_src = (const double **) malloc((size_t) ctx->col_rhs_cap * sizeof(const double *));
    ctx->col_max_rhs = max_rhs_node;

    if (!ctx->col_mat_tgt || !ctx->col_mat_src || !ctx->col_rhs_tgt || !ctx->col_rhs_src) {
        cudss_klu_free_mos_gather(ctx);
        return -1;
    }
    return 0;
}

static void cudss_klu_t1_mos_gather_add_mat_impl(KLUmatrix *km, const double *dst_ptr, const double *src_ptr)
{
    if (!km || !km->CUDSSctx || !dst_ptr || !src_ptr) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->col_csc_to_nl) return;
    ptrdiff_t csc = dst_ptr - km->KLUmatrixAx;
    if (csc < 0 || csc >= ctx->nz) return; /* ground / KLUmatrixTrashCOO: drop! */
    int nl_k = ctx->col_csc_to_nl[csc];
    if (nl_k < 0) return;

    if (ctx->col_mat_cnt >= ctx->col_mat_cap) {
        int new_cap = ctx->col_mat_cap * 2;
        int *nt = (int *) realloc(ctx->col_mat_tgt, (size_t) new_cap * sizeof(int));
        const double **ns = (const double **) realloc(ctx->col_mat_src, (size_t) new_cap * sizeof(const double *));
        if (!nt || !ns) return;
        ctx->col_mat_tgt = nt;
        ctx->col_mat_src = ns;
        ctx->col_mat_cap = new_cap;
    }
    ctx->col_mat_tgt[ctx->col_mat_cnt] = nl_k;
    ctx->col_mat_src[ctx->col_mat_cnt] = src_ptr;
    ctx->col_mat_cnt++;
}

static void cudss_klu_t1_mos_gather_add_rhs_impl(KLUmatrix *km, int node, const double *src_ptr)
{
    if (!km || !km->CUDSSctx || node <= 0 || !src_ptr) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->col_rhs_tgt || node > ctx->col_max_rhs) return;

    if (ctx->col_rhs_cnt >= ctx->col_rhs_cap) {
        int new_cap = ctx->col_rhs_cap * 2;
        int *nt = (int *) realloc(ctx->col_rhs_tgt, (size_t) new_cap * sizeof(int));
        const double **ns = (const double **) realloc(ctx->col_rhs_src, (size_t) new_cap * sizeof(const double *));
        if (!nt || !ns) return;
        ctx->col_rhs_tgt = nt;
        ctx->col_rhs_src = ns;
        ctx->col_rhs_cap = new_cap;
    }
    ctx->col_rhs_tgt[ctx->col_rhs_cnt] = node;
    ctx->col_rhs_src[ctx->col_rhs_cnt] = src_ptr;
    ctx->col_rhs_cnt++;
}

static int cudss_klu_t1_mos_gather_finalize_impl(KLUmatrix *km, int has_b4v5, int has_b4)
{
    if (!km || !km->CUDSSctx) return -1;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->col_csc_to_nl || ctx->col_mat_cnt == 0) {
        cudss_klu_free_mos_gather(ctx);
        return -1;
    }

    const int nnz_nl = ctx->nnz_nl;
    const int n_mat = ctx->col_mat_cnt;
    int *m_ptr = (int *) calloc((size_t) (nnz_nl + 1), sizeof(int));
    const double **m_src = (const double **) malloc((size_t) n_mat * sizeof(const double *));
    int *m_cur = (int *) malloc((size_t) (nnz_nl > 0 ? nnz_nl : 1) * sizeof(int));
    if (!m_ptr || !m_src || !m_cur) {
        free(m_ptr); free(m_src); free(m_cur);
        cudss_klu_free_mos_gather(ctx);
        return -1;
    }
    for (int e = 0; e < n_mat; ++e) m_ptr[ctx->col_mat_tgt[e] + 1]++;
    for (int k = 0; k < nnz_nl; ++k) {
        m_ptr[k + 1] += m_ptr[k];
        m_cur[k] = m_ptr[k];
    }
    for (int e = 0; e < n_mat; ++e) {
        int k = ctx->col_mat_tgt[e];
        m_src[m_cur[k]++] = ctx->col_mat_src[e];
    }
    free(m_cur);

    /* Build compact active-node CSR for RHS */
    const int max_nd = ctx->col_max_rhs;
    const int n_rhs = ctx->col_rhs_cnt;
    int *nd_cnt = (int *) calloc((size_t) (max_nd + 1), sizeof(int));
    int *nd_map = (int *) malloc((size_t) (max_nd + 1) * sizeof(int));
    if (!nd_cnt || !nd_map) {
        free(nd_cnt); free(nd_map); free(m_ptr); free(m_src);
        cudss_klu_free_mos_gather(ctx);
        return -1;
    }
    for (int e = 0; e < n_rhs; ++e) nd_cnt[ctx->col_rhs_tgt[e]]++;
    int n_act = 0;
    for (int nd = 1; nd <= max_nd; ++nd) {
        if (nd_cnt[nd] > 0) nd_map[nd] = n_act++;
        else nd_map[nd] = -1;
    }

    int *r_nodes = (int *) malloc((size_t) (n_act > 0 ? n_act : 1) * sizeof(int));
    int *r_ptr   = (int *) calloc((size_t) (n_act + 1), sizeof(int));
    const double **r_src = (const double **) malloc((size_t) (n_rhs > 0 ? n_rhs : 1) * sizeof(const double *));
    int *r_cur   = (int *) malloc((size_t) (n_act > 0 ? n_act : 1) * sizeof(int));
    if (!r_nodes || !r_ptr || !r_src || !r_cur) {
        free(nd_cnt); free(nd_map); free(m_ptr); free(m_src);
        free(r_nodes); free(r_ptr); free(r_src); free(r_cur);
        cudss_klu_free_mos_gather(ctx);
        return -1;
    }
    for (int nd = 1; nd <= max_nd; ++nd) {
        if (nd_map[nd] >= 0) {
            int r = nd_map[nd];
            r_nodes[r] = nd;
            r_ptr[r + 1] = nd_cnt[nd];
        }
    }
    for (int r = 0; r < n_act; ++r) {
        r_ptr[r + 1] += r_ptr[r];
        r_cur[r] = r_ptr[r];
    }
    for (int e = 0; e < n_rhs; ++e) {
        int r = nd_map[ctx->col_rhs_tgt[e]];
        r_src[r_cur[r]++] = ctx->col_rhs_src[e];
    }
    free(nd_cnt); free(nd_map); free(r_cur);

    /* Free temporary collector arrays */
    free(ctx->col_csc_to_nl); ctx->col_csc_to_nl = NULL;
    free(ctx->col_mat_tgt);   ctx->col_mat_tgt = NULL;
    free(ctx->col_mat_src);   ctx->col_mat_src = NULL;
    free(ctx->col_rhs_tgt);   ctx->col_rhs_tgt = NULL;
    free(ctx->col_rhs_src);   ctx->col_rhs_src = NULL;

    ctx->mat_row_ptr = m_ptr;
    ctx->mat_src_ptr = m_src;
    ctx->n_mat_terms = n_mat;
    ctx->n_rhs_nodes = n_act;
    ctx->rhs_nodes   = r_nodes;
    ctx->rhs_row_ptr = r_ptr;
    ctx->rhs_src_ptr = r_src;
    ctx->n_rhs_terms = n_rhs;
    ctx->mos_gather_has_b4v5 = has_b4v5;
    ctx->mos_gather_has_b4   = has_b4;
    ctx->mos_gather_ready = 1;

    if (ctx->verbose) {
        fprintf(stderr,
                "[ngspice-cuDSS L0-B] Parallel CSR MOS gather built: mat_terms=%d -> nnz_nl=%d (other_nl=%d), rhs_terms=%d -> %d active nodes\n",
                n_mat, nnz_nl, ctx->nnz_nl_other, n_rhs, n_act);
    }
    return 0;
}

typedef struct {
    KLUmatrix *km;
    CudssKluCtx *ctx;
    double *ckt_rhs;
    const double *v_cur;
    const double *v_ref;
    double abs_ag0;
    double cur_vtol;
    double l2w_vtol_pri;
    double l2w_vtol_run;
    int check_chord;
    int l2w_active;
    int l2w_exact;
    uint32_t l2w_bank_gen;
    uint32_t l2w_iter_gen;
    int jbad;
    int l2w_knew;
    int l2w_krun;
} CudssMosGatherWork;

static void cudss_klu_t1_mos_gather_omp_work_impl(void *vwork)
{
    CudssMosGatherWork *w = (CudssMosGatherWork *) vwork;
    KLUmatrix *km = w->km;
    CudssKluCtx *ctx = w->ctx;
    double * __restrict__ ckt_rhs = w->ckt_rhs;

    const int nnz_nl = ctx->nnz_nl;
    const double * __restrict__ ax = km->KLUmatrixAx;
    const int * __restrict__ nl_idx = ctx->h_nl_idx;
    const unsigned char * __restrict__ is_other = ctx->h_nl_is_other;
    const int * __restrict__ m_ptr = ctx->mat_row_ptr;
    const double * const * __restrict__ m_src = ctx->mat_src_ptr;
    double * __restrict__ h_nl = ctx->h_Ax_NL;

    const int n_rhs_nodes = ctx->n_rhs_nodes;
    const int * __restrict__ r_nodes = ctx->rhs_nodes;
    const int * __restrict__ r_ptr = ctx->rhs_row_ptr;
    const double * const * __restrict__ r_src = ctx->rhs_src_ptr;

    if (w->check_chord) {
        const double * __restrict__ h_fac   = ctx->h_Ax_NL_fac;
        const double * __restrict__ h_gdiag = ctx->h_nl_gdiag;
        const double * __restrict__ h_cdiag = ctx->h_nl_cdiag;
        const int * __restrict__ h_col_old  = ctx->h_nl_col_old;
        const double * __restrict__ v_cur   = w->v_cur;
        const double * __restrict__ v_ref   = w->v_ref;
        const double jtol   = ctx->chord_jtol;
        const double jfloor = ctx->chord_jfloor;
        const double dtol   = ctx->chord_dtol;
        const double vtol   = w->cur_vtol;
        const double abs_ag0 = w->abs_ag0;
        const int use_vtol  = (vtol > 0.0 && v_cur != NULL && v_ref != NULL && h_col_old != NULL);
        const int l2w_act   = w->l2w_active;
        const double vtol_pri = w->l2w_vtol_pri;
        const double vtol_run = w->l2w_vtol_run;
        const uint32_t b_gen  = w->l2w_bank_gen;
        const uint32_t i_gen  = w->l2w_iter_gen;
        const int * __restrict__ h_nl_row      = l2w_act ? ctx->h_nl_row     : NULL;
        const uint32_t * __restrict__ h_bgen   = l2w_act ? ctx->h_w_bank_gen : NULL;
        uint32_t * __restrict__ h_igen         = l2w_act ? ctx->h_w_iter_gen : NULL;
        uint32_t * __restrict__ h_rgen         = l2w_act ? ctx->h_w_run_gen  : NULL;
        int * __restrict__ h_new_rows          = l2w_act ? ctx->h_w_new_rows : NULL;
        int * __restrict__ h_run_rows          = l2w_act ? ctx->h_w_run_rows : NULL;
        const int max_track = (ctx->gmres_en > 0 && ctx->gmres_ready) ? (cudss_gmres_k_bad_limit(ctx) + 1) : 1;
        const int l2w_kstop = l2w_act ? (cudss_l2w_k_new_max(ctx, w->l2w_exact) + 1) : 0;
        const double l2w_jrel = w->l2w_exact ? 0.02 : 0.15;
        const double l2w_jflr = w->l2w_exact ? 1.0e-8 : 1.0e-6;
        int local_bad = 0;

#ifdef USE_OMP
#pragma omp for schedule(static) nowait
#endif
        for (int k = 0; k < nnz_nl; ++k) {
            double acc = is_other[k] ? ax[nl_idx[k]] : 0.0;
            const int p0 = m_ptr[k];
            const int p1 = m_ptr[k + 1];
            for (int p = p0; p < p1; ++p) {
                acc += *(m_src[p]);
            }
            h_nl[k] = acc;
            int need_j = (local_bad < max_track);
            int need_w = (l2w_act && __atomic_load_n(&w->l2w_knew, __ATOMIC_RELAXED) < l2w_kstop);
            if (need_j || need_w) {
                double f = h_fac[k];
                double d = fabs(acc - f);
                if (d > 0.0) {
                    double dv_col = use_vtol ? fabs(v_cur[h_col_old[k]] - v_ref[h_col_old[k]]) : 1.0;
                    double ddv = use_vtol ? (d * dv_col) : 1.0e30;
                    if (need_j) {
                        double tol = jtol * (fabs(f) + jfloor);
                        if (dtol > 0.0) {
                            tol += dtol * (h_gdiag[k] + abs_ag0 * h_cdiag[k]);
                        }
                        if (d > tol && (!use_vtol || ddv > vtol)) {
                            local_bad++;
                        }
                    }
                    if (need_w && d > l2w_jrel * fabs(f) + l2w_jflr) {
                        int is_pri = (!use_vtol || ddv > vtol_pri);
                        int is_run = (!is_pri && ddv > vtol_run);
                        if (is_pri || is_run) {
                            int row = h_nl_row[k];
                            if (h_bgen[row] != b_gen) {
                                if (is_pri) {
                                    if (__atomic_exchange_n(&h_igen[row], i_gen, __ATOMIC_RELAXED) != i_gen) {
                                        int pos = __atomic_fetch_add(&w->l2w_knew, 1, __ATOMIC_RELAXED);
                                        if (pos < 64) h_new_rows[pos] = row;
                                    }
                                } else if (__atomic_load_n(&w->l2w_krun, __ATOMIC_RELAXED) < 32) {
                                    if (__atomic_exchange_n(&h_rgen[row], i_gen, __ATOMIC_RELAXED) != i_gen) {
                                        int pos = __atomic_fetch_add(&w->l2w_krun, 1, __ATOMIC_RELAXED);
                                        if (pos < 64) h_run_rows[pos] = row;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (local_bad > 0) {
#ifdef USE_OMP
#pragma omp atomic update
#endif
            w->jbad += local_bad;
        }
    } else {
#ifdef USE_OMP
#pragma omp for schedule(static) nowait
#endif
        for (int k = 0; k < nnz_nl; ++k) {
            double acc = is_other[k] ? ax[nl_idx[k]] : 0.0;
            const int p0 = m_ptr[k];
            const int p1 = m_ptr[k + 1];
            for (int p = p0; p < p1; ++p) {
                acc += *(m_src[p]);
            }
            h_nl[k] = acc;
        }
    }

    if ((ctx->chord_vtol > 0.0 || ctx->chord_vtol1 > 0.0) &&
        ctx->h_nl_act_cols && ctx->h_v_next_iter && w->v_cur) {
        const int n_ac = ctx->n_nl_act_cols;
        const int * __restrict__ ac = ctx->h_nl_act_cols;
        const double * __restrict__ vc = w->v_cur;
        double * __restrict__ vn = ctx->h_v_next_iter;
#ifdef USE_OMP
#pragma omp for schedule(static) nowait
#endif
        for (int i = 0; i < n_ac; ++i) {
            int co = ac[i];
            vn[co] = vc[co];
        }
    }

#ifdef USE_OMP
#pragma omp for schedule(static)
#endif
    for (int r = 0; r < n_rhs_nodes; ++r) {
        const int nd = r_nodes[r];
        double acc = ckt_rhs[nd];
        const int p0 = r_ptr[r];
        const int p1 = r_ptr[r + 1];
        for (int p = p0; p < p1; ++p) {
            acc += *(r_src[p]);
        }
        ckt_rhs[nd] = acc;
    }
}

static void cudss_klu_t1_mos_gather_fill_work(
    CudssMosGatherWork *w, KLUmatrix *km, CudssKluCtx *ctx,
    double *ckt_rhs, const double *v_cur, double ag0, int is_pred)
{
    w->km = km;
    w->ctx = ctx;
    w->ckt_rhs = ckt_rhs;
    w->v_cur = v_cur;
    w->abs_ag0 = fabs(ag0);
    if (!is_pred && ctx->h_v_prev_iter_valid && ctx->h_v_prev_iter) {
        w->v_ref = ctx->h_v_prev_iter;
        w->cur_vtol = ctx->chord_vtol;
    } else {
        w->v_ref = ctx->h_v_fac;
        w->cur_vtol = ctx->chord_vtol1;
    }
    w->check_chord = ((ctx->chord_mode > 0 || ctx->gmres_en > 0 || ctx->l2w_en > 0) &&
                      ctx->chord_ready && ctx->chord_fac_valid &&
                      !ctx->chord_force_refac && ctx->chord_streak < ctx->chord_max_streak);
    double ag_ref = fabs(ctx->chord_ag0_fac);
    if (ag_ref < 1.0) ag_ref = 1.0;
    int ag0_same = (fabs(ag0 - ctx->chord_ag0_fac) <= 1.0e-7 * ag_ref);
    int is_dc_exact = (km->CUDSS_in_dc > 0 && !km->CUDSS_in_dctran) ? 1 : 0;
    int eff_exact = (ctx->gmres_exact_mode || is_dc_exact || (is_pred && !km->CUDSS_gear_pred_active)) ? 1 : 0;
    double vsc = eff_exact ? 0.02 : 0.35;
    w->l2w_active = (w->check_chord && ag0_same && ctx->l2w_en > 0 && ctx->l2w_ready && ctx->h_nl_row != NULL);
    w->l2w_exact  = eff_exact;
    w->l2w_vtol_pri = vsc * w->cur_vtol;
    w->l2w_vtol_run = 0.25 * vsc * w->cur_vtol;
    w->l2w_bank_gen = ctx->l2w_bank_gen;
    w->l2w_iter_gen = w->l2w_active ? cudss_l2w_next_iter_gen(ctx) : 0;
    w->jbad = 0;
    w->l2w_knew = 0;
    w->l2w_krun = 0;
}

static void cudss_klu_t1_mos_gather_execute_impl(KLUmatrix *km, double *ckt_rhs, const double *v_cur, double ag0, int is_pred)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->mos_gather_ready) return;

    CudssMosGatherWork w;
    cudss_klu_t1_mos_gather_fill_work(&w, km, ctx, ckt_rhs, v_cur, ag0, is_pred);

#ifdef USE_OMP
    if (ctx->nnz_nl >= ctx->gather_omp_min) {
#pragma omp parallel
        {
            cudss_klu_t1_mos_gather_omp_work_impl(&w);
        }
    } else
#endif
    {
        cudss_klu_t1_mos_gather_omp_work_impl(&w);
    }
    ctx->t1_h_ax_nl_ready = 1;
    ctx->chord_j_precomp_valid = w.check_chord;
    ctx->chord_j_precomp_nbad  = w.jbad;
    ctx->l2w_precomp_valid     = w.l2w_active;
    ctx->l2w_precomp_knew      = w.l2w_knew;
    ctx->l2w_precomp_krun      = w.l2w_krun;
    if ((ctx->chord_vtol > 0.0 || ctx->chord_vtol1 > 0.0) &&
        ctx->h_nl_act_cols && ctx->h_v_next_iter && w.v_cur) {
        double *tmp_v = ctx->h_v_prev_iter;
        ctx->h_v_prev_iter = ctx->h_v_next_iter;
        ctx->h_v_next_iter = tmp_v;
        ctx->h_v_prev_iter_valid = 1;
    }
}

static int cudss_klu_t1_mos_gather_prepare_impl(
    KLUmatrix *km, double *ckt_rhs, const double *v_cur, double ag0, int is_pred,
    void *storage_buf, size_t storage_bytes)
{
    if (!km || !km->CUDSSctx || !storage_buf || storage_bytes < sizeof(CudssMosGatherWork))
        return 0;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->mos_gather_ready) return 0;
    cudss_klu_t1_mos_gather_fill_work((CudssMosGatherWork *) storage_buf, km, ctx, ckt_rhs, v_cur, ag0, is_pred);
    return 1;
}

static void cudss_klu_t1_mos_gather_finish_impl(void *storage_buf)
{
    CudssMosGatherWork *w = (CudssMosGatherWork *) storage_buf;
    CudssKluCtx *ctx = w->ctx;
    ctx->t1_h_ax_nl_ready = 1;
    ctx->chord_j_precomp_valid = w->check_chord;
    ctx->chord_j_precomp_nbad  = w->jbad;
    ctx->l2w_precomp_valid     = w->l2w_active;
    ctx->l2w_precomp_knew      = w->l2w_knew;
    ctx->l2w_precomp_krun      = w->l2w_krun;
    if ((ctx->chord_vtol > 0.0 || ctx->chord_vtol1 > 0.0) &&
        ctx->h_nl_act_cols && ctx->h_v_next_iter && w->v_cur) {
        double *tmp_v = ctx->h_v_prev_iter;
        ctx->h_v_prev_iter = ctx->h_v_next_iter;
        ctx->h_v_next_iter = tmp_v;
        ctx->h_v_prev_iter_valid = 1;
    }
}

static int cudss_klu_t1_mos_gather_flags_impl(KLUmatrix *km, int *has_b4v5, int *has_b4)
{
    if (!km || !km->CUDSSctx) return 0;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (has_b4v5) *has_b4v5 = ctx->mos_gather_has_b4v5;
    if (has_b4)   *has_b4   = ctx->mos_gather_has_b4;
    return ctx->mos_gather_ready;
}

static void cudss_klu_t1_preassemble_linear_impl(KLUmatrix *km, double ag0)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->t1_gpu_ready) return;
    if (ctx->t1_lin_preassembled && ctx->t1_preassembled_ag0 == ag0) return;
    if (cudss_t1_preassemble_linear_gpu(ctx->d_Ax, ctx->d_Ax_Gconst, ctx->d_Ax_Clin,
                                        ag0, ctx->nz, g_cudss_stream) == 0) {
        ctx->t1_lin_preassembled = 1;
        ctx->t1_preassembled_ag0 = ag0;
    }
}

/*
 * Called from SMPreorder() (full_factor=1) or SMPluFac() (full_factor=0).
 * gmin_gpu is non-zero ONLY when T1-1 fast path deferred Gmin addition to GPU.
 */
static void cudss_klu_t1_set_volt_mask_impl(KLUmatrix *km, const unsigned char *is_volt_1based, int size)
{
    if (!km || !km->CUDSSctx || !is_volt_1based || size <= 0) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    int n = ctx->n;
    if (n <= 0) return;
    unsigned char *h_mask = (unsigned char *) calloc((size_t) n, 1);
    if (!h_mask) return;
    for (int i = 0; i < n; ++i) {
        unsigned int old_nd = (km->KLUmatrixNodeCollapsingNewToOld)
                              ? km->KLUmatrixNodeCollapsingNewToOld[i + 1]
                              : (unsigned int) (i + 1);
        h_mask[i] = (old_nd > 0 && (int) old_nd <= size) ? is_volt_1based[old_nd] : 0;
    }
    if (!ctx->d_is_volt) {
        if (cudaMalloc((void **) &ctx->d_is_volt, (size_t) n) != cudaSuccess) {
            ctx->d_is_volt = NULL;
            free(h_mask);
            return;
        }
    }
    cudaMemcpyAsync(ctx->d_is_volt, h_mask, (size_t) n, cudaMemcpyHostToDevice, g_cudss_stream);
    cudaStreamSynchronize(g_cudss_stream);
    free(h_mask);
}

static double *cudss_klu_get_pinned_rhs_impl(KLUmatrix *km)
{
    if (!km || !km->CUDSSctx) return NULL;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    return ctx->reg_Interm;
}

static void cudss_klu_t1_register_rhs_impl(KLUmatrix *km, double *rhs0, double *rhs1, int len)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!rhs0 || !rhs1 || len <= 1) {
        if (ctx->reg_rhs0 || ctx->reg_rhs1) {
            if (g_cudss_stream) cudaStreamSynchronize(g_cudss_stream);
            if (ctx->reg_rhs0) { cudaHostUnregister(ctx->reg_rhs0); ctx->reg_rhs0 = NULL; }
            if (ctx->reg_rhs1) { cudaHostUnregister(ctx->reg_rhs1); ctx->reg_rhs1 = NULL; }
        }
        return;
    }
    if (len < ctx->n + 1) return;
    if ((ctx->reg_rhs0 == rhs0 && ctx->reg_rhs1 == rhs1) ||
        (ctx->reg_rhs0 == rhs1 && ctx->reg_rhs1 == rhs0)) return;
    if (ctx->reg_rhs0 || ctx->reg_rhs1) {
        if (g_cudss_stream) cudaStreamSynchronize(g_cudss_stream);
        if (ctx->reg_rhs0) { cudaHostUnregister(ctx->reg_rhs0); ctx->reg_rhs0 = NULL; }
        if (ctx->reg_rhs1) { cudaHostUnregister(ctx->reg_rhs1); ctx->reg_rhs1 = NULL; }
    }
    size_t bytes = (size_t) len * sizeof(double);
    if (cudaHostRegister(rhs0, bytes, cudaHostRegisterDefault) == cudaSuccess)
        ctx->reg_rhs0 = rhs0;
    else
        (void) cudaGetLastError();
    if (rhs1 != rhs0) {
        if (cudaHostRegister(rhs1, bytes, cudaHostRegisterDefault) == cudaSuccess)
            ctx->reg_rhs1 = rhs1;
        else
            (void) cudaGetLastError();
    }
}

static int cudss_klu_rhs_is_pinned(const KLUmatrix *km, const double *rhs)
{
    if (!km || !km->CUDSSctx || !rhs) return 0;
    const CudssKluCtx *ctx = (const CudssKluCtx *) km->CUDSSctx;
    return (ctx->reg_rhs0 != NULL && (rhs == ctx->reg_rhs0 || rhs == ctx->reg_rhs1)) ? 1 : 0;
}

static int cudss_klu_factor(KLUmatrix *km, int full_factor, double piv_tol, double piv_rel, double gmin_gpu)
{
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    (void) piv_tol;
    (void) piv_rel;

    /* Step 1: Populate d_Ax on GPU (or skip cuDSS refactor via Tier L2-A/K/W Chord+Woodbury+GMRES!) */
    ctx->pending_chord_solve = 0;
    ctx->pending_gmres_reason = 0;
    ctx->l2w_pending_mode = 0;
    ctx->l2w_pending_knew = 0;
    ctx->l2w_pending_bucket = -1;
    ctx->cal_pending_type = 0;
    if (km->CUDSS_chord_iterno <= 1) {
        ctx->chord_prev_dv = 1.0e30;
        ctx->chord_prev_res = 1.0e30;
        ctx->chord_last_was_chord = 0;
    }
    if (ctx->profile_gpu) cudaEventRecord(ctx->ev_t0, g_cudss_stream);
    if (km->CUDSS_t1_load_mode == 2 && ctx->t1_gpu_ready) {
        /* T1-1 / L0-B+C Fast Path: direct pinned h_Ax_NL upload */
        double * __restrict__ h_nl = ctx->h_Ax_NL;
        const int nnz_nl = ctx->nnz_nl;
        if (!ctx->t1_h_ax_nl_ready) {
            const double * __restrict__ ax = km->KLUmatrixAx;
            const int * __restrict__ nl_idx = ctx->h_nl_idx;
#ifdef USE_OMP
#pragma omp parallel for if(nnz_nl >= 8192) schedule(static)
#endif
            for (int k = 0; k < nnz_nl; ++k) {
                h_nl[k] = ax[nl_idx[k]];
            }
        }
        ctx->t1_h_ax_nl_ready = 0;

        /* Tier L2-A/B/K/W: Decide whether to reuse L_fac U_fac (Chord, Cached Woodbury, or Right-GMRES) */
        const int reuse_lu_en = (ctx->chord_mode > 0 || (ctx->gmres_en > 0 && ctx->gmres_ready) ||
                                 (ctx->l2w_en > 0 && ctx->l2w_ready));
        int j_precomp = ctx->chord_j_precomp_valid;
        int j_precomp_nbad = ctx->chord_j_precomp_nbad;
        int l2w_precomp = ctx->l2w_precomp_valid;
        int l2w_knew = ctx->l2w_precomp_knew;
        int l2w_krun = ctx->l2w_precomp_krun;
        ctx->chord_j_precomp_valid = 0;
        ctx->l2w_precomp_valid = 0;
        int try_reason = 0; /* 1=chord(+rescue), 2=jtol_bypass/woodbury, 3=exact_newton */
        int allow_ok = 0;
        if (km->CUDSS_chord_allow > 0) {
            if (ctx->chord_mode > 0 && km->CUDSS_chord_allow <= ctx->chord_mode) {
                allow_ok = 1;
            } else if ((ctx->gmres_en > 0 && ctx->gmres_ready) || (ctx->l2w_en > 0 && ctx->l2w_ready)) {
                /* Mode 3 (noncon or unpredicted PRED) & conservative: Exact-Newton Woodbury/Krylov only */
                allow_ok = 2;
            }
        }
        const int eff_max_it = (allow_ok == 2 && km->CUDSS_in_dc > 0)
                               ? ((ctx->chord_max_iterno > 40) ? ctx->chord_max_iterno : 40)
                               : ctx->chord_max_iterno;
        if (reuse_lu_en && ctx->chord_ready && ctx->chord_fac_valid &&
            !full_factor && ctx->has_factored && !ctx->need_reanalyze &&
            allow_ok > 0 &&
            km->CUDSS_chord_iterno <= eff_max_it &&
            km->CUDSS_chord_vprev != NULL &&
            gmin_gpu == ctx->chord_gmin_fac)
        {
            if (ctx->chord_force_refac) {
                ctx->n_chord_refac_stall++;
            } else if (ctx->chord_streak >= ctx->chord_max_streak) {
                ctx->n_chord_refac_streak++;
            } else {
                double ag0_cur = km->CUDSS_t1_ag0;
                double ag0_ref = fabs(ctx->chord_ag0_fac);
                if (ag0_ref < 1.0) ag0_ref = 1.0;
                const double R_cur = cudss_gmres_est_ratio(ctx);
                /* v0.9: R-adaptive ag0_tol: for R < 11 (SAR/DSM/med PEX), tighten to 0.05 so ag0
                 * stays synced for L2-W & skips Clin scans; for high-R >= 11 (large/xl), keep 0.50
                 * because L2-K GMRES handles delta-ag0 cheaper than an expensive Refactor. */
                double eff_ag0_tol = ctx->chord_ag0_tol_user
                                     ? ctx->chord_ag0_tol
                                     : ((R_cur < 11.0) ? 0.05 : ctx->chord_ag0_tol);
                if (fabs(ag0_cur - ctx->chord_ag0_fac) > eff_ag0_tol * ag0_ref) {
                    ctx->n_chord_refac_ag0++;
                } else {
                    const int k_bad_lim = (ctx->gmres_en > 0 && ctx->gmres_ready) ? cudss_gmres_k_bad_limit(ctx) : 0;
                    const int is_exact  = (allow_ok == 2 || ctx->gmres_exact_mode) ? 1 : 0;
                    const int ag0_same  = (fabs(ag0_cur - ctx->chord_ag0_fac) <= 1.0e-7 * ag0_ref);
                    int n_jbad = 0;
                    if (j_precomp) {
                        n_jbad = j_precomp_nbad;
                    } else {
                        const double * __restrict__ h_fac   = ctx->h_Ax_NL_fac;
                        const double * __restrict__ h_gdiag = ctx->h_nl_gdiag;
                        const double * __restrict__ h_cdiag = ctx->h_nl_cdiag;
                        const int * __restrict__ h_col_old  = ctx->h_nl_col_old;
                        const double * __restrict__ v_cur   = km->CUDSS_chord_vprev;
                        const int use_step = (km->CUDSS_chord_iterno >= 2 &&
                                              ctx->h_v_prev_iter_valid &&
                                              ctx->h_v_prev_iter != NULL);
                        const double * __restrict__ v_ref   = use_step ? ctx->h_v_prev_iter : ctx->h_v_fac;
                        const double jtol   = ctx->chord_jtol;
                        const double jfloor = ctx->chord_jfloor;
                        const double dtol   = ctx->chord_dtol;
                        const double vtol   = (km->CUDSS_chord_iterno >= 2) ? ctx->chord_vtol : ctx->chord_vtol1;
                        const double abs_ag0 = fabs(ag0_cur);
                        const int use_vtol  = (vtol > 0.0 && v_cur != NULL && v_ref != NULL && h_col_old != NULL);
                        const int max_track = k_bad_lim + 1;
                        const int l2w_act   = (ag0_same && ctx->l2w_en > 0 && ctx->l2w_ready && ctx->h_nl_row != NULL);
                        const int l2w_kstop = l2w_act ? (cudss_l2w_k_new_max(ctx, is_exact) + 1) : 0;
                        const double l2w_jrel = is_exact ? 0.02 : 0.15;
                        const double l2w_jflr = is_exact ? 1.0e-8 : 1.0e-6;
                        const double vsc      = is_exact ? 0.02 : 0.35;
                        const double vtol_pri = vsc * vtol;
                        const double vtol_run = 0.25 * vsc * vtol;
                        const uint32_t b_gen  = ctx->l2w_bank_gen;
                        const uint32_t i_gen  = l2w_act ? cudss_l2w_next_iter_gen(ctx) : 0;
                        l2w_precomp = l2w_act;
                        l2w_knew = 0;
                        l2w_krun = 0;
#ifdef USE_OMP
#pragma omp parallel for if(nnz_nl >= 16384) schedule(static) reduction(+:n_jbad)
#endif
                        for (int k = 0; k < nnz_nl; ++k) {
                            int need_j = (n_jbad < max_track);
                            int need_w = (l2w_act && __atomic_load_n(&l2w_knew, __ATOMIC_RELAXED) < l2w_kstop);
                            if (!need_j && !need_w) continue;
                            double f = h_fac[k];
                            double d = fabs(h_nl[k] - f);
                            if (d > 0.0) {
                                double ddv = use_vtol ? (d * fabs(v_cur[h_col_old[k]] - v_ref[h_col_old[k]])) : 1.0e30;
                                if (need_j) {
                                    double tol = jtol * (fabs(f) + jfloor);
                                    if (dtol > 0.0) tol += dtol * (h_gdiag[k] + abs_ag0 * h_cdiag[k]);
                                    if (d > tol && (!use_vtol || ddv > vtol)) n_jbad++;
                                }
                                if (need_w && d > l2w_jrel * fabs(f) + l2w_jflr) {
                                    int is_pri = (!use_vtol || ddv > vtol_pri);
                                    int is_run = (!is_pri && ddv > vtol_run);
                                    if (is_pri || is_run) {
                                        int row = ctx->h_nl_row[k];
                                        if (ctx->h_w_bank_gen[row] != b_gen) {
                                            if (is_pri) {
                                                if (__atomic_exchange_n(&ctx->h_w_iter_gen[row], i_gen, __ATOMIC_RELAXED) != i_gen) {
                                                    int pos = __atomic_fetch_add(&l2w_knew, 1, __ATOMIC_RELAXED);
                                                    if (pos < 64) ctx->h_w_new_rows[pos] = row;
                                                }
                                            } else if (__atomic_load_n(&l2w_krun, __ATOMIC_RELAXED) < 32) {
                                                if (__atomic_exchange_n(&ctx->h_w_run_gen[row], i_gen, __ATOMIC_RELAXED) != i_gen) {
                                                    int pos = __atomic_fetch_add(&l2w_krun, 1, __ATOMIC_RELAXED);
                                                    if (pos < 64) ctx->h_w_run_rows[pos] = row;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    const int ski_ok    = ((double) ctx->gmres_cum_extra < 0.85 * R_cur);
                    const double l2w_ski_lim = 1.4 * R_cur;
                    const int r_cap     = ag0_same ? cudss_l2w_r_cap(ctx) : 0;
                    const int k_new_max = ag0_same ? cudss_l2w_k_new_max(ctx, is_exact) : 0;
                    if (n_jbad == 0) {
                        if (ag0_same && ctx->l2w_ready && ctx->l2w_r_bank > 0 && r_cap > 0) {
                            /* Cached-Y costs only ~20 us (0.08 solve); always reuse paid-for bank! */
                            try_reason = is_exact ? 3 : 1;
                            ctx->l2w_pending_mode = 1;
                        } else {
                            try_reason = is_exact ? 3 : 1;
                        }
                    } else {
                        /* Try Tier L2-W (Cached or Incremental Multi-RHS Woodbury) when ag0 is within tol! */
                        int l2w_picked = 0;
                        if (ag0_same && l2w_precomp && ctx->l2w_ready && r_cap > 0) {
                            if (l2w_knew == 0 && ctx->l2w_r_bank > 0) {
                                /* All active rows already live in VRAM bank Y! Only 1 RHS solve! */
                                try_reason = is_exact ? 3 : 2;
                                ctx->l2w_pending_mode = 1;
                                l2w_picked = 1;
                            } else if (l2w_knew >= 1 && l2w_knew <= k_new_max &&
                                       (ctx->l2w_r_bank + l2w_knew <= r_cap)) {
                                int b = cudss_l2w_pick_bucket(ctx, l2w_knew + 1);
                                if (b >= 0) {
                                    int B = k_l2w_buckets[b];
                                    double ex = cudss_l2w_bucket_extra_eq(B);
                                    if (ex < 0.70 * R_cur && (ctx->l2w_cum_extra_eq + ex < l2w_ski_lim)) {
                                        /* Speculative free bucket padding with runner-up rows */
                                        int kn = l2w_knew;
                                        int kr = (l2w_krun > 64) ? 64 : l2w_krun;
                                        uint32_t ig = ctx->l2w_iter_gen;
                                        uint32_t bg = ctx->l2w_bank_gen;
                                        for (int ri = 0; ri < kr && (kn + 1) < B && (ctx->l2w_r_bank + kn) < r_cap; ++ri) {
                                            int rr = ctx->h_w_run_rows[ri];
                                            if (ctx->h_w_bank_gen[rr] != bg && ctx->h_w_iter_gen[rr] != ig) {
                                                ctx->h_w_iter_gen[rr] = ig;
                                                ctx->h_w_new_rows[kn++] = rr;
                                            }
                                        }
                                        try_reason = is_exact ? 3 : 2;
                                        ctx->l2w_pending_mode = 2;
                                        ctx->l2w_pending_knew = kn;
                                        ctx->l2w_pending_bucket = b;
                                        l2w_picked = 1;
                                    }
                                }
                            }
                        }
                        if (!l2w_picked) {
                            if (ctx->gmres_en > 0 && ctx->gmres_ready &&
                                k_bad_lim > 0 && n_jbad <= k_bad_lim && ski_ok) {
                                try_reason = is_exact ? 3 : 2;
                            } else {
                                ctx->n_chord_refac_jtol++;
                            }
                        }
                    }
                }
            }
        }

        /* Update h_v_prev_iter only when mos_gather did not already swap it in parallel */
        if (!j_precomp && (ctx->chord_vtol > 0.0 || ctx->chord_vtol1 > 0.0) &&
            ctx->h_v_prev_iter && km->CUDSS_chord_vprev && ctx->h_v_fac_size > 0) {
            if (ctx->h_nl_act_cols) {
                const int n_ac = ctx->n_nl_act_cols;
                const int * __restrict__ ac = ctx->h_nl_act_cols;
                const double * __restrict__ vc = km->CUDSS_chord_vprev;
                double * __restrict__ vp = ctx->h_v_prev_iter;
                for (int i = 0; i < n_ac; ++i) vp[ac[i]] = vc[ac[i]];
            } else {
                memcpy(ctx->h_v_prev_iter + 1, km->CUDSS_chord_vprev + 1,
                       (size_t) ctx->h_v_fac_size * sizeof(double));
            }
            ctx->h_v_prev_iter_valid = 1;
        }

        if (nnz_nl > 0) {
            cudaError_t ce = cudaMemcpyAsync(ctx->d_Ax_NL, h_nl,
                                             (size_t) nnz_nl * sizeof(double),
                                             cudaMemcpyHostToDevice, g_cudss_stream);
            if (ce != cudaSuccess) return 1;
        }

        if (try_reason > 0) {
            /* SKIP cuDSS REFACTORIZATION! Chord or Row-Weighted Right-GMRES happens in cudss_klu_solve. */
            ctx->pending_chord_solve = 1;
            ctx->pending_gmres_reason = try_reason;
            ctx->pending_async_refac = 0;
            ctx->chord_cur_ag0 = km->CUDSS_t1_ag0;
            ctx->chord_cur_gmin = gmin_gpu;
            ctx->chord_streak++;
            ctx->n_chord_skip++;
            if (ctx->profile_gpu) {
                cudaEventRecord(ctx->ev_t1, g_cudss_stream);
                cudaEventRecord(ctx->ev_t2, g_cudss_stream);
            }
            if (km->KLUmatrixCommon) km->KLUmatrixCommon->status = KLU_OK;
            return 0;
        }

        /* Fresh refactorization path: O(1) pinned pointer swap (zero 450 KB host memcpy!) */
        double *save_fac_dev = NULL;
        if (reuse_lu_en && ctx->chord_ready && nnz_nl > 0) {
            double *tmp_nl = ctx->h_Ax_NL_fac;
            ctx->h_Ax_NL_fac = ctx->h_Ax_NL;
            ctx->h_Ax_NL = tmp_nl;
            if ((ctx->chord_vtol > 0.0 || ctx->chord_vtol1 > 0.0) &&
                ctx->h_v_fac && km->CUDSS_chord_vprev && ctx->h_v_fac_size > 0) {
                if (ctx->h_nl_act_cols) {
                    const int n_ac = ctx->n_nl_act_cols;
                    const int * __restrict__ ac = ctx->h_nl_act_cols;
                    const double * __restrict__ vc = km->CUDSS_chord_vprev;
                    double * __restrict__ vf = ctx->h_v_fac;
                    for (int i = 0; i < n_ac; ++i) vf[ac[i]] = vc[ac[i]];
                } else {
                    memcpy(ctx->h_v_fac + 1, km->CUDSS_chord_vprev + 1,
                           (size_t) ctx->h_v_fac_size * sizeof(double));
                }
            }
            save_fac_dev = ctx->d_Ax_NL_fac;
            ctx->chord_ag0_fac = km->CUDSS_t1_ag0;
            ctx->chord_gmin_fac = gmin_gpu;
            ctx->chord_fac_valid = 1;
            ctx->chord_streak = 0;
            ctx->chord_force_refac = 0;
            ctx->gmres_cum_extra = 0;
            ctx->gmres_prev_m = 0;
            cudss_l2w_reset_bank(ctx);
        }

        if (ctx->t1_lin_preassembled && ctx->t1_preassembled_ag0 == km->CUDSS_t1_ag0) {
            ctx->t1_lin_preassembled = 0;
            if (cudss_t1_scatter_nl_and_gmin_gpu(ctx->d_Ax, ctx->d_nl_idx, ctx->d_Ax_NL,
                                                 save_fac_dev, nnz_nl, ctx->d_diag_idx, ctx->n_diag,
                                                 gmin_gpu, g_cudss_stream) != 0) {
                ctx->chord_fac_valid = 0;
                return 1;
            }
        } else {
            ctx->t1_lin_preassembled = 0;
            if (cudss_t1_assemble_matrix_gpu(ctx->d_Ax, ctx->d_Ax_Gconst, ctx->d_Ax_Clin,
                                             km->CUDSS_t1_ag0, ctx->d_nl_idx, ctx->d_Ax_NL,
                                             save_fac_dev, ctx->nz, nnz_nl, ctx->d_diag_idx, ctx->n_diag,
                                             gmin_gpu, g_cudss_stream) != 0) {
                ctx->chord_fac_valid = 0;
                return 1;
            }
        }
        km->CUDSS_t1_load_mode = 3; /* d_Ax is now current on GPU */
        ctx->n_t1_fast_refac++;
    } else if (km->CUDSS_t1_load_mode != 3) {
        ctx->t1_lin_preassembled = 0;
        ctx->t1_h_ax_nl_ready = 0;
        ctx->chord_fac_valid = 0;
        cudss_l2w_reset_bank(ctx);
        /* Standard full host Ax upload (DC OP, MODEINITTRAN, or T1=0) */
        cudaError_t ce = cudaMemcpyAsync(ctx->d_Ax, km->KLUmatrixAx,
                                         (size_t) ctx->nz * sizeof(double),
                                         cudaMemcpyHostToDevice, g_cudss_stream);
        if (ce != cudaSuccess) return 1;
        km->CUDSS_t1_load_mode = 3;
    }
    /* Note: if CUDSS_t1_load_mode == 3, d_Ax is already up-to-date on GPU (e.g. E_SINGULAR retry) */

    int phase = (full_factor || !ctx->has_factored || ctx->need_reanalyze)
                ? CUDSS_PHASE_FACTORIZATION
                : CUDSS_PHASE_REFACTORIZATION;

    /* Auto-heal stale MC64 matching if a previous singular iteration triggered Recovery 3 */
    if (ctx->need_reanalyze && phase == CUDSS_PHASE_FACTORIZATION) {
        cudssStatus_t st_a = cudssExecute(g_cudss_handle, CUDSS_PHASE_ANALYSIS,
                                          ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
        cudaStreamSynchronize(g_cudss_stream);
        if (st_a == CUDSS_STATUS_SUCCESS) {
            ctx->n_analysis++;
            ctx->need_reanalyze = 0;
        }
    }

    /* Step 2A: T1-3 Fused Async Single-Stream Path for Refactorization */
    if (phase == CUDSS_PHASE_REFACTORIZATION && ctx->t1_async_fused) {
        int cal_r = ((ctx->gmres_en > 0 || ctx->l2w_en > 0) && ctx->ev_cal0 && ctx->ev_cal1 &&
                     ((ctx->n_refactor >= 2 && ctx->n_refactor <= 5) || ((ctx->n_refactor & 63) == 4)));
        if (ctx->profile_gpu) cudaEventRecord(ctx->ev_t1, g_cudss_stream);
        if (cal_r) cudaEventRecord(ctx->ev_cal0, g_cudss_stream);
        cudssStatus_t st = cudssExecute(g_cudss_handle, CUDSS_PHASE_REFACTORIZATION,
                                        ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
        if (cal_r) {
            cudaEventRecord(ctx->ev_cal1, g_cudss_stream);
            ctx->cal_pending_type = 1;
        }
        if (ctx->profile_gpu) cudaEventRecord(ctx->ev_t2, g_cudss_stream);
        if (st != CUDSS_STATUS_SUCCESS) {
            cudaStreamSynchronize(g_cudss_stream);
            ctx->cal_pending_type = 0;
            ctx->chord_fac_valid = 0;
            cudss_l2w_reset_bank(ctx);
            ctx->n_singular++;
            if (km->KLUmatrixCommon) km->KLUmatrixCommon->status = KLU_SINGULAR;
            return E_SINGULAR;
        }
        ctx->pending_async_refac = 1;
        ctx->n_refactor++;
        if (km->KLUmatrixCommon) km->KLUmatrixCommon->status = KLU_OK;
        return 0; /* Return IMMEDIATELY — CPU gathers RHS concurrently with GPU refactor! */
    }

    /* Step 2B: Synchronous Path (full factorization, or T1-3 async disabled) */
    ctx->pending_async_refac = 0;
    int info = 0;
    cudssDataSet(g_cudss_handle, ctx->data, CUDSS_DATA_INFO, &info, sizeof(info));

    cudssStatus_t st = cudssExecute(g_cudss_handle, phase,
                                    ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
    cudaStreamSynchronize(g_cudss_stream);

    size_t sw = 0;
    cudssDataGet(g_cudss_handle, ctx->data, CUDSS_DATA_INFO, &info, sizeof(info), &sw);

    if (st != CUDSS_STATUS_SUCCESS || info != 0) {
        if (ctx->pivot_type != 0) {
            /* Permanently latch CUDSS_PIVOT_AUTO on singular encounter and retry ANALYSIS + FACTORIZATION */
            ctx->pivot_type = 0;
            cudssPivotType_t pt_auto = CUDSS_PIVOT_AUTO;
            cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_TYPE, &pt_auto, sizeof(pt_auto));
            if (ctx->fac_alg_user < 0) {
                cudssFactorizationAlg_t falg_def = CUDSS_FACTORIZATION_ALG_DEFAULT;
                cudssConfigSet(ctx->config, CUDSS_CONFIG_FACTORIZATION_ALG, &falg_def, sizeof(falg_def));
            }
            if (ctx->static_eps_user != 0) {
                cudssPivotEpsilonAlg_t ealg = CUDSS_PIVOT_EPSILON_ALG_STATIC;
                double eps = 1e-15;
                cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON_ALG, &ealg, sizeof(ealg));
                cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON, &eps, sizeof(eps));
            }
            if (ctx->verbose) {
                fprintf(stderr, "[ngspice-cuDSS] PIVOT_NONE failed in sync factor (st=%d, info=%d); permanently latching CUDSS_PIVOT_AUTO\n",
                        (int) st, info);
            }
            info = 0;
            cudssDataSet(g_cudss_handle, ctx->data, CUDSS_DATA_INFO, &info, sizeof(info));
            cudssStatus_t st_a = cudssExecute(g_cudss_handle, CUDSS_PHASE_ANALYSIS,
                                              ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
            if (st_a == CUDSS_STATUS_SUCCESS) {
                ctx->n_analysis++;
                phase = CUDSS_PHASE_FACTORIZATION;
                st = cudssExecute(g_cudss_handle, phase,
                                  ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
            } else {
                st = st_a;
            }
            cudaStreamSynchronize(g_cudss_stream);
            cudssDataGet(g_cudss_handle, ctx->data, CUDSS_DATA_INFO, &info, sizeof(info), &sw);
        }
    }

    if (st != CUDSS_STATUS_SUCCESS || info != 0) {
        ctx->chord_fac_valid = 0;
        cudss_l2w_reset_bank(ctx);
        ctx->n_singular++;
        if (km->KLUmatrixCommon) {
            km->KLUmatrixCommon->status = KLU_SINGULAR;
            km->KLUmatrixCommon->singular_col = (info > 0 && info <= ctx->n) ? (info - 1) : 0;
        }
        return E_SINGULAR;
    }

    if (phase == CUDSS_PHASE_FACTORIZATION) {
        ctx->has_factored = 1;
        ctx->n_factor++;
        cudssDataGet(g_cudss_handle, ctx->data, CUDSS_DATA_LU_NNZ, &ctx->lu_nnz, sizeof(ctx->lu_nnz), &sw);
    } else {
        ctx->n_refactor++;
    }
    if (km->KLUmatrixCommon)
        km->KLUmatrixCommon->status = KLU_OK;
    return 0;
}

static int cudss_klu_solve_ex(KLUmatrix *km, double *host_vec)
{
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    double *b_copy = NULL;

    km->CUDSS_gpu_niconv_valid = 0;
    km->CUDSS_gpu_niconv_noncon = 1;
    int prev_x_ready = ctx->d_x_prev_ready;
    ctx->d_x_prev_ready = 0;

    if (ctx->check_res && ctx->n_solve < 5) {
        b_copy = (double *) malloc((size_t) ctx->n * sizeof(double));
        if (b_copy) memcpy(b_copy, host_vec, (size_t) ctx->n * sizeof(double));
    }

    int used_gmres_rhs_buf = 0;
    cudaError_t ce = cudaMemcpyAsync(ctx->d_b, host_vec,
                                     (size_t) ctx->n * sizeof(double),
                                     cudaMemcpyHostToDevice, g_cudss_stream);
    if (ce != cudaSuccess) {
        goto solve_early_err;
    }

    /* Tier L2-C: Zero-copy double-buffered d_x_prev swap on transient NR iter >= 2! */
    int has_d_x_prev = 0;
    if (ctx->d_x_prev && prev_x_ready &&
        km->CUDSS_chord_iterno >= 2 && km->CUDSS_is_tran) {
        double *tmp_x = ctx->d_x_prev;
        ctx->d_x_prev = ctx->d_x;
        ctx->d_x = tmp_x;
        if (cudssMatrixSetValues(ctx->matX, ctx->d_x) == CUDSS_STATUS_SUCCESS) {
            has_d_x_prev = 1;
        } else {
            ctx->d_x = ctx->d_x_prev;
            ctx->d_x_prev = tmp_x;
        }
    }

    /* Step 1: Always preserve exact uncorrected b_tot = b_host + d_b_C in ctx->d_b */
    km->CUDSS_chord_res_fail = 0;
    int was_chord    = ctx->pending_chord_solve;
    int gmres_reason = ctx->pending_gmres_reason;
    int l2w_mode     = ctx->l2w_pending_mode;
    int l2w_knew     = ctx->l2w_pending_knew;
    int l2w_bucket   = ctx->l2w_pending_bucket;
    ctx->pending_chord_solve  = 0;
    ctx->pending_gmres_reason = 0;
    ctx->l2w_pending_mode     = 0;
    ctx->l2w_pending_knew     = 0;
    ctx->l2w_pending_bucket   = -1;
    int chord_did_corr = 0;
    const double *d_b_C_ptr  = (km->CUDSS_t1_gpucap_add_rhs && ctx->gpucap_ready) ? ctx->d_b_C : NULL;
    const double *d_b_TN_ptr = (km->CUDSS_t1_tn_add_rhs && ctx->tn_ready && ctx->tn_cache_valid) ? ctx->d_b_TN : NULL;

    if (d_b_C_ptr != NULL && d_b_TN_ptr != NULL) {
        if (cudss_t1_vec_add2_inplace_gpu(ctx->d_b, d_b_C_ptr, d_b_TN_ptr, ctx->n, g_cudss_stream) != 0) {
            goto solve_early_err;
        }
    } else if (d_b_C_ptr != NULL) {
        if (cudss_t1_vec_add_inplace_gpu(ctx->d_b, d_b_C_ptr, ctx->n, g_cudss_stream) != 0) {
            goto solve_early_err;
        }
    } else if (d_b_TN_ptr != NULL) {
        if (cudss_t1_vec_add_inplace_gpu(ctx->d_b, d_b_TN_ptr, ctx->n, g_cudss_stream) != 0) {
            goto solve_early_err;
        }
    }
    if ((d_b_C_ptr != NULL || d_b_TN_ptr != NULL) && b_copy) {
        cudaMemcpyAsync(b_copy, ctx->d_b, (size_t) ctx->n * sizeof(double),
                        cudaMemcpyDeviceToHost, g_cudss_stream);
    }

    const int use_gmres = (ctx->gmres_en > 0 && ctx->gmres_ready && was_chord && ctx->chord_ready &&
                           km->CUDSS_chord_vprev != NULL);

    if (was_chord && ctx->chord_ready && ctx->d_gmres_rhs && km->CUDSS_chord_vprev != NULL) {
        if (!has_d_x_prev) {
            const double * __restrict__ vp = km->CUDSS_chord_vprev;
            if (km->CUDSS_t1_ident_map) {
                memcpy(ctx->h_x_prev, vp + 1, (size_t) ctx->n * sizeof(double));
            } else {
                for (int i = 0; i < ctx->n; ++i) {
                    unsigned int old_nd = km->KLUmatrixNodeCollapsingNewToOld[i + 1];
                    ctx->h_x_prev[i] = (old_nd != 0) ? vp[old_nd] : 0.0;
                }
            }
            ce = cudaMemcpyAsync(ctx->d_x_prev, ctx->h_x_prev,
                                 (size_t) ctx->n * sizeof(double),
                                 cudaMemcpyHostToDevice, g_cudss_stream);
            if (ce != cudaSuccess) { goto solve_early_err; }
            has_d_x_prev = 1;
        }
        if (cudss_t1_chord_rhs_correct_oob_gpu(
                ctx->d_gmres_rhs, ctx->d_b, ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                ctx->d_Ax_NL_fac, ctx->d_Ax_NL, ctx->d_x_prev,
                ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin,
                ctx->chord_ag0_fac - ctx->chord_cur_ag0, ctx->n, g_cudss_stream) != 0) {
            goto solve_early_err;
        }
        chord_did_corr = 1;
    }

    const double rtol_target = (gmres_reason == 3 || ctx->gmres_exact_mode)
                               ? ctx->gmres_exact_rtol
                               : ((ctx->chord_rtol > 0.0) ? ctx->chord_rtol : 1.0);
    const double ag_ref_s    = (fabs(ctx->chord_ag0_fac) < 1.0) ? 1.0 : fabs(ctx->chord_ag0_fac);
    const int ag0_same_s     = (fabs(ctx->chord_cur_ag0 - ctx->chord_ag0_fac) <= 1.0e-7 * ag_ref_s);
    const double R_solve     = cudss_gmres_est_ratio(ctx);
    const int use_l2w_this   = (l2w_mode > 0 && ctx->l2w_ready && chord_did_corr);
    const int track_bad_rows = (chord_did_corr && ag0_same_s && ctx->l2w_ready && ctx->l2w_en > 0);
    const int write_gmres_v0 = (use_gmres && (!use_l2w_this || R_solve >= 7.0));
    const double *d_x1_ptr   = ctx->d_x;

    int prof_this = (ctx->profile_gpu && (ctx->pending_async_refac || was_chord));
    /* Calibrate single-RHS T_solve ONLY on nrhs==1 solves (never Multi-RHS L2-W grow!) */
    int cal_s = ((ctx->gmres_en > 0 || ctx->l2w_en > 0) && ctx->ev_cal0 && ctx->ev_cal1 &&
                 ctx->cal_pending_type == 0 && !(use_l2w_this && l2w_mode == 2) &&
                 ((ctx->n_solve >= 3 && ctx->n_solve <= 7) || ((ctx->n_solve & 63) == 5)));
    if (prof_this) cudaEventRecord(ctx->ev_t3, g_cudss_stream);
    if (cal_s) {
        cudaEventRecord(ctx->ev_cal0, g_cudss_stream);
        ctx->cal_pending_type = 2;
    }

    cudssStatus_t st = CUDSS_STATUS_SUCCESS;
    int l2w_apply_err = 0;
    if (use_l2w_this && l2w_mode == 2 && l2w_knew > 0 && l2w_bucket >= 0) {
        /* Branch A: Incremental Multi-RHS Woodbury (P [Y_new | x_1] = [E_{R_new} | b_chord]) */
        int r_old = ctx->l2w_r_bank;
        int r_new = r_old + l2w_knew;
        int B = k_l2w_buckets[l2w_bucket];
        ctx->n_l2w_calls++;
        ctx->n_l2w_mrhs++;

        ce = cudaMemcpyAsync(ctx->d_w_new_rows, ctx->h_w_new_rows,
                             (size_t) l2w_knew * sizeof(int),
                             cudaMemcpyHostToDevice, g_cudss_stream);
        if (ce != cudaSuccess ||
            cudss_t1_woodbury_prepare_mrhs_gpu(
                ctx->n, r_old, l2w_knew, B, ctx->d_w_new_rows,
                ctx->d_w_bank_rows, ctx->d_w_row_slot,
                ctx->d_gmres_rhs, ctx->d_B_mrhs, g_cudss_stream) != 0) {
            st = CUDSS_STATUS_EXECUTION_FAILED;
        } else {
            /* Advance host & GPU bank state atomically only after d_w_bank_rows/d_w_row_slot are registered */
            uint32_t bg = ctx->l2w_bank_gen;
            for (int i = 0; i < l2w_knew; ++i) {
                ctx->h_w_bank_gen[ctx->h_w_new_rows[i]] = bg;
            }
            ctx->l2w_r_bank = r_new;
            if (r_new > ctx->l2w_max_bank) ctx->l2w_max_bank = r_new;
            ctx->n_l2w_rows_added += l2w_knew;

            if (cudssMatrixSetValues(ctx->matX_mrhs[l2w_bucket],
                                     ctx->d_Y + (size_t) r_old * (size_t) ctx->n) != CUDSS_STATUS_SUCCESS) {
                st = CUDSS_STATUS_EXECUTION_FAILED;
            } else {
                st = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                  ctx->config, ctx->data, ctx->matA,
                                  ctx->matX_mrhs[l2w_bucket], ctx->matB_mrhs[l2w_bucket]);
                if (st == CUDSS_STATUS_SUCCESS) {
                    d_x1_ptr = ctx->d_Y + (size_t) r_new * (size_t) ctx->n;
                    l2w_apply_err = cudss_t1_woodbury_apply_gpu(
                        ctx->n, r_new, ctx->d_w_bank_rows,
                        ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                        ctx->d_Ax_NL_fac, ctx->d_Ax_NL,
                        ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin,
                        ctx->chord_cur_ag0 - ctx->chord_ag0_fac,
                        ctx->d_Y, d_x1_ptr, ctx->d_x_prev,
                        ctx->d_w_M, ctx->d_w_u, ctx->d_w_val, ctx->d_w_singular,
                        ctx->d_x, g_cudss_stream);
                    if (l2w_apply_err != 0) st = CUDSS_STATUS_EXECUTION_FAILED;
                }
            }
        }
    } else if (use_l2w_this && l2w_mode == 1 && ctx->l2w_r_bank > 0) {
        /* Branch B: Cached-Y Woodbury (k_new == 0, nrhs = 1 + 12 us GPU Woodbury!) */
        ctx->n_l2w_calls++;
        ctx->n_l2w_cached++;
        used_gmres_rhs_buf = 1;
        if (cudssMatrixSetValues(ctx->matB, ctx->d_gmres_rhs) != CUDSS_STATUS_SUCCESS ||
            cudssMatrixSetValues(ctx->matX, ctx->d_w_x1) != CUDSS_STATUS_SUCCESS) {
            st = CUDSS_STATUS_EXECUTION_FAILED;
        } else {
            st = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                              ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
            if (st == CUDSS_STATUS_SUCCESS) {
                d_x1_ptr = ctx->d_w_x1;
                l2w_apply_err = cudss_t1_woodbury_apply_gpu(
                    ctx->n, ctx->l2w_r_bank, ctx->d_w_bank_rows,
                    ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                    ctx->d_Ax_NL_fac, ctx->d_Ax_NL,
                    ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin,
                    ctx->chord_cur_ag0 - ctx->chord_ag0_fac,
                    ctx->d_Y, d_x1_ptr, ctx->d_x_prev,
                    ctx->d_w_M, ctx->d_w_u, ctx->d_w_val, ctx->d_w_singular,
                    ctx->d_x, g_cudss_stream);
                if (l2w_apply_err != 0) st = CUDSS_STATUS_EXECUTION_FAILED;
            }
        }
    } else {
        /* Branch C: Standard Refactor solve or bare Chord/GMRES solve */
        if (chord_did_corr) {
            used_gmres_rhs_buf = 1;
            if (cudssMatrixSetValues(ctx->matB, ctx->d_gmres_rhs) != CUDSS_STATUS_SUCCESS) {
                goto solve_early_err;
            }
        }
        st = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                          ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
        d_x1_ptr = ctx->d_x;
    }

    if (cal_s) cudaEventRecord(ctx->ev_cal1, g_cudss_stream);
    if (prof_this) cudaEventRecord(ctx->ev_t4, g_cudss_stream);

    double c_abstol = (km->CUDSS_chord_abstol > 0.0) ? km->CUDSS_chord_abstol : 1.0e-12;
    double c_reltol = (km->CUDSS_chord_reltol > 0.0) ? km->CUDSS_chord_reltol : 1.0e-3;
    double c_vntol  = (km->CUDSS_chord_vntol  > 0.0) ? km->CUDSS_chord_vntol  : 1.0e-6;
    int check_conv_gpu = (ctx->gpu_niconv_en && has_d_x_prev &&
                          km->CUDSS_chord_iterno >= 2 && km->CUDSS_is_tran &&
                          ctx->d_is_volt != NULL);
    int did_gpu_stats = 0;
    int did_d2h_x = 0;

    if (st == CUDSS_STATUS_SUCCESS) {
        if (chord_did_corr && ctx->d_chord_stats && ctx->h_chord_stats) {
            /* Fused exact GPU KCL/KVL residual + NIconvTest + isfinite + GMRES v0 + bad-row capture */
            if (cudss_t1_chord_res_infnorm_gpu(
                    ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                    ctx->d_Ax_NL_fac, ctx->d_Ax_NL, ctx->d_x, ctx->d_x_prev,
                    ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin, ctx->d_is_volt,
                    ctx->chord_ag0_fac - ctx->chord_cur_ag0, ctx->chord_cur_ag0,
                    c_abstol, c_reltol, c_vntol, check_conv_gpu, ctx->n,
                    NULL,
                    use_l2w_this ? ctx->d_w_row_slot : NULL,
                    use_l2w_this ? ctx->d_w_val : NULL,
                    use_l2w_this ? ctx->d_w_singular : NULL,
                    track_bad_rows ? rtol_target : 0.0,
                    track_bad_rows ? ctx->d_res_bad_rows : NULL,
                    track_bad_rows ? ctx->d_res_bad_cnt : NULL,
                    track_bad_rows ? 24 : 0,
                    write_gmres_v0 ? ctx->d_gmres_V : NULL,
                    write_gmres_v0 ? ctx->d_gmres_tol : NULL,
                    ctx->d_chord_bres, ctx->d_chord_bdv, ctx->d_niconv_bnc,
                    write_gmres_v0 ? ctx->d_chord_bb2 : NULL,
                    ctx->chord_res_blocks, ctx->d_chord_stats, g_cudss_stream) != 0) {
                st = CUDSS_STATUS_EXECUTION_FAILED;
            } else {
                cudaError_t ce_st = cudaMemcpyAsync(ctx->h_chord_stats, ctx->d_chord_stats,
                                                    ((write_gmres_v0 || track_bad_rows) ? 5 : 3) * sizeof(double),
                                                    cudaMemcpyDeviceToHost, g_cudss_stream);
                if (ce_st != cudaSuccess) ce = ce_st;
                else did_gpu_stats = 2;
            }
        } else if (ctx->gpu_niconv_en && ctx->d_niconv_bnc && ctx->d_chord_stats && ctx->h_chord_stats) {
            if (cudss_t1_niconv_gpu(
                    ctx->d_x, ctx->d_x_prev, ctx->d_is_volt,
                    c_abstol, c_reltol, c_vntol, check_conv_gpu, ctx->n,
                    ctx->d_niconv_bnc, ctx->niconv_blocks, ctx->d_chord_stats, g_cudss_stream) != 0) {
                st = CUDSS_STATUS_EXECUTION_FAILED;
            } else {
                cudaError_t ce_st = cudaMemcpyAsync(ctx->h_chord_stats + 2, ctx->d_chord_stats + 2,
                                                    sizeof(double), cudaMemcpyDeviceToHost, g_cudss_stream);
                if (ce_st != cudaSuccess) ce = ce_st;
                else did_gpu_stats = 1;
            }
        }
        if (st == CUDSS_STATUS_SUCCESS && (use_l2w_this || !use_gmres || gmres_reason <= 1)) {
            ce = cudaMemcpyAsync(host_vec, ctx->d_x,
                                 (size_t) ctx->n * sizeof(double),
                                 cudaMemcpyDeviceToHost, g_cudss_stream);
            did_d2h_x = 1;
        }
    }
    if (prof_this && ctx->ev_t5) cudaEventRecord(ctx->ev_t5, g_cudss_stream);
    /* SINGLE sync point per NR iteration (on Refactor, m=0 Chord, and L2-W fast paths) */
    cudaStreamSynchronize(g_cudss_stream);
    {
        int cal_t = ctx->cal_pending_type;
        ctx->cal_pending_type = 0;
        if (cal_t != 0 && st == CUDSS_STATUS_SUCCESS && ce == cudaSuccess) {
            float dt_cal = 0.0f;
            if (cudaEventElapsedTime(&dt_cal, ctx->ev_cal0, ctx->ev_cal1) == cudaSuccess && dt_cal > 0.001f) {
                if (cal_t == 1) {
                    ctx->ema_refac_ms = (ctx->ema_refac_ms <= 0.0) ? (double) dt_cal : (0.75 * ctx->ema_refac_ms + 0.25 * (double) dt_cal);
                } else if (cal_t == 2) {
                    ctx->ema_solve_ms = (ctx->ema_solve_ms <= 0.0) ? (double) dt_cal : (0.75 * ctx->ema_solve_ms + 0.25 * (double) dt_cal);
                }
            }
        }
    }
    if (prof_this && st == CUDSS_STATUS_SUCCESS && ce == cudaSuccess) {
        float d_asm = 0.0f, d_ref = 0.0f, d_b = 0.0f, d_sol = 0.0f, d_d2h = 0.0f;
        cudaEventElapsedTime(&d_asm, ctx->ev_t0, ctx->ev_t1);
        cudaEventElapsedTime(&d_ref, ctx->ev_t1, ctx->ev_t2);
        cudaEventElapsedTime(&d_b,   ctx->ev_t2, ctx->ev_t3);
        cudaEventElapsedTime(&d_sol, ctx->ev_t3, ctx->ev_t4);
        if (ctx->ev_t5) cudaEventElapsedTime(&d_d2h, ctx->ev_t4, ctx->ev_t5);
        ctx->prof_asm_ms   += (double) d_asm;
        ctx->prof_refac_ms += (double) d_ref;
        ctx->prof_b_ms     += (double) d_b;
        ctx->prof_solve_ms += (double) d_sol;
        ctx->prof_d2h_ms   += (double) d_d2h;
        ctx->prof_iters++;
    }

    if (use_l2w_this) {
        double ex = (l2w_mode == 2 && l2w_bucket >= 0) ? cudss_l2w_bucket_extra_eq(k_l2w_buckets[l2w_bucket]) : 0.08;
        ctx->l2w_cum_extra_eq += ex;
    }

    int was_async = ctx->pending_async_refac;
    ctx->pending_async_refac = 0;
    int ok = (st == CUDSS_STATUS_SUCCESS && ce == cudaSuccess);
    double max_dv = 0.0;
    double max_res = 0.0;
    double beta2 = 0.0;
    int n_res_bad = 0;
    if (ok) {
        if (did_gpu_stats == 2) {
            max_res   = ctx->h_chord_stats[0];
            max_dv    = ctx->h_chord_stats[1];
            double nc_flag = ctx->h_chord_stats[2];
            beta2     = write_gmres_v0 ? ctx->h_chord_stats[3] : 0.0;
            n_res_bad = track_bad_rows ? (int) (ctx->h_chord_stats[4] + 0.5) : 0;
            if (!isfinite(max_res) || !isfinite(max_dv) || !isfinite(beta2) ||
                max_res > 1.0e200 || nc_flag >= 1.5) {
                ok = 0;
            } else if (check_conv_gpu) {
                km->CUDSS_gpu_niconv_valid = 1;
                km->CUDSS_gpu_niconv_noncon = (nc_flag >= 0.5) ? 1 : 0;
            }
        } else if (did_gpu_stats == 1) {
            double nc_flag = ctx->h_chord_stats[2];
            if (!isfinite(nc_flag) || nc_flag >= 1.5) {
                ok = 0;
            } else if (check_conv_gpu) {
                km->CUDSS_gpu_niconv_valid = 1;
                km->CUDSS_gpu_niconv_noncon = (nc_flag >= 0.5) ? 1 : 0;
            }
        } else if (did_d2h_x) {
            const double * __restrict__ x = host_vec;
            const int n = ctx->n;
            for (int i = 0; i < n; ++i) {
                if (!isfinite(x[i])) { ok = 0; break; }
            }
        }
    }

    /* Tier L2-W (Woodbury + Post-Solve Top-k Expansion) + Tier L2-K (GMRES) + In-Place Fallback */
    if ((use_gmres || use_l2w_this || track_bad_rows) && chord_did_corr) {
        if (ok && max_res <= rtol_target) {
            if (!did_d2h_x) {
                ce = cudaMemcpyAsync(host_vec, ctx->d_x,
                                     (size_t) ctx->n * sizeof(double),
                                     cudaMemcpyDeviceToHost, g_cudss_stream);
                cudaStreamSynchronize(g_cudss_stream);
                if (ce != cudaSuccess) ok = 0;
                did_d2h_x = 1;
            }
            if (use_l2w_this) {
                ctx->n_l2w_ok++;
                chord_did_corr = 0;
            } else if (gmres_reason == 3 || ctx->gmres_exact_mode) {
                if (gmres_reason == 3) ctx->n_gmres_exact_m0++;
                chord_did_corr = 0;
            }
            ctx->gmres_prev_m = 0;
        } else {
            int need_rescue = 1;
            const int is_exact_nr = (gmres_reason == 3 || ctx->gmres_exact_mode) ? 1 : 0;
            if (!is_exact_nr && (gmres_reason == 1 || use_l2w_this) && ok && max_res < 1.0e90) {
                int volt_conv = (check_conv_gpu && did_gpu_stats == 2 && ctx->h_chord_stats[2] < 0.5);
                int stalling  = ((km->CUDSS_chord_iterno >= 2 && max_res > ctx->chord_stall_res) ||
                                 (km->CUDSS_chord_iterno == 1 && ctx->chord_it1_res > 0.0 && max_res > ctx->chord_it1_res) ||
                                 (max_res > 1.0e4) ||
                                 (ctx->chord_last_was_chord && max_res > 0.70 * ctx->chord_prev_res));
                if (!volt_conv && !stalling) {
                    need_rescue = 0;
                }
            }
            if (!need_rescue) {
                if (use_l2w_this) ctx->n_l2w_ok++;
                ctx->gmres_prev_m = 0;
            } else {
            int l2w_verified   = 0;
            int gmres_verified = 0;
            int did_expand_try = 0;
            const int is_exact = (gmres_reason == 3 || ctx->gmres_exact_mode) ? 1 : 0;
            const double R_loop = cudss_gmres_est_ratio(ctx);

            /* 1-Pass Post-Solve Top-k L2-W Expansion (reuses already-computed x_1 in VRAM!) */
            if (ok && max_res < 1.0e90 && track_bad_rows && n_res_bad >= 1 && n_res_bad <= 24) {
                const int r_cap_e = cudss_l2w_r_cap(ctx);
                const int k_max_e = cudss_l2w_k_new_max(ctx, is_exact);
                if (r_cap_e > 0 && k_max_e > 0 && n_res_bad <= k_max_e &&
                    (ctx->l2w_r_bank + n_res_bad <= r_cap_e)) {
                    int b_exp = (n_res_bad == 1) ? -2 : cudss_l2w_pick_bucket(ctx, n_res_bad);
                    double ex_exp = (n_res_bad == 1) ? 1.05 : ((b_exp >= 0) ? (cudss_l2w_bucket_extra_eq(k_l2w_buckets[b_exp]) + 1.0) : 1.0e9);
                    if ((b_exp >= 0 || b_exp == -2) && (ctx->l2w_cum_extra_eq + ex_exp < 1.5 * R_loop)) {
                        if (cudaMemcpy(ctx->h_res_bad_rows, ctx->d_res_bad_rows,
                                       (size_t) n_res_bad * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess) {
                            uint32_t bg = ctx->l2w_bank_gen;
                            uint32_t ig = cudss_l2w_next_iter_gen(ctx);
                            int n_add = 0;
                            for (int bi = 0; bi < n_res_bad; ++bi) {
                                int rr = ctx->h_res_bad_rows[bi];
                                if (rr >= 0 && rr < ctx->n &&
                                    ctx->h_w_bank_gen[rr] != bg && ctx->h_w_iter_gen[rr] != ig) {
                                    ctx->h_w_iter_gen[rr] = ig;
                                    ctx->h_w_new_rows[n_add++] = rr;
                                }
                            }
                            if (n_add >= 1 && (ctx->l2w_r_bank + n_add <= r_cap_e)) {
                                did_expand_try = 1;
                                ctx->n_l2w_expand++;
                                int r_old_e = ctx->l2w_r_bank;
                                int r_new_e = r_old_e + n_add;

                                /* Preserve x_1 safely in d_w_x1 before writing Y_add or updating d_x */
                                int exp_err = 0;
                                if (d_x1_ptr != ctx->d_w_x1) {
                                    if (cudaMemcpyAsync(ctx->d_w_x1, d_x1_ptr,
                                                        (size_t) ctx->n * sizeof(double),
                                                        cudaMemcpyDeviceToDevice, g_cudss_stream) != cudaSuccess)
                                        exp_err = 1;
                                    d_x1_ptr = ctx->d_w_x1;
                                }
                                int b_idx_e = (n_add == 1) ? -2 : cudss_l2w_pick_bucket(ctx, n_add);
                                int B_e = (n_add == 1) ? 1 : ((b_idx_e >= 0) ? k_l2w_buckets[b_idx_e] : 0);
                                if (!exp_err && (b_idx_e >= 0 || b_idx_e == -2)) {
                                    if (cudaMemcpyAsync(ctx->d_w_new_rows, ctx->h_w_new_rows,
                                                        (size_t) n_add * sizeof(int),
                                                        cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess ||
                                        cudss_t1_woodbury_prepare_mrhs_gpu(
                                            ctx->n, r_old_e, n_add, B_e, ctx->d_w_new_rows,
                                            ctx->d_w_bank_rows, ctx->d_w_row_slot,
                                            NULL, ctx->d_B_mrhs, g_cudss_stream) != 0) {
                                        exp_err = 1;
                                    } else {
                                        /* Commit host bank state atomically once GPU slots are registered */
                                        for (int bi = 0; bi < n_add; ++bi) ctx->h_w_bank_gen[ctx->h_w_new_rows[bi]] = bg;
                                        ctx->l2w_r_bank = r_new_e;
                                        if (r_new_e > ctx->l2w_max_bank) ctx->l2w_max_bank = r_new_e;
                                        ctx->n_l2w_rows_added += n_add;
                                    }
                                    cudssStatus_t st_e = CUDSS_STATUS_EXECUTION_FAILED;
                                    if (!exp_err) {
                                        if (n_add == 1) {
                                            used_gmres_rhs_buf = 1;
                                            if (cudssMatrixSetValues(ctx->matB, ctx->d_B_mrhs) == CUDSS_STATUS_SUCCESS &&
                                                cudssMatrixSetValues(ctx->matX, ctx->d_Y + (size_t) r_old_e * (size_t) ctx->n) == CUDSS_STATUS_SUCCESS) {
                                                st_e = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                                                    ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
                                            }
                                        } else {
                                            if (cudssMatrixSetValues(ctx->matX_mrhs[b_idx_e],
                                                                     ctx->d_Y + (size_t) r_old_e * (size_t) ctx->n) == CUDSS_STATUS_SUCCESS) {
                                                st_e = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                                                    ctx->config, ctx->data, ctx->matA,
                                                                    ctx->matX_mrhs[b_idx_e], ctx->matB_mrhs[b_idx_e]);
                                            }
                                        }
                                    }
                                    if (!exp_err && st_e == CUDSS_STATUS_SUCCESS &&
                                        cudss_t1_woodbury_apply_gpu(
                                            ctx->n, r_new_e, ctx->d_w_bank_rows,
                                            ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                                            ctx->d_Ax_NL_fac, ctx->d_Ax_NL,
                                            ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin,
                                            ctx->chord_cur_ag0 - ctx->chord_ag0_fac,
                                            ctx->d_Y, ctx->d_w_x1, ctx->d_x_prev,
                                            ctx->d_w_M, ctx->d_w_u, ctx->d_w_val, ctx->d_w_singular,
                                            ctx->d_x, g_cudss_stream) == 0 &&
                                        cudss_t1_chord_res_infnorm_gpu(
                                            ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                                            ctx->d_Ax_NL_fac, ctx->d_Ax_NL, ctx->d_x, ctx->d_x_prev,
                                            ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin, ctx->d_is_volt,
                                            ctx->chord_ag0_fac - ctx->chord_cur_ag0, ctx->chord_cur_ag0,
                                            c_abstol, c_reltol, c_vntol, check_conv_gpu, ctx->n,
                                            NULL, ctx->d_w_row_slot, ctx->d_w_val, ctx->d_w_singular,
                                            0.0, NULL, NULL, 0, NULL, NULL,
                                            ctx->d_chord_bres, ctx->d_chord_bdv, ctx->d_niconv_bnc, NULL,
                                            ctx->chord_res_blocks, ctx->d_chord_stats, g_cudss_stream) == 0) {
                                        cudaError_t ce_s = cudaMemcpyAsync(ctx->h_chord_stats, ctx->d_chord_stats,
                                                                           3 * sizeof(double), cudaMemcpyDeviceToHost, g_cudss_stream);
                                        ce = cudaMemcpyAsync(host_vec, ctx->d_x,
                                                             (size_t) ctx->n * sizeof(double),
                                                             cudaMemcpyDeviceToHost, g_cudss_stream);
                                        cudaStreamSynchronize(g_cudss_stream);
                                        ctx->l2w_cum_extra_eq += (n_add == 1) ? 1.05 : (cudss_l2w_bucket_extra_eq(B_e) + 1.0);
                                        if (ce_s == cudaSuccess && ce == cudaSuccess) {
                                            max_res = ctx->h_chord_stats[0];
                                            max_dv  = ctx->h_chord_stats[1];
                                            double nc_flag = ctx->h_chord_stats[2];
                                            if (isfinite(max_res) && isfinite(max_dv) &&
                                                nc_flag < 1.5 && max_res <= rtol_target) {
                                                l2w_verified = 1;
                                                did_d2h_x = 1;
                                                ok = 1;
                                                if (check_conv_gpu) {
                                                    km->CUDSS_gpu_niconv_valid = 1;
                                                    km->CUDSS_gpu_niconv_noncon = (nc_flag >= 0.5) ? 1 : 0;
                                                }
                                                ctx->n_l2w_expand_ok++;
                                                if (use_l2w_this) ctx->n_l2w_ok++;
                                                chord_did_corr = 0;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            /* Tier L2-K GMRES fallback (seamlessly continues from Woodbury x_0 when R >= 7.0) */
            int m_used = 0;
            const int is_rescue = (gmres_reason == 1) ? 1 : 0;
            const int m_max = cudss_gmres_m_max(ctx, is_rescue);
            if (!l2w_verified && !did_expand_try && use_gmres && write_gmres_v0 &&
                ok && max_res < 1.0e90 && m_max > 0 && beta2 > 0.0 && isfinite(beta2)) {
                const int n = ctx->n;
                const double beta = sqrt(beta2);
                double H[7][6];
                double cs[6], sn[6], g[7];
                memset(H, 0, sizeof(H));
                memset(cs, 0, sizeof(cs));
                memset(sn, 0, sizeof(sn));
                memset(g, 0, sizeof(g));
                g[0] = beta;

                ctx->n_gmres_calls++;
                if (gmres_reason == 1) ctx->n_gmres_rescue++;
                else if (gmres_reason == 2) ctx->n_gmres_jtol_bypass++;

                int gmres_aborted = 0;
                int gmres_err = cudss_t1_gmres_scale_and_unscale_gpu(
                    n, 1.0 / beta, ctx->d_gmres_V, ctx->d_gmres_V,
                    ctx->d_gmres_tol, ctx->d_gmres_rhs, g_cudss_stream);

                for (int j = 0; j < m_max && !gmres_err && !gmres_aborted; ++j) {
                    double *d_zj = ctx->d_gmres_Z + (size_t) j * (size_t) n;
                    used_gmres_rhs_buf = 1;
                    if (cudssMatrixSetValues(ctx->matB, ctx->d_gmres_rhs) != CUDSS_STATUS_SUCCESS ||
                        cudssMatrixSetValues(ctx->matX, d_zj) != CUDSS_STATUS_SUCCESS ||
                        cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                     ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB) != CUDSS_STATUS_SUCCESS) {
                        gmres_err = 1;
                        break;
                    }
                    ctx->n_gmres_solves++;
                    if (cudss_t1_gmres_arnoldi_cgs2_gpu(
                            n, j + 1,
                            ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                            ctx->d_Ax_NL_fac, ctx->d_Ax_NL,
                            ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin,
                            ctx->chord_cur_ag0 - ctx->chord_ag0_fac,
                            ctx->d_gmres_tol, ctx->d_gmres_V, d_zj,
                            ctx->d_gmres_w, ctx->d_gmres_dots_blk, ctx->gmres_blocks,
                            ctx->d_gmres_h1, ctx->d_gmres_h2, ctx->d_gmres_htot,
                            g_cudss_stream) != 0) {
                        gmres_err = 1;
                        break;
                    }
                    if (cudaMemcpyAsync(ctx->h_gmres_htot, ctx->d_gmres_htot,
                                        (size_t) (j + 2) * sizeof(double),
                                        cudaMemcpyDeviceToHost, g_cudss_stream) != cudaSuccess) {
                        gmres_err = 1;
                        break;
                    }
                    cudaStreamSynchronize(g_cudss_stream);

                    for (int i = 0; i <= j; ++i) {
                        double hv = ctx->h_gmres_htot[i];
                        if (!isfinite(hv)) { gmres_err = 1; break; }
                        H[i][j] = hv;
                    }
                    double n2 = ctx->h_gmres_htot[j + 1];
                    if (gmres_err || !isfinite(n2)) { gmres_err = 1; break; }
                    double h_next = (n2 > 0.0) ? sqrt(n2) : 0.0;
                    H[j + 1][j] = h_next;

                    for (int i = 0; i < j; ++i) {
                        double t = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
                        H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
                        H[i][j] = t;
                    }
                    double denom = hypot(H[j][j], H[j + 1][j]);
                    if (denom > 1.0e-30) {
                        cs[j] = H[j][j] / denom;
                        sn[j] = H[j + 1][j] / denom;
                    } else {
                        cs[j] = 1.0;
                        sn[j] = 0.0;
                    }
                    H[j][j] = cs[j] * H[j][j] + sn[j] * H[j + 1][j];
                    H[j + 1][j] = 0.0;
                    g[j + 1] = -sn[j] * g[j];
                    g[j]     =  cs[j] * g[j];
                    m_used = j + 1;

                    double est_nres = fabs(g[j + 1]);
                    double break_tol = (j + 1 < m_max) ? (0.25 * rtol_target) : rtol_target;
                    if (est_nres <= break_tol || h_next <= 1.0e-14 * (fabs(H[j][j]) + 1.0e-30)) {
                        break;
                    }
                    if ((R_loop < 8.0 && j == 0 && est_nres > ctx->gmres_stall_ratio * beta) ||
                        (R_loop >= 8.0 && j == 1 && est_nres > ctx->gmres_stall_ratio * beta)) {
                        gmres_aborted = 1;
                        break;
                    }
                    if (j + 1 < m_max) {
                        gmres_err = cudss_t1_gmres_scale_and_unscale_gpu(
                            n, 1.0 / h_next, ctx->d_gmres_w,
                            ctx->d_gmres_V + (size_t) (j + 1) * (size_t) n,
                            ctx->d_gmres_tol, ctx->d_gmres_rhs, g_cudss_stream);
                    }
                }

                if (!gmres_err && !gmres_aborted && m_used > 0) {
                    double y[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
                    int y_ok = 1;
                    for (int r = m_used - 1; r >= 0; --r) {
                        double s = g[r];
                        for (int c = r + 1; c < m_used; ++c) s -= H[r][c] * y[c];
                        if (fabs(H[r][r]) <= 1.0e-30) { y_ok = 0; break; }
                        y[r] = s / H[r][r];
                        if (!isfinite(y[r])) { y_ok = 0; break; }
                    }
                    if (y_ok && cudss_t1_gmres_update_x_gpu(
                            n, m_used, ctx->d_x, ctx->d_gmres_Z, ctx->d_gmres_V,
                            ctx->d_gmres_tol, ctx->d_gmres_rhs, y, g_cudss_stream) == 0 &&
                        cudss_t1_chord_res_infnorm_gpu(
                            ctx->d_nl_csr_row, ctx->d_nl_csr_col, ctx->d_nl_csr_nlk,
                            ctx->d_Ax_NL_fac, ctx->d_Ax_NL, ctx->d_x, ctx->d_x_prev,
                            ctx->d_Ap, ctx->d_Ai, ctx->d_Ax_Clin, ctx->d_is_volt,
                            ctx->chord_ag0_fac - ctx->chord_cur_ag0, ctx->chord_cur_ag0,
                            c_abstol, c_reltol, c_vntol, check_conv_gpu, n,
                            ctx->d_gmres_rhs,
                            use_l2w_this ? ctx->d_w_row_slot : NULL,
                            use_l2w_this ? ctx->d_w_val : NULL,
                            use_l2w_this ? ctx->d_w_singular : NULL,
                            0.0, NULL, NULL, 0, NULL, NULL,
                            ctx->d_chord_bres, ctx->d_chord_bdv, ctx->d_niconv_bnc, NULL,
                            ctx->chord_res_blocks, ctx->d_chord_stats, g_cudss_stream) == 0) {
                        cudaError_t ce_s = cudaMemcpyAsync(ctx->h_chord_stats, ctx->d_chord_stats,
                                                           3 * sizeof(double), cudaMemcpyDeviceToHost, g_cudss_stream);
                        ce = cudaMemcpyAsync(host_vec, ctx->d_x,
                                             (size_t) n * sizeof(double),
                                             cudaMemcpyDeviceToHost, g_cudss_stream);
                        cudaStreamSynchronize(g_cudss_stream);
                        if (ce_s == cudaSuccess && ce == cudaSuccess) {
                            max_res = ctx->h_chord_stats[0];
                            max_dv  = ctx->h_chord_stats[1];
                            double nc_flag = ctx->h_chord_stats[2];
                            if (isfinite(max_res) && isfinite(max_dv) &&
                                nc_flag < 1.5 && max_res <= rtol_target) {
                                gmres_verified = 1;
                                did_d2h_x = 1;
                                ok = 1;
                                if (check_conv_gpu) {
                                    km->CUDSS_gpu_niconv_valid = 1;
                                    km->CUDSS_gpu_niconv_noncon = (nc_flag >= 0.5) ? 1 : 0;
                                }
                                ctx->n_gmres_ok++;
                                if (gmres_reason == 1) ctx->n_gmres_rescue_ok++;
                                else if (gmres_reason == 2) ctx->n_gmres_bypass_ok++;
                                ctx->gmres_cum_extra += m_used;
                                double R_cur = cudss_gmres_est_ratio(ctx);
                                if ((double) ctx->gmres_cum_extra >= 0.85 * R_cur ||
                                    (R_cur < 8.0 && m_used >= 2 && ctx->gmres_prev_m >= 2)) {
                                    ctx->chord_force_refac = 1;
                                }
                                ctx->gmres_prev_m = m_used;
                                chord_did_corr = 0;
                            }
                        }
                    }
                }
            }

            /* Restore matB -> ctx->d_b and matX -> ctx->d_x before fallback or exit */
            cudssMatrixSetValues(ctx->matB, ctx->d_b);
            cudssMatrixSetValues(ctx->matX, ctx->d_x);
            used_gmres_rhs_buf = 0;

            if (!l2w_verified && !gmres_verified) {
                /* Seamless In-Place GPU Refactor + Solve Fallback (ZERO repeated CPU CKTload!) */
                if (use_l2w_this || did_expand_try) ctx->n_l2w_fallback++;
                else if (m_used > 0) ctx->n_gmres_fallback++;
                if (ctx->n_chord_skip > 0) ctx->n_chord_skip--;
                did_gpu_stats = 0;
                did_d2h_x = 0;
                km->CUDSS_gpu_niconv_valid = 0;
                km->CUDSS_gpu_niconv_noncon = 1;
                cudss_l2w_reset_bank(ctx);
                if (ctx->nnz_nl > 0) {
                    double *tmp_nl = ctx->h_Ax_NL_fac;
                    ctx->h_Ax_NL_fac = ctx->h_Ax_NL;
                    ctx->h_Ax_NL = tmp_nl;
                    if ((ctx->chord_vtol > 0.0 || ctx->chord_vtol1 > 0.0) &&
                        ctx->h_v_fac && km->CUDSS_chord_vprev && ctx->h_v_fac_size > 0) {
                        if (ctx->h_nl_act_cols) {
                            const int n_ac = ctx->n_nl_act_cols;
                            const int * __restrict__ ac = ctx->h_nl_act_cols;
                            const double * __restrict__ vc = km->CUDSS_chord_vprev;
                            double * __restrict__ vf = ctx->h_v_fac;
                            for (int i = 0; i < n_ac; ++i) vf[ac[i]] = vc[ac[i]];
                        } else {
                            memcpy(ctx->h_v_fac + 1, km->CUDSS_chord_vprev + 1,
                                   (size_t) ctx->h_v_fac_size * sizeof(double));
                        }
                    }
                }
                int asm_err = 0;
                if (ctx->t1_lin_preassembled && ctx->t1_preassembled_ag0 == ctx->chord_cur_ag0) {
                    ctx->t1_lin_preassembled = 0;
                    asm_err = cudss_t1_scatter_nl_and_gmin_gpu(
                        ctx->d_Ax, ctx->d_nl_idx, ctx->d_Ax_NL, ctx->d_Ax_NL_fac,
                        ctx->nnz_nl, ctx->d_diag_idx, ctx->n_diag, ctx->chord_cur_gmin, g_cudss_stream);
                } else {
                    ctx->t1_lin_preassembled = 0;
                    asm_err = cudss_t1_assemble_matrix_gpu(
                        ctx->d_Ax, ctx->d_Ax_Gconst, ctx->d_Ax_Clin, ctx->chord_cur_ag0,
                        ctx->d_nl_idx, ctx->d_Ax_NL, ctx->d_Ax_NL_fac,
                        ctx->nz, ctx->nnz_nl, ctx->d_diag_idx, ctx->n_diag, ctx->chord_cur_gmin, g_cudss_stream);
                }
                ctx->chord_ag0_fac = ctx->chord_cur_ag0;
                ctx->chord_gmin_fac = ctx->chord_cur_gmin;
                ctx->chord_fac_valid = (asm_err == 0) ? 1 : 0;
                ctx->chord_streak = 0;
                ctx->chord_force_refac = 0;
                ctx->gmres_cum_extra = 0;
                ctx->gmres_prev_m = 0;
                ctx->n_t1_fast_refac++;

                cudssStatus_t st_r = CUDSS_STATUS_EXECUTION_FAILED;
                cudssStatus_t st_s = CUDSS_STATUS_EXECUTION_FAILED;
                if (asm_err == 0) {
                    st_r = cudssExecute(g_cudss_handle, CUDSS_PHASE_REFACTORIZATION,
                                        ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
                    if (st_r == CUDSS_STATUS_SUCCESS) {
                        ctx->n_refactor++;
                        st_s = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                            ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
                        if (st_s == CUDSS_STATUS_SUCCESS) {
                            if (ctx->gpu_niconv_en && ctx->d_niconv_bnc && ctx->d_chord_stats && ctx->h_chord_stats) {
                                if (cudss_t1_niconv_gpu(
                                        ctx->d_x, ctx->d_x_prev, ctx->d_is_volt,
                                        c_abstol, c_reltol, c_vntol, check_conv_gpu, ctx->n,
                                        ctx->d_niconv_bnc, ctx->niconv_blocks, ctx->d_chord_stats, g_cudss_stream) != 0) {
                                    st_s = CUDSS_STATUS_EXECUTION_FAILED;
                                } else {
                                    cudaError_t ce_st = cudaMemcpyAsync(ctx->h_chord_stats + 2, ctx->d_chord_stats + 2,
                                                                        sizeof(double), cudaMemcpyDeviceToHost, g_cudss_stream);
                                    if (ce_st != cudaSuccess) st_s = CUDSS_STATUS_EXECUTION_FAILED;
                                    else did_gpu_stats = 1;
                                }
                            }
                            if (st_s == CUDSS_STATUS_SUCCESS) {
                                ce = cudaMemcpyAsync(host_vec, ctx->d_x,
                                                     (size_t) ctx->n * sizeof(double),
                                                     cudaMemcpyDeviceToHost, g_cudss_stream);
                                did_d2h_x = 1;
                            }
                        }
                    }
                }
                cudaStreamSynchronize(g_cudss_stream);
                ok = (asm_err == 0 && st_r == CUDSS_STATUS_SUCCESS && st_s == CUDSS_STATUS_SUCCESS && ce == cudaSuccess);
                if (ok && did_gpu_stats == 1) {
                    double nc_flag = ctx->h_chord_stats[2];
                    if (!isfinite(nc_flag) || nc_flag >= 1.5) {
                        ok = 0;
                    } else if (check_conv_gpu) {
                        km->CUDSS_gpu_niconv_valid = 1;
                        km->CUDSS_gpu_niconv_noncon = (nc_flag >= 0.5) ? 1 : 0;
                    }
                } else if (ok && did_d2h_x) {
                    const double * __restrict__ x = host_vec;
                    for (int i = 0; i < ctx->n; ++i) {
                        if (!isfinite(x[i])) { ok = 0; break; }
                    }
                }
                chord_did_corr = 0;
                was_chord = 0;
                if (!ok) {
                    was_async = 1;
                    ctx->chord_fac_valid = 0;
                }
            }
            } /* end if (need_rescue) */
        }
    }
    if (used_gmres_rhs_buf) {
        cudssMatrixSetValues(ctx->matB, ctx->d_b);
        cudssMatrixSetValues(ctx->matX, ctx->d_x);
        used_gmres_rhs_buf = 0;
    }

    if (ok && (ctx->chord_mode > 0 || ctx->gmres_en > 0 || ctx->l2w_en > 0)) {
        if (chord_did_corr) {
            double rtol = (gmres_reason == 3 || ctx->gmres_exact_mode)
                          ? ctx->gmres_exact_rtol
                          : ((ctx->chord_rtol > 0.0) ? ctx->chord_rtol : 1.0);
            if (max_res > rtol) {
                km->CUDSS_chord_res_fail = 1;
                ctx->n_chord_res_fail++;
                if (did_gpu_stats == 2 &&
                    ((check_conv_gpu && ctx->h_chord_stats[2] < 0.5) ||
                     (!check_conv_gpu && max_dv < 1.0e-5))) {
                    ctx->chord_force_refac = 1;
                }
            }
            if ((km->CUDSS_chord_iterno >= 2 && max_res > ctx->chord_stall_res) ||
                (max_res > 1.0e4) ||
                (ctx->chord_last_was_chord && max_res > 0.70 * ctx->chord_prev_res && max_res > rtol) ||
                (ctx->chord_last_was_chord && max_dv > 0.70 * ctx->chord_prev_dv && max_dv > 1.0e-6)) {
                ctx->chord_force_refac = 1;
            }
            ctx->chord_prev_dv  = max_dv;
            ctx->chord_prev_res = max_res;
            ctx->chord_last_was_chord = 1;
        } else {
            ctx->chord_last_was_chord = 0;
            ctx->chord_prev_dv  = 1.0e30;
            ctx->chord_prev_res = 1.0e30;
        }
    }
    int chord_rec_rhs_ok = 1;
    if (!ok && was_chord && ctx->t1_gpu_ready) {
        if (ctx->n_chord_skip > 0) ctx->n_chord_skip--;
        km->CUDSS_gpu_niconv_valid = 0;
        cudss_l2w_reset_bank(ctx);
        cudss_t1_assemble_matrix_gpu(ctx->d_Ax, ctx->d_Ax_Gconst, ctx->d_Ax_Clin,
                                     ctx->chord_cur_ag0, ctx->d_nl_idx, ctx->d_Ax_NL,
                                     NULL, ctx->nz, ctx->nnz_nl, ctx->d_diag_idx, ctx->n_diag,
                                     ctx->chord_cur_gmin, g_cudss_stream);
        was_async = 0;
        ctx->t1_lin_preassembled = 0;
        ctx->chord_fac_valid = 0;
        ctx->chord_force_refac = 1;
    }
    if (!ok) {
        ctx->n_singular++;
        cudss_l2w_reset_bank(ctx);
        int info = 0;
        cudssDataSet(g_cudss_handle, ctx->data, CUDSS_DATA_INFO, &info, sizeof(info));
        cudssStatus_t st_f = CUDSS_STATUS_EXECUTION_FAILED;
        cudssStatus_t st_s = CUDSS_STATUS_EXECUTION_FAILED;

        int switched_pivot = 0;
        if (ctx->pivot_type != 0) {
            ctx->pivot_type = 0;
            cudssPivotType_t pt_auto = CUDSS_PIVOT_AUTO;
            cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_TYPE, &pt_auto, sizeof(pt_auto));
            if (ctx->fac_alg_user < 0) {
                cudssFactorizationAlg_t falg_def = CUDSS_FACTORIZATION_ALG_DEFAULT;
                cudssConfigSet(ctx->config, CUDSS_CONFIG_FACTORIZATION_ALG, &falg_def, sizeof(falg_def));
            }
            if (ctx->static_eps_user != 0) {
                cudssPivotEpsilonAlg_t ealg = CUDSS_PIVOT_EPSILON_ALG_STATIC;
                double eps = 1e-15;
                cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON_ALG, &ealg, sizeof(ealg));
                cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON, &eps, sizeof(eps));
            }
            switched_pivot = 1;
            if (ctx->verbose) {
                fprintf(stderr, "[ngspice-cuDSS] PIVOT_NONE failed in solve; permanently latching CUDSS_PIVOT_AUTO for recovery\n");
            }
        }

        if (was_async && !switched_pivot) {
            st_f = cudssExecute(g_cudss_handle, CUDSS_PHASE_FACTORIZATION,
                                ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
            if (st_f == CUDSS_STATUS_SUCCESS) {
                ctx->n_factor++;
                st_s = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                    ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
                if (st_s == CUDSS_STATUS_SUCCESS) {
                    ce = cudaMemcpyAsync(host_vec, ctx->d_x,
                                         (size_t) ctx->n * sizeof(double),
                                         cudaMemcpyDeviceToHost, g_cudss_stream);
                }
            }
            cudaStreamSynchronize(g_cudss_stream);
            ok = (st_f == CUDSS_STATUS_SUCCESS && st_s == CUDSS_STATUS_SUCCESS && ce == cudaSuccess);
            if (ok) {
                const double * __restrict__ x = host_vec;
                for (int i = 0; i < ctx->n; ++i) {
                    if (!isfinite(x[i])) { ok = 0; break; }
                }
            }
        }

        if (!ok && chord_rec_rhs_ok) {
            cudssStatus_t st_a = cudssExecute(g_cudss_handle, CUDSS_PHASE_ANALYSIS,
                                              ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
            if (st_a == CUDSS_STATUS_SUCCESS) {
                ctx->n_analysis++;
                st_f = cudssExecute(g_cudss_handle, CUDSS_PHASE_FACTORIZATION,
                                    ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
                if (st_f == CUDSS_STATUS_SUCCESS) {
                    ctx->n_factor++;
                    st_s = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                        ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
                    if (st_s == CUDSS_STATUS_SUCCESS) {
                        ce = cudaMemcpyAsync(host_vec, ctx->d_x,
                                             (size_t) ctx->n * sizeof(double),
                                             cudaMemcpyDeviceToHost, g_cudss_stream);
                    }
                }
            }
            cudaStreamSynchronize(g_cudss_stream);
            ok = (st_a == CUDSS_STATUS_SUCCESS && st_f == CUDSS_STATUS_SUCCESS &&
                  st_s == CUDSS_STATUS_SUCCESS && ce == cudaSuccess);
            if (ok) {
                const double * __restrict__ x = host_vec;
                for (int i = 0; i < ctx->n; ++i) {
                    if (!isfinite(x[i])) { ok = 0; break; }
                }
            }
        }

        if (!ok) {
            memset(host_vec, 0, (size_t) ctx->n * sizeof(double));
            if (ctx->d_x) {
                cudaMemsetAsync(ctx->d_x, 0, (size_t) ctx->n * sizeof(double), g_cudss_stream);
                cudaStreamSynchronize(g_cudss_stream);
            }
            ctx->chord_fac_valid = 0;
            ctx->need_reanalyze = 1;
        }
    }

    if (b_copy) {
        double *ax = (double *) calloc((size_t) ctx->n, sizeof(double));
        const double *x = host_vec;
        double *h_ax_full = km->KLUmatrixAx;
        double *tmp_ax = NULL;
        if (km->CUDSS_t1_load_mode == 3 && ctx->t1_gpu_ready) {
            tmp_ax = (double *) malloc((size_t) ctx->nz * sizeof(double));
            if (tmp_ax) {
                cudaMemcpy(tmp_ax, ctx->d_Ax, (size_t) ctx->nz * sizeof(double), cudaMemcpyDeviceToHost);
                h_ax_full = tmp_ax;
            }
        }
        for (int j = 0; j < ctx->n; ++j) {
            for (int p = km->KLUmatrixAp[j]; p < km->KLUmatrixAp[j + 1]; ++p) {
                ax[km->KLUmatrixAi[p]] += h_ax_full[p] * x[j];
            }
        }
        double r_a = 0.0, bn = 0.0;
        for (int i = 0; i < ctx->n; ++i) {
            double da = ax[i] - b_copy[i];
            r_a += da * da;
            bn += b_copy[i] * b_copy[i];
        }
        fprintf(stderr, "[ngspice-cuDSS CHECK iter=%lld] ||Ax-b||/||b||=%.3e\n",
                ctx->n_solve, sqrt(r_a / (bn > 1e-30 ? bn : 1.0)));
        free(tmp_ax); free(ax); free(b_copy);
    }

    ctx->d_x_prev_ready = (ok && km->CUDSS_is_tran) ? 1 : 0;
    ctx->n_solve++;
    return 1;

solve_early_err:
    if (used_gmres_rhs_buf) {
        cudssMatrixSetValues(ctx->matB, ctx->d_b);
        cudssMatrixSetValues(ctx->matX, ctx->d_x);
    }
    if (g_cudss_stream) cudaStreamSynchronize(g_cudss_stream);
    ctx->pending_async_refac = 0;
    ctx->cal_pending_type = 0;
    ctx->pending_chord_solve = 0;
    ctx->pending_gmres_reason = 0;
    ctx->l2w_pending_mode = 0;
    ctx->l2w_pending_knew = 0;
    ctx->l2w_pending_bucket = -1;
    memset(host_vec, 0, (size_t) ctx->n * sizeof(double));
    (void) cudaGetLastError();
    free(b_copy);
    return 0;
}

static int64_t cudss_klu_get_lu_nnz(const KLUmatrix *km)
{
    if (!km || !km->CUDSSctx) return -1;
    const CudssKluCtx *ctx = (const CudssKluCtx *) km->CUDSSctx;
    return ctx->enabled ? ctx->lu_nnz : -1;
}

/* ==========================================================================
 * Phase 3 (v0.6): Native Complex Uniform-Batch GPU Solver for .ac & .noise
 * Uses cuDSS CUDA_C_64F Uniform Batch with zero-copy CSC(Y) -> CSR(Y^T):
 *   - Forward .ac   (Y * x = b)  : CUDSS_SOLVE_MODE_TRANSPOSE
 *   - Adjoint .noise (Y^T * z = e): CUDSS_SOLVE_MODE_NORMAL
 * Automatically chunks F frequencies to stay safely within free VRAM and
 * returns non-zero on any error so caller falls back cleanly to CPU KLU.
 * ========================================================================== */
static int cudss_klu_complex_batch_available_impl(KLUmatrix *km)
{
    if (!km || km->KLUmatrixN == 0 || km->KLUmatrixNZ == 0 ||
        !km->KLUmatrixAp || !km->KLUmatrixAi || !km->KLUmatrixAxComplex)
        return 0;
    if (!cudss_env_int("NGSPICE_CUDSS", 1)) return 0;
    if (!cudss_env_int("NGSPICE_CUDSS_AC", 1)) return 0;
    int min_n = cudss_env_int("NGSPICE_CUDSS_MIN_N", 5000);
    if ((int) km->KLUmatrixN < min_n) return 0;
    int verbose = cudss_env_int("NGSPICE_CUDSS_VERBOSE", 1);
    if (!cudss_ensure_global_init(verbose)) return 0;
    return 1;
}

static int cudss_klu_complex_batch_solve_mrhs_impl(
    KLUmatrix *km,
    int F,
    int nrhs,
    const char *tag,
    const double *omega_list,
    int affine,
    const double *h_A0,
    const double *h_D,
    const double *h_Y_batch,
    int b_const,
    const double *h_b_in,
    int want_adj,
    const double *h_e_adj,
    double *h_x_out,
    double *h_z_out,
    double *out_decomp_s,
    double *out_solve_s)
{
    if (!cudss_klu_complex_batch_available_impl(km) || F <= 0 || nrhs <= 0 || !omega_list || !h_b_in || !h_x_out)
        return -1;
    if (affine && (!h_A0 || !h_D)) return -1;
    if (!affine && !h_Y_batch) return -1;
    if (want_adj && (!h_e_adj || !h_z_out)) return -1;

    const int n  = (int) km->KLUmatrixN;
    const int nz = (int) km->KLUmatrixNZ;
    const size_t rhs_stride = (size_t) n * (size_t) nrhs * 2ULL;
    const int verbose = cudss_env_int("NGSPICE_CUDSS_VERBOSE", 1);

    /* Ensure any pending async work on g_cudss_stream has finished */
    cudaStreamSynchronize(g_cudss_stream);

    /* Determine VRAM-safe Uniform-Batch chunk size (with OOM shrink-and-retry) */
    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    int64_t est_lu = (km->CUDSSluNnz > 0) ? km->CUDSSluNnz : ((int64_t) nz * 15);
    if (est_lu < (int64_t) nz * 4) est_lu = (int64_t) nz * 4;
    size_t per_freq_bytes = 16ULL * ((size_t) est_lu * 3ULL + (size_t) nz +
                                     (size_t) n * ((size_t) nrhs * (want_adj ? 4ULL : 2ULL) + 4ULL));
    if (per_freq_bytes < 1024ULL * 1024ULL) per_freq_bytes = 1024ULL * 1024ULL;
    size_t budget = (size_t) (0.55 * (double) free_mem);
    int max_b_vram = (int) (budget / per_freq_bytes);
    if (max_b_vram < 1) max_b_vram = 1;
    int chunk_B = (F < max_b_vram) ? F : max_b_vram;
    if (chunk_B > 256) chunk_B = 256;
    int user_b = cudss_env_int("NGSPICE_CUDSS_AC_BATCH", 0);
    if (user_b > 0) {
        chunk_B = (user_b < F) ? user_b : F;
    }
    /* cuDSS Hybrid Memory Mode does not support UBATCH_SIZE > 1; clamp upfront so VRAM-tight
     * sweeps never burn retry attempts allocating multi-frequency buffers. */
    if (cudss_env_int("NGSPICE_CUDSS_HYBRID_MEM", 0) > 0) {
        chunk_B = 1;
    }
    /* Keep chunk_B well within CUDA maxGridSize[1] (65535) for 2D affine/broadcast kernels */
    if (chunk_B > 16384) chunk_B = 16384;
    if (chunk_B < 1) chunk_B = 1;

    int ret = -1;
    for (int attempt = 0; attempt < 4; ++attempt) {
        int *d_Ap = NULL, *d_Ai = NULL;
        double *d_A0 = NULL, *d_D = NULL, *d_omega = NULL;
        double *d_Y = NULL, *d_b = NULL, *d_x = NULL, *d_e = NULL, *d_z = NULL;
        double *h_omega_chunk = NULL, *h_b_chunk = NULL;
        double *h_x_pin = NULL, *h_z_pin = NULL;
        cudssConfig_t cfg = NULL;
        cudssData_t data = NULL;
        cudssMatrix_t matA = NULL, matB = NULL, matX = NULL, matE = NULL, matZ = NULL;
        cudaEvent_t ev0 = NULL, ev1 = NULL, ev2 = NULL, ev3 = NULL;
        float ms_ana = 0.0f, ms_fac = 0.0f, ms_slv = 0.0f;
        int64_t lu_nnz = 0;
        int n_chunks = (F + chunk_B - 1) / chunk_B;
        int alloc_failed = 0;
        int unsupported_ubatch = 0;

        if (cudaMalloc((void **) &d_Ap, (size_t) (n + 1) * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void **) &d_Ai, (size_t) nz * sizeof(int)) != cudaSuccess ||
            cudaMalloc((void **) &d_Y, (size_t) chunk_B * (size_t) nz * 2ULL * sizeof(double)) != cudaSuccess ||
            cudaMalloc((void **) &d_b, (size_t) chunk_B * rhs_stride * sizeof(double)) != cudaSuccess ||
            cudaMalloc((void **) &d_x, (size_t) chunk_B * rhs_stride * sizeof(double)) != cudaSuccess) {
            alloc_failed = 1;
            goto cleanup_attempt;
        }
        if (want_adj) {
            if (cudaMalloc((void **) &d_e, (size_t) chunk_B * rhs_stride * sizeof(double)) != cudaSuccess ||
                cudaMalloc((void **) &d_z, (size_t) chunk_B * rhs_stride * sizeof(double)) != cudaSuccess) {
                alloc_failed = 1;
                goto cleanup_attempt;
            }
        }
        if (affine) {
            if (cudaMalloc((void **) &d_A0, (size_t) nz * 2ULL * sizeof(double)) != cudaSuccess ||
                cudaMalloc((void **) &d_D,  (size_t) nz * 2ULL * sizeof(double)) != cudaSuccess ||
                cudaMalloc((void **) &d_omega, (size_t) chunk_B * sizeof(double)) != cudaSuccess) {
                alloc_failed = 1;
                goto cleanup_attempt;
            }
            h_omega_chunk = (double *) malloc((size_t) chunk_B * sizeof(double));
            if (!h_omega_chunk) goto cleanup_attempt;
            if (cudaMemcpyAsync(d_A0, h_A0, (size_t) nz * 2ULL * sizeof(double), cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
            if (cudaMemcpyAsync(d_D,  h_D,  (size_t) nz * 2ULL * sizeof(double), cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
        }
        if (cudaMemcpyAsync(d_Ap, km->KLUmatrixAp, (size_t) (n + 1) * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
        if (cudaMemcpyAsync(d_Ai, km->KLUmatrixAi, (size_t) nz * sizeof(int), cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;

        if (b_const) {
            /* Upload slot 0 once over PCIe and broadcast to slots 1..chunk_B-1 directly in VRAM */
            if (cudaMemcpyAsync(d_b, h_b_in, rhs_stride * sizeof(double),
                                cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
            if (chunk_B > 1 && cudss_t1_broadcast_complex_batch_gpu(d_b, rhs_stride, chunk_B, g_cudss_stream) != 0)
                goto cleanup_attempt;
        } else {
            h_b_chunk = (double *) malloc((size_t) chunk_B * rhs_stride * sizeof(double));
            if (!h_b_chunk) goto cleanup_attempt;
        }
        if (want_adj) {
            if (cudaMemcpyAsync(d_e, h_e_adj, rhs_stride * sizeof(double),
                                cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
            if (chunk_B > 1 && cudss_t1_broadcast_complex_batch_gpu(d_e, rhs_stride, chunk_B, g_cudss_stream) != 0)
                goto cleanup_attempt;
        }
        /* Optional pinned staging buffer for fast multi-chunk D2H transfers */
        (void) cudaMallocHost((void **) &h_x_pin, (size_t) chunk_B * rhs_stride * sizeof(double));
        if (want_adj) {
            (void) cudaMallocHost((void **) &h_z_pin, (size_t) chunk_B * rhs_stride * sizeof(double));
        }

        if (cudssConfigCreate(&cfg) != CUDSS_STATUS_SUCCESS) goto cleanup_attempt;
        if (cudssDataCreate(g_cudss_handle, &data) != CUDSS_STATUS_SUCCESS) goto cleanup_attempt;

        int ac_hyb_mem = cudss_env_int("NGSPICE_CUDSS_HYBRID_MEM", 0);
        long long ac_hyb_mb = (long long) cudss_env_int("NGSPICE_CUDSS_HYBRID_MEM_LIMIT_MB", 0);
        {
            cudssReorderingAlg_t alg = CUDSS_REORDERING_ALG_DEFAULT;
            const char *alg_env = getenv("NGSPICE_CUDSS_ALG");
            if (alg_env) {
                if (strcmp(alg_env, "amd") == 0 || strcmp(alg_env, "AMD") == 0) alg = CUDSS_REORDERING_ALG_AMD;
                else if (strcmp(alg_env, "nd") == 0 || strcmp(alg_env, "ND") == 0) alg = CUDSS_REORDERING_ALG_NESTED_DISSECTION;
                else if (strcmp(alg_env, "btf") == 0 || strcmp(alg_env, "BTF") == 0) alg = CUDSS_REORDERING_ALG_BTF_COLAMD;
                else if (strcmp(alg_env, "colamd") == 0 || strcmp(alg_env, "COLAMD") == 0) alg = CUDSS_REORDERING_ALG_COLAMD;
            }
            if (ac_hyb_mem > 0 && (alg == CUDSS_REORDERING_ALG_COLAMD || alg == CUDSS_REORDERING_ALG_BTF_COLAMD)) {
                alg = CUDSS_REORDERING_ALG_DEFAULT;
            }
            cudssConfigSet(cfg, CUDSS_CONFIG_REORDERING_ALG, &alg, sizeof(alg));
            if (ac_hyb_mem > 0) {
                int hm_on = 1;
                if (cudssConfigSet(cfg, CUDSS_CONFIG_HYBRID_MEMORY_MODE, &hm_on, sizeof(hm_on)) != CUDSS_STATUS_SUCCESS) {
                    ac_hyb_mem = 0;
                }
            }

            /* Do NOT clamp low-frequency capacitive pivots to 1e-15 by default in .ac/.noise/.sp
             * (opt-in via NGSPICE_CUDSS_AC_STATIC_EPS=1 only). */
            if (cudss_env_int("NGSPICE_CUDSS_AC_STATIC_EPS", 0)) {
                cudssPivotEpsilonAlg_t ealg = CUDSS_PIVOT_EPSILON_ALG_STATIC;
                double eps = 1e-15;
                cudssConfigSet(cfg, CUDSS_CONFIG_PIVOT_EPSILON_ALG, &ealg, sizeof(ealg));
                cudssConfigSet(cfg, CUDSS_CONFIG_PIVOT_EPSILON, &eps, sizeof(eps));
            }
            int nd_lvl = -1;
            const char *nd_env = getenv("NGSPICE_CUDSS_ND_LEVELS");
            if (nd_env && nd_env[0] != '\0' && strcmp(nd_env, "auto") != 0 && strcmp(nd_env, "AUTO") != 0)
                nd_lvl = atoi(nd_env);
            if (nd_lvl < 0 &&
                (alg == CUDSS_REORDERING_ALG_DEFAULT || alg == CUDSS_REORDERING_ALG_NESTED_DISSECTION) &&
                n >= 15000 && n <= 100000) {
                nd_lvl = (n < 45000) ? 11 : 12;
            }
            if (nd_lvl > 0) {
                cudssConfigSet(cfg, CUDSS_CONFIG_ND_NLEVELS, &nd_lvl, sizeof(nd_lvl));
            }
            if (chunk_B > 1) {
                cudssConfigSet(cfg, CUDSS_CONFIG_UBATCH_SIZE, &chunk_B, sizeof(chunk_B));
            }
            /* Under UBATCH_SIZE > 1, cuDSS does not run MC64 matching, so zero-diagonal VSRC
             * branch rows use static pivot perturbation (~1e-13) which loses precision on
             * branch currents (S-parameters & RF noise). 1 step of FP64 iterative refinement
             * recovers full machine precision (~1e-10..1e-12) at full UBatch speed. */
            int ac_ir = cudss_env_int("NGSPICE_CUDSS_AC_IR", (chunk_B > 1) ? 1 : 0);
            if (ac_ir > 0) {
                cudssConfigSet(cfg, CUDSS_CONFIG_IR_N_STEPS, &ac_ir, sizeof(ac_ir));
            }
        }

        if (cudssMatrixCreateCsr(&matA, (int64_t) n, (int64_t) n, (int64_t) nz,
                                 d_Ap, NULL, d_Ai, d_Y,
                                 CUDA_R_32I, CUDA_R_32I, CUDA_C_64F,
                                 CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO) != CUDSS_STATUS_SUCCESS)
            goto cleanup_attempt;
        if (cudssMatrixCreateDn(&matB, (int64_t) n, (int64_t) nrhs, (int64_t) n, d_b, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS)
            goto cleanup_attempt;
        if (cudssMatrixCreateDn(&matX, (int64_t) n, (int64_t) nrhs, (int64_t) n, d_x, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS)
            goto cleanup_attempt;
        if (want_adj) {
            if (cudssMatrixCreateDn(&matE, (int64_t) n, (int64_t) nrhs, (int64_t) n, d_e, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS)
                goto cleanup_attempt;
            if (cudssMatrixCreateDn(&matZ, (int64_t) n, (int64_t) nrhs, (int64_t) n, d_z, CUDA_C_64F, CUDSS_LAYOUT_COL_MAJOR) != CUDSS_STATUS_SUCCESS)
                goto cleanup_attempt;
        }

        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventCreate(&ev2);
        cudaEventCreate(&ev3);

        for (int c = 0; c < n_chunks; ++c) {
            int off = c * chunk_B;
            int rem = (F - off < chunk_B) ? (F - off) : chunk_B;

            if (affine) {
                for (int k = 0; k < chunk_B; ++k) {
                    int fk = (k < rem) ? (off + k) : (F - 1);
                    h_omega_chunk[k] = omega_list[fk];
                }
                if (cudaMemcpyAsync(d_omega, h_omega_chunk, (size_t) chunk_B * sizeof(double),
                                    cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
                if (cudss_t1_build_complex_affine_batch_gpu(d_A0, d_D, d_omega, d_Y, nz, chunk_B, g_cudss_stream) != 0)
                    goto cleanup_attempt;
            } else {
                if (cudaMemcpyAsync(d_Y, h_Y_batch + (size_t) off * (size_t) nz * 2ULL,
                                    (size_t) rem * (size_t) nz * 2ULL * sizeof(double),
                                    cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
                for (int k = rem; k < chunk_B; ++k) {
                    if (cudaMemcpyAsync(d_Y + (size_t) k * (size_t) nz * 2ULL,
                                        d_Y + (size_t) (rem - 1) * (size_t) nz * 2ULL,
                                        (size_t) nz * 2ULL * sizeof(double),
                                        cudaMemcpyDeviceToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
                }
            }
            if (!b_const) {
                memcpy(h_b_chunk, h_b_in + (size_t) off * rhs_stride,
                       (size_t) rem * rhs_stride * sizeof(double));
                for (int k = rem; k < chunk_B; ++k) {
                    memcpy(h_b_chunk + (size_t) k * rhs_stride,
                           h_b_chunk + (size_t) (rem - 1) * rhs_stride,
                           rhs_stride * sizeof(double));
                }
                if (cudaMemcpyAsync(d_b, h_b_chunk, (size_t) chunk_B * rhs_stride * sizeof(double),
                                    cudaMemcpyHostToDevice, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
            }

            if (c == 0) {
                int fm = cudss_env_int("NGSPICE_CUDSS_FORCE_MATCH", 1);
                if (fm >= 0) cudssConfigSet(cfg, CUDSS_CONFIG_FORCE_NONSYMMETRIC_MATCHING, &fm, sizeof(fm));
                cudaEventRecord(ev0, g_cudss_stream);
                cudssStatus_t st_a = cudssExecute(g_cudss_handle, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX, matB);
                if (st_a != CUDSS_STATUS_SUCCESS && fm > 0) {
                    int fm0 = 0;
                    cudssConfigSet(cfg, CUDSS_CONFIG_FORCE_NONSYMMETRIC_MATCHING, &fm0, sizeof(fm0));
                    st_a = cudssExecute(g_cudss_handle, CUDSS_PHASE_ANALYSIS, cfg, data, matA, matX, matB);
                }
                cudaEventRecord(ev1, g_cudss_stream);
                if (st_a == CUDSS_STATUS_ALLOC_FAILED) { alloc_failed = 1; goto cleanup_attempt; }
                if (st_a == CUDSS_STATUS_NOT_SUPPORTED && chunk_B > 1) { unsupported_ubatch = 1; goto cleanup_attempt; }
                if (st_a != CUDSS_STATUS_SUCCESS) goto cleanup_attempt;
                cudaStreamSynchronize(g_cudss_stream);
                float dt_a = 0.0f;
                cudaEventElapsedTime(&dt_a, ev0, ev1);
                ms_ana += dt_a;
                size_t sw = 0;
                cudssDataGet(g_cudss_handle, data, CUDSS_DATA_LU_NNZ, &lu_nnz, sizeof(lu_nnz), &sw);
                if (lu_nnz > 0) km->CUDSSluNnz = (long long) lu_nnz;
                if (ac_hyb_mem > 0 && ac_hyb_mb > 0) {
                    int64_t min_b = 0;
                    size_t sw_b = 0;
                    cudssDataGet(g_cudss_handle, data, CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN, &min_b, sizeof(min_b), &sw_b);
                    int64_t lim_b = (int64_t) ac_hyb_mb * 1024LL * 1024LL;
                    if (min_b > 0 && lim_b < min_b) lim_b = min_b;
                    cudssConfigSet(cfg, CUDSS_CONFIG_HYBRID_DEVICE_MEMORY_LIMIT, &lim_b, sizeof(lim_b));
                }
            }

            int used_refac = (c > 0 && cudss_env_int("NGSPICE_CUDSS_AC_REFAC", 1)) ? 1 : 0;
            for (int fac_try = 0; fac_try < 2; ++fac_try) {
                cudssPhase_t fphase = (used_refac && fac_try == 0)
                                      ? CUDSS_PHASE_REFACTORIZATION
                                      : CUDSS_PHASE_FACTORIZATION;
                cudaEventRecord(ev1, g_cudss_stream);
                cudssStatus_t st_f = cudssExecute(g_cudss_handle, fphase, cfg, data, matA, matX, matB);
                cudaEventRecord(ev2, g_cudss_stream);
                if (st_f == CUDSS_STATUS_ALLOC_FAILED) { alloc_failed = 1; goto cleanup_attempt; }
                if (st_f == CUDSS_STATUS_NOT_SUPPORTED && chunk_B > 1) { unsupported_ubatch = 1; goto cleanup_attempt; }
                if (st_f != CUDSS_STATUS_SUCCESS) {
                    if (used_refac && fac_try == 0) { used_refac = 0; continue; }
                    goto cleanup_attempt;
                }

                /* Forward AC/SP solve: Y * X = B  <=>  (Y^T)^T * X = B -> SOLVE_MODE_TRANSPOSE */
                cudssSolveMode_t mode_fwd = CUDSS_SOLVE_MODE_TRANSPOSE;
                if (cudssConfigSet(cfg, CUDSS_CONFIG_SOLVE_MODE, &mode_fwd, sizeof(mode_fwd)) != CUDSS_STATUS_SUCCESS)
                    goto cleanup_attempt;
                cudssStatus_t st_s = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE, cfg, data, matA, matX, matB);
                if (st_s == CUDSS_STATUS_NOT_SUPPORTED && chunk_B > 1) { unsupported_ubatch = 1; goto cleanup_attempt; }
                if (st_s != CUDSS_STATUS_SUCCESS) {
                    if (used_refac && fac_try == 0) { used_refac = 0; continue; }
                    goto cleanup_attempt;
                }

                /* Optional Adjoint .noise / .sp noise solve: Y^T * Z = E -> SOLVE_MODE_NORMAL (unconjugated!) */
                if (want_adj) {
                    cudssSolveMode_t mode_adj = CUDSS_SOLVE_MODE_NORMAL;
                    if (cudssConfigSet(cfg, CUDSS_CONFIG_SOLVE_MODE, &mode_adj, sizeof(mode_adj)) != CUDSS_STATUS_SUCCESS)
                        goto cleanup_attempt;
                    cudssStatus_t st_z = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE, cfg, data, matA, matZ, matE);
                    if (st_z == CUDSS_STATUS_NOT_SUPPORTED && chunk_B > 1) { unsupported_ubatch = 1; goto cleanup_attempt; }
                    if (st_z != CUDSS_STATUS_SUCCESS) {
                        if (used_refac && fac_try == 0) { used_refac = 0; continue; }
                        goto cleanup_attempt;
                    }
                }
                cudaEventRecord(ev3, g_cudss_stream);

                const size_t n_dbl = (size_t) rem * rhs_stride;
                double *dst_x = h_x_pin ? h_x_pin : (h_x_out + (size_t) off * rhs_stride);
                if (cudaMemcpyAsync(dst_x, d_x, n_dbl * sizeof(double),
                                    cudaMemcpyDeviceToHost, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
                double *dst_z = NULL;
                if (want_adj) {
                    dst_z = h_z_pin ? h_z_pin : (h_z_out + (size_t) off * rhs_stride);
                    if (cudaMemcpyAsync(dst_z, d_z, n_dbl * sizeof(double),
                                        cudaMemcpyDeviceToHost, g_cudss_stream) != cudaSuccess) goto cleanup_attempt;
                }
                if (cudaStreamSynchronize(g_cudss_stream) != cudaSuccess) goto cleanup_attempt;

                int info = 0;
                size_t sw_i = 0;
                (void) cudssDataGet(g_cudss_handle, data, CUDSS_DATA_INFO, &info, sizeof(info), &sw_i);

                int all_fin = (info == 0) ? 1 : 0;
                if (all_fin) {
                    for (size_t i = 0; i < n_dbl; ++i) {
                        if (!isfinite(dst_x[i])) { all_fin = 0; break; }
                    }
                }
                if (all_fin && want_adj) {
                    for (size_t i = 0; i < n_dbl; ++i) {
                        if (!isfinite(dst_z[i])) { all_fin = 0; break; }
                    }
                }
                if (!all_fin) {
                    if (used_refac && fac_try == 0) { used_refac = 0; continue; }
                    goto cleanup_attempt;
                }

                if (h_x_pin) memcpy(h_x_out + (size_t) off * rhs_stride, h_x_pin, n_dbl * sizeof(double));
                if (want_adj && h_z_pin) memcpy(h_z_out + (size_t) off * rhs_stride, h_z_pin, n_dbl * sizeof(double));

                float dt_f = 0.0f, dt_s = 0.0f;
                cudaEventElapsedTime(&dt_f, ev1, ev2);
                cudaEventElapsedTime(&dt_s, ev2, ev3);
                ms_fac += dt_f;
                ms_slv += dt_s;
                break;
            }
        }

        if (verbose) {
            const char *lbl = (tag && tag[0]) ? tag : (want_adj ? "NOISE" : "AC");
            if (nrhs > 1) {
                fprintf(stderr,
                        "[ngspice-cuDSS %s UBatch] N=%d, nnz=%d, lu_nnz=%lld | F=%d, nrhs=%d (chunk_B=%d, chunks=%d, affine=%d) | ana=%.1fms fac=%.1fms slv=%.1fms total=%.1fms\n",
                        lbl, n, nz, (long long) lu_nnz, F, nrhs, chunk_B, n_chunks, affine,
                        (double) ms_ana, (double) ms_fac, (double) ms_slv,
                        (double) (ms_ana + ms_fac + ms_slv));
            } else {
                fprintf(stderr,
                        "[ngspice-cuDSS %s UBatch] N=%d, nnz=%d, lu_nnz=%lld | F=%d (chunk_B=%d, chunks=%d, affine=%d) | ana=%.1fms fac=%.1fms slv=%.1fms total=%.1fms\n",
                        lbl, n, nz, (long long) lu_nnz, F, chunk_B, n_chunks, affine,
                        (double) ms_ana, (double) ms_fac, (double) ms_slv,
                        (double) (ms_ana + ms_fac + ms_slv));
            }
        }
        if (out_decomp_s) *out_decomp_s = (double) (ms_ana + ms_fac) * 1.0e-3;
        if (out_solve_s)  *out_solve_s  = (double) ms_slv * 1.0e-3;
        ret = 0;

cleanup_attempt:
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (ev2) cudaEventDestroy(ev2);
        if (ev3) cudaEventDestroy(ev3);
        if (matZ) cudssMatrixDestroy(matZ);
        if (matE) cudssMatrixDestroy(matE);
        if (matX) cudssMatrixDestroy(matX);
        if (matB) cudssMatrixDestroy(matB);
        if (matA) cudssMatrixDestroy(matA);
        if (data) cudssDataDestroy(g_cudss_handle, data);
        if (cfg)  cudssConfigDestroy(cfg);
        if (d_z) cudaFree(d_z);
        if (d_e) cudaFree(d_e);
        if (d_x) cudaFree(d_x);
        if (d_b) cudaFree(d_b);
        if (d_Y) cudaFree(d_Y);
        if (d_omega) cudaFree(d_omega);
        if (d_D) cudaFree(d_D);
        if (d_A0) cudaFree(d_A0);
        if (d_Ai) cudaFree(d_Ai);
        if (d_Ap) cudaFree(d_Ap);
        if (h_z_pin) cudaFreeHost(h_z_pin);
        if (h_x_pin) cudaFreeHost(h_x_pin);
        free(h_b_chunk);
        free(h_omega_chunk);

        if (ret == 0) break;
        if (unsupported_ubatch && chunk_B > 1) {
            chunk_B = 1;
            continue;
        }
        if (alloc_failed && chunk_B > 1) {
            cudaGetLastError(); /* clear sticky OOM status before shrinking */
            int next_b = chunk_B / 2;
            if (lu_nnz > 0) {
                cudaMemGetInfo(&free_mem, &total_mem);
                size_t exact_pf = 16ULL * ((size_t) lu_nnz * 3ULL + (size_t) nz +
                                           (size_t) n * ((size_t) nrhs * (want_adj ? 4ULL : 2ULL) + 4ULL));
                if (exact_pf > 0) {
                    int est_b = (int) ((size_t) (0.50 * (double) free_mem) / exact_pf);
                    if (est_b >= 1 && est_b < next_b) next_b = est_b;
                }
            }
            if (next_b < 1) next_b = 1;
            chunk_B = next_b;
            continue;
        }
        break;
    }
    return ret;
}

static int cudss_klu_complex_batch_solve_impl(
    KLUmatrix *km,
    int F,
    const double *omega_list,
    int affine,
    const double *h_A0,
    const double *h_D,
    const double *h_Y_batch,
    int b_const,
    const double *h_b_in,
    int want_adj,
    const double *h_e_adj,
    double *h_x_out,
    double *h_z_out,
    double *out_decomp_s,
    double *out_solve_s)
{
    return cudss_klu_complex_batch_solve_mrhs_impl(
        km, F, 1, want_adj ? "NOISE" : "AC",
        omega_list, affine, h_A0, h_D, h_Y_batch,
        b_const, h_b_in, want_adj, h_e_adj,
        h_x_out, h_z_out, out_decomp_s, out_solve_s);
}

#endif /* NGSPICE_CUDSS */
#endif /* NGSPICE_CUDSS_KLU_HOOK_H */
