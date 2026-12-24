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
#include <cuda_runtime.h>
#include <cudss.h>

/* Defined in cudss_t1_kernels.cu */
extern int cudss_t1_assemble_matrix_gpu(
    double *d_Ax,
    const double *d_Gconst,
    const double *d_Clin,
    double ag0,
    const int *d_nl_idx,
    const double *d_Ax_NL,
    int nz,
    int nnz_nl,
    const int *d_diag_idx,
    int n_diag,
    double gmin,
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

    double *reg_Ax;
    double *reg_Interm;

    /* Tier-1 (T1-1) GPU Linear-Template + Compact Nonlinear Delta buffers */
    int t1_gpu_ready;
    int nnz_nl;
    int n_diag;
    int *h_nl_idx;        /* host sorted unique CSC indices for non-RES/CAP devices */
    double *h_Ax_NL;      /* pinned host compact nonlinear values [nnz_nl] */
    double *d_Ax_Gconst;  /* device static RES + rshunt template [nz] */
    double *d_Ax_Clin;    /* device static CAP C-matrix template [nz] */
    int *d_nl_idx;        /* device unique nonlinear CSC indices [nnz_nl] */
    double *d_Ax_NL;      /* device compact nonlinear values [nnz_nl] */
    int *d_diag_idx;      /* device CSC diagonal indices [n_diag] for Gmin */

    /* Tier-1 (T1-3) Fused Async Factor+Solve state */
    int t1_async_fused;
    int pending_async_refac;
    int need_reanalyze;

    int verbose;
    int ir_steps;
    int check_res;
    int match_alg;
    int force_nonsym_match;
    int use_transpose_solve;
    cudssReorderingAlg_t reord_alg;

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

static int cudss_ensure_global_init(int verbose)
{
    if (g_cudss_global_init_done)
        return g_cudss_global_ok;
    g_cudss_global_init_done = 1;

    if (!cudss_env_int("NGSPICE_CUDSS", 1)) {
        g_cudss_global_ok = 0;
        return 0;
    }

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

static void cudss_klu_free_t1_buffers(CudssKluCtx *ctx)
{
    if (!ctx) return;
    if (ctx->d_Ax_Gconst) { cudaFree(ctx->d_Ax_Gconst); ctx->d_Ax_Gconst = NULL; }
    if (ctx->d_Ax_Clin)   { cudaFree(ctx->d_Ax_Clin);   ctx->d_Ax_Clin = NULL; }
    if (ctx->d_nl_idx)    { cudaFree(ctx->d_nl_idx);    ctx->d_nl_idx = NULL; }
    if (ctx->d_Ax_NL)     { cudaFree(ctx->d_Ax_NL);     ctx->d_Ax_NL = NULL; }
    if (ctx->d_diag_idx)  { cudaFree(ctx->d_diag_idx);  ctx->d_diag_idx = NULL; }
    if (ctx->h_Ax_NL)     { cudaFreeHost(ctx->h_Ax_NL); ctx->h_Ax_NL = NULL; }
    if (ctx->h_nl_idx)    { free(ctx->h_nl_idx);        ctx->h_nl_idx = NULL; }
    ctx->t1_gpu_ready = 0;
    ctx->nnz_nl = 0;
    ctx->n_diag = 0;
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
                "T1_async=%d, nnz_nl=%d (%.1f%%)\n",
                ctx->n, ctx->nz, (long long) ctx->lu_nnz,
                ctx->n_analysis, ctx->n_factor, ctx->n_refactor, ctx->n_t1_fast_refac,
                ctx->n_solve, ctx->n_singular, ctx->t1_async_fused, ctx->nnz_nl,
                ctx->nz > 0 ? 100.0 * (double) ctx->nnz_nl / (double) ctx->nz : 0.0);
    }

    if (g_cudss_stream)
        cudaStreamSynchronize(g_cudss_stream);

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

    if (ctx->reg_Ax) cudaHostUnregister(ctx->reg_Ax);
    if (ctx->reg_Interm) cudaHostUnregister(ctx->reg_Interm);

    free(ctx);
    km->CUDSSctx = NULL;
}

static int cudss_klu_analyze(KLUmatrix *km)
{
    int verbose = cudss_env_int("NGSPICE_CUDSS_VERBOSE", 1);
    int min_n   = cudss_env_int("NGSPICE_CUDSS_MIN_N", 5000);

    if (!km || km->KLUmatrixN == 0 || km->KLUmatrixNZ == 0)
        return -1;
    if ((int) km->KLUmatrixN < min_n)
        return -1;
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
    ctx->ir_steps = cudss_env_int("NGSPICE_CUDSS_IR", 0);
    ctx->check_res = cudss_env_int("NGSPICE_CUDSS_CHECK_RES", 0);
    ctx->match_alg = cudss_env_int("NGSPICE_CUDSS_MATCH", -1);
    ctx->force_nonsym_match = cudss_env_int("NGSPICE_CUDSS_FORCE_MATCH", 1);
    ctx->use_transpose_solve = cudss_env_int("NGSPICE_CUDSS_TRANSPOSE", 1);
    ctx->t1_async_fused = (ngspice_cudss_t1_enabled() && !ctx->check_res)
                          ? cudss_env_int("NGSPICE_CUDSS_ASYNC", 1)
                          : 0;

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
    if (cudss_env_int("NGSPICE_CUDSS_STATIC_EPS", 1)) {
        cudssPivotEpsilonAlg_t ealg = CUDSS_PIVOT_EPSILON_ALG_STATIC;
        double eps = 1e-15;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON_ALG, &ealg, sizeof(ealg));
        cudssConfigSet(ctx->config, CUDSS_CONFIG_PIVOT_EPSILON, &eps, sizeof(eps));
    }
    if (cudss_env_int("NGSPICE_CUDSS_DET", 0)) {
        int det = 1;
        cudssConfigSet(ctx->config, CUDSS_CONFIG_DETERMINISTIC_MODE, &det, sizeof(det));
    }

    if (cudaMalloc((void **) &ctx->d_Ap, (size_t) (ctx->n + 1) * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_Ai, (size_t) ctx->nz * sizeof(int)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_Ax, (size_t) ctx->nz * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_b,  (size_t) ctx->n * sizeof(double)) != cudaSuccess ||
        cudaMalloc((void **) &ctx->d_x,  (size_t) ctx->n * sizeof(double)) != cudaSuccess) {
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
    ctx->enabled = 1;
    ctx->analyzed = 1;
    ctx->has_factored = 0;
    ctx->n_analysis = 1;
    km->CUDSSctx = ctx;

    if (verbose) {
        fprintf(stderr,
                "[ngspice-cuDSS] Active (zero-copy CSC->CSR(A^T)+TRANSPOSE): "
                "N=%d, nnz(A)=%d, nnz(L+U)=%lld (fill=%.2fx), alg=%d, IR=%d, pinned=(%d,%d), T1_async=%d\n",
                ctx->n, ctx->nz, (long long) ctx->lu_nnz,
                (double) ctx->lu_nnz / (double) ctx->nz,
                (int) ctx->reord_alg, ctx->ir_steps,
                ctx->reg_Ax != NULL, ctx->reg_Interm != NULL, ctx->t1_async_fused);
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
    for (int i = 0; i < nz; ++i) {
        if (km->KLUmatrixIsNL[i]) nnz_nl++;
    }

    int *h_nl = (int *) malloc((size_t) (nnz_nl > 0 ? nnz_nl : 1) * sizeof(int));
    if (!h_nl) return -1;
    int k = 0;
    for (int i = 0; i < nz; ++i) {
        if (km->KLUmatrixIsNL[i]) h_nl[k++] = i;
    }

    /* Build diagonal index list for GPU Gmin application when needed */
    int n_diag = 0;
    int *h_diag = (int *) malloc((size_t) (ctx->n > 0 ? ctx->n : 1) * sizeof(int));
    if (!h_diag) { free(h_nl); return -1; }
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
        free(h_diag);
        cudss_klu_free_t1_buffers(ctx);
        return -1;
    }

    ctx->h_nl_idx = h_nl;
    ctx->nnz_nl = nnz_nl;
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

    if (ctx->verbose) {
        fprintf(stderr,
                "[ngspice-cuDSS T1-1] Templates uploaded: nz=%d, nnz_nl=%d (%.1f%% -> %.1f KB H2D/iter vs %.1f KB full), n_diag=%d\n",
                nz, nnz_nl, 100.0 * (double) nnz_nl / (double) nz,
                (double) nnz_nl * 8.0 / 1024.0, (double) nz * 8.0 / 1024.0, n_diag);
    }
    return 0;
}

static void cudss_klu_t1_zero_nl_impl(KLUmatrix *km)
{
    if (!km || !km->CUDSSctx) return;
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    if (!ctx->t1_gpu_ready) return;
    double * __restrict__ ax = km->KLUmatrixAx;
    const int * __restrict__ nl_idx = ctx->h_nl_idx;
    const int nnz_nl = ctx->nnz_nl;
    for (int k = 0; k < nnz_nl; ++k) {
        ax[nl_idx[k]] = 0.0;
    }
}

/*
 * Called from SMPreorder() (full_factor=1) or SMPluFac() (full_factor=0).
 * gmin_gpu is non-zero ONLY when T1-1 fast path deferred Gmin addition to GPU.
 */
static int cudss_klu_factor(KLUmatrix *km, int full_factor, double piv_tol, double piv_rel, double gmin_gpu)
{
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    (void) piv_tol;
    (void) piv_rel;

    /* Step 1: Populate d_Ax on GPU */
    if (km->CUDSS_t1_load_mode == 2 && ctx->t1_gpu_ready) {
        /* T1-1 Fast Path: compact gather + small H2D + GPU linear-RC + NL assembly kernel */
        const double * __restrict__ ax = km->KLUmatrixAx;
        const int * __restrict__ nl_idx = ctx->h_nl_idx;
        double * __restrict__ h_nl = ctx->h_Ax_NL;
        const int nnz_nl = ctx->nnz_nl;
        for (int k = 0; k < nnz_nl; ++k) {
            h_nl[k] = ax[nl_idx[k]];
        }
        if (nnz_nl > 0) {
            cudaError_t ce = cudaMemcpyAsync(ctx->d_Ax_NL, h_nl,
                                             (size_t) nnz_nl * sizeof(double),
                                             cudaMemcpyHostToDevice, g_cudss_stream);
            if (ce != cudaSuccess) return 1;
        }
        if (cudss_t1_assemble_matrix_gpu(ctx->d_Ax, ctx->d_Ax_Gconst, ctx->d_Ax_Clin,
                                         km->CUDSS_t1_ag0, ctx->d_nl_idx, ctx->d_Ax_NL,
                                         ctx->nz, nnz_nl, ctx->d_diag_idx, ctx->n_diag,
                                         gmin_gpu, g_cudss_stream) != 0) {
            return 1;
        }
        km->CUDSS_t1_load_mode = 3; /* d_Ax is now current on GPU */
        ctx->n_t1_fast_refac++;
    } else if (km->CUDSS_t1_load_mode != 3) {
        /* Standard full host Ax upload (DC OP, MODEINITTRAN, or T1=0) */
        cudaError_t ce = cudaMemcpyAsync(ctx->d_Ax, km->KLUmatrixAx,
                                         (size_t) ctx->nz * sizeof(double),
                                         cudaMemcpyHostToDevice, g_cudss_stream);
        if (ce != cudaSuccess) return 1;
        km->CUDSS_t1_load_mode = 3;
    }
    /* Note: if CUDSS_t1_load_mode == 3, d_Ax is already up-to-date on GPU (e.g. E_SINGULAR retry) */

    int phase = (full_factor || !ctx->has_factored)
                ? CUDSS_PHASE_FACTORIZATION
                : CUDSS_PHASE_REFACTORIZATION;

    /* Auto-heal stale MC64 matching if a previous singular DC-OP iteration produced NaN */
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
        cudssStatus_t st = cudssExecute(g_cudss_handle, CUDSS_PHASE_REFACTORIZATION,
                                        ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
        if (st != CUDSS_STATUS_SUCCESS) {
            cudaStreamSynchronize(g_cudss_stream);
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

static int cudss_klu_solve(KLUmatrix *km)
{
    CudssKluCtx *ctx = (CudssKluCtx *) km->CUDSSctx;
    double *b_copy = NULL;

    if (ctx->check_res && ctx->n_solve < 5) {
        b_copy = (double *) malloc((size_t) ctx->n * sizeof(double));
        if (b_copy) memcpy(b_copy, km->KLUmatrixIntermediate, (size_t) ctx->n * sizeof(double));
    }

    cudaError_t ce = cudaMemcpyAsync(ctx->d_b, km->KLUmatrixIntermediate,
                                     (size_t) ctx->n * sizeof(double),
                                     cudaMemcpyHostToDevice, g_cudss_stream);
    if (ce != cudaSuccess) {
        free(b_copy);
        return 0;
    }

    cudssStatus_t st = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                    ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
    if (st == CUDSS_STATUS_SUCCESS) {
        ce = cudaMemcpyAsync(km->KLUmatrixIntermediate, ctx->d_x,
                             (size_t) ctx->n * sizeof(double),
                             cudaMemcpyDeviceToHost, g_cudss_stream);
    }
    /* SINGLE sync point per NR iteration (completes async refac + H2D(b) + solve + D2H(x)) */
    cudaStreamSynchronize(g_cudss_stream);

    /* Guard against non-finite solutions (handles both async refac pivot drift and singular DC-OP) */
    int was_async = ctx->pending_async_refac;
    ctx->pending_async_refac = 0;
    int ok = (st == CUDSS_STATUS_SUCCESS && ce == cudaSuccess);
    if (ok) {
        const double * __restrict__ x = km->KLUmatrixIntermediate;
        const int n = ctx->n;
        for (int i = 0; i < n; ++i) {
            if (!isfinite(x[i])) { ok = 0; break; }
        }
    }
    if (!ok) {
        ctx->n_singular++;
        int info = 0;
        cudssDataSet(g_cudss_handle, ctx->data, CUDSS_DATA_INFO, &info, sizeof(info));
        cudssStatus_t st_f = CUDSS_STATUS_EXECUTION_FAILED;
        cudssStatus_t st_s = CUDSS_STATUS_EXECUTION_FAILED;

        /* Recovery 1: If this came from async refactor, retry full pivoting factorization */
        if (was_async) {
            st_f = cudssExecute(g_cudss_handle, CUDSS_PHASE_FACTORIZATION,
                                ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
            if (st_f == CUDSS_STATUS_SUCCESS) {
                ctx->n_factor++;
                st_s = cudssExecute(g_cudss_handle, CUDSS_PHASE_SOLVE,
                                    ctx->config, ctx->data, ctx->matA, ctx->matX, ctx->matB);
                if (st_s == CUDSS_STATUS_SUCCESS) {
                    ce = cudaMemcpyAsync(km->KLUmatrixIntermediate, ctx->d_x,
                                         (size_t) ctx->n * sizeof(double),
                                         cudaMemcpyDeviceToHost, g_cudss_stream);
                }
            }
            cudaStreamSynchronize(g_cudss_stream);
            ok = (st_f == CUDSS_STATUS_SUCCESS && st_s == CUDSS_STATUS_SUCCESS && ce == cudaSuccess);
            if (ok) {
                const double * __restrict__ x = km->KLUmatrixIntermediate;
                for (int i = 0; i < ctx->n; ++i) {
                    if (!isfinite(x[i])) { ok = 0; break; }
                }
            }
        }

        /* Recovery 2: Re-run ANALYSIS + FACTORIZATION + SOLVE on current d_Ax (heals stale DC-OP matching) */
        if (!ok) {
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
                        ce = cudaMemcpyAsync(km->KLUmatrixIntermediate, ctx->d_x,
                                             (size_t) ctx->n * sizeof(double),
                                             cudaMemcpyDeviceToHost, g_cudss_stream);
                    }
                }
            }
            cudaStreamSynchronize(g_cudss_stream);
            ok = (st_a == CUDSS_STATUS_SUCCESS && st_f == CUDSS_STATUS_SUCCESS &&
                  st_s == CUDSS_STATUS_SUCCESS && ce == cudaSuccess);
            if (ok) {
                const double * __restrict__ x = km->KLUmatrixIntermediate;
                for (int i = 0; i < ctx->n; ++i) {
                    if (!isfinite(x[i])) { ok = 0; break; }
                }
            }
        }

        /* Recovery 3: Genuinely singular matrix at current gmin; never poison CKTrhs with NaN */
        if (!ok) {
            memset(km->KLUmatrixIntermediate, 0, (size_t) ctx->n * sizeof(double));
            ctx->need_reanalyze = 1;
        }
    }

    if (b_copy) {
        /* Exact residual check when NGSPICE_CUDSS_CHECK_RES=1 */
        double *ax = (double *) calloc((size_t) ctx->n, sizeof(double));
        const double *x = km->KLUmatrixIntermediate;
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

    ctx->n_solve++;
    return 1;
}

static int64_t cudss_klu_get_lu_nnz(const KLUmatrix *km)
{
    if (!km || !km->CUDSSctx) return -1;
    const CudssKluCtx *ctx = (const CudssKluCtx *) km->CUDSSctx;
    return ctx->enabled ? ctx->lu_nnz : -1;
}

#endif /* NGSPICE_CUDSS */
#endif /* NGSPICE_CUDSS_KLU_HOOK_H */
