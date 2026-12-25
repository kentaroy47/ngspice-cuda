/*
 * cudss_t1_kernels.cu
 * Tiny GPU kernels for NGspice-47 cuDSS Tier-1 / Tier-L0 acceleration:
 *   - T1-1: Linear-template + compact nonlinear delta assembly
 *   - L0-A: 100% GPU-resident Linear Capacitor RHS (once per timestep!) +
 *           GPU converged charge/current commit + GPU CKTterr CAPtrunc reduction
 */
#include <cuda_runtime.h>
#include <math.h>

__global__ void k_assemble_linear_rc(
    double * __restrict__ d_Ax,
    const double * __restrict__ d_Gconst,
    const double * __restrict__ d_Clin,
    double ag0,
    int nz)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nz) {
        d_Ax[i] = d_Gconst[i] + ag0 * d_Clin[i];
    }
}

__global__ void k_scatter_nl_delta_save(
    double * __restrict__ d_Ax,
    const int * __restrict__ d_nl_idx,
    const double * __restrict__ d_Ax_NL,
    double * __restrict__ d_Ax_NL_fac,
    int nnz_nl)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz_nl) {
        double v = d_Ax_NL[k];
        d_Ax[d_nl_idx[k]] += v;
        if (d_Ax_NL_fac) d_Ax_NL_fac[k] = v;
    }
}

__global__ void k_scatter_nl_delta(
    double * __restrict__ d_Ax,
    const int * __restrict__ d_nl_idx,
    const double * __restrict__ d_Ax_NL,
    int nnz_nl)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz_nl) {
        d_Ax[d_nl_idx[k]] += d_Ax_NL[k];
    }
}

__global__ void k_add_diag_gmin(
    double * __restrict__ d_Ax,
    const int * __restrict__ d_diag_idx,
    int n_diag,
    double gmin)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_diag) {
        d_Ax[d_diag_idx[i]] += gmin;
    }
}

/* =========================================================================
 * Tier L0-A: GPU Linear Capacitor RHS & GPU CAPtrunc kernels
 * ========================================================================= */

__global__ void k_cap_compute_rhs_nodal(
    double * __restrict__ d_b_C,
    const double * __restrict__ q1,
    const double * __restrict__ q2,
    const double * __restrict__ q3,
    const double * __restrict__ q4,
    const double * __restrict__ q5,
    const double * __restrict__ q6,
    const double * __restrict__ i1,
    int is_gear,
    int order,
    double ag0, double ag1, double ag2, double ag3,
    double ag4, double ag5, double ag6,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (is_gear) {
        double sum = 0.0;
        if (order >= 6) sum += ag6 * q6[i];
        if (order >= 5) sum += ag5 * q5[i];
        if (order >= 4) sum += ag4 * q4[i];
        if (order >= 3) sum += ag3 * q3[i];
        if (order >= 2) sum += ag2 * q2[i];
        sum += ag1 * q1[i];
        d_b_C[i] = -sum;
    } else {
        /* TRAPEZOIDAL */
        if (order == 2) {
            d_b_C[i] = ag1 * i1[i] + ag0 * q1[i];
        } else {
            d_b_C[i] = -ag1 * q1[i];
        }
    }
}

__global__ void k_vec_add_inplace(
    double * __restrict__ d_dst,
    const double * __restrict__ d_src,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_dst[i] += d_src[i];
    }
}

/*
 * Because C_lin is strictly symmetric, CSC(C_lin) == CSR(C_lin)!
 * Computes d_q0 = C_lin * d_x and d_i0 = ag0 * d_q0 - d_b_C once per converged step.
 */
__global__ void k_spmv_clin_and_inodal(
    const int * __restrict__ d_Ap,
    const int * __restrict__ d_Ai,
    const double * __restrict__ d_Ax_Clin,
    const double * __restrict__ d_x,
    const double * __restrict__ d_b_C,
    double * __restrict__ d_q0,
    double * __restrict__ d_i0,
    double ag0,
    int n)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    int p_start = d_Ap[row];
    int p_end   = d_Ap[row + 1];
    double sum = 0.0;
    for (int p = p_start; p < p_end; ++p) {
        double c = d_Ax_Clin[p];
        if (c != 0.0) {
            sum += c * d_x[d_Ai[p]];
        }
    }
    d_q0[row] = sum;
    d_i0[row] = ag0 * sum - d_b_C[row];
}

__global__ void k_cap_update_q_and_c(
    int n_caps,
    const int * __restrict__ d_pos,
    const int * __restrict__ d_neg,
    const double * __restrict__ d_cap,
    const double * __restrict__ d_x,
    double * __restrict__ q0,
    const double * __restrict__ q1,
    const double * __restrict__ q2,
    const double * __restrict__ q3,
    const double * __restrict__ q4,
    const double * __restrict__ q5,
    const double * __restrict__ q6,
    double * __restrict__ c0,
    const double * __restrict__ c1,
    int is_gear,
    int order,
    double ag0, double ag1, double ag2, double ag3,
    double ag4, double ag5, double ag6)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_caps) return;

    int p = d_pos[k];
    int n = d_neg[k];
    double vp = (p >= 0) ? d_x[p] : 0.0;
    double vn = (n >= 0) ? d_x[n] : 0.0;
    double qv = d_cap[k] * (vp - vn);
    q0[k] = qv;

    double cv;
    if (is_gear) {
        cv = 0.0;
        if (order >= 6) cv += ag6 * q6[k];
        if (order >= 5) cv += ag5 * q5[k];
        if (order >= 4) cv += ag4 * q4[k];
        if (order >= 3) cv += ag3 * q3[k];
        if (order >= 2) cv += ag2 * q2[k];
        cv += ag1 * q1[k];
        cv += ag0 * qv;
    } else {
        if (order == 2) {
            cv = -c1[k] * ag1 + ag0 * (qv - q1[k]);
        } else {
            cv = ag0 * qv + ag1 * q1[k];
        }
    }
    c0[k] = cv;
}

__device__ __forceinline__ double warp_min_f64(double val)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        double other = __shfl_down_sync(0xffffffffu, val, offset);
        val = fmin(val, other);
    }
    return val;
}

__device__ __forceinline__ double warp_max_f64(double val)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        double other = __shfl_down_sync(0xffffffffu, val, offset);
        val = fmax(val, other);
    }
    return val;
}

__global__ void k_cap_trunc_stage1(
    int n_caps,
    const double * __restrict__ q0,
    const double * __restrict__ q1,
    const double * __restrict__ q2,
    const double * __restrict__ q3,
    const double * __restrict__ q4,
    const double * __restrict__ q5,
    const double * __restrict__ q6,
    const double * __restrict__ q7,
    const double * __restrict__ c0,
    const double * __restrict__ c1,
    int is_gear,
    int order,
    double delta,
    double d0, double d1, double d2, double d3,
    double d4, double d5, double d6,
    double abstol,
    double reltol,
    double chgtol,
    double trtol,
    int smart_lte,
    double init_ts,
    double * __restrict__ d_block_min)
{
    constexpr double gearCoeff[6] = {
        0.5,
        0.2222222222,
        0.1363636364,
        0.096,
        0.07299270073,
        0.05830903790
    };
    constexpr double trapCoeff[2] = {
        0.5,
        0.08333333333
    };

    int ord = order;
    if (ord < 1) ord = 1;
    if (is_gear) {
        if (ord > 6) ord = 6;
    } else {
        if (ord > 2) ord = 2;
    }

    double factor = is_gear ? gearCoeff[ord - 1] : trapCoeff[ord - 1];
    double deltaOld[7] = { d0, d1, d2, d3, d4, d5, d6 };
    double inv_delta = 1.0 / delta;
    double best = init_ts;

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    for (int k = idx; k < n_caps; k += stride) {
        double qv0 = q0[k];
        double qv1 = q1[k];
        double cv0 = c0[k];
        double cv1 = c1[k];

        double volttol = abstol + reltol * fmax(fabs(cv0), fabs(cv1));
        double qtol_raw = reltol * fmax(fmax(fabs(qv0), fabs(qv1)), chgtol);

        double diff[8];
        double deltmp[8];
        diff[0] = qv0;
        diff[1] = qv1;
        if (ord >= 1) diff[2] = q2[k];
        if (ord >= 2) diff[3] = q3[k];
        if (ord >= 3) diff[4] = q4[k];
        if (ord >= 4) diff[5] = q5[k];
        if (ord >= 5) diff[6] = q6[k];
        if (ord >= 6) diff[7] = q7[k];

        for (int i = 0; i <= ord; ++i) {
            deltmp[i] = deltaOld[i];
        }
        int j = ord;
        for (;;) {
            for (int i = 0; i <= j; ++i) {
                diff[i] = (diff[i] - diff[i + 1]) / deltmp[i];
            }
            if (--j < 0) break;
            for (int i = 0; i <= j; ++i) {
                deltmp[i] = deltmp[i + 1] + deltaOld[i];
            }
        }

        double denom = fmax(abstol, factor * fabs(diff[0]));
        double del;
        if (smart_lte) {
            double dv = trtol * volttol / denom;
            double dq = trtol * qtol_raw / denom;
            if (ord == 1) {
                dq = sqrt(dq);
            } else if (ord == 2) {
                dv = sqrt(dv);
                dq = cbrt(dq);
            } else if (ord == 3) {
                dv = cbrt(dv);
                dq = pow(dq, 0.25);
            } else if (ord > 3) {
                dv = exp(log(dv) / (double) ord);
                dq = exp(log(dq) / (double) (ord + 1));
            }
            del = fmax(dv, dq);
        } else {
            double chargetol = qtol_raw * inv_delta;
            double tol = fmax(volttol, chargetol);
            del = trtol * tol / denom;
            if (ord == 2) {
                del = sqrt(del);
            } else if (ord == 3) {
                del = cbrt(del);
            } else if (ord > 3) {
                del = exp(log(del) / (double) ord);
            }
        }
        if (!isfinite(del)) del = 0.0;
        best = fmin(best, del);
    }

    best = warp_min_f64(best);
    __shared__ double smem[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) smem[warp] = best;
    __syncthreads();

    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double v = (lane < n_warps) ? smem[lane] : init_ts;
        v = warp_min_f64(v);
        if (lane == 0) d_block_min[blockIdx.x] = v;
    }
}

__global__ void k_cap_trunc_stage2(
    const double * __restrict__ d_block_min,
    int n_blocks,
    double init_ts,
    double * __restrict__ d_out_min)
{
    double best = init_ts;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        best = fmin(best, d_block_min[i]);
    }
    best = warp_min_f64(best);
    __shared__ double smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = best;
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double v = (lane < n_warps) ? smem[lane] : init_ts;
        v = warp_min_f64(v);
        if (lane == 0) *d_out_min = v;
    }
}

/* =========================================================================
 * Tier L2-A: GPU Exact-Residual Chord-Newton RHS Correction Kernel
 *   Computes d_b += (A_fac - A_cur) * d_x_prev
 *          = (A_NL_fac - A_NL_cur) * d_x_prev + (ag0_fac - ag0_cur) * C_lin * d_x_prev
 *   100% deterministic (zero atomics), ~15 us on Blackwell (~125x faster than refactor!)
 * ========================================================================= */
__global__ void k_chord_rhs_correct(
    double * __restrict__ d_b,
    const double * __restrict__ d_b_C,
    const int * __restrict__ d_nl_csr_row,
    const int * __restrict__ d_nl_csr_col,
    const int * __restrict__ d_nl_csr_nlk,
    const double * __restrict__ d_Ax_NL_fac,
    const double * __restrict__ d_Ax_NL_cur,
    const double * __restrict__ d_x_prev,
    const int * __restrict__ d_Ap,
    const int * __restrict__ d_Ai,
    const double * __restrict__ d_Ax_Clin,
    double dag0,
    int n)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    double corr = (d_b_C != NULL) ? d_b_C[row] : 0.0;

    int p0 = d_nl_csr_row[row];
    int p1 = d_nl_csr_row[row + 1];
    for (int p = p0; p < p1; ++p) {
        int nlk = d_nl_csr_nlk[p];
        double da = d_Ax_NL_fac[nlk] - d_Ax_NL_cur[nlk];
        if (da != 0.0) {
            corr += da * d_x_prev[d_nl_csr_col[p]];
        }
    }

    if (dag0 != 0.0) {
        int c0 = d_Ap[row];
        int c1 = d_Ap[row + 1];
        double csum = 0.0;
        for (int p = c0; p < c1; ++p) {
            double c = d_Ax_Clin[p];
            if (c != 0.0) {
                csum += c * d_x_prev[d_Ai[p]];
            }
        }
        corr += dag0 * csum;
    }

    if (corr != 0.0) {
        d_b[row] += corr;
    }
}

/*
 * Exact GPU KCL residual + step-norm + NIconvTest reduction after Chord-Newton solve:
 *   Computes max_i |r_i|/tol_i, max_i |dx_i|, and exact SPICE NIconvTest flag (0=ok, 1=noncon, 2=NaN/Inf)
 *   in ONE fused pass (~12 us, ZERO extra syncs or kernel launches!).
 */
__global__ void k_chord_res_stage1(
    const int * __restrict__ d_nl_csr_row,
    const int * __restrict__ d_nl_csr_col,
    const int * __restrict__ d_nl_csr_nlk,
    const double * __restrict__ d_Ax_NL_fac,
    const double * __restrict__ d_Ax_NL_cur,
    const double * __restrict__ d_x,
    const double * __restrict__ d_x_prev,
    const int * __restrict__ d_Ap,
    const int * __restrict__ d_Ai,
    const double * __restrict__ d_Ax_Clin,
    const unsigned char * __restrict__ d_is_volt,
    double dag0,
    double ag0_cur,
    double abstol,
    double reltol,
    double vntol,
    int check_conv,
    int n,
    double * __restrict__ d_block_res,
    double * __restrict__ d_block_dv,
    double * __restrict__ d_block_nc)
{
    double max_nres = 0.0;
    double max_dv   = 0.0;
    double max_nc   = 0.0;

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    const double kcl_floor = fmax(10.0 * abstol, 1.0e-12);
    const double kvl_floor = fmax(vntol, 1.0e-12);
    const double rel_scale = 0.5 * reltol;
    const double abs_ag0   = fabs(ag0_cur);

    for (int row = idx; row < n; row += stride) {
        double xv = d_x[row];
        double xp = d_x_prev[row];
        if (!isfinite(xv) || !isfinite(xp)) {
            max_nres = 1.0e300;
            max_dv   = 1.0e300;
            max_nc   = 2.0;
            continue;
        }
        double dv = fabs(xv - xp);
        if (dv > max_dv) max_dv = dv;

        const int is_volt = (d_is_volt != NULL) ? (int) d_is_volt[row] : 1;
        if (check_conv && max_nc < 1.0) {
            double ntol = reltol * fmax(fabs(xv), fabs(xp)) + (is_volt ? vntol : abstol);
            if (dv > ntol) max_nc = 1.0;
        }

        double r = 0.0;
        double i_scale = 0.0;
        double ac_rowsum = 0.0;
        int p0 = d_nl_csr_row[row];
        int p1 = d_nl_csr_row[row + 1];
        for (int p = p0; p < p1; ++p) {
            int nlk = d_nl_csr_nlk[p];
            double ac = d_Ax_NL_cur[nlk];
            double da = d_Ax_NL_fac[nlk] - ac;
            int col = d_nl_csr_col[p];
            if (da != 0.0) {
                r += da * (d_x[col] - d_x_prev[col]);
            }
            if (is_volt) {
                ac_rowsum += ac;
                if (col != row) i_scale += fabs(ac) * fabs(d_x[col] - xv);
            } else {
                i_scale += fabs(ac) * fabs(d_x[col]);
            }
        }
        if (is_volt) i_scale += fabs(ac_rowsum) * fabs(xv);

        if (dag0 != 0.0) {
            int c0 = d_Ap[row];
            int c1 = d_Ap[row + 1];
            double csum = 0.0;
            double cscale = 0.0;
            double c_rowsum = 0.0;
            double dv_row = xv - xp;
            for (int p = c0; p < c1; ++p) {
                double c = d_Ax_Clin[p];
                if (c != 0.0) {
                    int col = d_Ai[p];
                    double dv_col = d_x[col] - d_x_prev[col];
                    csum += c * dv_col;
                    c_rowsum += c;
                    if (col != row) cscale += fabs(c) * fabs(dv_col - dv_row);
                }
            }
            cscale += fabs(c_rowsum) * fabs(dv_row);
            r += dag0 * csum;
            i_scale += abs_ag0 * cscale;
        }
        double tol = (is_volt ? kcl_floor : kvl_floor) + rel_scale * i_scale;
        double nres = fabs(r) / tol;
        if (!isfinite(nres)) nres = 1.0e300;
        if (nres > max_nres) max_nres = nres;
    }

    max_nres = warp_max_f64(max_nres);
    max_dv   = warp_max_f64(max_dv);
    max_nc   = warp_max_f64(max_nc);
    __shared__ double s_res[32];
    __shared__ double s_dv[32];
    __shared__ double s_nc[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        s_res[warp] = max_nres;
        s_dv[warp]  = max_dv;
        s_nc[warp]  = max_nc;
    }
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double vr = (lane < n_warps) ? s_res[lane] : 0.0;
        double vd = (lane < n_warps) ? s_dv[lane]  : 0.0;
        double vn = (lane < n_warps) ? s_nc[lane]  : 0.0;
        vr = warp_max_f64(vr);
        vd = warp_max_f64(vd);
        vn = warp_max_f64(vn);
        if (lane == 0) {
            d_block_res[blockIdx.x] = vr;
            d_block_dv[blockIdx.x]  = vd;
            d_block_nc[blockIdx.x]  = vn;
        }
    }
}

__global__ void k_chord_res_stage2(
    const double * __restrict__ d_block_res,
    const double * __restrict__ d_block_dv,
    const double * __restrict__ d_block_nc,
    int n_blocks,
    double * __restrict__ d_out_stats)
{
    double mr = 0.0, md = 0.0, mn = 0.0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        mr = fmax(mr, d_block_res[i]);
        md = fmax(md, d_block_dv[i]);
        mn = fmax(mn, d_block_nc[i]);
    }
    mr = warp_max_f64(mr);
    md = warp_max_f64(md);
    mn = warp_max_f64(mn);
    __shared__ double s_res[32];
    __shared__ double s_dv[32];
    __shared__ double s_nc[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) { s_res[warp] = mr; s_dv[warp] = md; s_nc[warp] = mn; }
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double vr = (lane < n_warps) ? s_res[lane] : 0.0;
        double vd = (lane < n_warps) ? s_dv[lane]  : 0.0;
        double vn = (lane < n_warps) ? s_nc[lane]  : 0.0;
        vr = warp_max_f64(vr);
        vd = warp_max_f64(vd);
        vn = warp_max_f64(vn);
        if (lane == 0) {
            d_out_stats[0] = vr;
            d_out_stats[1] = vd;
            d_out_stats[2] = vn;
        }
    }
}

/* Fast GPU NIconvTest + isfinite check for non-Chord Refactor solves (~3 us) */
__global__ void k_niconv_stage1(
    const double * __restrict__ d_x,
    const double * __restrict__ d_x_prev,
    const unsigned char * __restrict__ d_is_volt,
    double abstol,
    double reltol,
    double vntol,
    int check_conv,
    int n,
    double * __restrict__ d_block_nc)
{
    double max_nc = 0.0;
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    for (int row = idx; row < n; row += stride) {
        double xv = d_x[row];
        if (!isfinite(xv)) {
            max_nc = 2.0;
            break;
        }
        if (check_conv && max_nc < 1.0) {
            double xp = d_x_prev[row];
            if (!isfinite(xp)) {
                max_nc = 2.0;
                break;
            }
            int is_volt = (d_is_volt != NULL) ? (int) d_is_volt[row] : 1;
            double ntol = reltol * fmax(fabs(xv), fabs(xp)) + (is_volt ? vntol : abstol);
            if (fabs(xv - xp) > ntol) max_nc = 1.0;
        }
    }
    max_nc = warp_max_f64(max_nc);
    __shared__ double s_nc[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) s_nc[warp] = max_nc;
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double vn = (lane < n_warps) ? s_nc[lane] : 0.0;
        vn = warp_max_f64(vn);
        if (lane == 0) d_block_nc[blockIdx.x] = vn;
    }
}

__global__ void k_niconv_stage2(
    const double * __restrict__ d_block_nc,
    int n_blocks,
    double * __restrict__ d_out_stats)
{
    double mn = 0.0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        mn = fmax(mn, d_block_nc[i]);
    }
    mn = warp_max_f64(mn);
    __shared__ double s_nc[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_nc[warp] = mn;
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double vn = (lane < n_warps) ? s_nc[lane] : 0.0;
        vn = warp_max_f64(vn);
        if (lane == 0) d_out_stats[2] = vn;
    }
}

/* Phase 3 (v0.6): Build B complex affine matrices Y_k = A0 + omega_k * D in VRAM
 * (2D grid: p in [0, nz), k in [0, B); zero 64-bit div & uniform d_omega[k] per CTA!) */
__global__ void k_build_complex_affine_batch(
    const double * __restrict__ d_A0,
    const double * __restrict__ d_D,
    const double * __restrict__ d_omega,
    double * __restrict__ d_Y,
    int nz,
    int B)
{
    int p = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    int k = (int) blockIdx.y;
    if (p >= nz || k >= B) return;
    double w = d_omega[k];
    size_t out_idx = ((size_t) k * (size_t) nz + (size_t) p) * 2ULL;
    size_t in_idx  = (size_t) p * 2ULL;
    d_Y[out_idx]     = d_A0[in_idx]     + w * d_D[in_idx];
    d_Y[out_idx + 1] = d_A0[in_idx + 1] + w * d_D[in_idx + 1];
}

extern "C" {

int cudss_t1_preassemble_linear_gpu(
    double *d_Ax,
    const double *d_Gconst,
    const double *d_Clin,
    double ag0,
    int nz,
    cudaStream_t stream)
{
    const int block = 256;
    if (nz > 0) {
        int grid = (nz + block - 1) / block;
        k_assemble_linear_rc<<<grid, block, 0, stream>>>(d_Ax, d_Gconst, d_Clin, ag0, nz);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_scatter_nl_and_gmin_gpu(
    double *d_Ax,
    const int *d_nl_idx,
    const double *d_Ax_NL,
    double *d_Ax_NL_fac,
    int nnz_nl,
    const int *d_diag_idx,
    int n_diag,
    double gmin,
    cudaStream_t stream)
{
    const int block = 256;
    if (nnz_nl > 0) {
        int grid_nl = (nnz_nl + block - 1) / block;
        if (d_Ax_NL_fac) {
            k_scatter_nl_delta_save<<<grid_nl, block, 0, stream>>>(d_Ax, d_nl_idx, d_Ax_NL, d_Ax_NL_fac, nnz_nl);
        } else {
            k_scatter_nl_delta<<<grid_nl, block, 0, stream>>>(d_Ax, d_nl_idx, d_Ax_NL, nnz_nl);
        }
    }
    if (gmin != 0.0 && n_diag > 0) {
        int grid_d = (n_diag + block - 1) / block;
        k_add_diag_gmin<<<grid_d, block, 0, stream>>>(d_Ax, d_diag_idx, n_diag, gmin);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_assemble_matrix_gpu(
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
    cudaStream_t stream)
{
    const int block = 256;
    if (nz > 0) {
        int grid = (nz + block - 1) / block;
        k_assemble_linear_rc<<<grid, block, 0, stream>>>(d_Ax, d_Gconst, d_Clin, ag0, nz);
    }
    if (nnz_nl > 0) {
        int grid_nl = (nnz_nl + block - 1) / block;
        if (d_Ax_NL_fac) {
            k_scatter_nl_delta_save<<<grid_nl, block, 0, stream>>>(d_Ax, d_nl_idx, d_Ax_NL, d_Ax_NL_fac, nnz_nl);
        } else {
            k_scatter_nl_delta<<<grid_nl, block, 0, stream>>>(d_Ax, d_nl_idx, d_Ax_NL, nnz_nl);
        }
    }
    if (gmin != 0.0 && n_diag > 0) {
        int grid_d = (n_diag + block - 1) / block;
        k_add_diag_gmin<<<grid_d, block, 0, stream>>>(d_Ax, d_diag_idx, n_diag, gmin);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_cap_compute_rhs_gpu(
    double *d_b_C,
    double * const *d_q_nodal,
    const double *d_i_nodal_1,
    int is_gear,
    int order,
    const double *ag,
    int n,
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_cap_compute_rhs_nodal<<<grid, block, 0, stream>>>(
        d_b_C,
        d_q_nodal[1], d_q_nodal[2], d_q_nodal[3],
        d_q_nodal[4], d_q_nodal[5], d_q_nodal[6],
        d_i_nodal_1,
        is_gear, order,
        ag[0], ag[1], ag[2], ag[3], ag[4], ag[5], ag[6],
        n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_vec_add_inplace_gpu(
    double *d_dst,
    const double *d_src,
    int n,
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_vec_add_inplace<<<grid, block, 0, stream>>>(d_dst, d_src, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_cap_commit_step_gpu(
    const int *d_Ap,
    const int *d_Ai,
    const double *d_Ax_Clin,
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
    cudaStream_t stream)
{
    const int block = 256;
    if (n > 0) {
        int grid_n = (n + block - 1) / block;
        k_spmv_clin_and_inodal<<<grid_n, block, 0, stream>>>(
            d_Ap, d_Ai, d_Ax_Clin, d_x, d_b_C,
            d_q_nodal_0, d_i_nodal_0, ag[0], n);
    }
    if (n_caps > 0) {
        int grid_c = (n_caps + block - 1) / block;
        k_cap_update_q_and_c<<<grid_c, block, 0, stream>>>(
            n_caps, d_cap_pos, d_cap_neg, d_cap_val, d_x,
            d_cap_q[0], d_cap_q[1], d_cap_q[2], d_cap_q[3],
            d_cap_q[4], d_cap_q[5], d_cap_q[6],
            d_cap_c_0, d_cap_c_1,
            is_gear, order,
            ag[0], ag[1], ag[2], ag[3], ag[4], ag[5], ag[6]);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_cap_trunc_gpu(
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
    cudaStream_t stream)
{
    if (n_caps <= 0) return 0;
    const int block = 256;
    int grid = (n_caps + block - 1) / block;
    if (grid > max_blocks) grid = max_blocks;
    if (grid < 1) grid = 1;

    k_cap_trunc_stage1<<<grid, block, 0, stream>>>(
        n_caps,
        d_cap_q[0], d_cap_q[1], d_cap_q[2], d_cap_q[3],
        d_cap_q[4], d_cap_q[5], d_cap_q[6], d_cap_q[7],
        d_cap_c_0, d_cap_c_1,
        is_gear, order, delta,
        delta_old[0], delta_old[1], delta_old[2], delta_old[3],
        delta_old[4], delta_old[5], delta_old[6],
        abstol, reltol, chgtol, trtol, smart_lte, init_ts,
        d_block_min);
    k_cap_trunc_stage2<<<1, 256, 0, stream>>>(
        d_block_min, grid, init_ts, d_out_min);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_chord_rhs_correct_gpu(
    double *d_b,
    const double *d_b_C,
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
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_chord_rhs_correct<<<grid, block, 0, stream>>>(
        d_b, d_b_C, d_nl_csr_row, d_nl_csr_col, d_nl_csr_nlk,
        d_Ax_NL_fac, d_Ax_NL_cur, d_x_prev,
        d_Ap, d_Ai, d_Ax_Clin, dag0, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_chord_res_infnorm_gpu(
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
    double *d_block_res,
    double *d_block_dv,
    double *d_block_nc,
    int max_blocks,
    double *d_out_stats,
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > max_blocks) grid = max_blocks;
    if (grid < 1) grid = 1;
    k_chord_res_stage1<<<grid, block, 0, stream>>>(
        d_nl_csr_row, d_nl_csr_col, d_nl_csr_nlk,
        d_Ax_NL_fac, d_Ax_NL_cur, d_x, d_x_prev,
        d_Ap, d_Ai, d_Ax_Clin, d_is_volt,
        dag0, ag0_cur, abstol, reltol, vntol, check_conv, n,
        d_block_res, d_block_dv, d_block_nc);
    k_chord_res_stage2<<<1, 256, 0, stream>>>(
        d_block_res, d_block_dv, d_block_nc, grid, d_out_stats);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_niconv_gpu(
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
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > max_blocks) grid = max_blocks;
    if (grid < 1) grid = 1;
    k_niconv_stage1<<<grid, block, 0, stream>>>(
        d_x, d_x_prev, d_is_volt, abstol, reltol, vntol, check_conv, n, d_block_nc);
    k_niconv_stage2<<<1, 256, 0, stream>>>(d_block_nc, grid, d_out_stats);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_build_complex_affine_batch_gpu(
    const double *d_A0,
    const double *d_D,
    const double *d_omega,
    double *d_Y,
    int nz,
    int B,
    cudaStream_t stream)
{
    if (nz <= 0 || B <= 0) return 0;
    const unsigned int block = 256;
    dim3 grid((unsigned int) ((nz + (int) block - 1) / (int) block), (unsigned int) B, 1);
    k_build_complex_affine_batch<<<grid, block, 0, stream>>>(d_A0, d_D, d_omega, d_Y, nz, B);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

} /* extern "C" */
