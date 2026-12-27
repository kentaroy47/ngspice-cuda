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
    const unsigned char * __restrict__ d_is_volt,
    const double * __restrict__ d_x,
    const double * __restrict__ d_b_C,
    double * __restrict__ d_q0,
    double * __restrict__ d_i0,
    double ag0,
    int n)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    /* d_Ax_Clin holds +C on SP_VOLTAGE rows and -L/-M on SP_CURRENT branch rows;
     * GPU L0-A nodal cap history only owns SP_VOLTAGE rows (IND/MUT RHS is separate). */
    if (d_is_volt && !d_is_volt[row]) {
        d_q0[row] = 0.0;
        d_i0[row] = 0.0;
        return;
    }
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
 * Tier L2-A/K: GPU Exact-Residual Chord-Newton & Matrix-Free GMRES Kernels
 *   Out-of-place: d_b_out = d_b + (A_fac - A_cur) * d_x_prev (keeps d_b intact
 *   for zero-cost in-place GPU Refactor+Solve fallback on GMRES stall!).
 *   100% deterministic (zero atomics), ~10 us on Ada/Blackwell.
 * ========================================================================= */
__global__ void k_chord_rhs_correct_oob(
    double * __restrict__ d_b_out,
    const double * __restrict__ d_b_in,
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
    double val = d_b_in[row];

    int p0 = d_nl_csr_row[row];
    int p1 = d_nl_csr_row[row + 1];
    for (int p = p0; p < p1; ++p) {
        int nlk = d_nl_csr_nlk[p];
        double da = d_Ax_NL_fac[nlk] - d_Ax_NL_cur[nlk];
        if (da != 0.0) {
            val += da * d_x_prev[d_nl_csr_col[p]];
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
        val += dag0 * csum;
    }

    d_b_out[row] = val;
}

__device__ __forceinline__ double warp_sum_f64(double val)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

/*
 * Exact GPU KCL residual + step-norm + NIconvTest + optional GMRES v0/tol/beta2
 * in ONE fused pass (~12 us, ZERO extra kernel launches on m=0 fast path!).
 * Note: r = (A_fac - A_cur)*(x - x_prev) = b_tot - A_cur * x (exact positive residual!).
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
    const double * __restrict__ d_p_dx,
    const short * __restrict__ d_w_row_slot,
    const double * __restrict__ d_w_val,
    double bad_thresh,
    int * __restrict__ d_res_bad_rows,
    int * __restrict__ d_res_bad_cnt,
    int max_bad_rows,
    double * __restrict__ d_v0,
    double * __restrict__ d_tol,
    double * __restrict__ d_block_res,
    double * __restrict__ d_block_dv,
    double * __restrict__ d_block_nc,
    double * __restrict__ d_block_b2)
{
    double max_nres = 0.0;
    double max_dv   = 0.0;
    double max_nc   = 0.0;
    double sum_b2   = 0.0;

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    const double kcl_floor = fmax(10.0 * abstol, 1.0e-12);
    const double kvl_floor = fmax(vntol, 1.0e-12);
    const double rel_scale = 0.5 * reltol;
    const double abs_ag0   = fabs(ag0_cur);
    const int write_v0     = (d_v0 != NULL && d_tol != NULL);
    const int track_bad    = (d_res_bad_rows != NULL && d_res_bad_cnt != NULL && max_bad_rows > 0 && bad_thresh > 0.0);

    for (int row = idx; row < n; row += stride) {
        double xv = d_x[row];
        double xp = d_x_prev[row];
        if (!isfinite(xv) || !isfinite(xp)) {
            max_nres = 1.0e300;
            max_dv   = 1.0e300;
            max_nc   = 2.0;
            if (write_v0) {
                d_tol[row] = kcl_floor;
                d_v0[row]  = 0.0;
            }
            continue;
        }
        double dv = fabs(xv - xp);
        if (dv > max_dv) max_dv = dv;

        const int is_volt = (d_is_volt != NULL) ? (int) d_is_volt[row] : 1;
        if (check_conv && max_nc < 1.0) {
            double ntol = reltol * fmax(fabs(xv), fabs(xp)) + (is_volt ? vntol : abstol);
            if (dv > ntol) max_nc = 1.0;
        }

        /* Cap voltage excursion in i_scale so a blown Chord spike cannot inflate tol */
        double xv_cap = fmin(fabs(xv), fmax(2.0 * fabs(xp), 5.0));

        /* Exact residual: b_tot - A_cur*x = -P*(x - x_1) + E_R*w + (A_fac - A_cur)*(x - x_prev) */
        double r = (d_p_dx != NULL) ? -d_p_dx[row] : 0.0;
        int w_slot = (d_w_row_slot != NULL) ? (int) d_w_row_slot[row] : -1;
        if (w_slot >= 0 && d_w_val != NULL) {
            r += d_w_val[w_slot];
        }
        double i_scale = 0.0;
        double ac_rowsum = 0.0;
        int p0 = d_nl_csr_row[row];
        int p1 = d_nl_csr_row[row + 1];
        for (int p = p0; p < p1; ++p) {
            int nlk = d_nl_csr_nlk[p];
            double ac = d_Ax_NL_cur[nlk];
            double da = d_Ax_NL_fac[nlk] - ac;
            int col = d_nl_csr_col[p];
            double xc = d_x[col];
            double xcp = d_x_prev[col];
            if (da != 0.0) {
                r += da * (xc - xcp);
            }
            double xc_cap = fmin(fabs(xc), fmax(2.0 * fabs(xcp), 5.0));
            if (is_volt) {
                ac_rowsum += ac;
                if (col != row) i_scale += fabs(ac) * fmin(fabs(xc - xv), xc_cap + xv_cap);
            } else {
                i_scale += fabs(ac) * xc_cap;
            }
        }
        if (is_volt) i_scale += fabs(ac_rowsum) * xv_cap;

        if (dag0 != 0.0) {
            int c0 = d_Ap[row];
            int c1 = d_Ap[row + 1];
            double csum = 0.0;
            double cscale = 0.0;
            double c_rowsum = 0.0;
            double dv_row = xv - xp;
            double dv_row_cap = fmin(fabs(dv_row), fmax(2.0 * fabs(xp), 5.0));
            for (int p = c0; p < c1; ++p) {
                double c = d_Ax_Clin[p];
                if (c != 0.0) {
                    int col = d_Ai[p];
                    double xcp_c = d_x_prev[col];
                    double dv_col = d_x[col] - xcp_c;
                    double dv_col_cap = fmin(fabs(dv_col), fmax(2.0 * fabs(xcp_c), 5.0));
                    csum += c * dv_col;
                    c_rowsum += c;
                    if (col != row) cscale += fabs(c) * fmin(fabs(dv_col - dv_row), dv_col_cap + dv_row_cap);
                }
            }
            cscale += fabs(c_rowsum) * dv_row_cap;
            r += dag0 * csum;
            i_scale += abs_ag0 * cscale;
        }
        double tol = (is_volt ? kcl_floor : kvl_floor) + rel_scale * i_scale;
        if (!isfinite(tol) || tol <= 0.0) {
            max_nres = 1.0e300;
            max_nc   = 2.0;
            if (write_v0) {
                d_tol[row] = is_volt ? kcl_floor : kvl_floor;
                d_v0[row]  = 0.0;
            }
            continue;
        }
        double sr = r / tol;
        double nres = fabs(sr);
        if (!isfinite(nres)) {
            nres = 1.0e300;
            sr = 0.0;
        }
        if (nres > max_nres) max_nres = nres;
        if (track_bad && nres > bad_thresh && w_slot < 0) {
            int pos = atomicAdd(d_res_bad_cnt, 1);
            if (pos < max_bad_rows) {
                d_res_bad_rows[pos] = row;
            }
        }
        if (write_v0) {
            d_tol[row] = tol;
            d_v0[row]  = sr;
            sum_b2    += sr * sr;
        }
    }

    max_nres = warp_max_f64(max_nres);
    max_dv   = warp_max_f64(max_dv);
    max_nc   = warp_max_f64(max_nc);
    if (write_v0) sum_b2 = warp_sum_f64(sum_b2);
    __shared__ double s_res[32];
    __shared__ double s_dv[32];
    __shared__ double s_nc[32];
    __shared__ double s_b2[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        s_res[warp] = max_nres;
        s_dv[warp]  = max_dv;
        s_nc[warp]  = max_nc;
        s_b2[warp]  = sum_b2;
    }
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double vr = (lane < n_warps) ? s_res[lane] : 0.0;
        double vd = (lane < n_warps) ? s_dv[lane]  : 0.0;
        double vn = (lane < n_warps) ? s_nc[lane]  : 0.0;
        double vb = (lane < n_warps) ? s_b2[lane]  : 0.0;
        vr = warp_max_f64(vr);
        vd = warp_max_f64(vd);
        vn = warp_max_f64(vn);
        if (write_v0) vb = warp_sum_f64(vb);
        if (lane == 0) {
            d_block_res[blockIdx.x] = vr;
            d_block_dv[blockIdx.x]  = vd;
            d_block_nc[blockIdx.x]  = vn;
            if (d_block_b2) d_block_b2[blockIdx.x] = vb;
        }
    }
}

__global__ void k_chord_res_stage2(
    const double * __restrict__ d_block_res,
    const double * __restrict__ d_block_dv,
    const double * __restrict__ d_block_nc,
    const double * __restrict__ d_block_b2,
    const int * __restrict__ d_w_singular,
    int * __restrict__ d_res_bad_cnt,
    int n_blocks,
    double * __restrict__ d_out_stats)
{
    double mr = 0.0, md = 0.0, mn = 0.0, sb = 0.0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        mr = fmax(mr, d_block_res[i]);
        md = fmax(md, d_block_dv[i]);
        mn = fmax(mn, d_block_nc[i]);
        if (d_block_b2) sb += d_block_b2[i];
    }
    mr = warp_max_f64(mr);
    md = warp_max_f64(md);
    mn = warp_max_f64(mn);
    if (d_block_b2) sb = warp_sum_f64(sb);
    __shared__ double s_res[32];
    __shared__ double s_dv[32];
    __shared__ double s_nc[32];
    __shared__ double s_b2[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) { s_res[warp] = mr; s_dv[warp] = md; s_nc[warp] = mn; s_b2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        double vr = (lane < n_warps) ? s_res[lane] : 0.0;
        double vd = (lane < n_warps) ? s_dv[lane]  : 0.0;
        double vn = (lane < n_warps) ? s_nc[lane]  : 0.0;
        double vb = (lane < n_warps) ? s_b2[lane]  : 0.0;
        vr = warp_max_f64(vr);
        vd = warp_max_f64(vd);
        vn = warp_max_f64(vn);
        if (d_block_b2) vb = warp_sum_f64(vb);
        if (lane == 0) {
            if (d_w_singular != NULL && *d_w_singular != 0) {
                vr = 1.0e100;
            }
            d_out_stats[0] = vr;
            d_out_stats[1] = vd;
            d_out_stats[2] = vn;
            d_out_stats[3] = vb;
            if (d_res_bad_cnt != NULL) {
                d_out_stats[4] = (double) (*d_res_bad_cnt);
                *d_res_bad_cnt = 0;
            } else {
                d_out_stats[4] = 0.0;
            }
        }
    }
}

/* =========================================================================
 * Tier L2-W: Cached Incremental Partial-Row Sherman-Morrison-Woodbury Kernels
 *   P_tilde = P + E_R C_R, with Y = P^{-1} E_R cached in VRAM across NR iters
 *   & timesteps. Cancellation-free full-shift Chord Woodbury identity:
 *     x_1 = P^{-1} b_chord,  M = I_r + C_R Y,  u = C_R (x_1 - x_prev),
 *     M w = u (1-CTA equilibrated GEPP + 1-step FP64 IR),  x = x_1 - Y w.
 * ========================================================================= */

__global__ void k_woodbury_clear_slots(
    int n,
    int r_old,
    const int * __restrict__ d_bank_rows,
    short * __restrict__ d_row_slot)
{
    int t = threadIdx.x;
    if (t < r_old) {
        int r = d_bank_rows[t];
        if (r >= 0 && r < n) d_row_slot[r] = (short) -1;
    }
}

__global__ void k_woodbury_register_rows(
    int r_old,
    int k_new,
    const int * __restrict__ d_new_rows,
    int * __restrict__ d_bank_rows,
    short * __restrict__ d_row_slot)
{
    int t = threadIdx.x;
    if (t < k_new) {
        int r = d_new_rows[t];
        int slot = r_old + t;
        d_bank_rows[slot] = r;
        d_row_slot[r] = (short) slot;
    }
}

__global__ void k_woodbury_fill_mrhs_B(
    int n,
    int k_new,
    int B,
    const int * __restrict__ d_new_rows,
    const double * __restrict__ d_b_chord,
    double * __restrict__ d_B_mrhs)
{
    __shared__ int s_nr[64];
    if (threadIdx.x < k_new && threadIdx.x < 64) {
        s_nr[threadIdx.x] = d_new_rows[threadIdx.x];
    }
    __syncthreads();

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;

    for (int c = 0; c < k_new; ++c) {
        d_B_mrhs[(size_t) c * (size_t) n + (size_t) row] = (row == s_nr[c]) ? 1.0 : 0.0;
    }
    int c_start = k_new;
    if (d_b_chord != NULL) {
        d_B_mrhs[(size_t) k_new * (size_t) n + (size_t) row] = d_b_chord[row];
        c_start = k_new + 1;
    }
    for (int c = c_start; c < B; ++c) {
        d_B_mrhs[(size_t) c * (size_t) n + (size_t) row] = 0.0;
    }
}

/* 1 block per active row k in [0, r), 128 threads: j < r computes M[k, j], j == r computes u[k] */
__global__ void k_woodbury_build_M_and_u(
    int n,
    int r,
    const int * __restrict__ d_bank_rows,
    const int * __restrict__ d_nl_csr_row,
    const int * __restrict__ d_nl_csr_col,
    const int * __restrict__ d_nl_csr_nlk,
    const double * __restrict__ d_Ax_NL_fac,
    const double * __restrict__ d_Ax_NL_cur,
    const int * __restrict__ d_Ap,
    const int * __restrict__ d_Ai,
    const double * __restrict__ d_Ax_Clin,
    double dag0_cur_minus_fac,
    const double * __restrict__ d_Y,
    const double * __restrict__ d_x1,
    const double * __restrict__ d_x_prev,
    double * __restrict__ d_M,
    double * __restrict__ d_u)
{
    int k = (int) blockIdx.x;
    int j = (int) threadIdx.x;
    if (k >= r || j > r) return;

    int row = d_bank_rows[k];
    double acc = (j == k) ? 1.0 : 0.0;
    const double * __restrict__ ycol = (j < r) ? (d_Y + (size_t) j * (size_t) n) : NULL;

    int p0 = d_nl_csr_row[row];
    int p1 = d_nl_csr_row[row + 1];
    for (int p = p0; p < p1; ++p) {
        int nlk = d_nl_csr_nlk[p];
        double da = d_Ax_NL_cur[nlk] - d_Ax_NL_fac[nlk]; /* POSITIVE +(A_cur - A_fac) */
        if (da != 0.0) {
            int col = d_nl_csr_col[p];
            if (j < r) {
                acc += da * ycol[col];
            } else {
                acc += da * (d_x1[col] - d_x_prev[col]);
            }
        }
    }

    if (dag0_cur_minus_fac != 0.0) {
        int c0 = d_Ap[row];
        int c1 = d_Ap[row + 1];
        double csum = 0.0;
        for (int p = c0; p < c1; ++p) {
            double c = d_Ax_Clin[p];
            if (c != 0.0) {
                int col = d_Ai[p];
                if (j < r) {
                    csum += c * ycol[col];
                } else {
                    csum += c * (d_x1[col] - d_x_prev[col]);
                }
            }
        }
        acc += dag0_cur_minus_fac * csum;
    }

    if (j < r) {
        d_M[k * 64 + j] = acc;
    } else {
        d_u[k] = acc;
    }
}

/* 1-CTA (64 threads) Two-Sided Power-of-2 Equilibrated GEPP + 1-Step FP64 Iterative Refinement */
__global__ void k_woodbury_lu_solve(
    int r,
    const double * __restrict__ d_M,
    const double * __restrict__ d_u,
    double * __restrict__ d_w_val,
    int * __restrict__ d_w_singular)
{
    __shared__ double s_LU[64][65];
    __shared__ double s_sR[64];
    __shared__ double s_sC[64];
    __shared__ double s_u[64];
    __shared__ double s_w[64];
    __shared__ double s_y[64];
    __shared__ int    s_piv[64];
    __shared__ int    s_err;

    int tid = (int) threadIdx.x;
    if (tid == 0) s_err = 0;
    __syncthreads();

    /* Step 1: Row equilibration sR[i] = 2^{-e_i} (zero mantissa rounding!) */
    if (tid < r) {
        double rmax = 0.0;
        for (int j = 0; j < r; ++j) {
            double v = d_M[tid * 64 + j];
            if (!isfinite(v)) { atomicExch(&s_err, 1); v = 0.0; }
            rmax = fmax(rmax, fabs(v));
        }
        double sr = 1.0;
        if (rmax > 1.0e-300 && isfinite(rmax)) {
            int er = 0;
            frexp(rmax, &er);
            int shift = -er;
            if (shift > 1000) shift = 1000;
            if (shift < -1000) shift = -1000;
            sr = ldexp(1.0, shift);
        } else {
            atomicExch(&s_err, 1);
        }
        s_sR[tid] = sr;
        double uv = d_u[tid];
        if (!isfinite(uv)) { atomicExch(&s_err, 1); uv = 0.0; }
        s_u[tid] = uv;
        for (int j = 0; j < r; ++j) {
            s_LU[tid][j] = sr * d_M[tid * 64 + j];
        }
    }
    __syncthreads();

    /* Step 2: Column equilibration sC[j] = 2^{-e_j} */
    if (!s_err && tid < r) {
        double cmax = 0.0;
        for (int i = 0; i < r; ++i) {
            cmax = fmax(cmax, fabs(s_LU[i][tid]));
        }
        double sc = 1.0;
        if (cmax > 1.0e-300 && isfinite(cmax)) {
            int ec = 0;
            frexp(cmax, &ec);
            int shift = -ec;
            if (shift > 1000) shift = 1000;
            if (shift < -1000) shift = -1000;
            sc = ldexp(1.0, shift);
        } else {
            atomicExch(&s_err, 1);
        }
        s_sC[tid] = sc;
        for (int i = 0; i < r; ++i) {
            s_LU[i][tid] *= sc;
        }
    }
    __syncthreads();

    /* Step 3: Gaussian Elimination with Partial Pivoting (GEPP) on equilibrated M_hat */
    for (int k = 0; k < r; ++k) {
        if (s_err) break;
        if (tid == 0) {
            int piv = k;
            double pmax = fabs(s_LU[k][k]);
            for (int i = k + 1; i < r; ++i) {
                double av = fabs(s_LU[i][k]);
                if (av > pmax) { pmax = av; piv = i; }
            }
            if (!isfinite(pmax) || pmax <= 1.0e-13) {
                s_err = 1;
            }
            s_piv[k] = piv;
        }
        __syncthreads();
        if (s_err) break;

        int piv = s_piv[k];
        if (piv != k && tid < r) {
            double tmp = s_LU[k][tid];
            s_LU[k][tid] = s_LU[piv][tid];
            s_LU[piv][tid] = tmp;
        }
        __syncthreads();

        if (tid > k && tid < r) {
            double mult = s_LU[tid][k] / s_LU[k][k];
            s_LU[tid][k] = mult;
            for (int j = k + 1; j < r; ++j) {
                s_LU[tid][j] -= mult * s_LU[k][j];
            }
        }
        __syncthreads();
    }

    /* Step 4: Forward/Back Solve on thread 0 + 1-Step FP64 Iterative Refinement */
    if (!s_err) {
        if (tid == 0) {
            for (int i = 0; i < r; ++i) s_y[i] = s_sR[i] * s_u[i];
            for (int k = 0; k < r; ++k) {
                int piv = s_piv[k];
                if (piv != k) { double tmp = s_y[k]; s_y[k] = s_y[piv]; s_y[piv] = tmp; }
                double yk = s_y[k];
                for (int i = k + 1; i < r; ++i) s_y[i] -= s_LU[i][k] * yk;
            }
            for (int i = r - 1; i >= 0; --i) {
                double sum = s_y[i];
                for (int j = i + 1; j < r; ++j) sum -= s_LU[i][j] * s_y[j];
                s_y[i] = sum / s_LU[i][i];
            }
            for (int j = 0; j < r; ++j) {
                double wv = s_sC[j] * s_y[j];
                if (!isfinite(wv)) s_err = 1;
                s_w[j] = wv;
            }
        }
        __syncthreads();

        /* 1-Step FP64 Iterative Refinement against unscaled d_M & s_u */
        if (!s_err) {
            if (tid < r) {
                double res = s_u[tid];
                for (int j = 0; j < r; ++j) res -= d_M[tid * 64 + j] * s_w[j];
                s_y[tid] = s_sR[tid] * res;
            }
            __syncthreads();
            if (tid == 0) {
                for (int k = 0; k < r; ++k) {
                    int piv = s_piv[k];
                    if (piv != k) { double tmp = s_y[k]; s_y[k] = s_y[piv]; s_y[piv] = tmp; }
                    double yk = s_y[k];
                    for (int i = k + 1; i < r; ++i) s_y[i] -= s_LU[i][k] * yk;
                }
                for (int i = r - 1; i >= 0; --i) {
                    double sum = s_y[i];
                    for (int j = i + 1; j < r; ++j) sum -= s_LU[i][j] * s_y[j];
                    s_y[i] = sum / s_LU[i][i];
                }
                for (int j = 0; j < r; ++j) {
                    double wv = s_w[j] + s_sC[j] * s_y[j];
                    if (!isfinite(wv)) s_err = 1;
                    s_w[j] = wv;
                }
            }
            __syncthreads();
        }
    }

    if (tid < r) {
        d_w_val[tid] = s_err ? 0.0 : s_w[tid];
    }
    if (tid == 0) {
        *d_w_singular = s_err ? 1 : 0;
    }
}

__global__ void k_woodbury_update_x(
    int n,
    int r,
    const double * __restrict__ d_x1,
    const double * __restrict__ d_Y,
    const double * __restrict__ d_w_val,
    const int * __restrict__ d_w_singular,
    double * __restrict__ d_x_out)
{
    __shared__ double s_w[64];
    __shared__ int s_sing;
    if (threadIdx.x == 0) s_sing = (d_w_singular != NULL) ? *d_w_singular : 0;
    if (threadIdx.x < r && threadIdx.x < 64) s_w[threadIdx.x] = d_w_val[threadIdx.x];
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double xv = d_x1[i];
    if (!s_sing) {
        for (int k = 0; k < r; ++k) {
            xv -= s_w[k] * d_Y[(size_t) k * (size_t) n + (size_t) i];
        }
    }
    d_x_out[i] = xv;
}

/* =========================================================================
 * Tier L2-K: Row-Weighted Matrix-Free Right-GMRES(m <= 6) GPU Kernels
 *   Operator: M_W(v) = v + W * (A_cur - A_fac) * P^{-1} (W^{-1} v),
 *   where W = diag(1 / d_tol[i]). CGS2 orthogonalization runs 100% on-device
 *   with ONLY ONE cudaStreamSynchronize per GMRES step (~12 us overhead!).
 * ========================================================================= */

__global__ void k_gmres_scale_and_unscale(
    int n,
    double inv_norm,
    const double *d_src,
    double *d_v_dst,
    const double * __restrict__ d_tol,
    double * __restrict__ d_rhs)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double v = d_src[i] * inv_norm;
    d_v_dst[i] = v;
    d_rhs[i]   = d_tol[i] * v;
}

__global__ void k_gmres_arnoldi_op_and_dots(
    int n,
    int n_vecs,
    const int * __restrict__ d_nl_csr_row,
    const int * __restrict__ d_nl_csr_col,
    const int * __restrict__ d_nl_csr_nlk,
    const double * __restrict__ d_Ax_NL_fac,
    const double * __restrict__ d_Ax_NL_cur,
    const int * __restrict__ d_Ap,
    const int * __restrict__ d_Ai,
    const double * __restrict__ d_Ax_Clin,
    double dag0_cur_minus_fac,
    const double * __restrict__ d_tol,
    const double * __restrict__ d_V,
    const double * __restrict__ d_zj,
    double * __restrict__ d_w,
    double * __restrict__ d_dots_blk)
{
    double acc[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const int j = n_vecs - 1;
    const double * __restrict__ d_vj = d_V + (size_t) j * (size_t) n;
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;

    for (int row = idx; row < n; row += stride) {
        double daz = 0.0;
        int p0 = d_nl_csr_row[row];
        int p1 = d_nl_csr_row[row + 1];
        for (int p = p0; p < p1; ++p) {
            int nlk = d_nl_csr_nlk[p];
            /* POSITIVE sign: +(A_NL_cur - A_NL_fac) */
            double da = d_Ax_NL_cur[nlk] - d_Ax_NL_fac[nlk];
            if (da != 0.0) {
                daz += da * d_zj[d_nl_csr_col[p]];
            }
        }
        if (dag0_cur_minus_fac != 0.0) {
            int c0 = d_Ap[row];
            int c1 = d_Ap[row + 1];
            double csum = 0.0;
            for (int p = c0; p < c1; ++p) {
                double c = d_Ax_Clin[p];
                if (c != 0.0) {
                    csum += c * d_zj[d_Ai[p]];
                }
            }
            daz += dag0_cur_minus_fac * csum;
        }
        double wv = d_vj[row] + daz / d_tol[row];
        d_w[row] = wv;
        for (int k = 0; k < n_vecs; ++k) {
            acc[k] += d_V[(size_t) k * (size_t) n + (size_t) row] * wv;
        }
    }

    __shared__ double sm[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;
    for (int k = 0; k < n_vecs; ++k) {
        double s = warp_sum_f64(acc[k]);
        if (lane == 0) sm[warp] = s;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < n_warps) ? sm[lane] : 0.0;
            v = warp_sum_f64(v);
            if (lane == 0) d_dots_blk[(size_t) k * (size_t) gridDim.x + (size_t) blockIdx.x] = v;
        }
        __syncthreads();
    }
}

__global__ void k_gmres_reduce_multi(
    int n_blocks,
    int n_vecs,
    const double * __restrict__ d_dots_blk,
    double * __restrict__ d_out)
{
    __shared__ double sm[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    for (int k = 0; k < n_vecs; ++k) {
        double s = 0.0;
        const double * __restrict__ row = d_dots_blk + (size_t) k * (size_t) n_blocks;
        for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) s += row[i];
        s = warp_sum_f64(s);
        if (lane == 0) sm[warp] = s;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < n_warps) ? sm[lane] : 0.0;
            v = warp_sum_f64(v);
            if (lane == 0) d_out[k] = v;
        }
        __syncthreads();
    }
}

__global__ void k_gmres_cgs_pass1_and_dots2(
    int n,
    int n_vecs,
    const double * __restrict__ d_V,
    const double * __restrict__ d_h1,
    double * __restrict__ d_w,
    double * __restrict__ d_dots_blk)
{
    double h1[6];
    double acc[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < n_vecs; ++k) h1[k] = d_h1[k];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    for (int row = idx; row < n; row += stride) {
        double wv = d_w[row];
        for (int k = 0; k < n_vecs; ++k) {
            wv -= h1[k] * d_V[(size_t) k * (size_t) n + (size_t) row];
        }
        d_w[row] = wv;
        for (int k = 0; k < n_vecs; ++k) {
            acc[k] += d_V[(size_t) k * (size_t) n + (size_t) row] * wv;
        }
    }

    __shared__ double sm[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;
    for (int k = 0; k < n_vecs; ++k) {
        double s = warp_sum_f64(acc[k]);
        if (lane == 0) sm[warp] = s;
        __syncthreads();
        if (warp == 0) {
            double v = (lane < n_warps) ? sm[lane] : 0.0;
            v = warp_sum_f64(v);
            if (lane == 0) d_dots_blk[(size_t) k * (size_t) gridDim.x + (size_t) blockIdx.x] = v;
        }
        __syncthreads();
    }
}

__global__ void k_gmres_cgs_pass2_and_norm(
    int n,
    int n_vecs,
    const double * __restrict__ d_V,
    const double * __restrict__ d_h2,
    double * __restrict__ d_w,
    double * __restrict__ d_dots_blk)
{
    double h2[6];
    for (int k = 0; k < n_vecs; ++k) h2[k] = d_h2[k];

    double acc_n2 = 0.0;
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = blockDim.x * gridDim.x;
    for (int row = idx; row < n; row += stride) {
        double wv = d_w[row];
        for (int k = 0; k < n_vecs; ++k) {
            wv -= h2[k] * d_V[(size_t) k * (size_t) n + (size_t) row];
        }
        d_w[row] = wv;
        acc_n2 += wv * wv;
    }

    acc_n2 = warp_sum_f64(acc_n2);
    __shared__ double sm[32];
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;
    if (lane == 0) sm[warp] = acc_n2;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < n_warps) ? sm[lane] : 0.0;
        v = warp_sum_f64(v);
        if (lane == 0) d_dots_blk[blockIdx.x] = v;
    }
}

__global__ void k_gmres_reduce_finish(
    int n_blocks,
    int n_vecs,
    const double * __restrict__ d_dots_blk,
    const double * __restrict__ d_h1,
    const double * __restrict__ d_h2,
    double * __restrict__ d_htot)
{
    double s = 0.0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) s += d_dots_blk[i];
    s = warp_sum_f64(s);
    __shared__ double sm[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < n_warps) ? sm[lane] : 0.0;
        v = warp_sum_f64(v);
        if (lane == 0) {
            for (int k = 0; k < n_vecs; ++k) d_htot[k] = d_h1[k] + (d_h2 ? d_h2[k] : 0.0);
            d_htot[n_vecs] = v;
        }
    }
}

__global__ void k_gmres_update_x(
    int n,
    int m,
    double * __restrict__ d_x,
    const double * __restrict__ d_Z,
    const double * __restrict__ d_V,
    const double * __restrict__ d_tol,
    double * __restrict__ d_p_dx,
    double y0, double y1, double y2, double y3, double y4, double y5)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double dx = y0 * d_Z[(size_t) i];
    double vy = y0 * d_V[(size_t) i];
    if (m > 1) { dx += y1 * d_Z[(size_t) n + (size_t) i];        vy += y1 * d_V[(size_t) n + (size_t) i]; }
    if (m > 2) { dx += y2 * d_Z[2ULL * (size_t) n + (size_t) i]; vy += y2 * d_V[2ULL * (size_t) n + (size_t) i]; }
    if (m > 3) { dx += y3 * d_Z[3ULL * (size_t) n + (size_t) i]; vy += y3 * d_V[3ULL * (size_t) n + (size_t) i]; }
    if (m > 4) { dx += y4 * d_Z[4ULL * (size_t) n + (size_t) i]; vy += y4 * d_V[4ULL * (size_t) n + (size_t) i]; }
    if (m > 5) { dx += y5 * d_Z[5ULL * (size_t) n + (size_t) i]; vy += y5 * d_V[5ULL * (size_t) n + (size_t) i]; }
    d_x[i] += dx;
    if (d_p_dx) d_p_dx[i] = d_tol[i] * vy; /* exact P*(x - x_1) = W^{-1} * (V * y) */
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

/* v1.3.0: Broadcast slot 0 ([n x nrhs] complex = stride_dbl doubles) into slots 1..B-1 in VRAM */
__global__ void k_broadcast_complex_batch(
    double * __restrict__ d_buf,
    size_t stride_dbl,
    int B)
{
    size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    int k = (int) blockIdx.y + 1;
    if (idx >= stride_dbl || k >= B) return;
    d_buf[(size_t) k * stride_dbl + idx] = d_buf[idx];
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
    cudaStream_t stream)
{
    const int block = 256;
    if (n > 0) {
        int grid_n = (n + block - 1) / block;
        k_spmv_clin_and_inodal<<<grid_n, block, 0, stream>>>(
            d_Ap, d_Ai, d_Ax_Clin, d_is_volt, d_x, d_b_C,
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

int cudss_t1_chord_rhs_correct_oob_gpu(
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
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_chord_rhs_correct_oob<<<grid, block, 0, stream>>>(
        d_b_out, d_b_in, d_nl_csr_row, d_nl_csr_col, d_nl_csr_nlk,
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
        d_p_dx, d_w_row_slot, d_w_val, bad_thresh, d_res_bad_rows, d_res_bad_cnt, max_bad_rows,
        d_v0, d_tol,
        d_block_res, d_block_dv, d_block_nc, (d_v0 && d_tol) ? d_block_b2 : NULL);
    k_chord_res_stage2<<<1, 256, 0, stream>>>(
        d_block_res, d_block_dv, d_block_nc, (d_v0 && d_tol) ? d_block_b2 : NULL,
        d_w_singular, (d_res_bad_rows && d_res_bad_cnt && max_bad_rows > 0 && bad_thresh > 0.0) ? d_res_bad_cnt : NULL,
        grid, d_out_stats);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_woodbury_clear_slots_gpu(
    int n,
    int r_old,
    const int *d_bank_rows,
    short *d_row_slot,
    cudaStream_t stream)
{
    if (n <= 0 || r_old <= 0) return 0;
    if (r_old > 64) r_old = 64;
    k_woodbury_clear_slots<<<1, 64, 0, stream>>>(n, r_old, d_bank_rows, d_row_slot);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_woodbury_prepare_mrhs_gpu(
    int n,
    int r_old,
    int k_new,
    int B,
    const int *d_new_rows,
    int *d_bank_rows,
    short *d_row_slot,
    const double *d_b_chord,
    double *d_B_mrhs,
    cudaStream_t stream)
{
    if (n <= 0 || r_old < 0 || k_new <= 0 || k_new > 64 || r_old + k_new > 64 || B <= 0 || k_new > B)
        return 1;
    k_woodbury_register_rows<<<1, 64, 0, stream>>>(r_old, k_new, d_new_rows, d_bank_rows, d_row_slot);
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_woodbury_fill_mrhs_B<<<grid, block, 0, stream>>>(n, k_new, B, d_new_rows, d_b_chord, d_B_mrhs);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_woodbury_apply_gpu(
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
    cudaStream_t stream)
{
    if (n <= 0 || r <= 0 || r > 64) return 1;
    k_woodbury_build_M_and_u<<<r, 128, 0, stream>>>(
        n, r, d_bank_rows, d_nl_csr_row, d_nl_csr_col, d_nl_csr_nlk,
        d_Ax_NL_fac, d_Ax_NL_cur, d_Ap, d_Ai, d_Ax_Clin, dag0_cur_minus_fac,
        d_Y, d_x1, d_x_prev, d_M, d_u);
    k_woodbury_lu_solve<<<1, 64, 0, stream>>>(r, d_M, d_u, d_w_val, d_w_singular);
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_woodbury_update_x<<<grid, block, 0, stream>>>(n, r, d_x1, d_Y, d_w_val, d_w_singular, d_x_out);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_gmres_scale_and_unscale_gpu(
    int n,
    double inv_norm,
    const double *d_src,
    double *d_v_dst,
    const double *d_tol,
    double *d_rhs,
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_gmres_scale_and_unscale<<<grid, block, 0, stream>>>(n, inv_norm, d_src, d_v_dst, d_tol, d_rhs);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_gmres_arnoldi_cgs2_gpu(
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
    cudaStream_t stream)
{
    if (n <= 0 || n_vecs <= 0 || n_vecs > 6) return 1;
    const int block = 256;
    int grid = (n + block - 1) / block;
    if (grid > max_blocks) grid = max_blocks;
    if (grid < 1) grid = 1;
    /* Pass 1: w = v_j + W*(A_cur - A_fac)*z_j, compute h1 = V^T * w */
    k_gmres_arnoldi_op_and_dots<<<grid, block, 0, stream>>>(
        n, n_vecs, d_nl_csr_row, d_nl_csr_col, d_nl_csr_nlk,
        d_Ax_NL_fac, d_Ax_NL_cur, d_Ap, d_Ai, d_Ax_Clin,
        dag0_cur_minus_fac, d_tol, d_V, d_zj, d_w, d_dots_blk);
    k_gmres_reduce_multi<<<1, 256, 0, stream>>>(grid, n_vecs, d_dots_blk, d_h1);
    if (n_vecs == 1) {
        /* For j==0 (1 unit vector v_0), single pass orth + norm saves 2 kernel launches & 35% DRAM traffic */
        k_gmres_cgs_pass2_and_norm<<<grid, block, 0, stream>>>(
            n, 1, d_V, d_h1, d_w, d_dots_blk);
        k_gmres_reduce_finish<<<1, 256, 0, stream>>>(grid, 1, d_dots_blk, d_h1, NULL, d_htot);
    } else {
        /* CGS2 Pass 1 subtract + Pass 2 reorthogonalization dots h2 = V^T * w */
        k_gmres_cgs_pass1_and_dots2<<<grid, block, 0, stream>>>(
            n, n_vecs, d_V, d_h1, d_w, d_dots_blk);
        k_gmres_reduce_multi<<<1, 256, 0, stream>>>(grid, n_vecs, d_dots_blk, d_h2);
        /* CGS2 Pass 2 subtract + ||w||^2 + sum h_tot = h1 + h2 */
        k_gmres_cgs_pass2_and_norm<<<grid, block, 0, stream>>>(
            n, n_vecs, d_V, d_h2, d_w, d_dots_blk);
        k_gmres_reduce_finish<<<1, 256, 0, stream>>>(grid, n_vecs, d_dots_blk, d_h1, d_h2, d_htot);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_gmres_update_x_gpu(
    int n,
    int m,
    double *d_x,
    const double *d_Z,
    const double *d_V,
    const double *d_tol,
    double *d_p_dx,
    const double *y,
    cudaStream_t stream)
{
    if (n <= 0 || m <= 0 || m > 6) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_gmres_update_x<<<grid, block, 0, stream>>>(
        n, m, d_x, d_Z, d_V, d_tol, d_p_dx,
        y[0], (m > 1 ? y[1] : 0.0), (m > 2 ? y[2] : 0.0),
        (m > 3 ? y[3] : 0.0), (m > 4 ? y[4] : 0.0), (m > 5 ? y[5] : 0.0));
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

int cudss_t1_broadcast_complex_batch_gpu(
    double *d_buf,
    size_t stride_dbl,
    int B,
    cudaStream_t stream)
{
    if (!d_buf || stride_dbl == 0 || B <= 1) return 0;
    const unsigned int block = 256;
    unsigned int gx = (unsigned int) ((stride_dbl + (size_t) block - 1ULL) / (size_t) block);
    dim3 grid(gx, (unsigned int) (B - 1), 1);
    k_broadcast_complex_batch<<<grid, block, 0, stream>>>(d_buf, stride_dbl, B);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

/* =========================================================================
 * v1.2.0: Stateless Philox4x32-10 GPU Transient Noise (Linear PEX Resistors)
 * Matches src/include/ngspice/trannoise_gpu.h bit-for-bit.
 * ========================================================================= */

__device__ static __forceinline__ unsigned int tn_mulhilo32_d(
    unsigned int a, unsigned int b, unsigned int *hi)
{
    unsigned long long p = (unsigned long long) a * (unsigned long long) b;
    *hi = (unsigned int) (p >> 32);
    return (unsigned int) p;
}

__device__ static __forceinline__ void tn_gauss_pair_d(
    unsigned long long pair_idx,
    unsigned int dev_id,
    unsigned int sub_id,
    unsigned long long seed,
    double *z0,
    double *z1)
{
    unsigned int c0 = (unsigned int) (pair_idx & 0xFFFFFFFFULL);
    unsigned int c1 = (unsigned int) (pair_idx >> 32);
    unsigned int c2 = dev_id;
    unsigned int c3 = sub_id;
    unsigned int k0 = (unsigned int) (seed & 0xFFFFFFFFULL);
    unsigned int k1 = (unsigned int) (seed >> 32);
    const unsigned int M0 = 0xD2511F53U;
    const unsigned int M1 = 0xCD9E8D57U;
    const unsigned int W0 = 0x9E3779B9U;
    const unsigned int W1 = 0xBB67AE85U;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        unsigned int hi0, hi1;
        unsigned int lo0 = tn_mulhilo32_d(M0, c0, &hi0);
        unsigned int lo1 = tn_mulhilo32_d(M1, c2, &hi1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }

    const double inv2p53     = 1.11022302462515654042e-16;
    const double inv2p53_2pi = 6.9757369960172638652e-16;
    unsigned long long bits_u = ((((unsigned long long) c0) << 21) ^ ((unsigned long long) c1 >> 11)) & 0x001FFFFFFFFFFFFFULL;
    unsigned long long bits_p = ((((unsigned long long) c2) << 21) ^ ((unsigned long long) c3 >> 11)) & 0x001FFFFFFFFFFFFFULL;
    double u   = ((double) bits_u + 0.5) * inv2p53;
    double phi = ((double) bits_p + 0.5) * inv2p53_2pi;
    double rad = sqrt(-2.0 * log(u));
    double sp, cp;
    sincos(phi, &sp, &cp);
    *z0 = rad * cp;
    *z1 = rad * sp;
}

__global__ static void k_trannoise_res_eval(
    int n_res,
    const int * __restrict__ d_pos,
    const int * __restrict__ d_neg,
    const unsigned int * __restrict__ d_id,
    const double * __restrict__ d_sigma,
    double * __restrict__ d_b_TN,
    double t,
    double tstart,
    double dt_noise,
    unsigned long long seed)
{
    int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_res) return;

    double sig = d_sigma[idx];
    if (sig == 0.0) return;

    double u = (t - tstart) / dt_noise;
    unsigned long long m = (unsigned long long) floor(u);
    double alpha = u - (double) m;
    double zm = 0.0, zm1 = 0.0;
    /* Original resistor index d_id[idx] guarantees bit-exact GPU/CPU parity even if a resistor collapses */
    const unsigned int dev_id = d_id ? d_id[idx] : (unsigned int) idx;
    const unsigned int sub_id = 0x10000000U;

    if (m == 0ULL) {
        double za, zb;
        tn_gauss_pair_d(0ULL, dev_id, sub_id, seed, &za, &zb);
        zm = 0.0;
        zm1 = za;
    } else if ((m & 1ULL) == 1ULL) {
        tn_gauss_pair_d((m - 1ULL) >> 1, dev_id, sub_id, seed, &zm, &zm1);
    } else {
        double d0, d1;
        tn_gauss_pair_d((m >> 1) - 1ULL, dev_id, sub_id, seed, &d0, &zm);
        tn_gauss_pair_d(m >> 1, dev_id, sub_id, seed, &zm1, &d1);
    }

    double i_n = sig * ((1.0 - alpha) * zm + alpha * zm1);
    int p = d_pos[idx];
    int q = d_neg[idx];
    if (p >= 0) atomicAdd(&d_b_TN[p],  i_n);
    if (q >= 0) atomicAdd(&d_b_TN[q], -i_n);
}

__global__ static void k_vec_add2_inplace(
    double * __restrict__ d_dst,
    const double * __restrict__ d_src1,
    const double * __restrict__ d_src2,
    int n)
{
    int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        d_dst[i] += d_src1[i] + d_src2[i];
    }
}

int cudss_t1_vec_add2_inplace_gpu(
    double *d_dst,
    const double *d_src1,
    const double *d_src2,
    int n,
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    const int block = 256;
    int grid = (n + block - 1) / block;
    k_vec_add2_inplace<<<grid, block, 0, stream>>>(d_dst, d_src1, d_src2, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

int cudss_t1_trannoise_res_eval_gpu(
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
    cudaStream_t stream)
{
    if (n <= 0) return 0;
    if (cudaMemsetAsync(d_b_TN, 0, (size_t) n * sizeof(double), stream) != cudaSuccess)
        return 1;
    if (n_res <= 0 || t <= tstart || dt_noise <= 0.0)
        return 0;
    const int block = 256;
    int grid = (n_res + block - 1) / block;
    k_trannoise_res_eval<<<grid, block, 0, stream>>>(
        n_res, d_pos, d_neg, d_id, d_sigma, d_b_TN, t, tstart, dt_noise, seed);
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

} /* extern "C" */
