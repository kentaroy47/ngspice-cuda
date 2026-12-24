/*
 * cudss_t1_kernels.cu
 * Tiny GPU kernels for NGspice-47 cuDSS Tier-1 linear-template + compact nonlinear delta assembly.
 *
 *   d_Ax[i] = d_Ax_Gconst[i] + ag0 * d_Ax_Clin[i]    (i = 0 .. nz-1)
 *   d_Ax[d_nl_idx[k]] += d_Ax_NL[k]                  (k = 0 .. nnz_nl-1, strictly unique indices!)
 *   if (gmin != 0.0): d_Ax[d_diag_idx[d]] += gmin    (d = 0 .. n_diag-1)
 */
#include <cuda_runtime.h>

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

extern "C" {

int cudss_t1_assemble_matrix_gpu(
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
    cudaStream_t stream)
{
    const int block = 256;
    if (nz > 0) {
        int grid = (nz + block - 1) / block;
        k_assemble_linear_rc<<<grid, block, 0, stream>>>(d_Ax, d_Gconst, d_Clin, ag0, nz);
    }
    if (nnz_nl > 0) {
        int grid_nl = (nnz_nl + block - 1) / block;
        k_scatter_nl_delta<<<grid_nl, block, 0, stream>>>(d_Ax, d_nl_idx, d_Ax_NL, nnz_nl);
    }
    if (gmin != 0.0 && n_diag > 0) {
        int grid_d = (n_diag + block - 1) / block;
        k_add_diag_gmin<<<grid_d, block, 0, stream>>>(d_Ax, d_diag_idx, n_diag, gmin);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : 1;
}

} /* extern "C" */
