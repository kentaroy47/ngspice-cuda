// bench_cudss_noise_complex.cu
// Real CUDA cuDSS 1.0 Complex (CUDA_C_64F) Uniform-Batch .noise / .ac Adjoint Solver Benchmark
// Benchmarks separated (G, C) post-layout RC-PEX MNA matrices loaded from .gcbin format.
//
// Full GPU .noise pipeline per sweep of F frequency points (f_k in [10 Hz, 1 GHz]):
//   1. GPU kernel builds Y_k = G + j * omega_k * C for all F frequencies in VRAM (zero H2D of F matrices!)
//   2. cuDSS CUDSS_PHASE_ANALYSIS (1x per topology across the entire Uniform Batch)
//   3. cuDSS CUDSS_PHASE_FACTORIZATION (CUDA_C_64F, UBATCH_SIZE=F)
//   4. cuDSS CUDSS_PHASE_SOLVE (NORMAL):    Y_k   x_k = b_in  (forward AC transfer gain)
//   5. cuDSS CUDSS_PHASE_SOLVE (TRANSPOSE): Y_k^T z_k = e_out (adjoint noise transfer vector)
//   6. GPU kernel reduces S_v,out(f_k) = sum_m |z_k[p_m] - z_k[q_m]|^2 * (S_th,m + S_1f,m / f_k)
//
// Also tests:
//   - Reordering algorithms: DEFAULT (Nested Dissection), AMD, BTF_COLAMD
//   - Batch sizes F = 1 (sequential), 16, 64, 100, 200
//   - Complex FP64 (CUDA_C_64F) vs Complex FP32 (CUDA_C_32F + IR)
//   - Exact forward residual, adjoint residual, and Tellegen reciprocity |z^T b - e^T x| / |e^T x|!
//   - Real FP64 Uniform Batch B = 1, 64, 200 (trannoise Monte Carlo lockstep benchmark + UBATCH_MASK test!)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <complex>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <cuComplex.h>
#include <cudss.h>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while(0)

struct GcMatrix {
    int n = 0;
    int nnz = 0;
    int n_noise = 0;
    int in_node = 0;
    int out_p = 0;
    int out_n = -1;
    std::vector<int> indptr;
    std::vector<int> indices;
    std::vector<double> g_vals;
    std::vector<double> c_vals;
    std::vector<int> noise_p;
    std::vector<int> noise_q;
    std::vector<double> noise_st;
    std::vector<double> noise_sf;
};

static GcMatrix load_gcbin(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror("fopen"); exit(1); }
    GcMatrix m;
    int hdr[6];
    if (fread(hdr, sizeof(int), 6, f) != 6) { fprintf(stderr, "Bad header\n"); exit(1); }
    m.n = hdr[0]; m.nnz = hdr[1]; m.n_noise = hdr[2];
    m.in_node = hdr[3]; m.out_p = hdr[4]; m.out_n = hdr[5];
    m.indptr.resize(m.n + 1);
    m.indices.resize(m.nnz);
    m.g_vals.resize(m.nnz);
    m.c_vals.resize(m.nnz);
    m.noise_p.resize(m.n_noise);
    m.noise_q.resize(m.n_noise);
    m.noise_st.resize(m.n_noise);
    m.noise_sf.resize(m.n_noise);
    size_t ok = 0;
    ok += fread(m.indptr.data(), sizeof(int), m.n + 1, f);
    ok += fread(m.indices.data(), sizeof(int), m.nnz, f);
    ok += fread(m.g_vals.data(), sizeof(double), m.nnz, f);
    ok += fread(m.c_vals.data(), sizeof(double), m.nnz, f);
    ok += fread(m.noise_p.data(), sizeof(int), m.n_noise, f);
    ok += fread(m.noise_q.data(), sizeof(int), m.n_noise, f);
    ok += fread(m.noise_st.data(), sizeof(double), m.n_noise, f);
    ok += fread(m.noise_sf.data(), sizeof(double), m.n_noise, f);
    fclose(f);
    (void)ok;
    return m;
}

__global__ void build_complex_batch_kernel(
    const double* __restrict__ d_G,
    const double* __restrict__ d_C,
    const double* __restrict__ d_omega,
    cuDoubleComplex* __restrict__ d_Y,
    int nnz, int F)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nnz * F;
    if (idx >= total) return;
    int k = (int)(idx / nnz);
    int p = (int)(idx - (size_t)k * nnz);
    d_Y[idx] = make_cuDoubleComplex(d_G[p], d_omega[k] * d_C[p]);
}

__global__ void build_complex_batch_f32_kernel(
    const double* __restrict__ d_G,
    const double* __restrict__ d_C,
    const double* __restrict__ d_omega,
    cuFloatComplex* __restrict__ d_Y,
    int nnz, int F)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nnz * F;
    if (idx >= total) return;
    int k = (int)(idx / nnz);
    int p = (int)(idx - (size_t)k * nnz);
    d_Y[idx] = make_cuFloatComplex((float)d_G[p], (float)(d_omega[k] * d_C[p]));
}

// Each block reduces all M noise sources for one frequency point k -> d_psd[k]
__global__ void noise_psd_reduce_kernel(
    const cuDoubleComplex* __restrict__ d_z, // [F, n]
    const int* __restrict__ d_p,
    const int* __restrict__ d_q,
    const double* __restrict__ d_st,
    const double* __restrict__ d_sf,
    const double* __restrict__ d_freq,
    double* __restrict__ d_psd,
    int n, int M)
{
    int k = blockIdx.x;
    const cuDoubleComplex* zk = d_z + (size_t)k * n;
    double inv_f = 1.0 / d_freq[k];
    double acc = 0.0;
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        int u = d_p[m];
        int v = d_q[m];
        double re = (u >= 0 ? zk[u].x : 0.0) - (v >= 0 ? zk[v].x : 0.0);
        double im = (u >= 0 ? zk[u].y : 0.0) - (v >= 0 ? zk[v].y : 0.0);
        double mag2 = re * re + im * im;
        double si = d_st[m] + d_sf[m] * inv_f;
        acc += mag2 * si;
    }
    __shared__ double smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) d_psd[k] = smem[0];
}

static const char* alg_name(cudssReorderingAlg_t a) {
    switch (a) {
        case CUDSS_REORDERING_ALG_DEFAULT: return "DEFAULT(ND)";
        case CUDSS_REORDERING_ALG_BTF_COLAMD: return "BTF_COLAMD";
        case CUDSS_REORDERING_ALG_COLAMD: return "COLAMD";
        case CUDSS_REORDERING_ALG_AMD: return "AMD";
        default: return "OTHER";
    }
}

static double verify_complex_residuals(
    const GcMatrix& m, double omega,
    const cuDoubleComplex* x, const cuDoubleComplex* z,
    const std::vector<std::complex<double>>& b_in,
    const std::vector<std::complex<double>>& e_out,
    double& out_res_adj, double& out_recip)
{
    int n = m.n;
    double num_f = 0.0, den_f = 0.0;
    std::vector<std::complex<double>> ytz(n, {0.0, 0.0});
    for (int i = 0; i < n; ++i) {
        std::complex<double> sum(0.0, 0.0);
        std::complex<double> zi(z[i].x, z[i].y);
        for (int p = m.indptr[i]; p < m.indptr[i + 1]; ++p) {
            int j = m.indices[p];
            std::complex<double> yij(m.g_vals[p], omega * m.c_vals[p]);
            std::complex<double> xj(x[j].x, x[j].y);
            sum += yij * xj;
            ytz[j] += yij * zi;
        }
        std::complex<double> rf = sum - b_in[i];
        num_f += std::norm(rf);
        den_f += std::norm(b_in[i]);
    }
    double num_a = 0.0, den_a = 0.0;
    std::complex<double> ztb(0.0, 0.0), etx(0.0, 0.0);
    for (int i = 0; i < n; ++i) {
        std::complex<double> ra = ytz[i] - e_out[i];
        num_a += std::norm(ra);
        den_a += std::norm(e_out[i]);
        ztb += std::complex<double>(z[i].x, z[i].y) * b_in[i];
        etx += e_out[i] * std::complex<double>(x[i].x, x[i].y);
    }
    out_res_adj = std::sqrt(num_a / std::max(den_a, 1e-30));
    out_recip = std::abs(ztb - etx) / std::max({1e-30, std::abs(ztb), std::abs(etx)});
    return std::sqrt(num_f / std::max(den_f, 1e-30));
}

static void bench_complex_ubatch(
    const GcMatrix& m, cudssHandle_t handle, cudaStream_t stream,
    cudssReorderingAlg_t reord_alg, int F, int n_iters, bool use_fp32 = false)
{
    const char* prec = use_fp32 ? "C32F" : "C64F";
    cudaDataType_t dtype = use_fp32 ? CUDA_C_32F : CUDA_C_64F;
    size_t elem_sz = use_fp32 ? sizeof(cuFloatComplex) : sizeof(cuDoubleComplex);

    // Log-spaced frequencies from 10 Hz to 1 GHz
    std::vector<double> h_freq(F), h_omega(F);
    for (int k = 0; k < F; ++k) {
        double t = (F > 1) ? (double)k / (double)(F - 1) : 0.5;
        h_freq[k] = std::pow(10.0, 1.0 + 8.0 * t); // 10 Hz .. 1e9 Hz
        h_omega[k] = 2.0 * M_PI * h_freq[k];
    }

    int *d_row = nullptr, *d_col = nullptr, *d_np = nullptr, *d_nq = nullptr;
    double *d_G = nullptr, *d_C = nullptr, *d_omega = nullptr, *d_freq = nullptr;
    double *d_nst = nullptr, *d_nsf = nullptr, *d_psd = nullptr;
    void *d_Y = nullptr, *d_b = nullptr, *d_x = nullptr, *d_e = nullptr, *d_z = nullptr;

    CHECK_CUDA(cudaMalloc(&d_row, (m.n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_col, m.nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_G, m.nnz * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_C, m.nnz * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_omega, F * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_freq, F * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_np, m.n_noise * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_nq, m.n_noise * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_nst, m.n_noise * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_nsf, m.n_noise * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_psd, F * sizeof(double)));

    CHECK_CUDA(cudaMalloc(&d_Y, (size_t)F * m.nnz * elem_sz));
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)F * m.n * elem_sz));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t)F * m.n * elem_sz));
    CHECK_CUDA(cudaMalloc(&d_e, (size_t)F * m.n * elem_sz));
    CHECK_CUDA(cudaMalloc(&d_z, (size_t)F * m.n * elem_sz));

    CHECK_CUDA(cudaMemcpy(d_row, m.indptr.data(), (m.n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_col, m.indices.data(), m.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_G, m.g_vals.data(), m.nnz * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_C, m.c_vals.data(), m.nnz * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_omega, h_omega.data(), F * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_freq, h_freq.data(), F * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_np, m.noise_p.data(), m.n_noise * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nq, m.noise_q.data(), m.n_noise * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nst, m.noise_st.data(), m.n_noise * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nsf, m.noise_sf.data(), m.n_noise * sizeof(double), cudaMemcpyHostToDevice));

    // Prepare RHS vectors b_in (forward AC) and e_out (adjoint noise)
    std::vector<std::complex<double>> b_one(m.n, {0.0, 0.0});
    b_one[m.in_node] = {1e3, 0.0};
    std::vector<std::complex<double>> e_one(m.n, {0.0, 0.0});
    e_one[m.out_p] = {1.0, 0.0};

    if (!use_fp32) {
        std::vector<cuDoubleComplex> h_b((size_t)F * m.n, make_cuDoubleComplex(0.0, 0.0));
        std::vector<cuDoubleComplex> h_e((size_t)F * m.n, make_cuDoubleComplex(0.0, 0.0));
        for (int k = 0; k < F; ++k) {
            h_b[(size_t)k * m.n + m.in_node] = make_cuDoubleComplex(1e3, 0.0);
            h_e[(size_t)k * m.n + m.out_p] = make_cuDoubleComplex(1.0, 0.0);
        }
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * elem_sz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_e, h_e.data(), h_e.size() * elem_sz, cudaMemcpyHostToDevice));
    } else {
        std::vector<cuFloatComplex> h_b((size_t)F * m.n, make_cuFloatComplex(0.0f, 0.0f));
        std::vector<cuFloatComplex> h_e((size_t)F * m.n, make_cuFloatComplex(0.0f, 0.0f));
        for (int k = 0; k < F; ++k) {
            h_b[(size_t)k * m.n + m.in_node] = make_cuFloatComplex(1e3f, 0.0f);
            h_e[(size_t)k * m.n + m.out_p] = make_cuFloatComplex(1.0f, 0.0f);
        }
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * elem_sz, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_e, h_e.data(), h_e.size() * elem_sz, cudaMemcpyHostToDevice));
    }

    // Build Y_k = G + j*omega_k*C on GPU
    size_t total_nnz = (size_t)m.nnz * F;
    int threads = 256;
    int blocks = (int)((total_nnz + threads - 1) / threads);
    if (!use_fp32)
        build_complex_batch_kernel<<<blocks, threads, 0, stream>>>(d_G, d_C, d_omega, (cuDoubleComplex*)d_Y, m.nnz, F);
    else
        build_complex_batch_f32_kernel<<<blocks, threads, 0, stream>>>(d_G, d_C, d_omega, (cuFloatComplex*)d_Y, m.nnz, F);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    cudssConfig_t config;
    cudssData_t data;
    cudssConfigCreate(&config);
    cudssDataCreate(handle, &data);
    cudssConfigSet(config, CUDSS_CONFIG_REORDERING_ALG, &reord_alg, sizeof(reord_alg));
    if (F > 1) {
        cudssConfigSet(config, CUDSS_CONFIG_UBATCH_SIZE, &F, sizeof(F));
    }
    if (use_fp32) {
        int ir = 2;
        cudssConfigSet(config, CUDSS_CONFIG_IR_N_STEPS, &ir, sizeof(ir));
    }

    cudssMatrix_t A, x_mat, b_mat, z_mat, e_mat;
    cudssStatus_t st;
    st = cudssMatrixCreateCsr(&A, m.n, m.n, m.nnz, d_row, NULL, d_col, d_Y,
                              CUDA_R_32I, CUDA_R_32I, dtype,
                              CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO);
    cudssMatrixCreateDn(&b_mat, m.n, 1, m.n, d_b, dtype, CUDSS_LAYOUT_COL_MAJOR);
    cudssMatrixCreateDn(&x_mat, m.n, 1, m.n, d_x, dtype, CUDSS_LAYOUT_COL_MAJOR);
    cudssMatrixCreateDn(&e_mat, m.n, 1, m.n, d_e, dtype, CUDSS_LAYOUT_COL_MAJOR);
    cudssMatrixCreateDn(&z_mat, m.n, 1, m.n, d_z, dtype, CUDSS_LAYOUT_COL_MAJOR);

    if (st != CUDSS_STATUS_SUCCESS) {
        printf("  [%s %-11s F=%3d] MatrixCreateCsr failed st=%d\n", prec, alg_name(reord_alg), F, st);
        goto cleanup;
    }

    {
        auto ta0 = std::chrono::high_resolution_clock::now();
        st = cudssExecute(handle, CUDSS_PHASE_ANALYSIS, config, data, A, x_mat, b_mat);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto ta1 = std::chrono::high_resolution_clock::now();
        if (st != CUDSS_STATUS_SUCCESS) {
            printf("  [%s %-11s F=%3d] ANALYSIS failed st=%d\n", prec, alg_name(reord_alg), F, st);
            goto cleanup;
        }
        double t_ana = std::chrono::duration<double, std::milli>(ta1 - ta0).count();

        int64_t lu_nnz = 0; size_t sw = 0;
        cudssDataGet(handle, data, CUDSS_DATA_LU_NNZ, &lu_nnz, sizeof(lu_nnz), &sw);

        // Warmup factorization
        st = cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, config, data, A, x_mat, b_mat);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (st != CUDSS_STATUS_SUCCESS) {
            printf("  [%s %-11s F=%3d] FACTOR failed st=%d\n", prec, alg_name(reord_alg), F, st);
            goto cleanup;
        }

        // Check forward solve
        cudssSolveMode_t mode_n = CUDSS_SOLVE_MODE_NORMAL;
        cudssConfigSet(config, CUDSS_CONFIG_SOLVE_MODE, &mode_n, sizeof(mode_n));
        st = cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x_mat, b_mat);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (st != CUDSS_STATUS_SUCCESS) {
            printf("  [%s %-11s F=%3d] FWD SOLVE failed st=%d\n", prec, alg_name(reord_alg), F, st);
            goto cleanup;
        }

        // Check adjoint transpose solve (Y^T z = e_out)
        cudssSolveMode_t mode_t = CUDSS_SOLVE_MODE_TRANSPOSE;
        cudssConfigSet(config, CUDSS_CONFIG_SOLVE_MODE, &mode_t, sizeof(mode_t));
        cudssStatus_t st_adj = cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, z_mat, e_mat);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        bool adj_ok = (st_adj == CUDSS_STATUS_SUCCESS);

        // Time GPU Y_k = G + jwC assembly
        auto tb0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < n_iters; ++it) {
            if (!use_fp32)
                build_complex_batch_kernel<<<blocks, threads, 0, stream>>>(d_G, d_C, d_omega, (cuDoubleComplex*)d_Y, m.nnz, F);
            else
                build_complex_batch_f32_kernel<<<blocks, threads, 0, stream>>>(d_G, d_C, d_omega, (cuFloatComplex*)d_Y, m.nnz, F);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto tb1 = std::chrono::high_resolution_clock::now();
        double t_build = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / n_iters;

        // Time Factorization (full)
        auto tf0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < n_iters; ++it) {
            cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, config, data, A, x_mat, b_mat);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto tf1 = std::chrono::high_resolution_clock::now();
        double t_fac = std::chrono::duration<double, std::milli>(tf1 - tf0).count() / n_iters;

        // Check refactorization (if supported)
        double t_refac = -1.0;
        cudssStatus_t st_ref = cudssExecute(handle, CUDSS_PHASE_REFACTORIZATION, config, data, A, x_mat, b_mat);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (st_ref == CUDSS_STATUS_SUCCESS) {
            auto tr0 = std::chrono::high_resolution_clock::now();
            for (int it = 0; it < n_iters; ++it) {
                cudssExecute(handle, CUDSS_PHASE_REFACTORIZATION, config, data, A, x_mat, b_mat);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto tr1 = std::chrono::high_resolution_clock::now();
            t_refac = std::chrono::duration<double, std::milli>(tr1 - tr0).count() / n_iters;
        }

        // Time Forward AC solve
        cudssConfigSet(config, CUDSS_CONFIG_SOLVE_MODE, &mode_n, sizeof(mode_n));
        auto ts0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < n_iters; ++it) {
            cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x_mat, b_mat);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto ts1 = std::chrono::high_resolution_clock::now();
        double t_slv_fwd = std::chrono::duration<double, std::milli>(ts1 - ts0).count() / n_iters;

        // Time Adjoint Transpose solve
        double t_slv_adj = -1.0;
        if (adj_ok) {
            cudssConfigSet(config, CUDSS_CONFIG_SOLVE_MODE, &mode_t, sizeof(mode_t));
            auto tsa0 = std::chrono::high_resolution_clock::now();
            for (int it = 0; it < n_iters; ++it) {
                cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, z_mat, e_mat);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto tsa1 = std::chrono::high_resolution_clock::now();
            t_slv_adj = std::chrono::duration<double, std::milli>(tsa1 - tsa0).count() / n_iters;
        }

        // Time GPU Noise PSD reduction kernel (FP64)
        double t_psd = 0.0;
        double onoise_mid = 0.0;
        if (!use_fp32 && adj_ok) {
            noise_psd_reduce_kernel<<<F, 256, 0, stream>>>((cuDoubleComplex*)d_z, d_np, d_nq, d_nst, d_nsf, d_freq, d_psd, m.n, m.n_noise);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto tp0 = std::chrono::high_resolution_clock::now();
            for (int it = 0; it < n_iters; ++it) {
                noise_psd_reduce_kernel<<<F, 256, 0, stream>>>((cuDoubleComplex*)d_z, d_np, d_nq, d_nst, d_nsf, d_freq, d_psd, m.n, m.n_noise);
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto tp1 = std::chrono::high_resolution_clock::now();
            t_psd = std::chrono::duration<double, std::milli>(tp1 - tp0).count() / n_iters;

            std::vector<double> h_psd(F);
            CHECK_CUDA(cudaMemcpy(h_psd.data(), d_psd, F * sizeof(double), cudaMemcpyDeviceToHost));
            onoise_mid = std::sqrt(std::max(0.0, h_psd[F / 2]));
        }

        // Verify accuracy across low, mid, high frequency points
        double max_res_f = -1.0, max_res_a = -1.0, max_recip = -1.0;
        if (!use_fp32 && adj_ok) {
            // Re-run clean fac + fwd + adj solve so d_x, d_z are fresh
            cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, config, data, A, x_mat, b_mat);
            cudssConfigSet(config, CUDSS_CONFIG_SOLVE_MODE, &mode_n, sizeof(mode_n));
            cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x_mat, b_mat);
            cudssConfigSet(config, CUDSS_CONFIG_SOLVE_MODE, &mode_t, sizeof(mode_t));
            cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, z_mat, e_mat);
            CHECK_CUDA(cudaStreamSynchronize(stream));

            std::vector<cuDoubleComplex> hx(m.n), hz(m.n);
            max_res_f = max_res_a = max_recip = 0.0;
            for (int k : {0, F / 2, F - 1}) {
                CHECK_CUDA(cudaMemcpy(hx.data(), (cuDoubleComplex*)d_x + (size_t)k * m.n, m.n * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hz.data(), (cuDoubleComplex*)d_z + (size_t)k * m.n, m.n * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost));
                double ra = 0.0, rec = 0.0;
                double rf = verify_complex_residuals(m, h_omega[k], hx.data(), hz.data(), b_one, e_one, ra, rec);
                max_res_f = std::max(max_res_f, rf);
                max_res_a = std::max(max_res_a, ra);
                max_recip = std::max(max_recip, rec);
            }
        } else if (use_fp32 && adj_ok) {
            std::vector<cuFloatComplex> hxf(m.n), hzf(m.n);
            std::vector<cuDoubleComplex> hx(m.n), hz(m.n);
            max_res_f = max_res_a = max_recip = 0.0;
            for (int k : {0, F / 2, F - 1}) {
                CHECK_CUDA(cudaMemcpy(hxf.data(), (cuFloatComplex*)d_x + (size_t)k * m.n, m.n * sizeof(cuFloatComplex), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(hzf.data(), (cuFloatComplex*)d_z + (size_t)k * m.n, m.n * sizeof(cuFloatComplex), cudaMemcpyDeviceToHost));
                for (int i = 0; i < m.n; ++i) {
                    hx[i] = make_cuDoubleComplex((double)hxf[i].x, (double)hxf[i].y);
                    hz[i] = make_cuDoubleComplex((double)hzf[i].x, (double)hzf[i].y);
                }
                double ra = 0.0, rec = 0.0;
                double rf = verify_complex_residuals(m, h_omega[k], hx.data(), hz.data(), b_one, e_one, ra, rec);
                max_res_f = std::max(max_res_f, rf);
                max_res_a = std::max(max_res_a, ra);
                max_recip = std::max(max_recip, rec);
            }
        }

        double tot_no_ana = t_build + t_fac + t_slv_fwd + (adj_ok ? t_slv_adj : t_slv_fwd) + t_psd;
        double tot_with_ana = t_ana + tot_no_ana;
        printf("  [%s %-11s F=%3d] lu_nnz=%7lld | ana=%5.1fms | bld=%4.2fms | fac=%6.2fms (ref=%6.2fms) | fwd=%5.2fms | adj=%5.2fms(ok=%d) | psd=%4.2fms | TOT=%6.2fms (%.3fms/f, +ana=%.2fms) | resF=%.1e resA=%.1e rec=%.1e | onoise_mid=%.2e\n",
               prec, alg_name(reord_alg), F, (long long)lu_nnz,
               t_ana, t_build, t_fac, t_refac, t_slv_fwd, t_slv_adj, (int)adj_ok, t_psd,
               tot_no_ana, tot_no_ana / F, tot_with_ana,
               max_res_f, max_res_a, max_recip, onoise_mid);
    }

cleanup:
    cudssMatrixDestroy(A); cudssMatrixDestroy(x_mat); cudssMatrixDestroy(b_mat);
    cudssMatrixDestroy(z_mat); cudssMatrixDestroy(e_mat);
    cudaFree(d_row); cudaFree(d_col); cudaFree(d_G); cudaFree(d_C);
    cudaFree(d_omega); cudaFree(d_freq);
    cudaFree(d_np); cudaFree(d_nq); cudaFree(d_nst); cudaFree(d_nsf); cudaFree(d_psd);
    cudaFree(d_Y); cudaFree(d_b); cudaFree(d_x); cudaFree(d_e); cudaFree(d_z);
    cudssDataDestroy(handle, data);
    cudssConfigDestroy(config);
}

// Bonus Task 4 measurement: Real FP64 Uniform Batch B=200 + CUDSS_DATA_UBATCH_MASK (selective NR iterations for 200-seed trannoise!)
static void bench_real_trannoise_ubatch_mask(
    const GcMatrix& m, cudssHandle_t handle, cudaStream_t stream, int B, int n_iters)
{
    cudssConfig_t config;
    cudssData_t data;
    cudssConfigCreate(&config);
    cudssDataCreate(handle, &data);
    cudssReorderingAlg_t alg = CUDSS_REORDERING_ALG_DEFAULT;
    cudssConfigSet(config, CUDSS_CONFIG_REORDERING_ALG, &alg, sizeof(alg));
    cudssConfigSet(config, CUDSS_CONFIG_UBATCH_SIZE, &B, sizeof(B));

    int *d_row = nullptr, *d_col = nullptr;
    double *d_val = nullptr, *d_b = nullptr, *d_x = nullptr;
    CHECK_CUDA(cudaMalloc(&d_row, (m.n + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_col, m.nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_val, (size_t)B * m.nnz * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_b, (size_t)B * m.n * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t)B * m.n * sizeof(double)));

    double dt = 1e-10;
    std::vector<double> h_val((size_t)B * m.nnz);
    std::vector<double> h_b((size_t)B * m.n, 0.0);
    for (int k = 0; k < B; ++k) {
        double s = 1.0 + 1e-4 * k;
        for (int p = 0; p < m.nnz; ++p) h_val[(size_t)k * m.nnz + p] = (m.g_vals[p] + m.c_vals[p] / dt) * s;
        h_b[(size_t)k * m.n + m.in_node] = 1e3 * s;
    }
    CHECK_CUDA(cudaMemcpy(d_row, m.indptr.data(), (m.n + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_col, m.indices.data(), m.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(double), cudaMemcpyHostToDevice));

    cudssMatrix_t A, x, b;
    cudssMatrixCreateCsr(&A, m.n, m.n, m.nnz, d_row, NULL, d_col, d_val,
                         CUDA_R_32I, CUDA_R_32I, CUDA_R_64F,
                         CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO);
    cudssMatrixCreateDn(&b, m.n, 1, m.n, d_b, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR);
    cudssMatrixCreateDn(&x, m.n, 1, m.n, d_x, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR);

    cudssStatus_t st = cudssExecute(handle, CUDSS_PHASE_ANALYSIS, config, data, A, x, b);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (st != CUDSS_STATUS_SUCCESS) {
        printf("  [TRANNOISE REAL B=%3d] ANALYSIS failed st=%d\n", B, st);
        goto done;
    }
    st = cudssExecute(handle, CUDSS_PHASE_FACTORIZATION, config, data, A, x, b);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (st != CUDSS_STATUS_SUCCESS) {
        printf("  [TRANNOISE REAL B=%3d] FACTOR failed st=%d\n", B, st);
        goto done;
    }
    // Check refactor + solve full batch (100% active)
    {
        cudssStatus_t st_r = cudssExecute(handle, CUDSS_PHASE_REFACTORIZATION, config, data, A, x, b);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int phase = (st_r == CUDSS_STATUS_SUCCESS) ? CUDSS_PHASE_REFACTORIZATION : CUDSS_PHASE_FACTORIZATION;

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < n_iters; ++it) {
            cudssExecute(handle, phase, config, data, A, x, b);
            cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x, b);
        }
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::high_resolution_clock::now();
        double t_full = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_iters;

        // Now test CUDSS_DATA_UBATCH_MASK with 10% active (simulating tail NR iterations for 20/200 switching seeds!)
        std::vector<int> h_mask(B, 0);
        int active_cnt = std::max(1, B / 10);
        for (int k = 0; k < active_cnt; ++k) h_mask[k] = 1;
        cudssStatus_t st_m = cudssDataSet(handle, data, CUDSS_DATA_UBATCH_MASK, h_mask.data(), B * sizeof(int));
        double t_masked = -1.0;
        if (st_m == CUDSS_STATUS_SUCCESS) {
            cudssStatus_t st_mr = cudssExecute(handle, phase, config, data, A, x, b);
            cudssStatus_t st_ms = cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x, b);
            CHECK_CUDA(cudaStreamSynchronize(stream));
            if (st_mr == CUDSS_STATUS_SUCCESS && st_ms == CUDSS_STATUS_SUCCESS) {
                auto tm0 = std::chrono::high_resolution_clock::now();
                for (int it = 0; it < n_iters; ++it) {
                    cudssExecute(handle, phase, config, data, A, x, b);
                    cudssExecute(handle, CUDSS_PHASE_SOLVE, config, data, A, x, b);
                }
                CHECK_CUDA(cudaStreamSynchronize(stream));
                auto tm1 = std::chrono::high_resolution_clock::now();
                t_masked = std::chrono::duration<double, std::milli>(tm1 - tm0).count() / n_iters;
            }
        }
        printf("  [TRANNOISE REAL DEFAULT B=%3d] full(100%%)=%6.2fms (%.3fms/seed) | mask(10%%=%d/%d)=%6.2fms (mask_st=%d)\n",
               B, t_full, t_full / B, active_cnt, B, t_masked, (int)st_m);
    }

done:
    cudssMatrixDestroy(A); cudssMatrixDestroy(x); cudssMatrixDestroy(b);
    cudaFree(d_row); cudaFree(d_col); cudaFree(d_val); cudaFree(d_b); cudaFree(d_x);
    cudssDataDestroy(handle, data);
    cudssConfigDestroy(config);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <matrix_gc.bin> [iters]\n", argv[0]);
        return 1;
    }
    int n_iters = (argc >= 3) ? atoi(argv[2]) : 10;
    GcMatrix m = load_gcbin(argv[1]);

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int maj=0, min=0, pat=0;
    cudssGetProperty(MAJOR_VERSION, &maj);
    cudssGetProperty(MINOR_VERSION, &min);
    cudssGetProperty(PATCH_LEVEL, &pat);
    printf("========================================================================================================================\n");
    printf("GPU: %s (SM %d.%d, %.1f GB) | cuDSS %d.%d.%d\n", prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9, maj, min, pat);
    printf("Matrix: %s | N=%d, nnz=%d, M_noise=%d | in=%d, out=%d | iters=%d\n",
           argv[1], m.n, m.nnz, m.n_noise, m.in_node, m.out_p, n_iters);
    printf("========================================================================================================================\n");

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudssHandle_t handle;
    cudssCreate(&handle);
    cudssSetStream(handle, stream);

    printf("--- COMPLEX (CUDA_C_64F) UNIFORM BATCH .NOISE / .AC ADJOINT BENCHMARK ---\n");
    for (int F : {1, 16, 64, 100, 200}) {
        bench_complex_ubatch(m, handle, stream, CUDSS_REORDERING_ALG_DEFAULT, F, std::max(3, n_iters));
    }
    printf("--- REORDERING COMPARISON AT F=100 (CUDA_C_64F) ---\n");
    bench_complex_ubatch(m, handle, stream, CUDSS_REORDERING_ALG_AMD, 100, std::max(3, n_iters / 2));
    bench_complex_ubatch(m, handle, stream, CUDSS_REORDERING_ALG_BTF_COLAMD, 100, std::max(3, n_iters / 2));

    printf("--- COMPLEX FP32 (CUDA_C_32F + IR=2) ACCURACY CHECK AT F=100 ---\n");
    bench_complex_ubatch(m, handle, stream, CUDSS_REORDERING_ALG_DEFAULT, 100, std::max(3, n_iters), true);

    printf("--- TRANNOISE LOCKSTEP REAL FP64 UNIFORM BATCH + UBATCH_MASK BENCHMARK ---\n");
    for (int B : {64, 200}) {
        bench_real_trannoise_ubatch_mask(m, handle, stream, B, std::max(3, n_iters / 2));
    }

    cudssDestroy(handle);
    cudaStreamDestroy(stream);
    return 0;
}
