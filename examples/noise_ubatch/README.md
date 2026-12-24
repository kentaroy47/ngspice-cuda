# Complex Uniform-Batch `.noise` / `.ac` Adjoint GPU Preview (Phase 2)

In upstream `ngspice-47`, `.noise` analysis is incompatible with `option klu` and falls back to single-threaded SPARSE 1.3, making broadband post-layout RC-PEX noise sweeps prohibitively slow.

This standalone CUDA/cuDSS prototype demonstrates the Phase 2 GPU architecture:

1. Build $Y(\omega_k) = G + j\omega_k C$ for all $F$ frequency points simultaneously on the GPU (zero host-to-device copy per frequency).
2. Factor all $F$ complex FP64 (`CUDA_C_64F`) matrices in one `cuDSS` Uniform Batch using Nested Dissection reordering.
3. Solve both forward AC gain ($Y_k x_k = b_{\text{in}}$) and adjoint noise transfer ($Y_k^T z_k = e_{\text{out}}$) via `CUDSS_SOLVE_MODE_TRANSPOSE`.
4. Reduce thermal + $1/f$ output-referred PSD across all devices on the GPU, verifying Tellegen reciprocity $|z^T b - e^T x| / |e^T x| \sim 10^{-13}$.

## Quick Build & Run

```bash
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
# Point CUDSS_ROOT to your nvidia-cudss installation (e.g. site-packages/nvidia/cu13)
"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=native \
  -I"$CUDSS_ROOT/include" -L"$CUDSS_ROOT/lib" \
  -Xlinker -rpath="$CUDSS_ROOT/lib" \
  bench_cudss_noise_complex.cu -l:libcudss.so.1 -o bench_cudss_noise_complex

python3 gen_gc_matrix.py --nx 80 --ny 70 --layers 6 --out synthetic_33k.gcbin
./bench_cudss_noise_complex synthetic_33k.gcbin 5
```
