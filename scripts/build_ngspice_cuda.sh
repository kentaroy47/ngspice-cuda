#!/usr/bin/env bash
# One-command builder for ngspice-cuda (ngspice-47 + NVIDIA cuDSS 1.0 backend).
# Prerequisites:
#   - gcc, g++, make, curl, tar, patch
#   - CUDA Toolkit (libcudart + headers)
#   - NVIDIA cuDSS 1.0+ (e.g., `pip install nvidia-cudss-cu13` or NVIDIA HPC SDK)
#
# Usage:
#   CUDSS_ROOT=/path/to/nvidia/cu13 CUDA_HOME=/usr/local/cuda ./scripts/build_ngspice_cuda.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

NGSPICE_VER="${NGSPICE_VER:-47}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
BUILD_ROOT="${BUILD_ROOT:-$REPO_ROOT/build}"
PREFIX="${PREFIX:-$REPO_ROOT/install}"
JOBS="${JOBS:-$(nproc)}"
CC="${CC:-gcc}"
CXX="${CXX:-g++}"
HOST_ARCH_EXPLICIT=0
if [ -n "${HOST_ARCH_FLAGS+x}" ]; then
  HOST_ARCH_EXPLICIT=1
else
  HOST_ARCH_FLAGS="-march=native"
fi

# Auto-detect CUDSS_ROOT from active python environment if not explicitly set
if [ -z "${CUDSS_ROOT:-}" ]; then
  CUDSS_ROOT="$(python3 - << 'PY' 2>/dev/null || true
import os, sys, glob
for p in sys.path:
    for pat in ("nvidia/cu13/include/cudss.h", "nvidia/cu12/include/cudss.h", "nvidia/cudss/include/cudss.h"):
        hits = glob.glob(os.path.join(p, pat))
        if hits:
            print(os.path.dirname(os.path.dirname(hits[0])))
            raise SystemExit(0)
PY
)"
fi

if [ -z "${CUDSS_ROOT:-}" ] || [ ! -f "$CUDSS_ROOT/include/cudss.h" ]; then
  echo "ERROR: cudss.h not found. Set CUDSS_ROOT or install via: pip install nvidia-cudss-cu13" >&2
  exit 1
fi

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -d "$CUDA_HOME/include" ] && [ -f "$CUDSS_ROOT/include/cuda_runtime.h" ]; then
  CUDA_HOME="$CUDSS_ROOT"
fi
CUDA_LIBDIR="$CUDA_HOME/lib64"
if [ ! -d "$CUDA_LIBDIR" ] && [ -d "$CUDA_HOME/lib" ]; then
  CUDA_LIBDIR="$CUDA_HOME/lib"
fi

NVCC_BIN="${NVCC_BIN:-$CUDA_HOME/bin/nvcc}"
if [ ! -x "$NVCC_BIN" ] && [ -x "$CUDSS_ROOT/bin/nvcc" ]; then
  NVCC_BIN="$CUDSS_ROOT/bin/nvcc"
elif [ ! -x "$NVCC_BIN" ] && command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
fi
if [ ! -x "$NVCC_BIN" ]; then
  echo "ERROR: nvcc not found (checked $CUDA_HOME/bin/nvcc, $CUDSS_ROOT/bin/nvcc, PATH). Set CUDA_HOME or NVCC_BIN." >&2
  exit 1
fi

echo "=== ngspice-cuda build configuration ==="
echo "  NGSPICE_VER     : $NGSPICE_VER"
echo "  CC / CXX        : $CC / $CXX"
echo "  HOST_ARCH_FLAGS : $HOST_ARCH_FLAGS"
echo "  CUDA_HOME       : $CUDA_HOME"
echo "  CUDSS_ROOT      : $CUDSS_ROOT"
echo "  PREFIX          : $PREFIX"
echo "  JOBS            : $JOBS"

mkdir -p "$BUILD_ROOT"
cd "$BUILD_ROOT"

TARBALL="ngspice-${NGSPICE_VER}.tar.gz"
if [ ! -f "$TARBALL" ]; then
  echo "Downloading ngspice-${NGSPICE_VER}..."
  curl -fSL -o "$TARBALL" \
    "https://sourceforge.net/projects/ngspice/files/ng-spice-rework/${NGSPICE_VER}/${TARBALL}/download"
fi

rm -rf "ngspice-${NGSPICE_VER}" "build_obj" "cudss_link"
tar -xzf "$TARBALL"

# Create local libcudss.so symlink if distribution ships only libcudss.so.1 / .so.0
mkdir -p cudss_link
CUDSS_SO="$(ls "$CUDSS_ROOT/lib"/libcudss.so* 2>/dev/null | head -n 1)"
if [ -z "$CUDSS_SO" ]; then
  echo "ERROR: libcudss.so* not found under $CUDSS_ROOT/lib" >&2
  exit 1
fi
ln -sf "$CUDSS_SO" cudss_link/libcudss.so
if [ ! -e "$CUDA_LIBDIR/libcudart.so" ]; then
  CUDART_SO="$(ls "$CUDA_LIBDIR"/libcudart.so* "$CUDSS_ROOT/lib"/libcudart.so* 2>/dev/null | head -n 1 || true)"
  if [ -n "$CUDART_SO" ]; then
    ln -sf "$CUDART_SO" cudss_link/libcudart.so
  fi
fi

cd "ngspice-${NGSPICE_VER}"
echo "Applying ngspice-cuda patch..."
patch -p1 < "$REPO_ROOT/patches/ngspice-47-cuda-cudss.patch"

# Copy standalone headers shipped by ngspice-cuda (fail loudly if missing)
cp -f "$REPO_ROOT/src/"*.h src/maths/KLU/

EXTRA_LIBS=""
if ls "$REPO_ROOT/src/"*.cu >/dev/null 2>&1; then
  PORTABLE_ARCH_FLAGS="-gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90"
  if [ -n "${CUDA_ARCH:-}" ]; then
    case "$CUDA_ARCH" in
      [0-9][0-9]|[0-9][0-9][0-9]) NVCC_ARCH_FLAGS="-arch=sm_${CUDA_ARCH}" ;;
      *) NVCC_ARCH_FLAGS="-arch=${CUDA_ARCH}" ;;
    esac
  elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && \
       "$NVCC_BIN" -arch=native -x cu /dev/null -c -o /dev/null >/dev/null 2>&1; then
    NVCC_ARCH_FLAGS="-arch=native"
  else
    # Portable multi-arch PTX/SASS fallback (Volta sm_70 through Hopper/Blackwell PTX)
    NVCC_ARCH_FLAGS="$PORTABLE_ARCH_FLAGS"
  fi
  echo "Compiling CUDA helper kernels ($NVCC_ARCH_FLAGS)..."
  OBJS=""
  for cu in "$REPO_ROOT/src/"*.cu; do
    obj="$BUILD_ROOT/$(basename "${cu%.cu}").o"
    "$NVCC_BIN" -O3 -std=c++17 $NVCC_ARCH_FLAGS -Xcompiler -fPIC \
      -I"$CUDA_HOME/include" -I"$CUDSS_ROOT/include" -c "$cu" -o "$obj"
    OBJS="$OBJS $obj"
  done
  ar rcs "$BUILD_ROOT/cudss_link/libcudss_t1_kern.a" $OBJS
  EXTRA_LIBS="-lcudss_t1_kern"
fi

# Include sibling PyPI nvidia wheel lib dirs (cublas/cuda_nvrtc for nvidia-cudss-cu12 split wheels)
EXTRA_RPATH=""
NVIDIA_PARENT="$(dirname "$CUDSS_ROOT")"
for sublib in cublas/lib cuda_nvrtc/lib cuda_runtime/lib; do
  if [ -d "$NVIDIA_PARENT/$sublib" ]; then
    EXTRA_RPATH="$EXTRA_RPATH -L$NVIDIA_PARENT/$sublib -Wl,-rpath,$NVIDIA_PARENT/$sublib"
  fi
done

mkdir -p "$BUILD_ROOT/build_obj"
cd "$BUILD_ROOT/build_obj"

CC="$CC" CXX="$CXX" "$BUILD_ROOT/ngspice-${NGSPICE_VER}/configure" \
  --prefix="$PREFIX" \
  --enable-klu \
  --enable-openmp \
  --enable-osdi \
  --enable-xspice \
  --enable-cider \
  --disable-debug \
  --without-x \
  --without-readline \
  CFLAGS="-O3 $HOST_ARCH_FLAGS" \
  CPPFLAGS="-DNGSPICE_CUDSS -I$CUDA_HOME/include -I$CUDSS_ROOT/include" \
  LDFLAGS="-L$BUILD_ROOT/cudss_link -L$CUDSS_ROOT/lib -L$CUDA_LIBDIR -Wl,-rpath,$CUDSS_ROOT/lib -Wl,-rpath,$CUDA_LIBDIR $EXTRA_RPATH" \
  LIBS="$EXTRA_LIBS -lcudss -lcudart -lstdc++"

if [ -f "$REPO_ROOT/src/b4v5_simd8.cpp" ]; then
  # Always build pure AVX512F+FMA path with runtime CPUID dispatch (safe on non-AVX-512 CPUs)
  SIMD_FLAGS="-O3 -std=c++14 $HOST_ARCH_FLAGS -fopenmp -fPIC"
  if "$CXX" -mavx512f -mfma -x c++ /dev/null -c -o /dev/null >/dev/null 2>&1; then
    SIMD_FLAGS="$SIMD_FLAGS -mavx512f -mfma"
  fi
  echo "Compiling Tier L1-B2 BSIM4v5 SIMD8 engine ($CXX $SIMD_FLAGS)..."
  "$CXX" $SIMD_FLAGS -DHAVE_CONFIG_H -DUSE_OMP -DNGSPICE_CUDSS \
    -I"$BUILD_ROOT/build_obj/src/include" \
    -I"$BUILD_ROOT/ngspice-${NGSPICE_VER}/src/include" \
    -I"$BUILD_ROOT/ngspice-${NGSPICE_VER}/src/spicelib/devices/bsim4v5" \
    -c "$REPO_ROOT/src/b4v5_simd8.cpp" -o "$BUILD_ROOT/b4v5_simd8.o"
  ar rcs "$BUILD_ROOT/cudss_link/libcudss_t1_kern.a" "$BUILD_ROOT/b4v5_simd8.o"
fi

make -j"$JOBS"
make install

echo ""
echo "=== Build complete! ==="
echo "Binary: $PREFIX/bin/ngspice"
echo "Test  : NGSPICE_CUDSS=1 NGSPICE_CUDSS_VERBOSE=1 $PREFIX/bin/ngspice --version"
