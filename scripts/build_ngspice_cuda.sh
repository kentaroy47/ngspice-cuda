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

echo "=== ngspice-cuda build configuration ==="
echo "  NGSPICE_VER : $NGSPICE_VER"
echo "  CUDA_HOME   : $CUDA_HOME"
echo "  CUDSS_ROOT  : $CUDSS_ROOT"
echo "  PREFIX      : $PREFIX"
echo "  JOBS        : $JOBS"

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

cd "ngspice-${NGSPICE_VER}"
echo "Applying ngspice-cuda patch..."
patch -p1 < "$REPO_ROOT/patches/ngspice-47-cuda-cudss.patch"

# Copy any standalone headers / CUDA kernel sources shipped by ngspice-cuda
cp -f "$REPO_ROOT/src/"*.h src/maths/KLU/ 2>/dev/null || true

EXTRA_LIBS=""
if ls "$REPO_ROOT/src/"*.cu >/dev/null 2>&1; then
  CUDA_ARCH="${CUDA_ARCH:-native}"
  case "$CUDA_ARCH" in
    [0-9][0-9]|[0-9][0-9][0-9]) CUDA_ARCH="sm_${CUDA_ARCH}" ;;
  esac
  echo "Compiling CUDA helper kernels (arch=$CUDA_ARCH)..."
  OBJS=""
  for cu in "$REPO_ROOT/src/"*.cu; do
    obj="$BUILD_ROOT/$(basename "${cu%.cu}").o"
    "$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch="$CUDA_ARCH" -Xcompiler -fPIC \
      -I"$CUDSS_ROOT/include" -c "$cu" -o "$obj"
    OBJS="$OBJS $obj"
  done
  ar rcs "$BUILD_ROOT/cudss_link/libcudss_t1_kern.a" $OBJS
  EXTRA_LIBS="-lcudss_t1_kern"
fi

mkdir -p "$BUILD_ROOT/build_obj"
cd "$BUILD_ROOT/build_obj"

"$BUILD_ROOT/ngspice-${NGSPICE_VER}/configure" \
  --prefix="$PREFIX" \
  --enable-klu \
  --enable-openmp \
  --enable-osdi \
  --enable-xspice \
  --enable-cider \
  --disable-debug \
  --without-x \
  --without-readline \
  CFLAGS="-O3 -march=native" \
  CPPFLAGS="-DNGSPICE_CUDSS -I$CUDA_HOME/include -I$CUDSS_ROOT/include" \
  LDFLAGS="-L$BUILD_ROOT/cudss_link -L$CUDSS_ROOT/lib -L$CUDA_HOME/lib64 -Wl,-rpath,$CUDSS_ROOT/lib -Wl,-rpath,$CUDA_HOME/lib64" \
  LIBS="$EXTRA_LIBS -lcudss -lcudart -lstdc++"

if [ -f "$REPO_ROOT/src/b4v5_simd8.cpp" ]; then
  SIMD_FLAGS="-O3 -std=c++14 -march=native -fopenmp -fPIC"
  if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then
    SIMD_FLAGS="$SIMD_FLAGS -mavx512f -mavx512dq -mfma"
  fi
  echo "Compiling Tier L1-B2 BSIM4v5 SIMD8 engine ($SIMD_FLAGS)..."
  g++ $SIMD_FLAGS -DHAVE_CONFIG_H -DUSE_OMP -DKLU -DNGSPICE_CUDSS \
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
