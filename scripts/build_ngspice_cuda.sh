#!/usr/bin/env bash
# One-command builder for ngspice-cuda (ngspice-47 / pre-master-48 + NVIDIA cuDSS 1.0 backend).
# Builds both the standalone CLI (`bin/ngspice`) and the shared library (`lib/libngspice.so`)
# for in-process Python integration (`pyngspice-cuda`) by default.
#
# Prerequisites:
#   - gcc, g++, make, curl, tar, patch, bison, flex
#   - CUDA Toolkit (libcudart + nvcc + headers) [when USE_CUDA=1, default]
#   - NVIDIA cuDSS 1.0+ (e.g., `pip install nvidia-cudss-cu13` or `nvidia-cudss-cu12`) [when USE_CUDA=1]
#
# Usage:
#   CUDA_HOME=/usr/local/cuda ./scripts/build_ngspice_cuda.sh
#
# Optional env vars:
#   NGSPICE_VER=47|pre-master-48  Upstream version (default: pre-master-48 on this branch; needs autoconf >= 2.70, automake, libtool, bison, flex)
#   NGSPICE_GIT_REF=...           Git commit/branch when NGSPICE_VER=pre-master-48 (default: pinned tested SHA)
#   USE_CUDA=1|0                  Enable CUDA cuDSS backend (default: 1; 0 builds stock CPU KLU CLI + libngspice.so)
#   BUILD_CLI=1|0                 Build standalone CLI binary (default: 1)
#   BUILD_SHARED=1|0              Build libngspice.so via --with-ngshared (default: 1)
#   CUDA_ARCH=89|80,89            Override nvcc target arch(s) (default: auto/multi-arch)
#   HOST_ARCH_FLAGS=...           Host CPU tuning flags (default: -march=native; use -march=x86-64-v3 for clusters)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

NGSPICE_VER="${NGSPICE_VER:-pre-master-48}"
NGSPICE_GIT_URL="${NGSPICE_GIT_URL:-https://github.com/ngspice/ngspice.git}"
NGSPICE_GIT_REF="${NGSPICE_GIT_REF:-5314f2386530dcdff888e28e62dd18fd4892a9c0}"
USE_CUDA="${USE_CUDA:-1}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
BUILD_ROOT="${BUILD_ROOT:-$REPO_ROOT/build}"
PREFIX="${PREFIX:-$REPO_ROOT/install}"
JOBS="${JOBS:-$(nproc)}"
CC="${CC:-gcc}"
CXX="${CXX:-g++}"
BUILD_CLI="${BUILD_CLI:-1}"
BUILD_SHARED="${BUILD_SHARED:-1}"

if [ -z "${HOST_ARCH_FLAGS+x}" ]; then
  HOST_ARCH_FLAGS="-march=native"
fi

# Older GCC (< 11, e.g. RHEL/Rocky 8 GCC 8.5) does not recognize -march=x86-64-v3; fall back cleanly to -march=haswell
if [ "$HOST_ARCH_FLAGS" = "-march=x86-64-v3" ]; then
  if ! "$CC" -march=x86-64-v3 -x c /dev/null -c -o /dev/null >/dev/null 2>&1; then
    echo "Note: $CC does not support -march=x86-64-v3; falling back to -march=haswell (AVX2+FMA)."
    HOST_ARCH_FLAGS="-march=haswell"
  fi
fi

if [ "$BUILD_CLI" = "0" ] && [ "$BUILD_SHARED" = "0" ]; then
  echo "ERROR: Both BUILD_CLI=0 and BUILD_SHARED=0; nothing to build." >&2
  exit 1
fi

CUDSS_ROOT="${CUDSS_ROOT:-}"
CUDA_INCDIR=""
CUDA_LIBDIR=""
NVCC_BIN="${NVCC_BIN:-}"

if [ "$USE_CUDA" != "0" ]; then
  # Auto-detect CUDSS_ROOT from active python environment if not explicitly set
  if [ -z "$CUDSS_ROOT" ]; then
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

  if [ -z "$CUDSS_ROOT" ] || [ ! -f "$CUDSS_ROOT/include/cudss.h" ]; then
    echo "ERROR: cudss.h not found. Set CUDSS_ROOT or install via: pip install nvidia-cudss-cu13 (or set USE_CUDA=0 for CPU-only)." >&2
    exit 1
  fi

  # Resolve CUDA include & lib dirs across classic and modular targets/<arch>-linux layouts
  ARCH_TARGET="$(uname -m)-linux"
  for cand in "$CUDA_HOME/include" "$CUDA_HOME/targets/$ARCH_TARGET/include" "$CUDA_HOME/targets/sbsa-linux/include" "$CUDSS_ROOT/include"; do
    if [ -f "$cand/cuda_runtime.h" ]; then
      CUDA_INCDIR="$cand"
      break
    fi
  done
  for cand in "$CUDA_HOME/lib64" "$CUDA_HOME/targets/$ARCH_TARGET/lib" "$CUDA_HOME/targets/sbsa-linux/lib" "$CUDA_HOME/lib" "$CUDSS_ROOT/lib"; do
    if [ -d "$cand" ] && ls "$cand"/libcudart.so* >/dev/null 2>&1; then
      CUDA_LIBDIR="$cand"
      break
    fi
  done
  if [ -z "$CUDA_INCDIR" ] || [ -z "$CUDA_LIBDIR" ]; then
    echo "ERROR: Could not locate cuda_runtime.h / libcudart.so under CUDA_HOME=$CUDA_HOME." >&2
    exit 1
  fi

  if [ -z "$NVCC_BIN" ]; then
    for cand in "$CUDA_HOME/bin/nvcc" "$CUDSS_ROOT/bin/nvcc" "$(command -v nvcc 2>/dev/null || true)"; do
      if [ -n "$cand" ] && [ -x "$cand" ]; then
        NVCC_BIN="$cand"
        break
      fi
    done
  fi
  if [ -z "$NVCC_BIN" ] || [ ! -x "$NVCC_BIN" ]; then
    echo "ERROR: nvcc not found (checked $CUDA_HOME/bin/nvcc, $CUDSS_ROOT/bin/nvcc, PATH). Set CUDA_HOME or NVCC_BIN." >&2
    exit 1
  fi
fi

echo "=== ngspice-cuda build configuration ==="
echo "  NGSPICE_VER     : $NGSPICE_VER"
echo "  USE_CUDA        : $USE_CUDA"
echo "  CC / CXX        : $CC / $CXX"
echo "  HOST_ARCH_FLAGS : $HOST_ARCH_FLAGS"
if [ "$USE_CUDA" != "0" ]; then
  echo "  CUDA_HOME       : $CUDA_HOME (inc=$CUDA_INCDIR, lib=$CUDA_LIBDIR)"
  echo "  CUDSS_ROOT      : $CUDSS_ROOT"
  echo "  NVCC            : $NVCC_BIN"
fi
echo "  PREFIX          : $PREFIX"
echo "  BUILD_CLI       : $BUILD_CLI"
echo "  BUILD_SHARED    : $BUILD_SHARED"
echo "  JOBS            : $JOBS"

mkdir -p "$BUILD_ROOT"
cd "$BUILD_ROOT"

# Clean prior build trees and cached helper objects so incremental reruns never go stale
rm -rf "ngspice-${NGSPICE_VER}" "build_obj" "build_shared" "cudss_link" "$BUILD_ROOT"/*.o

if [ "$NGSPICE_VER" = "pre-master-48" ]; then
  PATCH_FILE="$REPO_ROOT/patches/ngspice-pre-master-48-cuda-cudss.patch"
  for tool in git autoconf automake libtoolize bison flex; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo "ERROR: $tool is required when NGSPICE_VER=pre-master-48." >&2
      exit 1
    fi
  done
  AC_VER="$(autoconf --version 2>/dev/null | head -n 1 | grep -oE '[0-9]+\.[0-9]+' | head -n 1 || true)"
  if [ -z "$AC_VER" ] || ! awk -v v="$AC_VER" 'BEGIN{ split(v,a,"."); exit !(a[1] > 2 || (a[1] == 2 && a[2] >= 70)) }'; then
    echo "ERROR: NGSPICE_VER=pre-master-48 requires autoconf >= 2.70 (found ${AC_VER:-unknown})." >&2
    echo "       Upgrade autoconf (e.g. Ubuntu 22.04+/24.04) or use the default NGSPICE_VER=47." >&2
    exit 1
  fi
  echo "Fetching upstream ngspice pre-master-48 ($NGSPICE_GIT_REF)..."
  mkdir -p "ngspice-${NGSPICE_VER}"
  cd "ngspice-${NGSPICE_VER}"
  git init -q
  git remote add origin "$NGSPICE_GIT_URL"
  git fetch --depth 1 origin "$NGSPICE_GIT_REF"
  git checkout -q FETCH_HEAD
else
  PATCH_FILE="$REPO_ROOT/patches/ngspice-${NGSPICE_VER}-cuda-cudss.patch"
  TARBALL="ngspice-${NGSPICE_VER}.tar.gz"
  if [ ! -f "$TARBALL" ]; then
    echo "Downloading ngspice-${NGSPICE_VER}..."
    curl -fSL --retry 5 --retry-delay 3 --retry-all-errors -o "$TARBALL" \
      "https://sourceforge.net/projects/ngspice/files/ng-spice-rework/${NGSPICE_VER}/${TARBALL}/download"
  fi
  tar -xzf "$TARBALL"
  cd "ngspice-${NGSPICE_VER}"
fi

mkdir -p "$BUILD_ROOT/cudss_link"
EXTRA_LIBS=""
CUDA_OBJS=""
EXTRA_RPATH=""
COMMON_CPPFLAGS=""
COMMON_LDFLAGS=""
COMMON_LIBS=""

echo "Applying ngspice-cuda patch ($(basename "$PATCH_FILE"))..."
patch -p1 < "$PATCH_FILE"

if [ "$NGSPICE_VER" = "pre-master-48" ] && [ ! -x "./configure" ]; then
  echo "Running ./autogen.sh for pre-master-48..."
  ./autogen.sh
fi

if [ "$USE_CUDA" != "0" ]; then
  # Create local libcudss.so symlink if distribution ships only libcudss.so.1 / .so.0
  CUDSS_SO="$(ls "$CUDSS_ROOT/lib"/libcudss.so* 2>/dev/null | head -n 1 || true)"
  if [ -z "$CUDSS_SO" ]; then
    echo "ERROR: libcudss.so* not found under $CUDSS_ROOT/lib" >&2
    exit 1
  fi
  ln -sf "$CUDSS_SO" "$BUILD_ROOT/cudss_link/libcudss.so"
  if [ ! -e "$CUDA_LIBDIR/libcudart.so" ]; then
    CUDART_SO="$(ls "$CUDA_LIBDIR"/libcudart.so* "$CUDSS_ROOT/lib"/libcudart.so* 2>/dev/null | head -n 1 || true)"
    if [ -n "$CUDART_SO" ]; then
      ln -sf "$CUDART_SO" "$BUILD_ROOT/cudss_link/libcudart.so"
    fi
  fi

  # Copy standalone headers shipped by ngspice-cuda
  cp -f "$REPO_ROOT/src/"*.h src/maths/KLU/

  if ls "$REPO_ROOT/src/"*.cu >/dev/null 2>&1; then
    PORTABLE_ARCH_FLAGS="-gencode arch=compute_70,code=sm_70 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90"
    if [ -n "${CUDA_ARCH:-}" ]; then
      NVCC_ARCH_FLAGS=""
      IFS=',; ' read -r -a _archs <<< "$CUDA_ARCH"
      for _a in "${_archs[@]}"; do
        [ -z "$_a" ] && continue
        _num="${_a#sm_}"
        _num="${_num#compute_}"
        case "$_num" in
          [0-9][0-9]|[0-9][0-9][0-9]) NVCC_ARCH_FLAGS="$NVCC_ARCH_FLAGS -gencode arch=compute_${_num},code=sm_${_num}" ;;
          *) NVCC_ARCH_FLAGS="$NVCC_ARCH_FLAGS -arch=${_a}" ;;
        esac
      done
    elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && \
         "$NVCC_BIN" -arch=native -x cu /dev/null -c -o /dev/null >/dev/null 2>&1; then
      NVCC_ARCH_FLAGS="-arch=native"
    else
      # Portable multi-arch PTX/SASS fallback (Volta sm_70 through Hopper/Blackwell PTX)
      NVCC_ARCH_FLAGS="$PORTABLE_ARCH_FLAGS"
    fi
    echo "Compiling CUDA helper kernels ($NVCC_ARCH_FLAGS)..."
    for cu in "$REPO_ROOT/src/"*.cu; do
      obj="$BUILD_ROOT/$(basename "${cu%.cu}").o"
      "$NVCC_BIN" -O3 -std=c++17 $NVCC_ARCH_FLAGS -Xcompiler -fPIC \
        -I"$CUDA_INCDIR" -I"$CUDSS_ROOT/include" -c "$cu" -o "$obj"
      CUDA_OBJS="$CUDA_OBJS $obj"
    done
    ar rcs "$BUILD_ROOT/cudss_link/libcudss_t1_kern.a" $CUDA_OBJS
    EXTRA_LIBS="-lcudss_t1_kern"
  fi

  # Include sibling PyPI nvidia wheel lib dirs (cublas/cuda_nvrtc for nvidia-cudss-cu12 split wheels)
  NVIDIA_PARENT="$(dirname "$CUDSS_ROOT")"
  for sublib in cublas/lib cuda_nvrtc/lib cuda_runtime/lib; do
    if [ -d "$NVIDIA_PARENT/$sublib" ]; then
      EXTRA_RPATH="$EXTRA_RPATH -L$NVIDIA_PARENT/$sublib -Wl,-rpath,$NVIDIA_PARENT/$sublib -Wl,-rpath-link,$NVIDIA_PARENT/$sublib"
    fi
  done

  COMMON_CPPFLAGS="-DNGSPICE_CUDSS -I$CUDA_INCDIR -I$CUDSS_ROOT/include"
  COMMON_LDFLAGS="-L$BUILD_ROOT/cudss_link -L$CUDSS_ROOT/lib -L$CUDA_LIBDIR -Wl,--enable-new-dtags -Wl,-rpath,$CUDSS_ROOT/lib -Wl,-rpath,$CUDA_LIBDIR -Wl,-rpath-link,$CUDSS_ROOT/lib -Wl,-rpath-link,$CUDA_LIBDIR $EXTRA_RPATH"
  COMMON_LIBS="-lcudss -lcudart -lstdc++"
fi

COMMON_CONFIGURE_FLAGS=(
  --prefix="$PREFIX"
  --enable-klu
  --enable-openmp
  --enable-osdi
  --enable-xspice
  --enable-cider
  --disable-debug
  --without-x
  --without-readline
)

compile_b4v5_simd8() {
  local cfg_inc_dir="$1"
  local out_obj="$2"
  if [ "$USE_CUDA" != "0" ] && [ -f "$REPO_ROOT/src/b4v5_simd8.cpp" ]; then
    # Always build pure AVX512F+FMA path with runtime CPUID dispatch (safe on non-AVX-512 CPUs)
    local SIMD_FLAGS="-O3 -std=c++14 $HOST_ARCH_FLAGS -fopenmp -fPIC"
    if "$CXX" -mavx512f -mfma -x c++ /dev/null -c -o /dev/null >/dev/null 2>&1; then
      SIMD_FLAGS="$SIMD_FLAGS -mavx512f -mfma"
    fi
    echo "Compiling Tier L1-B2 BSIM4v5 SIMD8 engine ($(basename "$out_obj"): $CXX $SIMD_FLAGS)..."
    "$CXX" $SIMD_FLAGS -DHAVE_CONFIG_H -DUSE_OMP -DNGSPICE_CUDSS \
      -I"$cfg_inc_dir" \
      -I"$BUILD_ROOT/ngspice-${NGSPICE_VER}/src/include" \
      -I"$BUILD_ROOT/ngspice-${NGSPICE_VER}/src/spicelib/devices/bsim4v5" \
      -c "$REPO_ROOT/src/b4v5_simd8.cpp" -o "$out_obj"
  fi
}

# 1. Standalone CLI executable ($PREFIX/bin/ngspice)
if [ "$BUILD_CLI" != "0" ]; then
  echo "=== Configuring & building standalone CLI (bin/ngspice) ==="
  mkdir -p "$BUILD_ROOT/build_obj"
  cd "$BUILD_ROOT/build_obj"
  CC="$CC" CXX="$CXX" "$BUILD_ROOT/ngspice-${NGSPICE_VER}/configure" \
    "${COMMON_CONFIGURE_FLAGS[@]}" \
    CFLAGS="-O3 $HOST_ARCH_FLAGS" \
    CPPFLAGS="$COMMON_CPPFLAGS" \
    LDFLAGS="$COMMON_LDFLAGS" \
    LIBS="$EXTRA_LIBS $COMMON_LIBS"
  compile_b4v5_simd8 "$BUILD_ROOT/build_obj/src/include" "$BUILD_ROOT/b4v5_simd8_cli.o"
  if [ -f "$BUILD_ROOT/b4v5_simd8_cli.o" ]; then
    ar rcs "$BUILD_ROOT/cudss_link/libcudss_t1_kern.a" "$BUILD_ROOT/b4v5_simd8_cli.o"
  fi
  make -j"$JOBS"
  make install
fi

# 2. Shared library ($PREFIX/lib/libngspice.so) for pyngspice-cuda / C API
if [ "$BUILD_SHARED" != "0" ]; then
  echo "=== Configuring & building shared library (lib/libngspice.so) ==="
  mkdir -p "$BUILD_ROOT/build_shared"
  cd "$BUILD_ROOT/build_shared"
  CC="$CC" CXX="$CXX" "$BUILD_ROOT/ngspice-${NGSPICE_VER}/configure" \
    "${COMMON_CONFIGURE_FLAGS[@]}" \
    --with-ngshared \
    CFLAGS="-O3 $HOST_ARCH_FLAGS -fPIC" \
    CPPFLAGS="$COMMON_CPPFLAGS" \
    LDFLAGS="$COMMON_LDFLAGS" \
    LIBS="$COMMON_LIBS"
  compile_b4v5_simd8 "$BUILD_ROOT/build_shared/src/include" "$BUILD_ROOT/b4v5_simd8_shared.o"

  # Embed -fPIC CUDA/SIMD8 objects ONLY into libngspice.la (never into XSPICE .cm modules)
  # so libtool produces a clean self-contained libngspice.so with zero static-archive warnings.
  # Append -Wl,--no-as-needed -Wl,-lstdc++ -Wl,--as-needed AFTER -Wl,*.o so Debian/Ubuntu
  # libtool's --as-needed reordering cannot drop libstdc++.so.6 when C++ objects arrive via -Wl.
  SHARED_OBJ_LDFLAGS=""
  for obj in $CUDA_OBJS "$BUILD_ROOT/b4v5_simd8_shared.o"; do
    if [ -f "$obj" ]; then
      SHARED_OBJ_LDFLAGS="$SHARED_OBJ_LDFLAGS -Wl,$obj"
    fi
  done
  if [ -n "$SHARED_OBJ_LDFLAGS" ]; then
    printf '\nlibngspice_la_LDFLAGS += %s -Wl,--no-as-needed -Wl,-lstdc++ -Wl,--as-needed\n' "$SHARED_OBJ_LDFLAGS" >> "$BUILD_ROOT/build_shared/src/Makefile"
  fi
  make -j"$JOBS"
  make install
fi

echo ""
echo "=== Build complete! ==="
[ "$BUILD_CLI" != "0" ] && echo "CLI Binary : $PREFIX/bin/ngspice"
[ "$BUILD_SHARED" != "0" ] && echo "Shared Lib : $PREFIX/lib/libngspice.so"
if [ "$USE_CUDA" != "0" ]; then
  echo "Test CLI   : NGSPICE_CUDSS=1 NGSPICE_CUDSS_VERBOSE=1 $PREFIX/bin/ngspice --version"
else
  echo "Test CLI   : $PREFIX/bin/ngspice --version"
fi
echo "Test Python: PYTHONPATH=$REPO_ROOT/python python3 -c 'import pyngspice_cuda; print(pyngspice_cuda.__file__)'"
