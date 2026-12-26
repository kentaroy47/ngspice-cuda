# Multi-stage Dockerfile for ngspice-cuda (CLI + libngspice.so + pyngspice-cuda + cuDSS)
#
# Build (default portable Volta..Blackwell PTX/SASS + x86-64-v3):
#   docker build -t ngspice-cuda:1.4.0 .
#
# Build for a specific GPU arch (faster compile, e.g., Ampere=80, Ada=89, Hopper=90):
#   docker build --build-arg CUDA_ARCH=89 -t ngspice-cuda:1.4.0-sm89 .
#
# Native Blackwell (sm_120) SASS requires CUDA 12.8+ base images (default portable PTX
# also JIT-compiles automatically on Blackwell):
#   docker build \
#     --build-arg CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04 \
#     --build-arg CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04 \
#     --build-arg CUDA_ARCH=120 -t ngspice-cuda:1.4.0-sm120 .
#
# Run on GPU workstation:
#   docker run --rm --gpus all -v "$PWD:/work" -w /work ngspice-cuda:1.4.0 \
#     ngspice -b your_pex_deck.cir
#
# Run on HPC clusters (Slurm / LSF via Apptainer / Singularity):
#   apptainer build ngspice-cuda.sif docker-daemon://ngspice-cuda:1.4.0
#   apptainer exec --nv --cleanenv ngspice-cuda.sif ngspice -b your_pex_deck.cir

ARG CUDA_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04
FROM ${CUDA_IMAGE} AS builder

ARG NGSPICE_VER=pre-master-48
ARG CUDA_ARCH=""
ARG HOST_ARCH_FLAGS="-march=x86-64-v3"
ARG JOBS=8

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc g++ make patch curl tar git autoconf automake libtool bison flex ca-certificates \
      python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/cudss_venv && \
    /opt/cudss_venv/bin/pip install --no-cache-dir nvidia-cudss-cu12 setuptools wheel

WORKDIR /src/ngspice-cuda
COPY patches/ patches/
COPY src/ src/
COPY scripts/ scripts/
COPY python/ python/
COPY pyproject.toml LICENSE README.md ./

RUN PATH="/opt/cudss_venv/bin:$PATH" \
    NGSPICE_VER="${NGSPICE_VER}" \
    CUDA_HOME=/usr/local/cuda \
    CUDA_ARCH="${CUDA_ARCH}" \
    HOST_ARCH_FLAGS="${HOST_ARCH_FLAGS}" \
    PREFIX=/opt/ngspice-cuda \
    BUILD_CLI=1 \
    BUILD_SHARED=1 \
    JOBS="${JOBS}" \
    ./scripts/build_ngspice_cuda.sh && \
    /opt/cudss_venv/bin/pip wheel --no-deps --no-build-isolation -w /opt/wheels . && \
    rm -rf /src/ngspice-cuda/build

# ---- Slim runtime image ----
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.6.3-runtime-ubuntu24.04
FROM ${CUDA_RUNTIME_IMAGE} AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libstdc++6 python3 python3-pip python3-numpy ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/ngspice-cuda /opt/ngspice-cuda
COPY --from=builder /opt/cudss_venv /opt/cudss_venv
COPY --from=builder /opt/wheels /tmp/wheels
COPY bench/ /opt/ngspice-cuda/bench/
COPY scripts/ngspice_cuda_batch.py /opt/ngspice-cuda/scripts/ngspice_cuda_batch.py
RUN ln -sf /opt/ngspice-cuda/scripts/ngspice_cuda_batch.py /opt/ngspice-cuda/bin/ngspice_cuda_batch.py && \
    chmod +x /opt/ngspice-cuda/scripts/ngspice_cuda_batch.py

# Install pyngspice-cuda into system site-packages (survives custom PYTHONPATH) and
# register dynamic library paths via ldconfig (survives Apptainer --cleanenv)
RUN pip3 install --no-cache-dir --break-system-packages --no-deps /tmp/wheels/*.whl && \
    rm -rf /tmp/wheels && \
    { \
      echo "/opt/ngspice-cuda/lib"; \
      find /opt/cudss_venv -type d -path "*/nvidia/*/lib"; \
      echo "/usr/local/cuda/lib64"; \
    } | sort -u > /etc/ld.so.conf.d/ngspice-cuda.conf && \
    ldconfig

ENV PATH="/opt/ngspice-cuda/bin:${PATH}" \
    NGSPICE_LIB="/opt/ngspice-cuda/lib/libngspice.so" \
    NGSPICE_CUDSS=1 \
    NGSPICE_CUDSS_PRESET=moderate

# Build-time smoke verification (CPU fallback mode works without GPU during docker build)
RUN NGSPICE_CUDSS=0 ngspice --version && \
    MODE=cpu python3 /opt/ngspice-cuda/bench/test_pyngspice.py && \
    MODE=cpu python3 /opt/ngspice-cuda/bench/test_trannoise.py && \
    NGSPICE_BIN=/opt/ngspice-cuda/bin/ngspice MODE=cpu python3 /opt/ngspice-cuda/bench/test_v13.py && \
    NGSPICE_BIN=/opt/ngspice-cuda/bin/ngspice MODE=cpu python3 /opt/ngspice-cuda/bench/test_v14.py

WORKDIR /work
CMD ["ngspice", "--version"]
