# Build Stage
#
# ⚠️  CUDA COMPATIBILITY WARNING — DO NOT UPGRADE TO 12.3+ ⚠️
#
# This Dockerfile deliberately uses CUDA 12.2. It is the last NVIDIA toolkit
# version compatible with Pascal-architecture GPUs (compute capability 6.1).
#
# Affected GPUs: GTX 1060, GTX 1050 Ti, Tesla P4/P40/P100, Quadro Pxxxx, etc.
#
# Starting with CUDA 12.3, NVIDIA introduced "forward compatibility" support that
# requires GPUs with compute capability ≥9.0 (Ampere or newer). Pascal GPUs are
# not compatible and fail with:
#
#   ggml_cuda_init: failed to initialize CUDA:
#   forward compatibility was attempted on non supported HW
#
# More information:
#   - Original PR: https://github.com/fogarhome/fogar-transcriber/pull/63
#   - NVIDIA CUDA 12.2 Release Notes: Pascal compatible
#   - NVIDIA CUDA 12.3+ Release Notes: requires Ampere or newer
#
# NOTE: Dependabot is configured to IGNORE nvidia/cuda. If you need to upgrade
# for any reason, check compatibility first at:
#   https://github.com/fogarhome/fogar-transcriber/pull/63
#
FROM nvidia/cuda:12.2.0-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    libboost-all-dev \
    libssl-dev \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavutil-dev \
    libswresample-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CUDA driver stubs needed to link libggml-cuda
ENV LIBRARY_PATH="/usr/local/cuda/lib64/stubs:${LIBRARY_PATH}"

# ── Stage A: whisper.cpp + external dependencies ───────────────────────────
# This layer is only invalidated when third_party/ or CMakeLists.txt changes.
# Configure with BUILD_SERVER=ON so FetchContent downloads nlohmann/json
# here (cmake does not check that .cpp files exist at configure time, only at
# build time). Boost and OpenSSL are already installed above, so find_package
# succeeds.
COPY third_party/ third_party/
COPY CMakeLists.txt .
# CMake checks that sources exist at configure time; create empty stubs so
# configuration passes without src/ yet (they are overwritten later).
RUN mkdir -p src/whisper src/server src/server/handlers src/audio && \
    touch src/whisper/StreamingWhisperEngine.cpp \
          src/whisper/VadGate.cpp \
          src/whisper/SpeechSegmenter.cpp \
          src/whisper/ChunkDecoder.cpp \
          src/whisper/TranscriptionPipeline.cpp \
          src/server.cpp \
          src/server/SessionHandler.cpp \
          src/server/StreamingSession.cpp \
          src/server/AuthManager.cpp \
          src/server/ConnectionLimiter.cpp \
          src/server/TrustedProxyResolver.cpp \
          src/server/ConnectionGuard.cpp \
          src/audio/AudioDecoder.cpp \
          src/server/MultipartParser.cpp \
          src/server/HttpRouter.cpp \
          src/server/Routes.cpp \
          src/server/handlers/HandleHealth.cpp \
          src/server/handlers/HandleReady.cpp \
          src/server/handlers/HandleMetrics.cpp \
          src/server/handlers/HandleTranscribe.cpp
RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SERVER=ON \
    -DBUILD_TESTS=OFF \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=1 \
    -DCMAKE_CUDA_ARCHITECTURES=61

# Build whisper + ggml (includes the CUDA kernels — the slow part).
RUN cmake --build build --target whisper -j2

# ── Stage B: server code ───────────────────────────────────────────────────
# Only invalidated when src/ changes.
# cmake detects that whisper/ggml are already built and skips them.
COPY src/ src/
RUN cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SERVER=ON \
    -DBUILD_TESTS=OFF \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_CUDA=1
RUN cmake --build build --target fogar-transcriber -j2

# Runtime Stage
# ⚠️  Same CUDA compatibility warning as in the Build Stage (above).
# Always use nvidia/cuda:12.2.0-runtime-ubuntu22.04 — do NOT upgrade.
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

# Essential runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libboost-system1.74.0 \
    libboost-thread1.74.0 \
    libssl3 \
    libgomp1 \
    ca-certificates \
    libavformat58 \
    libavcodec58 \
    libavutil56 \
    libswresample3 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -ms /bin/bash appuser

WORKDIR /app

# Binary and helper scripts
COPY --from=builder /app/build/fogar-transcriber /app/fogar-transcriber
COPY scripts/generate_certs.sh /app/generate_certs.sh

RUN mkdir -p /app/models && chown -R appuser:appuser /app
USER appuser

EXPOSE 8003

CMD ["./fogar-transcriber"]
