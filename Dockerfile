# Build Stage
#
# CUDA version: 12.9 is the newest toolkit that still builds for Pascal
# (compute capability 6.1, the GTX 1060 in production). CUDA 13 drops sm_61:
# do not move to 13.x while production runs on Pascal (Dependabot ignores it).
#
# The host driver must support the toolkit: 12.9 needs driver >= 575
# (green-house runs 580). The old 12.2 cap (PR #63) came from the previous
# 535 driver: with a toolkit newer than the driver, the CUDA runtime tries
# forward compatibility, which consumer GPUs do not support:
#   ggml_cuda_init: failed to initialize CUDA:
#   forward compatibility was attempted on non supported HW
# That error means the host driver is too old for this image.
#
FROM nvidia/cuda:12.9.2-devel-ubuntu22.04 AS builder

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
    touch src/whisper/VadGate.cpp \
          src/whisper/SpeechSegmenter.cpp \
          src/whisper/ChunkDecoder.cpp \
          src/whisper/TranscriptionPipeline.cpp \
          src/server.cpp \
          src/server/SessionHandler.cpp \
          src/server/StreamingSession.cpp \
          src/server/AuthManager.cpp \
          src/server/ConnectionLimiter.cpp \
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
# Same CUDA version as the build stage (see the note there).
FROM nvidia/cuda:12.9.2-runtime-ubuntu22.04 AS runtime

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

# /app/usage-data: mount point of the usage store (USAGE_DATA_DIR); a named volume copies this ownership.
RUN mkdir -p /app/models /app/usage-data && chown -R appuser:appuser /app
USER appuser

EXPOSE 8003

CMD ["./fogar-transcriber"]
