# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

fogar-transcriber: real-time audio transcription microservice in C++17 using OpenAI Whisper (`whisper.cpp`). Clients stream raw PCM float32 audio over WebSocket (WS or WSS), receiving partial and final transcription results as JSON. It can also serve an OpenAI-compatible file endpoint, `POST /v1/audio/transcriptions`, on the same port (off by default, `ENABLE_HTTP_API=true`).

## Build Commands

```bash
# Full build (server + tests)
cmake -B build -DBUILD_TESTS=ON -DBUILD_SERVER=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)

# Server only (skip tests)
cmake -B build -DBUILD_TESTS=OFF -DBUILD_SERVER=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)

# With CUDA/GPU support
cmake -B build -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=1
cmake --build build -j$(nproc)

# Build and run all tests (tests only, no server)
./run_tests.sh

# Run the test binary manually
./build/tests/unit_tests

# Run a single suite / test
./build/tests/unit_tests --gtest_filter=StreamingWhisperEngineTest.*
```

Tests that load a real model look for it in `third_party/whisper.cpp/models/` and `GTEST_SKIP()` when it is missing (CI downloads no models, so it skips them):
- `ggml-small.bin` — `test_model_cache.cpp`, `test_streaming_whisper_engine.cpp`, `test_handle_transcribe.cpp`
- `ggml-base.bin` — two real-model tests in `test_streaming_session.cpp`
- `ggml-silero-v5.1.2.bin` (Silero VAD) — `test_vad_gate.cpp`, `test_handle_transcribe.cpp` and the VAD tests in `test_streaming_whisper_engine.cpp`

## Running the Server

```bash
# Download the Silero VAD model (required — silence gating is always on)
./third_party/whisper.cpp/models/download-vad-model.sh silero-v5.1.2

# Run the server (binary defaults: 127.0.0.1, port 9001, model ggml-small.bin)
./build/fogar-transcriber --model /path/to/ggml-base.bin
# Or with params (a non-loopback bind requires --auth-token or --allow-no-auth):
./build/fogar-transcriber \
    --model /path/to/ggml-base.bin \
    --bind 0.0.0.0 --port 8003 \
    --whisper-beam-size 5 --whisper-threads 4 \
    --auth-token "$(openssl rand -hex 32)" \
    --cert server.crt --key server.key \
    --max-connections 8 --max-connections-per-ip 2 \
    --vad-model third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin

# Generate self-signed certs
./scripts/generate_certs.sh
```

Auth is a single static `AUTH_TOKEN` / `--auth-token`; empty disables auth. Any `AUTH_API_*` environment variable makes the server refuse to start (the external auth API was removed).

Secure defaults (v3.0.0), all enforced in code and covered by tests:
- Binds to `127.0.0.1` by default. On a non-loopback bind the server refuses to start without `AUTH_TOKEN` unless `ALLOW_NO_AUTH=true` / `--allow-no-auth`. A token shorter than 32 characters is always refused (`AuthManager::startupError`).
- HTTP routes come from `server/Routes.cpp`: `/health` and `/ready` always (fogar-gateway polls `/ready`), `/metrics` unless `ENABLE_METRICS=false`, `POST /v1/audio/transcriptions` only with `ENABLE_HTTP_API=true` (it feeds client files to FFmpeg).
- WebSocket: messages over 1 MB are rejected by Beast while reading; a valid `config` must arrive within `AUTH_TIMEOUT_SEC` (10); sessions end after `MAX_SESSION_SEC` (1800) with `SESSION_TOO_LONG`.
- Never log client-controlled values (tokens, transcripts, the `type` field): log lengths, ids or fixed text.

### VAD silence gating (Silero, always on)

Runs whisper.cpp's public Silero VAD API (`whisper_vad_*`) in front of Whisper decoding, trimming silences ≥ `--vad-min-silence-ms` before inference. Implemented in `src/whisper/VadGate.h`/`.cpp` (factory: `VadGate::create()`), wired through both `StreamingWhisperEngine::setVadConfig()` (WebSocket path) and `HandleTranscribe::handle()` (HTTP path) — same `--vad-*` config applies to both. No env-var override — configure via CLI flags only (see `--vad-*` in `--help`) or `docker-compose.yml`'s `command:`. This is distinct from the per-session `vad_thold` client config and `--whisper-no-speech-thold`, which only tune Whisper's internal no-speech heuristic and are not real silence detection.

## Docker

```bash
# Build and start with GPU
docker-compose up --build

# Rebuild only
docker-compose build
```

Model files must be placed in `./models/` before starting (mounted to `/app/models/` in the container; `.env.example` sets `MODEL_PATH=/app/models/ggml-medium.bin`). Also place the Silero VAD model (`ggml-silero-v5.1.2.bin`) in `./models/` — `docker-compose.yml` passes `--vad-model /app/models/ggml-silero-v5.1.2.bin` explicitly since VAD flags have no env-var override. The Docker image (`fogar-transcriber:latest`), the container and the executable inside are all named `fogar-transcriber`. Hosts still running the old `jota-transcriber` container must `docker compose down` it before pulling the rename (see README, "Migrating from the old `jota-transcriber` container").

## Architecture

### Two-tier design

**Tier 1 — Transcription Engine** (`src/whisper/`)
- `StreamingWhisperEngine`: thread-safe wrapper around the whisper.cpp C API
- Keeps a PCM float32 buffer at 16 kHz (hard cap 30 s; incoming chunks are dropped once it holds 20 s — the high-water mark)
- Main entry points: `processAudioChunk(const std::vector<float>&)` (returns true when the chunk was dropped) and `transcribeSlidingWindow(bool force_commit)` (returns `committed_text` + `partial_text`)
- `ModelCache` (shared model context with TTL unload), `InferenceLimiter` (concurrent decode cap), `VadGate` (Silero)

**Tier 2 — WebSocket / HTTP Server** (`src/server/`)
- `server.cpp`: entry point, parses CLI/env, runs the ASIO accept loop, spawns one thread per connection
- `StreamingSession<Stream>`: template class handling WebSocket framing and session lifecycle
  - Validates the token in the JSON `config` message (when auth is enabled), then buffers incoming binary audio
  - A per-session `flushLoop` thread runs inference once ≥ `FLUSH_MIN_NEW_AUDIO_MS` (default 500 ms) of new audio has accumulated and the buffer holds ≥ 2 s (or after 400 ms of silence with unprocessed audio); it skips the cycle when the GPU is saturated
  - Sends `{"type":"transcription","text":"...","is_final":true/false}` responses, plus `status`, `warning` and `flow_control` messages
- `HttpRouter` + `Routes.cpp` + `handlers/`: `/health`, `/ready`, `/metrics` (switchable), `POST /v1/audio/transcriptions` (opt-in)
- `AuthManager`: constant-time token comparison to resist timing attacks
- `ConnectionLimiter` + `ConnectionGuard` (RAII): enforces global and per-IP connection caps
- `ServerConfig`: plain struct aggregating all runtime configuration

### WebSocket Protocol

Full reference: `clients/API_GUIDE.md`.

1. Client connects (WS or WSS)
2. Client sends JSON config: `{"type":"config","language":"en","token":"TOKEN"}` (`token` only when auth is enabled; server answers `ready`)
3. Client streams binary frames: raw PCM float32 little-endian, 16 kHz, mono (int16 is not accepted)
4. Server replies with partial transcriptions as audio accumulates
5. Client sends `{"type":"end"}` to signal end-of-stream → final transcription returned, then the server closes

### Linking — important

whisper.cpp builds **shared libraries by default** (`BUILD_SHARED_LIBS=ON`). The binary would then link against `.so` files with absolute paths into the build directory, which breaks deployment in Docker and when the binary is moved. Always build with **`-DBUILD_SHARED_LIBS=OFF`** so ggml/whisper are statically linked into the binary. The system libraries still needed at runtime are: `libssl3`, `libgomp1`, `libboost-system`, `libboost-thread`, `libstdc++6` and the FFmpeg libraries (`libavformat`, `libavcodec`, `libavutil`, `libswresample`).

### Key constraints
- `StreamingSession` is a **template** (`<Stream>`) to support both plain TCP (`tcp::socket`) and TLS (`ssl::stream<tcp::socket>`); implementation lives entirely in the `.h` file
- whisper.cpp is a **git submodule** at `third_party/whisper.cpp/`
- nlohmann/json and Google Test are fetched via CMake `FetchContent`
- Everything written in this repo (code, comments, logs, docs, commits) is in English
