# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

fogar-transcriber: real-time audio transcription microservice in C++17 using OpenAI Whisper (`whisper.cpp`). Clients stream raw PCM float32 audio over WebSocket (WS or WSS, protocol 2), receiving confirmed `segment`s, provisional `partial`s and one `final` per utterance as JSON. It can also serve, on the same port and off by default (`ENABLE_HTTP_API=true`), an OpenAI-compatible file endpoint, `POST /v1/audio/transcriptions`, and a streaming upload, `POST /v1/audio/stream` (`src/server/handlers/HandleStream.h`): the same pipeline fed from a chunked body, the whole text in the response. `SessionHandler` reads the request header first and only then decides between a WebSocket session, a streamed body or a normal route. `src/server/SessionOptions.h` holds the options and pipeline construction both entries share.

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
./build/tests/unit_tests --gtest_filter=PipelineTest.*
```

Tests that load a real model look for it in `third_party/whisper.cpp/models/` and `GTEST_SKIP()` when it is missing (CI downloads no models, so it skips them):
- `ggml-small.bin` — `test_model_cache.cpp`, `test_handle_transcribe.cpp`
- `ggml-base.bin` — real-model tests in `test_streaming_session.cpp` and `test_transcription_pipeline.cpp`
- `ggml-silero-v5.1.2.bin` (Silero VAD) — `test_vad_gate.cpp`, `test_handle_transcribe.cpp` and the real-VAD tests in `test_speech_segmenter.cpp`, `test_streaming_session.cpp` and `test_transcription_pipeline.cpp`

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
    --max-sessions-per-token 64 --max-queued-audio-sec 120 \
    --vad-model third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin

# Generate self-signed certs
./scripts/generate_certs.sh
```

Auth is a single static `AUTH_TOKEN` / `--auth-token`; empty disables auth. Any `AUTH_API_*` environment variable makes the server refuse to start (the external auth API was removed).

Secure defaults (v3.0.0), all enforced in code and covered by tests:
- Binds to `127.0.0.1` by default. On a non-loopback bind the server refuses to start without `AUTH_TOKEN` unless `ALLOW_NO_AUTH=true` / `--allow-no-auth`. A token shorter than 32 characters is always refused (`AuthManager::startupError`).
- HTTP routes come from `server/Routes.cpp`: `/health` and `/ready` always (fogar-gateway polls `/ready`; 503 `busy` only when the global audio queue is at `MAX_QUEUED_AUDIO_SEC`, i.e. when a new session would get `QUEUE_FULL`, not when the inference slots are taken), `/metrics` unless `ENABLE_METRICS=false`, `POST /v1/audio/transcriptions` only with `ENABLE_HTTP_API=true` (it feeds client files to FFmpeg).
- WebSocket: messages over 1 MB are rejected by Beast while reading; a valid `start` must arrive within `AUTH_TIMEOUT_SEC` (10); one utterance holds at most `MAX_SESSION_SEC` (1800) of audio, then `UTTERANCE_TOO_LONG` closes the connection.
- Never log client-controlled values (tokens, transcripts, the `type` field): log lengths, ids or fixed text.

### Silero VAD (always on)

Two uses of whisper.cpp's public Silero VAD API (`whisper_vad_*`), both needing `--vad-model`. No env-var override — configure via CLI flags only (see `--vad-*` in `--help`) or `docker-compose.yml`'s `command:`.
- **WebSocket:** `SpeechSegmenter` runs Silero frame by frame (`SileroFrameVad`) to cut chunks at pauses. Only `--vad-threshold` is configurable; the cutting rules are fixed in `SpeechSegmenter::Config`.
- **HTTP (`POST /v1/audio/transcriptions`):** `VadGate` (`src/whisper/VadGate.h`/`.cpp`, factory `VadGate::create()`, called from `HandleTranscribe::handle()`) trims silences ≥ `--vad-min-silence-ms` before inference. `--vad-min-speech-ms`, `--vad-min-silence-ms`, `--vad-max-speech-s`, `--vad-speech-pad-ms` and `--vad-samples-overlap` affect **only** this path (and `--vad-threshold` also applies here).

This is distinct from `--whisper-no-speech-thold`, which only tunes Whisper's internal no-speech heuristic and is not real silence detection.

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
Pipeline: `SpeechSegmenter` → `TranscriptionPipeline` → `ChunkDecoder`.
- `SpeechSegmenter`: cuts the 16 kHz float32 stream into chunks with Silero VAD (`FrameVad`, `SileroFrameVad`). Cuts at a pause ≥ 400 ms after ≥ 1 s of speech (or ≥ 1.5 s after any speech), and forces a cut at 20 s, with or without partials (shorter chunks made Whisper drop words at their edges). Ends an utterance by itself on endpointing (opt-in) or after 60 s without speech. Not thread-safe; one per session.
- `TranscriptionPipeline`: transport-independent. `feed()` runs the segmenter and queues closed chunks, `commit()` ends the utterance. One worker thread decodes each chunk once, in order, and calls back `onSegment` / `onPartial` / `onFinal` / `onBusy`. Partials only run with the queue empty, a free inference slot and no chunk of any session waiting or decoding (`InferenceLimiter::confirmedPending()`), and an in-flight partial is aborted (whisper's abort callbacks) as soon as a chunk or commit arrives or another session's chunk needs the GPU; chunks and finals are never aborted. The priority is process-wide on purpose: while any session's chunk waits for or uses the GPU, partials of all sessions pause, so a `/v1/audio/stream` upload with a backlog (or several people dictating at once) pauses every WebSocket session's partials until it catches up. A refused or aborted partial does not use up its 1 s interval. `queuedAudioSeconds()` drives back-pressure (pause above 20 s, resume below 10 s).
- `ChunkDecoder` / `WhisperChunkDecoder`: one `whisper_full_with_state()` call per chunk, with the tail of the utterance text as prompt. It owns no `whisper_state`: each `decode()` borrows one from the model's `WhisperStatePool` and gives it back.
- `ModelCache` (shared model context with TTL unload), `InferenceLimiter` (concurrent decode cap), `VadGate` (Silero, HTTP path only)
- `WhisperStatePool` (`src/whisper/StatePool.h`): the model's whisper states, one per inference slot (`--max-concurrent-inference`, via `ModelCache::configure`), created on first use and freed with the model, before `whisper_free`. No session or request owns a state: a decode (WebSocket chunk or partial, `/v1/audio/stream`, `POST /v1/audio/transcriptions`) borrows one only while it holds an `InferenceLimiter` slot, for `whisper_full_with_state()` plus reading its results, so VRAM is the model plus at most N states (~236 MiB each for large-v3-turbo, ~357 MiB after a beam search) however many connections are open. A borrowed state comes with the previous user's text context cleared, so it decodes exactly like a fresh one; a state whisper freed (rc -7) is forgotten and replaced on the next borrow.

**Tier 2 — WebSocket / HTTP Server** (`src/server/`)
- `server.cpp`: entry point, parses CLI/env, runs the ASIO accept loop, spawns one thread per connection
- `StreamingSession<Stream>`: template class handling WebSocket framing and session lifecycle
  - Validates `protocol: 2` and the token in the JSON `start` message (when auth is enabled), builds the pipeline, then feeds incoming binary audio to it. A protocol 1 `config` message is rejected with `PROTOCOL_UNSUPPORTED`
  - Threads: the read thread parses messages and feeds audio (never waits for inference); the pipeline's worker thread decodes and writes `segment` / `partial` / `final` / `status`; a watchdog thread enforces the idle and auth deadlines and a 10 s deadline on every write, and never writes (a client that stops reading cannot stall it); `flow_control` resume goes out from the read thread with the next accepted frame
  - Sends `segment`, `partial` and `final` messages, plus `status`, `warning` and `flow_control`
- `HttpRouter` + `Routes.cpp` + `handlers/`: `/health`, `/ready`, `/metrics` (switchable), `POST /v1/audio/transcriptions` (opt-in)
- `AuthManager`: constant-time token comparison to resist timing attacks
- `ConnectionLimiter` + `ConnectionGuard` (RAII): open-socket cap, per-IP cap on connections that have not authenticated yet (plain HTTP requests give it back once read), and per-token session cap taken on a valid `start`. The GPU is protected by `MAX_QUEUED_AUDIO_SEC` (all sessions' queued audio, `InferenceStats::queuedAudioSeconds()`), not by connections
- `ServerConfig`: plain struct aggregating all runtime configuration

### WebSocket Protocol

Full reference: `clients/API_GUIDE.md`.

1. Client connects (WS or WSS)
2. Client sends `{"type":"start","protocol":2,"language":"en","token":"TOKEN"}` (`token` only when auth is enabled; optional `partials`, `prompt`, `endpointing`, `text_mode` (`clean` | `literal`; `null` is rejected on purpose), `subject`, `data_consent`; server answers `ready`)
3. Client streams binary frames: raw PCM float32 little-endian, 16 kHz, mono (int16 is not accepted)
4. Server sends `segment` (confirmed, never changes) and, while a chunk is open, `partial` (provisional, replaced by the next `partial` or `segment`)
5. Client sends `{"type":"commit"}` to end the utterance → last `segment` and a `final` (`raw_text` = concatenation of the segments with the replacements applied, always present; `text` = `raw_text` after the text rules of `src/text/` in `text_mode` `clean` (default), equal to it in `literal`, so it may differ from the segments, which are never rewritten; in `clean` mode `text` is trimmed (no leading space), so a client joining finals must add its own space; `edits` = kinds of rule edits only, never whitespace; `applied_replacements` = rules applied to `raw_text`; `uncertain` = words of `text` with a low Whisper probability (`UNCERTAIN_P_THRESHOLD`, 0 = off; `[{start, end, p, suggestion?}]`, offsets in Unicode code points; marks only, never changes `text`, and a word the rules or replacements rewrote loses its flag); optional punctuation for long, almost bare Spanish finals, `PUNCTUATION_PORT` (`src/server/PunctuationClient.h` and the Python service in `punctuation/`), off by default: marks and capitals only, the rules' text on any failure; an optional LLM pass, `TEXT_LLM_URL`, off by default and currently ignored (no client yet), will fall back to the rules' text on timeout or error; `reason` absent for a commit, else `endpointing`, `silence_timeout`, `gpu_timeout`, `decode_error`, `buffer_full`, `queue_full` or `invalid_audio` (a frame not made of whole float32 samples); `complete:false` means audio was lost). The connection stays open for the next utterance; the client ends the session by closing the WebSocket, and audio after the last commit is discarded

### Usage data (opt-in, off by default)

`src/data/UsageStore.{h,cpp}`, enabled by `USAGE_DATA_DIR` (the server refuses to start with it and no `USAGE_DATA_TOKEN`, or with an unusable directory). The gateway is the only identity: `start.subject` is its opaque HMAC (strictly 16-128 chars of `A-Za-z0-9_-`, `INVALID_CONFIG` otherwise; it is a path component only after that check). With `start.data_consent: true` **and** a subject **and** the store, `StreamingSession` writes one record per final with text (`raw_text`, `text`, edit kinds, vocabulary count, no audio, no vocabulary terms); `ready.config.data_collection` echoes whether it does. Files 0600 in dirs 0700, atomic, retention (`USAGE_DATA_RETENTION_DAYS`, purge at startup and hourly) and a size cap (`USAGE_DATA_MAX_BYTES`; dropped records only move `transcription_rejected_total{reason="usage_store_full"}`). An erase is final: `UsageStore` remembers when each subject was erased and refuses (`usage_store_erased`) the records of sessions that began before it. `GET`/`DELETE /v1/data/{subject}` (`HandleUsageData.h`, only `USAGE_DATA_TOKEN` opens them, never `AUTH_TOKEN`) export and erase. **Never** put the subject or any text in a log, an error message or a metrics label. `POST /v1/audio/stream` stores nothing.

### Linking — important

whisper.cpp builds **shared libraries by default** (`BUILD_SHARED_LIBS=ON`). The binary would then link against `.so` files with absolute paths into the build directory, which breaks deployment in Docker and when the binary is moved. Always build with **`-DBUILD_SHARED_LIBS=OFF`** so ggml/whisper are statically linked into the binary. The system libraries still needed at runtime are: `libssl3`, `libgomp1`, `libboost-system`, `libboost-thread`, `libstdc++6` and the FFmpeg libraries (`libavformat`, `libavcodec`, `libavutil`, `libswresample`).

### Key constraints
- `StreamingSession` is a **template** (`<Stream>`) to support both plain TCP (`tcp::socket`) and TLS (`ssl::stream<tcp::socket>`); implementation lives entirely in the `.h` file
- whisper.cpp is a **git submodule** at `third_party/whisper.cpp/`
- nlohmann/json and Google Test are fetched via CMake `FetchContent`
- Everything written in this repo (code, comments, logs, docs, commits) is in English
