![Status: Maintained](https://img.shields.io/badge/status-Maintained-2ea44f)

> **Role in the Fogar ecosystem:** streaming speech-to-text (STT) microservice for the Fogar gateway. Receives PCM Float32 audio over WebSocket (protocol 2) and emits segments, partials and finals. Receives `language` (and optionally `partials`, `prompt` and `endpointing`) from the gateway's per-client configuration.
>
> Part of [Fogar Home](https://github.com/fogarhome).

---

# fogar-transcriber

[![CI State](https://github.com/fogarhome/fogar-transcriber/actions/workflows/test.yml/badge.svg)](https://github.com/fogarhome/fogar-transcriber/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![C++ Standard](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/w/cpp/17)
[![CUDA Support](https://img.shields.io/badge/CUDA-Ready-green.svg)](https://developer.nvidia.com/cuda-zone)

High-performance real-time audio transcription microservice built with C++17 and [whisper.cpp](https://github.com/ggerganov/whisper.cpp). Clients stream raw PCM audio over WebSocket and receive confirmed segments, provisional partials and a final per utterance as JSON. An optional OpenAI-compatible HTTP endpoint (`POST /v1/audio/transcriptions`, off by default) transcribes whole files.

## Features

- Real-time streaming: Silero VAD cuts audio at pauses, each chunk is decoded once and sent as a `segment` that never changes; optional provisional `partial`s for the open chunk
- Utterances ended by the client (`commit`), by opt-in server-side endpointing, or by a 60 s silence safety net
- WebSocket (WS) and WebSocket over TLS (WSS)
- OpenAI-compatible file transcription over HTTP (`POST /v1/audio/transcriptions`, opt-in)
- Authentication: optional static token (`AUTH_TOKEN`)
- Per-IP and global connection limits, with an opt-in DNS-based exemption for a trusted gateway proxy
- Non-blocking reads — the socket never waits for inference; chunks wait for a GPU slot and partials never take the last one
- Decode-queue high-water mark (20s) with `flow_control` pause/resume and `dropped_chunks` warnings
- Silero VAD (always on) and a hallucination guard against Whisper decoder loops
- Prometheus metrics at `/metrics`, health check at `/health`, readiness at `/ready`
- Docker with NVIDIA GPU support

## Quick Start

### Prerequisites

- CMake 3.16+, GCC 9+ or Clang 10+ (C++17)
- Boost (asio, beast, system, thread)
- OpenSSL
- FFmpeg libraries (`libavformat`, `libavcodec`, `libavutil`, `libswresample`) for audio decoding

### Build

```bash
# Clone with submodules (whisper.cpp is at third_party/whisper.cpp/)
git clone --recursive https://github.com/fogarhome/fogar-transcriber.git
cd fogar-transcriber

# Build server + tests (static linking)
cmake -B build -DBUILD_TESTS=ON -DBUILD_SERVER=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build -j$(nproc)
```

### Download a model

```bash
# Example: small model (~500 MB, good balance of speed and accuracy)
cd third_party/whisper.cpp/models
./download-ggml-model.sh small

# Silero VAD model (required — silence gating is always on)
./download-vad-model.sh silero-v5.1.2
```

### Run

```bash
# Minimal — loopback only (127.0.0.1), no auth, no TLS
./build/fogar-transcriber --model third_party/whisper.cpp/models/ggml-small.bin

# Exposed on the network: a token (32+ characters) is required, and TLS is recommended
./build/fogar-transcriber \
  --model /path/to/ggml-small.bin \
  --bind 0.0.0.0 --port 9001 \
  --auth-token "$(openssl rand -hex 32)" \
  --cert server.crt --key server.key \
  --max-connections 10 \
  --max-connections-per-ip 2 \
  --whisper-beam-size 5 \
  --whisper-threads 4

# With a trusted gateway proxy (exempt from the per-IP cap — see below)
./build/fogar-transcriber \
  --model /path/to/ggml-small.bin \
  --max-connections 8 --max-connections-per-ip 2 \
  --trusted-proxy-hosts fogar-gateway --trusted-proxy-refresh-sec 30

# Generate self-signed certs for development
./scripts/generate_certs.sh
```

> **Note on auth:** the only auth mode is a per-service static `AUTH_TOKEN` (`--auth-token`), at least 32 characters (`openssl rand -hex 32`). The old external auth API (`AUTH_API_*` variables, `--auth-api-*` flags) was removed; the server refuses to start if any `AUTH_API_*` variable is still set. Leaving `AUTH_TOKEN` empty disables authentication entirely — every token is accepted. Prefer the `AUTH_TOKEN` variable (or `.env`) over `--auth-token` in production: command-line arguments are visible to other local users in `/proc/<pid>/cmdline`.

### Secure defaults

The server is meant to sit behind fogar-gateway (or another authenticating proxy) and is safe by default:

- **Loopback bind.** It listens on `127.0.0.1` unless `--bind` / `BIND_ADDRESS` says otherwise.
- **No unauthenticated exposure.** On any non-loopback bind (including `0.0.0.0` and `::`) it refuses to start without `AUTH_TOKEN`. Set `ALLOW_NO_AUTH=true` (or `--allow-no-auth`) only when something else, such as a firewall, already restricts who can reach the port. A token shorter than 32 characters is always refused.
- **Minimal HTTP surface.** `/health`, `/ready` and the WebSocket are always on; `/metrics` is on (aggregate counters only) and can be turned off with `ENABLE_METRICS=false` / `--disable-metrics`; `POST /v1/audio/transcriptions` is off unless `ENABLE_HTTP_API=true` / `--enable-http-api`. That endpoint decodes client files with FFmpeg and reads the whole body before checking the token: enable it only with `AUTH_TOKEN` set or behind an authenticating proxy.
- **WebSocket limits.** Messages over 1 MB close the connection; a client must send a valid `start` within `AUTH_TIMEOUT_SEC` (10 s); one utterance may hold at most `MAX_SESSION_SEC` (30 min) of audio, then the server sends `UTTERANCE_TOO_LONG` and closes.
- **TLS** (`--cert` / `--key`) is up to the deployment: on loopback it adds nothing; on a network, terminate it here or in the proxy.

> **Note on ports:** the binary listens on `9001` by default (`--port`). `.env.example` sets `PORT=8003`, which is what the Docker deployment uses. fogar-gateway's `TRANSCRIBER_WS_URL` defaults to `localhost:9000`, so set it to the port the transcriber actually listens on (e.g. `ws://localhost:8003`).

### Run tests

```bash
./run_tests.sh
# or directly: ./build/tests/unit_tests
```

Some tests need model files in `third_party/whisper.cpp/models/`:

| Model file | Used by |
|---|---|
| `ggml-small.bin` | `test_model_cache.cpp`, `test_handle_transcribe.cpp` |
| `ggml-base.bin` | real-model tests in `test_streaming_session.cpp` and `test_transcription_pipeline.cpp` |
| `ggml-silero-v5.1.2.bin` | `test_vad_gate.cpp`, `test_handle_transcribe.cpp`, real-VAD tests in `test_speech_segmenter.cpp`, `test_streaming_session.cpp` and `test_transcription_pipeline.cpp` |

Tests skip automatically when their model is absent. CI does not download models, so it runs only the model-free tests; run the full suite locally with all three models present.

## Docker

```bash
# Build and start (requires an NVIDIA GPU — this Dockerfile always builds
# with CUDA baked in, there is no CPU-only build target)
docker-compose up --build
```

Model files must be placed in `./models/` before starting (mounted at `/app/models/` inside the container). This must include the Silero VAD model (`ggml-silero-v5.1.2.bin`) alongside the main Whisper model — silence gating is always on and has no environment-variable override, so `docker-compose.yml` passes `--vad-model /app/models/ggml-silero-v5.1.2.bin` explicitly.

The image (`fogar-transcriber:latest`), the container and the executable inside are all named `fogar-transcriber`.

**Migrating from the old `jota-transcriber` container.** Before this rename, the image and container were named `jota-transcriber`. Stop and remove the old container **before** updating the checkout, then start the new one:

```bash
docker compose down              # with the old docker-compose.yml: removes jota-transcriber
git pull                         # get the renamed docker-compose.yml
docker compose up -d --build     # builds fogar-transcriber:latest and starts the fogar-transcriber container

# Already pulled? Remove the old container by name instead of `docker compose down`:
#   docker stop jota-transcriber && docker rm jota-transcriber
# Optional, once the new container works:
#   docker image rm jota-transcriber:latest
```

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--model PATH` | `third_party/whisper.cpp/models/ggml-small.bin` | Path to Whisper GGML model file |
| `--bind ADDR` | `127.0.0.1` | Bind address. Non-loopback needs `--auth-token` or `--allow-no-auth` |
| `--port N` | `9001` | TCP port |
| `--cert FILE` | — | TLS certificate (enables WSS) |
| `--key FILE` | — | TLS private key |
| `--auth-token TOKEN` | — | Static token (32+ characters) — constant-time comparison. Empty = auth disabled |
| `--allow-no-auth` | off | Allow an empty token on a non-loopback bind |
| `--enable-http-api` | off | Serve `POST /v1/audio/transcriptions` |
| `--disable-metrics` | off (`/metrics` on) | Stop serving `/metrics` |
| `--env-file PATH` | — | Load `KEY=VALUE` pairs from a file into the environment (existing variables win) |
| `--max-connections N` | `8` | Global connection cap |
| `--max-connections-per-ip N` | `2` | Per-IP connection cap |
| `--trusted-proxy-hosts HOSTS` | — | CSV hostnames exempt from the per-IP cap (empty = disabled). See [Trusted Proxy Exemption](#trusted-proxy-exemption-per-ip-limit) |
| `--trusted-proxy-refresh-sec N` | `30` | DNS re-resolution interval for `--trusted-proxy-hosts` |
| `--session-timeout-sec N` | `30` | Idle session timeout |
| `--handshake-timeout-sec N` | `10` | Seconds to complete the TLS / HTTP-upgrade handshake before the socket is closed |
| `--auth-timeout-sec N` | `10` | Seconds after the WebSocket upgrade to send a valid `start` (0 = off) |
| `--max-session-sec N` | `1800` | Maximum audio in one utterance, before `commit` (0 = unlimited) |
| `--shutdown-timeout-sec N` | `10` | Graceful shutdown wait |
| `--whisper-beam-size N` | `1` | Beam size (1 = greedy, fastest) |
| `--whisper-threads N` | `4` | CPU threads per inference |
| `--max-concurrent-inference N` | `4` | Max simultaneous Whisper decodes |
| `--model-cache-ttl N` | `300` | Seconds to keep model loaded after last session (-1 = forever) |
| `--whisper-initial-prompt TEXT` | — | Decoder initial prompt for vocabulary guidance |
| `--whisper-temperature F` | `0.0` | Initial sampling temperature (`0.0` = greedy, fastest for streaming) |
| `--whisper-temperature-inc F` | `0.0` | Temperature increment on repetition fallback, WS path (`0.0` disables fallback) |
| `--whisper-temperature-inc-http F` | `0.2` | Same, but for `POST /v1/audio/transcriptions` only — whisper.cpp's own upstream default |
| `--whisper-no-speech-thold F` | `0.3` | Probability threshold to reject non-speech segments |
| `--whisper-logprob-thold F` | `-0.7` | Log-prob threshold to reject low-confidence segments (`-1.0` disables) |
| `--max-upload-bytes N` | `26214400` (25 MB) | Max body size for `POST /v1/audio/transcriptions` |
| `--max-audio-duration-sec N` | `600` (10 min) | Max DECODED PCM duration for `POST /v1/audio/transcriptions`, independent of upload byte size |
| `--vad-model PATH` | `third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin` | Silero VAD model file — always required (WebSocket and HTTP) |
| `--vad-threshold F` | `0.5` | VAD speech probability threshold (WebSocket and HTTP) |
| `--vad-min-speech-ms N` | `250` | Minimum speech segment duration (**HTTP only**) |
| `--vad-min-silence-ms N` | `2000` | Silence ≥ this duration is trimmed before Whisper decoding (**HTTP only**) |
| `--vad-max-speech-s F` | unlimited | Max speech segment duration before a forced split (**HTTP only**) |
| `--vad-speech-pad-ms N` | `400` | Audio kept on each side of a detected speech segment (**HTTP only**) |
| `--vad-samples-overlap F` | `0.1` | Overlap (seconds) between adjacent speech segments (**HTTP only**) |

All flags are also available as environment variables (see `.env.example`), **except the `--vad-*` flags**, which are CLI-only — pass them via `command:` in `docker-compose.yml` if not using the defaults. On the WebSocket path the segmentation rules are fixed in code (`SpeechSegmenter::Config`); only `--vad-model` and `--vad-threshold` apply to it.

## Trusted Proxy Exemption (Per-IP Limit)

`--max-connections-per-ip` caps how many simultaneous sessions a single IP can hold, to stop one client from monopolizing the service. In production the only real client is often a single shared gateway process (e.g. `fogar-gateway`) proxying many real users from one IP — which turns the per-IP cap into a de-facto global cap, independent of how many real users are active.

`--trusted-proxy-hosts` exempts a configured gateway (identified by hostname, resolved via DNS) from the per-IP cap. This **only** widens the per-IP allowance — the global `--max-connections` cap and authentication (`--auth-token`) are never affected.

**How it works:**
- Configure one or more hostnames (not IPs), comma-separated. Empty (the default) = feature off, zero behavior change.
- Every `--trusted-proxy-refresh-sec` seconds (default `30`), the server re-resolves each hostname via `getaddrinfo` (IPv4 + IPv6) and caches the result.
- **Fail-closed:** a hostname that has never resolved trusts nothing. A later transient resolution failure keeps that host's last known-good IPs — one flaky host among several doesn't undo another host's trust.
- Internals: `src/server/TrustedProxyResolver.h` / `.cpp`.

**Configuration:**

| CLI flag | Env var | Default | Description |
|---|---|---|---|
| `--trusted-proxy-hosts HOSTS` | `TRUSTED_PROXY_HOSTS` | *(empty = disabled)* | Comma-separated hostnames exempt from the per-IP cap |
| `--trusted-proxy-refresh-sec N` | `TRUSTED_PROXY_REFRESH_SEC` | `30` | DNS re-resolution interval in seconds |

**Deploy scenarios:**
- **docker-compose / same host** — this repo's `docker-compose.yml` uses `network_mode: host`, so the gateway and transcriber share the host's network namespace; `--trusted-proxy-hosts localhost` (or the host's own hostname) is usually correct.
- **Kubernetes** — point at the gateway's Service DNS name, e.g. `--trusted-proxy-hosts fogar-gateway.default.svc.cluster.local`. CoreDNS resolves it to the current pod IP(s) on each refresh, so pod restarts/rescheduling don't require a config change.
- **Dual-stack caveat** — on a dual-stack bind (`--bind ::`), Boost.Asio reports IPv4 peers as `::ffff:a.b.c.d`, but DNS resolution returns bare IPv4 addresses, so an IPv4 trusted host won't match in that setup. This fails closed (not a security issue), but is a silent no-op worth knowing about when troubleshooting.

## WebSocket Protocol

Protocol 2. Full documentation in [`clients/API_GUIDE.md`](clients/API_GUIDE.md). Protocol 1 (`config` / `end` / `transcription`) is no longer supported: a v1 `config` message is rejected with `PROTOCOL_UNSUPPORTED` and the connection closes.

### Session flow

```
Client                           Server
  │                                 │
  │──── WebSocket connect ─────────►│
  │──── JSON: start ───────────────►│
  │◄─── JSON: ready ────────────────│
  │                                 │
  │──── Binary: PCM float32 ───────►│
  │◄─── JSON: partial ──────────────│  (guess for the open chunk)
  │──── Binary: PCM float32 ───────►│
  │◄─── JSON: segment ──────────────│  (confirmed, never changes)
  │                                 │
  │──── JSON: commit ──────────────►│  (end of the utterance)
  │◄─── JSON: segment, final ───────│
  │                                 │  (the connection stays open for the next utterance)
  │──── WebSocket close ───────────►│  (audio after the last commit is discarded)
```

### Start message (client → server)

```json
{
  "type": "start",
  "protocol": 2,
  "token": "YOUR_TOKEN",
  "language": "es",
  "partials": true,
  "prompt": "Names: Sito, Fogar",
  "endpointing": {"silence_ms": 1200}
}
```

- `protocol`: required, must be `2` (`PROTOCOL_UNSUPPORTED` otherwise).
- `token`: required only if the server has auth enabled (`AUTH_REQUIRED` / `AUTH_FAILED` otherwise).
- `language`: ISO 639-1 code (`"es"`, `"en"`, `"fr"`, …) or `"auto"` for detection. Default: `"es"`.
- `partials`: default `true`. With `false` no `partial` messages are sent.
- `prompt`: at most 1000 bytes, appended to the server's `--whisper-initial-prompt`.
- `endpointing`: `{"silence_ms": 200–10000}`. Off by default; when set, the server ends the utterance after that much silence.

The server answers `ready` with `protocol`, `session_id` and the active `config`.

### Audio format

Binary WebSocket frames — raw PCM float32, 16 kHz, mono, little-endian. Recommended chunk size: 100–500 ms. Messages (binary or text) larger than 1 MB, or sustained input above roughly 200 KB/s, close the connection. A connection with no message for `SESSION_TIMEOUT_SEC` (30 s) is closed.

```python
# Convert int16 PCM to float32
float_samples = int16_samples.astype(np.float32) / 32768.0
ws.send(float_samples.tobytes())
```

### Server messages

| `type` | When |
|---|---|
| `ready` | Session started (includes `protocol`, `session_id`, `config`) |
| `segment` | A confirmed chunk (`utterance`, `index`, `text`, `start_ms`, `end_ms`, relative to the start of the utterance). Never changes |
| `partial` | Provisional guess for the open chunk only (`utterance`, `text`), at most about once per second. The next `partial` or `segment` replaces it |
| `final` | End of an utterance (`utterance`, `text` = concatenation of its segments, `complete`, optional `reason`). `reason` is absent for a client `commit`; otherwise `endpointing` or `silence_timeout` (`complete: true`), `gpu_timeout`, `decode_error` or `buffer_full` (`complete: false`, audio was lost). A commit with no new audio gives an empty final |
| `status` | `state: "busy"` (with `reason: "gpu_saturated"`) when this session's chunks are waiting for an inference slot; `state: "ok"` once one frees up |
| `warning` | Non-fatal issue. `code: "buffer_full"` when the decode queue is saturated — sent every 10 dropped chunks while it stays saturated (field `dropped_chunks`, resets to 0 each time the queue drains and a new saturation episode starts) |
| `flow_control` | `action: "pause"` when more than 20s of audio waits to be decoded and the server starts dropping incoming audio; `action: "resume"` with the first audio frame accepted once it drains below 10s. Informational — the server keeps dropping audio while over the limit regardless of whether the client honors this signal |
| `error` | Session error with a `code` (`PROTOCOL_UNSUPPORTED`, `AUTH_REQUIRED`, `AUTH_FAILED`, `NOT_STARTED`, `ALREADY_STARTED`, `INVALID_CONFIG`, `INVALID_MESSAGE`, `UNKNOWN_TYPE`, `PARSE_ERROR`, `AUDIO_ERROR`, `CONFIG_ERROR`, `UTTERANCE_TOO_LONG`). The connection closes after `PROTOCOL_UNSUPPORTED`, `AUTH_REQUIRED`, `AUTH_FAILED`, `CONFIG_ERROR` and `UTTERANCE_TOO_LONG` |

### Ending an utterance

```json
{"type": "commit"}
```

The server decodes the last chunk and sends its `segment` and the `final`; the connection stays open for the next utterance. There is no end-of-session message: the client closes the WebSocket, and audio sent after the last `commit` is discarded.

## HTTP Endpoints

The same port serves both WebSocket and HTTP (see [Secure defaults](#secure-defaults) for which endpoints are on):

| Endpoint | Description |
|---|---|
| `GET /health` | Returns `{"status": "ok"}` — always 200 if the process is alive |
| `GET /ready` | Returns `{"status": "ready"}` (200) or `{"status": "busy"}` (503) based on inference capacity |
| `GET /metrics` | Prometheus text format — active inferences, connections, model load state. On by default; `ENABLE_METRICS=false` turns it off |
| `POST /v1/audio/transcriptions` | OpenAI-compatible file transcription (`multipart/form-data`). Off by default; `ENABLE_HTTP_API=true` turns it on |

### `POST /v1/audio/transcriptions`

Off by default: start the server with `ENABLE_HTTP_API=true` (or `--enable-http-api`). Same auth as the WebSocket: when auth is enabled, send `Authorization: Bearer <token>` (401 otherwise).

```bash
curl http://localhost:9001/v1/audio/transcriptions \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F file=@audio.mp3 \
  -F model=whisper-1 \
  -F response_format=verbose_json
```

Form fields:

| Field | Required | Description |
|---|---|---|
| `file` | yes | Audio in any container/codec FFmpeg/libav can decode |
| `model` | yes | Required for OpenAI compatibility; the value is ignored — the server always uses the model loaded with `--model` |
| `language` | no | ISO 639-1 code; default `auto` |
| `prompt` | no | Decoder initial prompt; falls back to `--whisper-initial-prompt` |
| `temperature` | no | `0.0`–`1.0`; out of range → 400; a non-numeric value is ignored. Default `--whisper-temperature`; the fallback increment is `--whisper-temperature-inc-http` |
| `task` | no | `transcribe` (default) or `translate` (any other value behaves as `transcribe`) |
| `response_format` | no | `json` (default) → `{"text": ...}`; `text` → `text/plain`; `verbose_json` → `id`, `created_at`, `task`, `language`, `duration`, `text` and `segments` (each with `start`, `end`, `text`, `no_speech_prob`); any other value → 400 |

Notes:
- The request body may be up to `--max-upload-bytes` and the decoded audio up to `--max-audio-duration-sec`; beyond either, the response is 413.
- 503 when every inference slot is busy.
- Silero VAD runs first: when it finds no speech, inference is skipped and the text is empty. Segment timestamps are mapped back to the uploaded audio's timeline. In `verbose_json`, `duration` is the end of the last segment (0 when there are none), not the file length.
- Errors use the OpenAI shape: `{"error": {"message": ..., "type": ...}}`.

## Architecture

### Two-tier design

**Tier 1 — Transcription engine** (`src/whisper/`)
- `SpeechSegmenter`: Silero VAD (`FrameVad` / `SileroFrameVad`) cuts the stream into chunks at pauses and decides when an utterance ends (endpointing, silence safety net)
- `TranscriptionPipeline`: one worker thread per session decodes each closed chunk once and calls back with `segment`, `partial`, `final` and `busy`; independent of the transport
- `ChunkDecoder` (`WhisperChunkDecoder`): one `whisper_full_with_state()` call per chunk
- `ModelCache`: singleton with reference counting and TTL unload
- `InferenceLimiter`: semaphore with blocking `acquire()` and non-blocking `try_acquire()`
- `VadGate`: Silero VAD silence gating for the HTTP path (`POST /v1/audio/transcriptions`)

**Tier 2 — WebSocket / HTTP server** (`src/server/`)
- `StreamingSession<Stream>`: template over plain TCP / TLS stream, handles framing and session lifecycle
  - The read loop only feeds the pipeline and never waits for inference; a watchdog thread enforces the idle/auth deadlines and a 10 s deadline on every write, and never writes itself
- `ConnectionLimiter` + `ConnectionGuard`: RAII global and per-IP caps
- `SessionTracker`: enables graceful shutdown of all active sessions on SIGINT/SIGTERM
- `HttpRouter` + `handlers/`: `/health`, `/ready`, `/metrics` and `/v1/audio/transcriptions`

### Key build constraint

Always build with `-DBUILD_SHARED_LIBS=OFF`. whisper.cpp defaults to shared libs, which breaks deployment when the binary is moved or run in Docker.

## Testing

```bash
./run_tests.sh                                              # all tests
./build/tests/unit_tests --gtest_filter=AudioPipeline*      # one suite
./build/tests/unit_tests --gtest_filter=-*ModelCache*       # skip model-dependent
```

See [Run tests](#run-tests) for the model files the suite needs. Test sources live in `tests/unit/`.

## Client Examples

See [`clients/`](clients/) for a Python test client (file / mic / synthetic audio) and the full API reference.

## Status & roadmap

- **Status:** Maintained. Latest release before this refresh: v1.4.2.
- **Auth:** per-service static `AUTH_TOKEN` only; the external auth API was removed.

---

*Built with [whisper.cpp](https://github.com/ggerganov/whisper.cpp), Boost.Beast, and Boost.Asio.*
