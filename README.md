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
- Streaming upload over HTTP (`POST /v1/audio/stream`, opt-in): decoded while it arrives, text at the end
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
  --max-sessions-per-token 64 \
  --whisper-beam-size 5 \
  --whisper-threads 4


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

### Punctuation

Whisper sometimes writes long run-on dictation with almost no marks. The optional service in `punctuation/` adds them: a small token classifier ([Horizon-Labs/multilingual-punctuation-truecase-small](https://huggingface.co/Horizon-Labs/multilingual-punctuation-truecase-small), Apache-2.0) on the CPU, about 0.5 GB of memory. It is off by default.

```bash
punctuation/download-model.sh            # ~300 MB into models/punctuation, pinned and checksummed
# in .env:  PUNCTUATION_PORT=8007  and  COMPOSE_PROFILES=punctuation
docker compose up -d --build
```

- **When it runs:** Spanish sessions (`language: "es"`) in `clean` mode, finals of 30 words or more (up to 6 KB) where fewer than 5 % of the words carry a mark. Every other text stays as it is.
- **What it may change:** marks and capital letters in `text`. The server rebuilds the text from its own words, spaces and line breaks, and drops an answer that changed anything else. `raw_text` keeps what Whisper wrote.
- **If it is slow or down:** the final goes out with the text it had, at most 1.7 s later. The server sends at most two requests at a time.
- **Known limits:** some full stops land in the wrong place, and few questions are recognised. It does not fix words or accents.
- **Privacy:** the text goes only to `127.0.0.1`, and is never logged. The service stores nothing; the opt-in usage data store (`USAGE_DATA_DIR`) keeps the final text as always.

## CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--model PATH` | `third_party/whisper.cpp/models/ggml-small.bin` | Path to Whisper GGML model file |
| `--bind ADDR` | `127.0.0.1` | Bind address. Non-loopback needs `--auth-token` or `--allow-no-auth` |
| `--port N` | `9001` | TCP port |
| `--cert FILE` | — | TLS certificate (enables WSS) |
| `--key FILE` | — | TLS private key. Set both or neither: with only one the server refuses to start |
| `--auth-token TOKEN` | — | Static token (32+ characters) — constant-time comparison. Empty = auth disabled |
| `--allow-no-auth` | off | Allow an empty token on a non-loopback bind |
| `--enable-http-api` | off | Serve `POST /v1/audio/transcriptions` and `POST /v1/audio/stream` |
| `--disable-metrics` | off (`/metrics` on) | Stop serving `/metrics` |
| `--enable-vocabulary-api` | off | Serve `POST /v1/vocabulary/candidates` (`ENABLE_VOCABULARY_API`) |
| `--common-words PATH` | none | Common-word list for that endpoint, one lowercase word per line (`COMMON_WORDS_PATH`); without it, no replacement candidates |
| `--text-llm-url URL` | empty (off) | Optional LLM pass over each `final` text (`TEXT_LLM_URL`). Empty: no refiner is built and nothing goes over the network. The HTTP client is not implemented yet: a set URL is currently ignored (the server logs a warning). Whatever the refiner does, a slow, failing or absent one leaves the rules' text, with no error |
| `--text-llm-timeout-ms N` | `800` | Most a `final` waits for that pass (`TEXT_LLM_TIMEOUT_MS`), 1-10000; past it the rules' text is used |
| `--punctuation-port N` | `0` (off) | Port on `127.0.0.1` of the local punctuation service (`PUNCTUATION_PORT`). See [Punctuation](#punctuation) |
| `--usage-data-dir PATH` | empty (off) | Keep dictated text pairs, only for sessions with the user's consent (`USAGE_DATA_DIR`). Needs `USAGE_DATA_TOKEN` (environment only, 32+ characters, different from `AUTH_TOKEN`): the Bearer token of `/v1/data/`, which `AUTH_TOKEN` does not open. Turns on `GET`/`DELETE /v1/data/{subject}`. Text only, never audio; use a volume of its own. See [clients/API_GUIDE.md](clients/API_GUIDE.md#usage-data-opt-in-get-and-delete-v1datasubject) |
| `--usage-data-retention-days N` | `90` | Days a record is kept (`USAGE_DATA_RETENTION_DAYS`), `0` = forever |
| `--usage-data-max-bytes N` | `1073741824` | Cap on the store's size (`USAGE_DATA_MAX_BYTES`), `0` = unlimited; beyond it new records are dropped |
| `--env-file PATH` | — | Load `KEY=VALUE` pairs from a file into the environment (existing variables win) |
| `--max-connections N` | `256` | Open sockets (technical cap). See [Limits](#limits) |
| `--max-connections-per-ip N` | `32` | Connections per IP that have not authenticated yet |
| `--max-sessions-per-token N` | `64` | WebSocket sessions per token (all sessions when auth is off) |
| `--max-queued-audio-sec N` | `120` | Audio waiting for the GPU, all sessions; beyond it audio is dropped |
| `--session-timeout-sec N` | `30` | Idle session timeout |
| `--handshake-timeout-sec N` | `10` | Seconds to complete the TLS / HTTP-upgrade handshake (and to read a plain HTTP request whole) before the socket is closed. An HTTP response gets the same, plus 1 s per 256 KiB, to be written |
| `--auth-timeout-sec N` | `10` | Seconds after the WebSocket upgrade to send a valid `start` (0 = off) |
| `--max-session-sec N` | `1800` | Maximum audio in one utterance, before `commit` (0 = unlimited) |
| `--shutdown-timeout-sec N` | `10` | Graceful shutdown wait |
| `--whisper-beam-size N` | `1` | Beam size (1 = greedy, fastest) |
| `--whisper-threads N` | `4` | CPU threads per inference |
| `--max-concurrent-inference N` | `2` | Max simultaneous Whisper decodes |
| `--model-cache-ttl N` | `300` | Seconds to keep model loaded after last session (-1 = forever) |
| `--whisper-initial-prompt TEXT` | — | Decoder initial prompt for vocabulary guidance |
| `--whisper-style-prompt TEXT` | — | Short example of the written style, used only in sessions with a `vocabulary` (`WHISPER_STYLE_PROMPT`) |
| `--whisper-temperature F` | `0.0` | Initial sampling temperature (`0.0` = greedy, fastest for streaming) |
| `--whisper-temperature-inc F` | `0.0` | Temperature increment on repetition fallback, WS path (`0.0` disables fallback) |
| `--whisper-temperature-inc-http F` | `0.2` | Same, but for `POST /v1/audio/transcriptions` only — whisper.cpp's own upstream default |
| `--uncertain-p-threshold F` | `0.65` | Words with a Whisper probability below this go in `final.uncertain` (`UNCERTAIN_P_THRESHOLD`; `0` = off). Marks only, never changes the text; see "Doubtful words" |
| `--whisper-no-speech-thold F` | `0.3` | Probability threshold to reject non-speech segments |
| `--whisper-logprob-thold F` | `-0.7` | Log-prob threshold to reject low-confidence segments (`-1.0` disables) |
| `--max-upload-bytes N` | `26214400` (25 MB) | Max body size for the HTTP API (`/v1/audio/transcriptions`, `/v1/audio/stream`) |
| `--max-audio-duration-sec N` | `600` (10 min) | Max audio duration for the HTTP API, independent of upload byte size |
| `--vad-model PATH` | `third_party/whisper.cpp/models/ggml-silero-v5.1.2.bin` | Silero VAD model file — always required (WebSocket and HTTP) |
| `--vad-threshold F` | `0.5` | VAD speech probability threshold (WebSocket and HTTP) |
| `--vad-min-speech-ms N` | `250` | Minimum speech segment duration (**HTTP only**) |
| `--vad-min-silence-ms N` | `2000` | Silence ≥ this duration is trimmed before Whisper decoding (**HTTP only**) |
| `--vad-max-speech-s F` | unlimited | Max speech segment duration before a forced split (**HTTP only**) |
| `--vad-speech-pad-ms N` | `400` | Audio kept on each side of a detected speech segment (**HTTP only**) |
| `--vad-samples-overlap F` | `0.1` | Overlap (seconds) between adjacent speech segments (**HTTP only**) |

All flags are also available as environment variables (see `.env.example`), **except the `--vad-*` flags**, which are CLI-only — pass them via `command:` in `docker-compose.yml` if not using the defaults. On the WebSocket path the segmentation rules are fixed in code (`SpeechSegmenter::Config`); only `--vad-model` and `--vad-threshold` apply to it.

## Limits

Limits follow the credential, not the IP: the usual client is one gateway process serving many users from one address.

| Layer | Setting (env / flag) | Default | What it protects |
|---|---|---|---|
| Open sockets | `MAX_CONNECTIONS` / `--max-connections` | `256` | File descriptors: a technical cap on every open connection |
| Before authentication | `MAX_CONNECTIONS_PER_IP` / `--max-connections-per-ip` | `32` | Connections per IP that have not sent a valid `start` yet (they also get `AUTH_TIMEOUT_SEC`, 10 s); the default fits a gateway reconnecting all its sessions at once. Unauthenticated connections from all IPs together take at most half of `MAX_CONNECTIONS`. Plain HTTP requests (`/health`, `/ready`, `/metrics`) give their slot back as soon as the request is read |
| After authentication | `MAX_SESSIONS_PER_TOKEN` / `--max-sessions-per-token` | `64` | WebSocket sessions per token. With auth off, everyone who reaches the port shares these 64. Beyond it: `TOO_MANY_SESSIONS` and the connection closes. Per-user quotas are the gateway's job |
| GPU | `MAX_QUEUED_AUDIO_SEC` / `--max-queued-audio-sec` | `120` | Audio waiting to be decoded, all sessions together. When full, a new `start` gets `QUEUE_FULL` and the connection closes; incoming audio is dropped and the utterance ends with `reason: "queue_full"` |
| GPU | `MAX_CONCURRENT_INFERENCE` / `--max-concurrent-inference` | `2` | Whisper decodes running at the same time (1-64), and so VRAM: each slot keeps one whisper state, created on first use and kept until the model unloads (large-v3-turbo: ~236 MiB, ~357 MiB after a beam-search decode), however many sessions are open. With the ~1.2 GB model on a 3 GB GPU, 2 slots peak at about the model plus 2 grown states, ~1.9 GB (4 would peak near 2.6 GB). Measured on a GTX 1060: with 4 decodes at once each takes 2-2.4 s instead of 0.9-1.1 s, and with 4 people dictating at once the final p50 goes from 3.2 s to 1.5 s with 2 slots |

`/metrics` reports `transcription_active_connections`, `transcription_active_sessions`, `transcription_queue_audio_seconds` and `transcription_rejected_total{reason}` (`connections`, `preauth`, `preauth_per_ip`, `sessions_per_credential`, `queue_full` for rejected starts, and `queue_full_audio` / `buffer_full_audio` / `invalid_audio` once per utterance that lost audio). The limits must be positive; the server refuses to start otherwise. A WebSocket upgrade is always a session, whatever its path.

`TRUSTED_PROXY_HOSTS` / `TRUSTED_PROXY_REFRESH_SEC` were removed: the token identifies the gateway, so it needs no IP exemption. The server logs a warning and ignores them if they are set; the `--trusted-proxy-*` flags are rejected.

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
| `final` | End of an utterance (`utterance`, `text` = concatenation of its segments, `complete`, optional `reason`). `reason` is absent for a client `commit`; otherwise `endpointing` or `silence_timeout` (`complete: true`), `gpu_timeout`, `decode_error`, `buffer_full`, `queue_full` or `invalid_audio` (`complete: false`, audio was lost). A commit with no new audio gives an empty final |
| `status` | `state: "busy"` (with `reason: "gpu_saturated"`) when this session's chunks are waiting for an inference slot; `state: "ok"` once one frees up |
| `warning` | Non-fatal issue. `code: "buffer_full"` when the decode queue is saturated — sent every 10 dropped chunks while it stays saturated (field `dropped_chunks`, resets to 0 each time the queue drains and a new saturation episode starts) |
| `flow_control` | `action: "pause"` when more than 20s of audio waits to be decoded and the server starts dropping incoming audio; `action: "resume"` with the first audio frame accepted once it drains below 10s. Informational — the server keeps dropping audio while over the limit regardless of whether the client honors this signal |
| `error` | Session error with a `code` (`PROTOCOL_UNSUPPORTED`, `AUTH_REQUIRED`, `AUTH_FAILED`, `NOT_STARTED`, `ALREADY_STARTED`, `INVALID_CONFIG`, `INVALID_MESSAGE`, `UNKNOWN_TYPE`, `PARSE_ERROR`, `AUDIO_ERROR`, `CONFIG_ERROR`, `UTTERANCE_TOO_LONG`, `TOO_MANY_SESSIONS`, `QUEUE_FULL`). The connection closes after `PROTOCOL_UNSUPPORTED`, `AUTH_REQUIRED`, `AUTH_FAILED`, `CONFIG_ERROR`, `UTTERANCE_TOO_LONG` and `TOO_MANY_SESSIONS` |

### Ending an utterance

```json
{"type": "commit"}
```

The server decodes the last chunk and sends its `segment` and the `final`; the connection stays open for the next utterance. There is no end-of-session message: the client closes the WebSocket, and audio sent after the last `commit` is discarded.

### Doubtful words

The `final` may carry `uncertain`: `[{"start", "end", "p", "suggestion"?}]`, the words of `final.text` whose Whisper
probability `p` (the lowest among the word's tokens) is below `UNCERTAIN_P_THRESHOLD` (default `0.65`, `0` = off).
**It only marks: `text` never changes.** `start`/`end` are offsets in `text` in Unicode code points (not bytes). If a flagged
word sounds like a single-word term of the session `vocabulary` (a small Spanish phonetic key: silent `h`, `v`=`b`, `ll`=`y`,
`z`=`s`, `c`=`s` before `e`/`i`, `qu`/`k`/`c`=`k` otherwise, `g`=`j` before `e`/`i`...), the term goes in `suggestion`. The key is
Spanish-only: on English terms it can suggest wrongly («vas» → «Bash») or miss («Git»). A word that the text rules,
the replacements or the LLM pass rewrote or removed loses its flag. In `literal` mode the flags are still reported. `segment`
and `partial` never carry it. Details: `clients/API_GUIDE.md`.

The threshold comes from the E3 measurement (production model, turbo q8_0 with beam 5, on CPU; 25 real-voice FLEURS clips and 40
synthetic technical clips, 2307 words, 96 of them wrong). The combined figures are pulled up by the synthetic clips, so **read the
real-voice rows**:

| `UNCERTAIN_P_THRESHOLD` | flags per 100 words | wrong words caught | flags that were real errors |
|---|---|---|---|
| **0.65, real voice only (FLEURS)** | **2.6** | **22 %** | **20 %** |
| 0.65, synthetic technical clips only | 11.8 | 73 % | 63 % |
| 0.65, both (65 clips) | 4.7 | 51 % | 45 % |
| 0.5, both | 2.0 | 30 % | 63 % |
| 0.7, both | 5.5 | 55 % | 42 % |
| 0.8, both | 7.7 | 60 % | 33 % |

**On real voice, about 4 of 5 flags at 0.65 are not errors, and only about a fifth of the wrong words are flagged.** Flags follow
the errors, and the technical clips are synthetic voices with many English terms; the sample is small (41 wrong words on real
voice). **Clients should not show the marks by default** until the threshold is measured on real dictations. The bench scripts and the full tables live outside the repo
(`fogar-bench/e3` on the build host).

## HTTP Endpoints

The same port serves both WebSocket and HTTP (see [Secure defaults](#secure-defaults) for which endpoints are on):

| Endpoint | Description |
|---|---|
| `GET /health` | Returns `{"status": "ok"}` — always 200 if the process is alive |
| `GET /ready` | Returns `{"status": "ready"}` (200) or `{"status": "busy"}` (503). `busy` only when the global queue of audio waiting for the GPU is at `MAX_QUEUED_AUDIO_SEC` (the same condition under which a new session `start` is refused with `QUEUE_FULL`); all inference slots taken with the queue below the limit is still `ready`. fogar-gateway polls it |
| `GET /metrics` | Prometheus text format — active inferences, connections, model load state. On by default; `ENABLE_METRICS=false` turns it off |
| `POST /v1/vocabulary/candidates` | Vocabulary and replacement candidates from a user's corrections (text only, no GPU, stateless). Off unless `ENABLE_VOCABULARY_API=true`; see `clients/API_GUIDE.md` |
| `GET /v1/data/{subject}`, `DELETE /v1/data/{subject}` | Export or erase the texts stored with a user's consent, for the gateway only (Bearer token required). Exist only with `USAGE_DATA_DIR`; see `clients/API_GUIDE.md` |
| `POST /v1/audio/transcriptions` | OpenAI-compatible file transcription (`multipart/form-data`). Off by default; `ENABLE_HTTP_API=true` turns it on |
| `POST /v1/audio/stream` | Streaming upload of raw float32 audio (chunked), transcribed while it arrives by the same pipeline as the WebSocket; the whole text comes back at the end. Off by default, same switch. See [clients/API_GUIDE.md](clients/API_GUIDE.md#http-alternative-post-v1audiostream) |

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
| `language` | no | ISO 639-1 code or Whisper's full name (`english`); empty or `auto` detects it (default); anything else → 400 |
| `prompt` | no | Decoder initial prompt; falls back to `--whisper-initial-prompt` |
| `temperature` | no | `0.0`–`1.0`; out of range or `nan` → 400; a non-numeric value is ignored. Default `--whisper-temperature`; the fallback increment is `--whisper-temperature-inc-http` |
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
- `WhisperStatePool`: the model's whisper states, one per inference slot; each decode borrows one while it holds a slot, so no session owns a state
- `VadGate`: Silero VAD silence gating for the HTTP path (`POST /v1/audio/transcriptions`)

**Tier 2 — WebSocket / HTTP server** (`src/server/`)
- `StreamingSession<Stream>`: template over plain TCP / TLS stream, handles framing and session lifecycle
  - The read loop only feeds the pipeline and never waits for inference; a watchdog thread enforces the idle/auth deadlines and a 10 s deadline on every write, and never writes itself
- `ConnectionLimiter` + `ConnectionGuard`: RAII connection, pre-auth-per-IP and per-token session caps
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
