# Integration guide — fogar-transcriber API

The server exposes a WebSocket endpoint that receives streaming audio and returns real-time transcriptions. The same port also serves HTTP (`/health`, `/ready`, `/metrics`, and the OpenAI-compatible `POST /v1/audio/transcriptions` when enabled; see the [README](../README.md#http-endpoints)). The server listens on `127.0.0.1` by default and is meant to sit behind fogar-gateway.

---

## Connection

| Environment | Default URL |
|---|---|
| Docker / production (`PORT` from `.env.example`) | `ws://HOST:8003` |
| Local (binary default) | `ws://localhost:9001` |
| With TLS | `wss://HOST:PORT` |

```
ws://192.168.1.100:8003
wss://my-server.example.com:8003
```

The binary listens on `9001` unless `--port` / `PORT` says otherwise; the Docker deployment sets `PORT=8003`. Use the port the server actually listens on.

For TLS with a self-signed certificate, the client must either disable certificate verification or add the certificate to its trust store.

---

## Session flow

```
Client                           Server
  │                                 │
  │──── WebSocket connect ─────────►│
  │                                 │
  │──── JSON: config ──────────────►│  (required before anything else)
  │◄─── JSON: ready ────────────────│
  │                                 │
  │──── Binary: audio chunk ───────►│
  │──── Binary: audio chunk ───────►│
  │◄─── JSON: transcription ────────│  (partial, is_final: false)
  │──── Binary: audio chunk ───────►│
  │──── Binary: audio chunk ───────►│
  │◄─── JSON: transcription ────────│  (partial, is_final: false)
  │                                 │
  │──── JSON: end ─────────────────►│
  │◄─── JSON: transcription ────────│  (final, is_final: true)
  │◄─── WebSocket close ────────────│
```

---

## Client → server messages

### 1. `config` — initial configuration (required)

Must be the **first message** of the session. The server does not accept audio until it has received it.

```json
{
  "type": "config",
  "language": "es",
  "token": "YOUR_TOKEN"
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | yes | Always `"config"` |
| `language` | string | no | ISO 639-1 language code. Default: `"es"`. Use `"auto"` for automatic detection |
| `token` | string | only if the server has auth enabled | Static authentication token (`AUTH_TOKEN`) |
| `vad_thold` | number | no | Per-session override of Whisper's no-speech threshold `[0.0–1.0]`. `0.0` (default) keeps the server's `--whisper-no-speech-thold`. Silero VAD silence gating is separate and always on (server-side `--vad-*` flags) |

**Supported languages** (selection): `"es"`, `"en"`, `"fr"`, `"de"`, `"it"`, `"pt"`, `"zh"`, `"ja"`, `"ko"`, `"ru"`, `"auto"` (any code supported by Whisper).

**Expected response:** a `ready` message (see the server messages section).

---

### 2. Audio — binary chunks

After receiving `ready`, send the audio data as **binary WebSocket frames** (not text).

**Required format:**
- Encoding: `float32` little-endian (int16 is **not** accepted)
- Sample rate: **16,000 Hz**
- Channels: **mono** (1 channel)
- Value range: `[-1.0, 1.0]`

**Recommended chunk size:** 100–500 ms of audio (1,600–8,000 samples = 6,400–32,000 bytes).

Limits: any message (binary or text) larger than **1 MB**, or sustained input above roughly **200 KB/s**, closes the connection. A valid `config` must arrive within **10 s** of connecting (`AUTH_TIMEOUT_SEC`), and a session lasts at most **30 min** (`MAX_SESSION_SEC`, error `SESSION_TOO_LONG`). A frame smaller than 4 bytes, or whose size is not a multiple of 4, is ignored.

The server keeps an audio buffer of at most **30 seconds**. A **high-water mark** at **20 seconds** protects it: once the buffer holds that much, new incoming chunks are dropped and the server sends a `flow_control` message with `action: "pause"` and `warning` messages with `code: "buffer_full"` (see below). Chunks are dropped whenever the buffer is at the high-water mark; a `flow_control` message with `action: "resume"` is sent once inference drains the buffer below 10 seconds.

Partial transcriptions are produced automatically once at least `--flush-min-new-audio-ms` (default **500 ms**) of new audio has accumulated, or after 400 ms of silence with unprocessed audio. No inference runs until the buffer holds 2 seconds.

**Converting from int16 (standard PCM):**
```python
# Python / numpy
float_samples = int16_samples.astype(np.float32) / 32768.0
audio_bytes = float_samples.tobytes()  # float32 LE
```

```javascript
// JavaScript
const float32Array = new Float32Array(int16Array.length);
for (let i = 0; i < int16Array.length; i++) {
  float32Array[i] = int16Array[i] / 32768.0;
}
const bytes = float32Array.buffer;
```

---

### 3. `end` — end of stream

Tells the server there is no more audio. The server returns the final transcription of the whole buffer and closes the connection.

```json
{
  "type": "end"
}
```

---

## Server → client messages

All server messages are JSON **text WebSocket frames**.

### `ready` — session configured

Response to the `config` message when everything is correct.

```json
{
  "type": "ready",
  "protocol_version": 1,
  "session_id": "session-1709123456789-4821",
  "config": {
    "language": "es",
    "sample_rate": 16000,
    "beam_size": 1
  }
}
```

`protocol_version` identifies the WebSocket protocol version. It will be incremented if incompatible changes are introduced; clients can use it to negotiate compatibility.

---

### `transcription` — transcription result

```json
{
  "type": "transcription",
  "text": "Hello, this is a transcription test.",
  "is_final": false
}
```

| Field | Type | Description |
|---|---|---|
| `text` | string | Text transcribed so far (cumulative) |
| `is_final` | bool | `false` = partial (more audio may follow). `true` = definitive result after `end` |
| `complete` | bool | Only on a final message, and only when `false`: the final decode could not get an inference slot within 3 s, so `text` is whatever was already committed |
| `reason` | string | Present with `complete: false`; currently `"gpu_saturated_timeout"` |

The text of partial transcriptions **includes all the audio processed up to that point**, not just the latest chunk.

---

### `status` — inference capacity

Sent when this session's inference cycles start or stop being skipped because every inference slot is busy.

```json
{"type": "status", "state": "busy", "reason": "gpu_saturated"}
```

```json
{"type": "status", "state": "ok"}
```

`busy` is sent once when the condition starts; `ok` once when it clears. While busy, audio keeps being buffered and partials are delayed.

---

### `flow_control` — buffer back-pressure

```json
{"type": "flow_control", "action": "pause"}
```

`pause` is sent when the buffer reaches the 20 s high-water mark and the server starts dropping incoming audio; `resume` is sent once the buffer drains below the 10 s low-water mark. It is informational — the server keeps dropping audio at the high-water mark whether or not the client honors it.

---

### `warning` — non-fatal notice

```json
{
  "type": "warning",
  "code": "buffer_full",
  "dropped_chunks": 10,
  "message": "Audio buffer full, dropping incoming audio"
}
```

| `code` | When it happens |
|---|---|
| `buffer_full` | The audio buffer is at the 20 s high-water mark and incoming chunks are being dropped. Sent every 10 dropped chunks while saturated, and once more when the episode ends if the last count was not a multiple of 10. `dropped_chunks` counts the current episode and resets afterwards |

---

### `error` — session error

```json
{
  "type": "error",
  "message": "Human-readable description of the error",
  "code": "AUTH_FAILED"
}
```

| `code` | When it happens |
|---|---|
| `AUTH_REQUIRED` | A token is required but was missing or not a string |
| `AUTH_FAILED` | The token is wrong |
| `NOT_CONFIGURED` | Audio or `end` (or any other message) was sent before `config` |
| `INVALID_MESSAGE` | JSON without a string `type` field |
| `UNKNOWN_TYPE` | `type` field with an unknown value |
| `PARSE_ERROR` | The text received is not valid JSON |
| `AUDIO_ERROR` | Error while processing an audio frame |
| `CONFIG_ERROR` | Error while initializing the engine (e.g. model not found) |
| `SESSION_TOO_LONG` | The session reached `MAX_SESSION_SEC` (default 1800 s) |

After an authentication error (`AUTH_REQUIRED`, `AUTH_FAILED`) or `SESSION_TOO_LONG` the server closes the connection immediately.

---

## Minimal Python example

```python
import asyncio
import websockets
import json
import numpy as np

async def transcribe(audio_float32: np.ndarray, server="ws://localhost:8003", token=None):
    async with websockets.connect(server) as ws:
        # 1. Configure the session
        config = {"type": "config", "language": "es"}
        if token:
            config["token"] = token
        await ws.send(json.dumps(config))

        # 2. Wait for ready
        msg = json.loads(await ws.recv())
        assert msg["type"] == "ready", f"Error: {msg}"

        # 3. Send audio in 500 ms chunks
        chunk_size = 8000  # 500 ms @ 16 kHz
        for i in range(0, len(audio_float32), chunk_size):
            chunk = audio_float32[i:i + chunk_size]
            await ws.send(chunk.tobytes())

            # Collect partial transcriptions if any arrive
            try:
                resp = await asyncio.wait_for(ws.recv(), timeout=0.01)
                print(json.loads(resp))
            except asyncio.TimeoutError:
                pass

        # 4. Signal the end
        await ws.send(json.dumps({"type": "end"}))

        # 5. Receive the final transcription (skip any late partials/status)
        while True:
            final = json.loads(await ws.recv())
            if final["type"] == "transcription" and final["is_final"]:
                return final["text"]
```

---

## Minimal JavaScript (Node.js) example

```javascript
const WebSocket = require('ws');

async function transcribe(audioFloat32, serverUrl = 'ws://localhost:8003', token = null) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(serverUrl);

    ws.on('open', () => {
      // 1. Configure the session
      const config = { type: 'config', language: 'es' };
      if (token) config.token = token;
      ws.send(JSON.stringify(config));
    });

    let configured = false;

    ws.on('message', (data) => {
      const msg = JSON.parse(data);

      if (msg.type === 'ready' && !configured) {
        configured = true;

        // 3. Send audio in 500 ms chunks (8000 samples)
        const chunkSize = 8000;
        for (let i = 0; i < audioFloat32.length; i += chunkSize) {
          const chunk = audioFloat32.slice(i, i + chunkSize);
          ws.send(Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength));
        }

        // 4. Signal the end
        ws.send(JSON.stringify({ type: 'end' }));

      } else if (msg.type === 'transcription') {
        if (msg.is_final) resolve(msg.text);
        else console.log('Partial:', msg.text);

      } else if (msg.type === 'error') {
        reject(new Error(`${msg.code}: ${msg.message}`));
      }
    });

    ws.on('error', reject);
  });
}
```

---

## Audio conversion with FFmpeg

If the source audio is not in the required format (float32, 16 kHz, mono):

```bash
# Any audio to raw float32 16 kHz mono
ffmpeg -i input.mp3 -ar 16000 -ac 1 -f f32le output.raw

# Inspect the format of a WAV
ffprobe -i audio.wav
```

---

## Included test client

The repository includes a test client at `clients/test_client.py`:

```bash
pip install websockets numpy sounddevice

# From a WAV file
python clients/test_client.py --file audio.wav --url ws://localhost:8003

# From the microphone
python clients/test_client.py --mic --url ws://localhost:8003

# With authentication
python clients/test_client.py --file audio.wav --token MY_TOKEN

# Synthetic audio (to test without real audio)
python clients/test_client.py --generate silence --duration 5
```

Without `--url` the client connects to `ws://localhost:9001` (the binary default).
