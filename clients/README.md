# Test clients

This directory contains example clients for testing the streaming transcription server.

## Python client

### Requirements

```bash
pip install websockets numpy sounddevice
```

### Usage

The client supports three modes of operation:

#### 1. Audio file
Sends an existing WAV file:
```bash
python test_client.py --file <file.wav>
```

#### 2. Microphone
Streams real-time audio from the default microphone:
```bash
python test_client.py --mic
```

#### 3. Audio generation
Generates test signals to check robustness and VAD:
```bash
# Silence (test VAD)
python test_client.py --generate silence --duration 5

# White noise (test robustness)
python test_client.py --generate noise --duration 5

# Pure tone (test signal processing)
python test_client.py --generate tone --freq 440

# Frequency sweep
python test_client.py --generate sweep --duration 5
```

### Common options

- `--url`: server URL (default: `ws://localhost:9001`; the Docker deployment listens on `ws://HOST:8003`)
- `--token`: authentication token (only needed if the server has auth enabled)
- `--partials on|off`: ask for provisional `partial` messages (default: `on`, the server default)
- `--endpointing-ms N`: let the server end an utterance after `N` ms of silence (200–10000; default: off)
- `--duration`: duration in seconds for generated audio (default: 5.0)
- `--freq`: tone frequency in Hz (default: 440.0)

### Audio format

The client accepts WAV files with the following characteristics:
- **Channels**: mono (1 channel) — if stereo, only the first channel is used
- **Sample rate**: 16 kHz (recommended) — other rates are sent as-is and will hurt accuracy, since the server always assumes 16 kHz
- **Format**: int16 or float32

### Converting audio with FFmpeg

If your audio is in another format, convert it with FFmpeg:

```bash
# Convert any audio to 16 kHz mono WAV
ffmpeg -i input.mp3 -ar 16000 -ac 1 -sample_fmt s16 output.wav

# From a video
ffmpeg -i video.mp4 -ar 16000 -ac 1 -sample_fmt s16 audio.wav
```

### Protocol

The client speaks WebSocket protocol 2 (full reference in [`API_GUIDE.md`](API_GUIDE.md)):

1. **Start** (required first message):
```json
{
  "type": "start",
  "protocol": 2,
  "token": "YOUR_TOKEN",
  "language": "es",
  "partials": true,
  "endpointing": {"silence_ms": 1200}
}
```
`protocol` is required. `token`, `language`, `partials`, `prompt` and `endpointing` are optional (`token` is only required if the server has auth enabled). The client sends `token`, `partials` and `endpointing` only when the matching option is given.

2. **Audio** (binary WebSocket frames, NOT JSON):

Audio data is sent as **binary WebSocket frames**: float32 little-endian, 16 kHz, mono. Recommended chunks of 100–500 ms (1,600–8,000 samples = 6,400–32,000 bytes).

3. **Commit** (ends the utterance):
```json
{"type": "commit"}
```
The client then waits for the `final` and closes the WebSocket. There is no end-of-session message.

### Server responses

- **`ready`**: session started, with `session_id` and the active `config`
- **`segment`**: a confirmed chunk of text that never changes, with `utterance`, `index`, `start_ms` and `end_ms` (relative to the start of the utterance)
- **`partial`**: a provisional guess for the open chunk only; the next `partial` or `segment` replaces it
- **`final`**: the utterance is over; `text` is the concatenation of its segments. `reason` is absent for a client `commit`; `complete: false` means audio was lost (`gpu_timeout`, `decode_error`, `buffer_full`, `queue_full`)
- **`status`**: `state: "busy"` / `"ok"` when inference capacity is saturated / recovers
- **`flow_control`**: `action: "pause"` / `"resume"` around decode-queue saturation
- **`warning`**: non-fatal notice, e.g. `"code": "buffer_full"` when audio is being dropped
- **`error`**: session error with a `code` (see `clients/API_GUIDE.md` for the full list)

The included Python client prints `segment`, `partial`, `final`, `warning` and `error` messages; it ignores `status` and `flow_control`.

## Web client (coming soon)

HTML/JavaScript client that captures real-time microphone audio.

## Example output

`⚪` marks a partial, `🟢` a confirmed segment and `🔴` the final.

```
🔌 Connecting to ws://localhost:9001...
✓ Connected
⚙️  Sending start: {'type': 'start', 'protocol': 2, 'language': 'es'}
✓ Server ready: {'type': 'ready', 'protocol': 2, 'session_id': 'session-1234567890-5678', ...}
📁 Loading audio: test.wav
   Format: 1 channel(s), 16000Hz, 16bits
📤 Sending audio in 500ms chunks...
⚪ Hello world, how
🟢 [0-2100 ms] Hello world, how are you
✓ Sent 10 chunks
🏁 Commit sent
⏳ Waiting for the final transcription...
🔴 Hello world, how are you
👋 Disconnected
```
