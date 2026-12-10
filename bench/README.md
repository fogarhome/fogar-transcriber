# Benchmark

Measures what a dictation costs on a running server: latency from the end of speech to the final transcript, word error rate and Whisper inference cost. Use it before and after any change to the engine.

## What it measures

Each dictation is streamed over the WebSocket (protocol 2) at real-time pace (100 ms chunks, one per 100 ms of wall time, like a microphone), and `commit` is sent right after the audio, like releasing a push-to-talk key. With `--endpointing-ms`, finals that the server closes on its own before the commit are joined into the dictation's text.

| Field | Meaning |
|---|---|
| `latency_voice_ms` | Last chunk with voice sent → final transcript received (p50/p95 in the summary). The chunk goes out up to `--chunk-ms` after the real end of speech, as a microphone would deliver it |
| `latency_end_ms` | `commit` sent → final transcript received |
| `partials`, `segments` | Messages received while speaking (`--partials on` is the server's default) |
| `wer` / `wer_raw` | Word error rate, normalized (lowercase, no punctuation, accents kept) and as-is. The summary aggregates errors over reference words, not a mean of per-dictation WERs |
| `passes` | Whisper decode passes for the dictation |
| `decoded_s / audio_s` | How many times each second of audio went through Whisper |
| `inference_s` | Wall time inside Whisper; per second of audio, it approximates GPU time when one session runs alone |

The cost fields come from the server's `/metrics` counters (`transcription_inference_*`, `transcription_*_audio_seconds_total`), read before and after each dictation. Run one benchmark at a time against an otherwise idle server, or the counters include other sessions.

## Datasets

A dataset is a directory with `manifest.jsonl`, one JSON object per line:

```json
{"id": "d01", "audio": "d01.wav", "text": "Reference transcript.", "speech_end_s": 4.2}
```

Audio must be 16 kHz mono PCM16 WAV. `speech_end_s` is optional; without it, the end of speech is found from the audio energy.

**Personal recordings never go into this repository.** Keep them in a local folder and pass it with `--dataset`.

### Public set (FLEURS)

`fleurs.py` builds 25 Spanish dictations (about 11 minutes in total) from [FLEURS](https://huggingface.co/datasets/google/fleurs) `es_419` (Conneau et al., 2022, licensed **CC BY 4.0**):

- 10 single sentences;
- 10 dictations of 3 sentences with 0.3-1.5 s pauses;
- 5 dictations of 7 sentences with 0.05-0.15 s gaps, about one minute of nearly continuous speech.

It downloads a pinned revision (about 580 MB, checked by SHA-256) into a cache directory and writes the WAVs outside the repository. The audio is Latin American read speech: it is useful for comparing versions, not as a stand-in for real dictation.

```bash
python3 -I bench/fleurs.py --cache ~/fogar-bench/cache --out ~/fogar-bench/fleurs-es
```

## Running

```bash
pip install websockets
python3 bench/bench.py --url ws://127.0.0.1:8003 --dataset ~/fogar-bench/fleurs-es \
  --out ~/fogar-bench/results/$(date +%F)-baseline.json \
  --label "v2.0.0 turbo-q8 beam1" --meta model=large-v3-turbo-q8_0 --meta gpu="GTX 1060 3GB"
```

- `--limit N` runs only the first N dictations.
- `--tail-silence-ms` adds silence before `commit`, for clients that keep the microphone open (both providers).
- `--partials off` and `--endpointing-ms N` set those session options (fogar only).
- `--provider fogar-http` sends each dictation as a chunked `POST /v1/audio/stream` at the same pace, with the same `--url ws://host:port` (the server needs `ENABLE_HTTP_API=true`). `latency_end_ms` counts from the end of the body.
- A dictation that fails (timeout, closed without a final) is reported as an error and the run continues; the exit code is 1 if any failed.
- If the server has `AUTH_TOKEN`, pass it in `TRANSCRIBER_TOKEN`, never on the command line.
- `--provider elevenlabs --url wss://api.elevenlabs.io/v1/speech-to-text/realtime` runs the same dictations against ElevenLabs realtime STT (the gateway's current provider, with a single manual commit) as a reference. The key goes in `ELEVENLABS_API_KEY`. This sends the audio to a third party: use it only with the public set unless the owner of the recordings agrees.

Results are written as JSON: per-dictation rows, a summary and the metadata you passed. They include transcripts, so keep them outside the repository too.

## Tests

```bash
python3 bench/test_bench.py
```

These tests need no server, GPU or model, and also run in CI.
