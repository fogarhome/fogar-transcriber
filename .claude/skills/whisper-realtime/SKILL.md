---
name: whisper-realtime
description: >
  Expert skill for real-time audio transcription using whisper.cpp in C++ projects.
  ALWAYS use this skill when the user is working with: whisper.cpp (submodule or dependency),
  SpeechSegmenter, TranscriptionPipeline, ChunkDecoder, ModelCache, InferenceLimiter,
  real-time audio via WebSocket, VAD-based chunking, lag accumulation in transcription,
  VAD tuning, whisper_full_with_state(), whisper_full_params tuning, CMake integration of
  whisper.cpp as a git submodule, threading models for non-blocking inference, GGML/CUDA build
  issues, or any C++ server receiving PCM audio over WebSocket and transcribing with Whisper.
  Also trigger for: segment/partial/final message design, utterance endpointing, high-pass filtering
  of PCM, beam search vs greedy tradeoffs, or performance problems in whisper inference.
  This skill contains battle-tested patterns specific to this architecture
  (StreamingSession + TranscriptionPipeline) with ModelCache singleton.
---

# whisper-realtime Skill

Expert knowledge for the exact architecture of this project (`fogar-transcriber`, binary `build/fogar-transcriber`).

Architecture (WebSocket protocol 2):
- `StreamingSession<Stream>` (`src/server/`) speaks the protocol: `start` → `ready`, binary audio, `commit` → `final`. The read loop only feeds audio and never waits for inference.
- `SpeechSegmenter` (Silero VAD) cuts the stream at pauses into chunks and decides when an utterance ends.
- `TranscriptionPipeline` queues closed chunks; one worker thread decodes each chunk **once** through a `ChunkDecoder` (`WhisperChunkDecoder`, one `whisper_full_with_state()` call) and calls back `segment` (never changes), `partial` (guess for the open chunk only) and `final` (end of an utterance).
- `ModelCache` (shared model, TTL unload) and `InferenceLimiter` (concurrent decode cap) are shared by all sessions.
- There is no sliding window, no re-decoding of audio, no flush loop and no per-session VAD threshold.

Facts to keep in mind (all verified against the code):
- Auth is a single optional static token (`AUTH_TOKEN` / `--auth-token`, checked in the WebSocket `start` message and the `Authorization: Bearer` header of the HTTP endpoint). There is no external auth API.
- The streaming audio format is raw float32 little-endian, 16 kHz, mono. When more than 20 s of audio waits to be decoded, incoming chunks are dropped (`flow_control` pause, resume below 10 s).
- Silero VAD is always on and needs `--vad-model`. On the WebSocket path only `--vad-threshold` applies; the other `--vad-*` flags affect only `POST /v1/audio/transcriptions` (`VadGate`). All are CLI-only.
- A protocol 1 `config` message is rejected with `PROTOCOL_UNSUPPORTED`.

Read `references/pipeline.md` for segmentation rules, the `reason` / `complete` contract and the thread model.
Read `references/cmake-submodule.md` for build troubleshooting.
