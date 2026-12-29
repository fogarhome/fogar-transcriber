# Transcription pipeline (protocol 2)

Source of truth: `src/whisper/SpeechSegmenter.h`, `src/whisper/TranscriptionPipeline.h`, `src/server/StreamingSession.h`. If this file and the code disagree, the code wins.

```
read thread ──feed()──► SpeechSegmenter (Silero VAD) ──closed chunks──► queue ──► worker thread ──► ChunkDecoder (whisper)
                                                                                        │
                                                                         onSegment / onPartial / onFinal / onBusy
```

Each chunk is decoded **once**. A `segment` never changes; there is no sliding window and no re-decoding of old audio.

## Segmentation rules (`SpeechSegmenter::Config` defaults)

- Speech if VAD probability ≥ `threshold` (`--vad-threshold`, 0.5); silence below `neg_threshold` (0.35); in between keeps the state.
- Cut a chunk after ≥ 1000 ms of speech (`min_chunk_speech_ms_to_cut`) followed by a pause ≥ 400 ms (`pause_ms`), or after any speech followed by a pause ≥ 1500 ms (`long_pause_ms`). The cut goes in the middle of the pause.
- Forced cut at `max_chunk_ms`: 20 s, with or without partials. Cut at the least speech-like frame of the last 3 s. Do not shorten it for partials: Whisper drops words at the edges of chunks that start or end mid-sentence, and 10 s chunks doubled those edges (FLEURS long dictations, 2026-12-14). With `audio_ctx` at the full 30 s, a shorter chunk saves no encoder time; a partial near the end of a long chunk does decode more tokens (bench criterion: GPU time with partials +15 % at most). A chunk that closes during a partial no longer waits for it: the partial is aborted (see Partials).
- Chunks with < 250 ms of speech are dropped (clicks, coughs). Silence before the first speech is trimmed to a 300 ms pre-roll.
- The VAD state (Silero LSTM, hysteresis) is never reset between utterances: the stream is continuous.
- Only `--vad-model` and `--vad-threshold` come from the server config on this path. The other `--vad-*` flags affect only `POST /v1/audio/transcriptions` (`VadGate`).

## Utterance end and the `final` contract

An utterance ends in exactly one of three ways; each produces one `final`:

| Cause | `reason` | `complete` |
|---|---|---|
| Client `commit` | absent | `true` |
| Endpointing (`start.endpointing.silence_ms` > 0, default off) | `endpointing` | `true` |
| Safety net: 60 s without speech (`MAX_SILENCE_SEC`) | `silence_timeout` | `true` |

Silence is counted from the last speech frame, and only once the utterance has had ≥ 250 ms of speech. Audio loss overrides the cause:

| Failure | `reason` | `complete` |
|---|---|---|
| A chunk got no inference slot within `chunk_slot_timeout` (10 s) | `gpu_timeout` | `false` |
| Whisper threw on a chunk | `decode_error` | `false` |
| The session dropped audio (back-pressure) | `buffer_full` | `false` |
| The global decode queue was full (`MAX_QUEUED_AUDIO_SEC`) | `queue_full` | `false` |

`final.text` is the concatenation of the utterance's segments. A commit with no new audio gives an empty `final` with `complete: true`. A chunk that decodes to blank text, or to a hallucination (`isHallucination`), produces no segment. The next utterance continues on the same connection; audio after the last commit is discarded when the client closes.

## Partials

Provisional guess for the **open chunk only**, replaced by the next `partial` or `segment`. At most one per `partial_interval` (1 s). They yield to confirmed text: they run only when the queue is empty and an inference slot is free right away, never take the last free slot (another session's chunk may need it), and do not start while a chunk of any session (WebSocket or HTTP stream) is waiting for a slot or decoding (`InferenceLimiter::confirmedPending()`).

A partial in flight is **aborted** as soon as it is stale: a chunk or an utterance end is queued in its pipeline, `stop()` was called, or any session's chunk starts waiting. `WhisperChunkDecoder` passes the check to whisper.cpp as `encoder_begin_callback` (before the encoder) and `abort_callback` (after the encoder and after every decoder step), so a final waits at most for one of those steps, not for the whole beam-search pass. The check is lock-free (atomics: `has_jobs_`, `stopping_`, the global count), because `feed()` holds the pipeline lock while it runs Silero. An aborted pass returns no text and is dropped like any stale guess; it counts in `transcription_inference_passes_total` and `_seconds_total` (also `transcription_inference_aborted_passes_total`) but not in `decoded_audio_seconds`. The ERROR lines whisper prints while unwinding an abort are filtered (`WhisperLog.h`, only while the abort flag of that thread is set). Chunks and finals are never aborted: same params, same prompt. Worst case for a final is one encoder pass (whisper checks only between graphs; hundreds of ms for large-v3-turbo on a GTX 1060), and a partial aborted after its encoder has still spent that encoder's GPU time.

The priority is process-wide on purpose (confirmed text first): while any session's chunk waits for or uses the GPU, partials of **all** sessions pause. A `POST /v1/audio/stream` upload with a backlog decodes chunks back to back, so it pauses every WebSocket session's partials until it catches up; several people dictating at once, whose chunks keep the GPU busy, make partials rare too. Only a partial that ran to the end uses up `partial_interval`: a refused one (a chunk goes first, or no slot to spare) or an aborted one tries again on the worker's next turn (~100 ms), so it starts as soon as the GPU is free. `POST /v1/audio/transcriptions` (whole files) does not count as a chunk here.

## Thread model

- **Read thread** (`StreamingSession::run`): parses messages, enforces the rate limit, the per-utterance audio cap (`MAX_SESSION_SEC`) and back-pressure, and calls `feed()` / `commit()`. `feed()` runs the VAD (CPU, fast) and queues closed chunks. It never waits for inference.
- **Worker thread** (one per `TranscriptionPipeline`): decodes queued chunks in order. Callbacks (`onSegment`, `onPartial`, `onFinal`, `onBusy`) run on this thread, without the pipeline lock and without an inference slot; an exception from a callback is logged and dropped. Chunks wait for a slot in short slices (so `stop()` is not held up) and report `onBusy(true)` / `onBusy(false)`.
- **Watchdog thread** (per session): idle deadline (`SESSION_TIMEOUT_SEC`), auth deadline (`AUTH_TIMEOUT_SEC`, a valid `start`) and a deadline on every write or close (10 s / 2 s). It never writes, so a client that stops reading cannot stall it. Asio ignores `SO_SNDTIMEO`/`SO_RCVTIMEO`, hence the forced `shutdown()`.
- **Whisper states**: no session owns one. The model's `WhisperStatePool` (owned by `ModelCache`, one state per inference slot, created on first use) lends one to each decode for the `whisper_full_with_state()` call and the reading of its results; the decode holds an `InferenceLimiter` slot meanwhile, so a free state always exists (else `borrow()` waits and throws after 30 s). A borrowed state has its text context (`prompt_past`, the only thing whisper carries between calls) cleared, so results do not depend on who used it before. When whisper frees a state itself (rc -7, it could not grow the KV cache) the lease is marked freed and the pool makes a new one.
- `stop()` / the destructor discard queued audio and return within ~100 ms plus any decode in progress; they may be called from a callback. The worker stops before the model is released.
- The next chunk's prompt is the last 200 characters of the utterance text so far.

## Back-pressure

`queuedAudioSeconds()` = closed chunks waiting to be decoded. At ≥ 40 s (twice the longest chunk) the session drops incoming audio and sends `flow_control` `pause` plus `warning` `buffer_full` (every 10 dropped chunks); below 20 s the read thread sends `resume` with the next accepted frame, and the utterance that lost audio ends with `reason: "buffer_full"`.
