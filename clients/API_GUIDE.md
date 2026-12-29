# Integration guide — fogar-transcriber API

The server exposes a WebSocket endpoint that receives streaming audio and returns real-time transcriptions. The same port also serves HTTP (`/health`, `/ready`, `/metrics`, and, when enabled, the OpenAI-compatible `POST /v1/audio/transcriptions` and the streaming upload `POST /v1/audio/stream` described below; see the [README](../README.md#http-endpoints)). `GET /ready` answers 503 `{"status": "busy"}` only when the global queue of audio waiting for the GPU is full (`MAX_QUEUED_AUDIO_SEC`), the same condition under which a new session is refused with `QUEUE_FULL`; busy decode slots alone still answer 200. The server listens on `127.0.0.1` by default and is meant to sit behind fogar-gateway.

This guide describes **WebSocket protocol 2**. Protocol 1 (`config` / `end` / `transcription`) is no longer supported.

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

## How it works

Audio is cut into chunks at pauses by Silero VAD (a pause of ≥ 400 ms after ≥ 1 s of speech; a chunk is also forced at 20 s). Each chunk is decoded **once** with Whisper and sent as a `segment` that never changes. While a chunk is still open, the server may send a `partial`: a provisional guess for that open chunk only.

An **utterance** is everything between two ends. It ends when the client sends `commit`, when endpointing fires (opt-in), or when the 60 s silence safety net fires. Every utterance ends with exactly one `final`. The connection stays open: the next audio starts a new utterance (numbered from 1 within the session).

---

## Session flow

```
Client                           Server
  │                                 │
  │──── WebSocket connect ─────────►│
  │                                 │
  │──── JSON: start ───────────────►│  (required before anything else)
  │◄─── JSON: ready ────────────────│
  │                                 │
  │──── Binary: audio chunk ───────►│
  │──── Binary: audio chunk ───────►│
  │◄─── JSON: partial ──────────────│  (guess for the open chunk)
  │──── Binary: audio chunk ───────►│
  │◄─── JSON: segment ──────────────│  (confirmed, never changes)
  │──── Binary: audio chunk ───────►│
  │◄─── JSON: partial ──────────────│
  │                                 │
  │──── JSON: commit ──────────────►│  (end of utterance 1)
  │◄─── JSON: segment ──────────────│  (the last chunk)
  │◄─── JSON: final ────────────────│
  │                                 │
  │──── Binary: audio chunk ───────►│  (utterance 2 starts)
  │            ...                  │
  │──── WebSocket close ───────────►│  (audio after the last commit is discarded)
```

---

## Client → server messages

### 1. `start` — open the session (required)

Must be the **first message** of the session. The server does not accept audio until it has received it. A second `start` is rejected with `ALREADY_STARTED`.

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

| Field | Type | Required | Description |
|---|---|---|---|
| `type` | string | yes | Always `"start"` |
| `protocol` | integer | yes | Must be `2`. Anything else is rejected with `PROTOCOL_UNSUPPORTED` and the connection closes |
| `token` | string | only if the server has auth enabled | Static authentication token (`AUTH_TOKEN`) |
| `language` | string | no | ISO 639-1 language code. Default: `"es"`. Use `"auto"` for automatic detection. An unknown code gives `INVALID_CONFIG` |
| `partials` | bool | no | Default `true`. With `false` no `partial` messages are sent and the open chunk is never decoded: each chunk costs one GPU pass, which makes the session cheaper and the end of an utterance slightly faster (bench, turbo q8_0 beam 5: 0.11 against 0.89 GPU s per audio s). Use it when nobody watches the text while speaking. `POST /v1/audio/stream` always runs this way |
| `prompt` | string | no | At most 1000 bytes. Appended to the server's initial prompt (`--whisper-initial-prompt`). Whisper keeps only the last ~223 prompt tokens, so a long `prompt` is cut from its start. For terms, prefer `vocabulary` |
| `endpointing` | object | no | `{"silence_ms": N}` with `N` an integer in `200`–`10000`. When set, the server ends the utterance by itself after `N` ms without speech (after the utterance had some speech). Off by default: only the client ends utterances |
| `vocabulary` | string[] | no | Up to 100 terms of 1–40 bytes, most important first (names, technical words). The server turns them into a Whisper prompt (`Glosario: a, b, c.`) and keeps as many as fit in 140 tokens, dropping from the end of the list; `ready.config.vocabulary_used` says how many. It goes after `prompt`, right before the context Whisper gets from the utterance so far: Whisper keeps only the last ~223 prompt tokens, so a long `prompt` is cut from its start, never the vocabulary. The operator's style prompt (`--whisper-style-prompt`), if set, goes before the client's `prompt` and only when there is a vocabulary; it is not counted in the 140 tokens and is among the first things cut when the prompt is too long |
| `replacements` | object[] | no | Up to 200 rules `{"id", "from", "to"}`: `from` and `to` 1–60 bytes, `id` 1–64 characters of `A-Z a-z 0-9 _ -`. Applied to `segment`, `partial` and `final` text: whole words, case-insensitive (also for accented capitals), longest `from` first (equal length: first in the list), `to` written exactly as given. Literal text, never regular expressions. Word boundaries are checked only around the match, so a `from` starting or ending with punctuation can match next to more punctuation |
| `text_mode` | string | no | `"clean"` (default) or `"literal"`; anything else, including `null`, gives `INVALID_CONFIG` (on purpose: omit the field for the default). In `clean` mode the **`final` text only** goes through deterministic text rules (see `final`): self-corrections, fillers, spoken numbers, dictated punctuation and lists. `literal` leaves it as Whisper wrote it (plus `replacements`). Echoed in `ready.config.text_mode`. An older server ignores the field, so check the echo |
| `subject` | string | no | An opaque pseudonym for the user, computed by the **gateway** (an HMAC with a key only it holds, no personal data): 16–128 characters of `A-Z a-z 0-9 _ -`. Anything else, including `null` and an empty string, gives `INVALID_CONFIG`. The transcriber has no other identity: it uses this only as the key of the stored data (see [Usage data](#usage-data-opt-in-get-and-delete-v1datasubject)), never as a metrics label and never in a log |
| `data_consent` | bool | no | Default `false`. `true` = the user agreed that this session's texts are kept. With a `subject` and a server store (`USAGE_DATA_DIR`), every `final` with text is stored; otherwise nothing is. Echoed as `ready.config.data_collection`. Not a boolean gives `INVALID_CONFIG` |

`vocabulary` and `replacements` are personal data: the server never logs them, only how many there are. An older server ignores unknown `start` fields, so check `ready.config.vocabulary_used` and `replacements_used` before relying on them.

**Supported languages** (selection): `"es"`, `"en"`, `"fr"`, `"de"`, `"it"`, `"pt"`, `"zh"`, `"ja"`, `"ko"`, `"ru"`, `"auto"` (any code supported by Whisper).

**Expected response:** a `ready` message, or an `error` (see below).

A protocol 1 client that sends `{"type":"config", ...}` gets `PROTOCOL_UNSUPPORTED` and the connection closes.

---

### 2. Audio — binary chunks

After receiving `ready`, send the audio data as **binary WebSocket frames** (not text).

**Required format:**
- Encoding: `float32` little-endian (int16 is **not** accepted)
- Sample rate: **16,000 Hz**
- Channels: **mono** (1 channel)
- Value range: `[-1.0, 1.0]`

**Recommended chunk size:** 100–500 ms of audio (1,600–8,000 samples = 6,400–32,000 bytes).

Limits:
- Any message (binary or text) larger than **1 MB**, or sustained input above roughly **200 KB/s**, closes the connection.
- A valid `start` must arrive within **10 s** of connecting (`AUTH_TIMEOUT_SEC`).
- A connection with no message at all for **30 s** (`SESSION_TIMEOUT_SEC`) is closed.
- One utterance may hold at most **30 min** of audio (`MAX_SESSION_SEC`, default 1800 s): beyond that the server sends `UTTERANCE_TOO_LONG` and closes. `commit` resets the count.
- An empty frame is ignored. A frame whose size is not a multiple of 4 is dropped, and the utterance ends with `complete: false` and `reason: "invalid_audio"`.

**Back-pressure.** Closed chunks wait in a decode queue. When it holds more than **40 s** of audio, new incoming audio is dropped and the server sends `flow_control` with `action: "pause"` and `warning` messages with `code: "buffer_full"`. Once the queue is below **20 s**, the next audio frame the client sends is accepted and the server sends `flow_control` with `action: "resume"`. The utterance that lost audio ends with `complete: false` and `reason: "buffer_full"`. The queue counts only chunks waiting for the GPU, not the chunk being decoded or the one still open. A client that stays near real time never gets there.

**Silence.** If an utterance has had speech and then 60 s pass without any (`MAX_SILENCE_SEC`), the server closes it on its own with `reason: "silence_timeout"`, keeping what was said. Keep sending audio while you wait: a silent connection is closed by the 30 s idle timeout above.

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

### 3. `commit` — end the current utterance

```json
{"type": "commit"}
```

Closes the open chunk, decodes it, and sends its `segment` (if it holds speech) followed by the `final`. A commit with no new audio still gets a `final`, with empty `text` and `complete: true`. The connection stays open for the next utterance.

There is no "end of session" message: the client ends the session by closing the WebSocket. Audio sent after the last `commit` is discarded, so always `commit` before closing and wait for the `final`.

---

## Server → client messages

All server messages are JSON **text WebSocket frames**.

### `ready` — session started

```json
{
  "type": "ready",
  "protocol": 2,
  "session_id": "session-1709123456789-4821",
  "config": {
    "language": "es",
    "sample_rate": 16000,
    "partials": true,
    "beam_size": 1,
    "endpointing": {"silence_ms": 1200},
    "text_mode": "clean",
    "vocabulary_used": 0,
    "replacements_used": 0,
    "data_collection": false
  }
}
```

`config` echoes the active settings; `endpointing` is `null` when it is off. `vocabulary_used` is how many `vocabulary` terms fit in the prompt; `replacements_used` how many rules are active. `data_collection` is `true` when this session's texts are being stored: consent given, a valid `subject` and a server store. It stays `true` even if the store is full (or the subject was erased meanwhile) and a record is dropped for that; it never carries the subject. An older server omits it, so a client that must be sure nothing is stored should treat a missing field as unknown, not as `false`.

---

### `segment` — confirmed text

```json
{"type": "segment", "utterance": 1, "index": 0, "text": " Hello, this is a test.", "start_ms": 0, "end_ms": 3200}
```

| Field | Type | Description |
|---|---|---|
| `utterance` | integer | Utterance number, from 1 |
| `index` | integer | Position of this segment in the utterance, from 0 |
| `text` | string | Decoded text of one chunk. **Never changes** afterwards. May start with a space |
| `start_ms`, `end_ms` | integer | Position of the chunk, relative to the start of the utterance |

A chunk that decodes to nothing (or to a recognised Whisper hallucination) produces no segment.

---

### `partial` — provisional guess

```json
{"type": "partial", "utterance": 1, "text": " Hello, this"}
```

A guess for the **open chunk only**, not for the whole utterance. The next `partial` or `segment` replaces it. Partials are sent at most about once per second, never delay a chunk, and are skipped (or cut short) while the server decodes confirmed text for any session or no inference slot is free: while other sessions' segments or a `POST /v1/audio/stream` upload keep the GPU busy, partials pause and resume when it is free. Not sent when `partials` is `false`.

---

### `final` — end of an utterance

```json
{"type": "final", "utterance": 1, "text": "Quedamos el miércoles.", "raw_text": "Quedamos el lunes, no, no, el miércoles.",
 "edits": [{"kind": "self_correction"}], "complete": true}
```

With a session `vocabulary` of `["Kubernetes"]`, a word Whisper was unsure of and that sounds like a term of it:

```json
{"type": "final", "utterance": 2, "text": "Despliega cubernetes en el clúster.", "raw_text": " Despliega cubernetes en el clúster.",
 "uncertain": [{"start": 10, "end": 20, "p": 0.41, "suggestion": "Kubernetes"}], "complete": true}
```

| Field | Type | Description |
|---|---|---|
| `text` | string | The utterance's text, for the user. In `clean` mode (default) it is `raw_text` after the text rules; in `literal` mode it equals `raw_text`. **It may differ from the segments:** segments are confirmed text and are never rewritten, so a correction ("el lunes, no, el miércoles"), a filler or a number written out can only change the `final`. A client that shows segments live should replace them with `final.text` when the utterance ends. **In `clean` mode `text` is trimmed** (no leading or trailing space; the segments and `raw_text` keep Whisper's leading space), so a client that joins several finals must add its own space between them |
| `raw_text` | string | Always present, even when equal to `text` and in `literal` mode: the concatenation of the segments with the `replacements` applied (once, over the whole utterance, so a rule whose `from` spans two segments changes this but not those segments), before the text rules. Use it to show what was actually said, or to learn from the user's corrections |
| `edits` | object[] | One `{"kind": "..."}` per change the text rules made, in order; `kind` is `self_correction`, `list`, `number`, `file`, `version`, `filler` or `punctuation`. Never any user text (privacy). Lists the rule edits only, not whitespace trimming or normalisation. Absent when nothing changed |
| `complete` | bool | `false` when audio was lost (see `reason`) |
| `reason` | string | Why the utterance ended or failed. Absent for a client `commit` |
| `uncertain` | object[] | Words Whisper was unsure of, as `{"start", "end", "p", "suggestion"?}`, in order. Absent when there are none or the operator turned it off (`UNCERTAIN_P_THRESHOLD=0`). **`start`/`end` are offsets in `text`, counted in Unicode code points** (not bytes; for text without emoji they equal JavaScript's UTF-16 indices), `end` exclusive, covering the word without its surrounding punctuation (Python: `text[start:end]`). `p` is Whisper's lowest token probability for the word (0-1, rounded to 3 decimals): the lower, the less sure. `suggestion`, when present, is a term of the session `vocabulary` that sounds like the word (a rough Spanish phonetic match, single-word terms only); it is a hint for the UI, never applied. **This field only marks: it never changes `text`, `raw_text` or the segments.** A flag is kept only if the word reaches `text` unchanged: a word that the text rules, the replacements or the optional LLM pass rewrote, merged or removed loses its flag, so a corrected passage has none. In `literal` mode the flags are still reported, over the (replaced) raw text. Never on `segment` or `partial`. The default threshold comes from the E3 measurement (README, "Doubtful words"). **Do not show the marks by default** until the threshold is measured on real dictations: on real voice about 4 of 5 flags are not errors |
| `applied_replacements` | string[] | Ids of the `replacements` that changed `raw_text` (the replacements run on the raw text, before the text rules; a match that wrote the same text does not count), each once. Absent when none applied. A client can send them back with the user's edits to detect a rule the user undid |

`reason` values:

| `reason` | `complete` | Meaning |
|---|---|---|
| *(absent)* | `true` | The client sent `commit` |
| `endpointing` | `true` | Endpointing fired (`start.endpointing`) |
| `silence_timeout` | `true` | 60 s without speech (`MAX_SILENCE_SEC`) |
| `gpu_timeout` | `false` | A chunk got no inference slot within the wait limit and was dropped |
| `decode_error` | `false` | Whisper failed on a chunk, or an audio frame could not be processed (`AUDIO_ERROR`) |
| `buffer_full` | `false` | Audio was dropped by back-pressure (see `flow_control`) |
| `queue_full` | `false` | Audio was dropped because the server's decode queue, all sessions together, was full |
| `invalid_audio` | `false` | A frame (or, in `POST /v1/audio/stream`, the end of the body) was not whole float32 samples and was dropped |

**Optional punctuation (off by default).** If the operator sets `PUNCTUATION_PORT`, a long final in Spanish that came out almost without marks (30 words or more, fewer than 5 % of them with a mark) gets punctuation and capitals in `text` from a small local model. Words, spaces and line breaks never change, `raw_text` keeps what Whisper wrote, `edits` does not mention it, and `literal` mode skips it. If that service is slow or down, `text` is the rules' output and the `final` arrives at most 1.7 s later.

**Optional LLM pass (off, not implemented yet: `TEXT_LLM_URL` is currently ignored).** Once the client exists, if the operator sets `TEXT_LLM_URL`, a model may refine `text` once more after the rules (never `raw_text`, never in `literal` mode). It is off by default and clients cannot turn it on. It never costs the client an error: if it is slow (more than `TEXT_LLM_TIMEOUT_MS`, default 800), unreachable or fails, `text` is the rules' output, and the `final` arrives at most that long later. The server writes only counts and sizes to its logs, never `text`, `raw_text`, `edits` or the vocabulary.

---

### `status` — inference capacity

Sent when this session's chunks are waiting for a free inference slot.

```json
{"type": "status", "state": "busy", "reason": "gpu_saturated"}
```

```json
{"type": "status", "state": "ok"}
```

`busy` is sent once when the wait starts; `ok` once when a slot frees up. While busy, audio keeps being queued and segments are delayed.

---

### `flow_control` — back-pressure

```json
{"type": "flow_control", "action": "pause"}
```

`pause` is sent when more than 40 s of audio waits to be decoded and the server starts dropping incoming audio; `resume` is sent with the first audio frame accepted after the queue falls below 20 s. It is informational — the server keeps dropping audio while over the limit whether or not the client honors it.

---

### `warning` — non-fatal notice

```json
{
  "type": "warning",
  "code": "buffer_full",
  "dropped_chunks": 10,
  "message": "Decode queue full, dropping incoming audio"
}
```

| `code` | When it happens |
|---|---|
| `buffer_full` | The decode queue is over the 40 s limit and incoming chunks are being dropped. Sent every 10 dropped chunks while saturated, and once more when the episode ends if the last count was not a multiple of 10. `dropped_chunks` counts the current episode and resets afterwards |

---

### `error` — session error

```json
{
  "type": "error",
  "message": "Human-readable description of the error",
  "code": "AUTH_FAILED"
}
```

| `code` | Closes | When it happens |
|---|---|---|
| `PROTOCOL_UNSUPPORTED` | yes | `start` without `"protocol": 2`, or a protocol 1 `config` message |
| `AUTH_REQUIRED` | yes | A token is required but was missing or not a string |
| `AUTH_FAILED` | yes | The token is wrong |
| `NOT_STARTED` | no | Audio, `commit` (or any other message) was sent before `start` |
| `ALREADY_STARTED` | no | A second `start` |
| `INVALID_CONFIG` | no | A `start` field has the wrong type or value (`language`, `partials`, `prompt`, `endpointing`, `text_mode`, `subject`, `data_consent`, `vocabulary`, `replacements`). The client may send `start` again |
| `INVALID_MESSAGE` | no | JSON without a string `type` field |
| `UNKNOWN_TYPE` | no | `type` field with an unknown value |
| `PARSE_ERROR` | no | The text received is not valid JSON |
| `AUDIO_ERROR` | no | Error while processing an audio frame |
| `CONFIG_ERROR` | yes | Error while initializing the engine (e.g. model not found) |
| `UTTERANCE_TOO_LONG` | yes | One utterance reached `MAX_SESSION_SEC` (default 1800 s) of audio |
| `TOO_MANY_SESSIONS` | yes | This token already holds `MAX_SESSIONS_PER_TOKEN` sessions (default 64) |
| `QUEUE_FULL` | yes | The server's decode queue is full; reconnect and retry later |

Exceeding the 1 MB message limit or the input rate limit closes the connection without an `error` message. So do 20 invalid messages before `start`, more than 256 pending utterances (commits whose finals the client never reads), and a client that stops reading: a message that cannot be written within 10 s ends the session.

---

## HTTP alternative: `POST /v1/audio/stream`

For clients that only want the whole text at the end, without protocol messages. The body is the audio; the server transcribes it **while it arrives**, with the same pipeline as the WebSocket, so when the body ends only the last chunk is left. Off unless `ENABLE_HTTP_API=true`.

```
POST /v1/audio/stream?language=es&endpointing_silence_ms=1000 HTTP/1.1
Authorization: Bearer <AUTH_TOKEN>              (if the server has one)
Content-Type: audio/pcm;rate=16000;encoding=float32
Transfer-Encoding: chunked                      (a Content-Length body works too)

<float32 little-endian, 16 kHz, mono, sent as it is recorded>
```

| Query parameter | Meaning |
|---|---|
| `language` | As in `start` (default `es`) |
| `prompt` | As in `start`, URL-encoded, at most 1000 bytes |
| `text_mode` | `clean` (default) or `literal`, as in `start` |
| `endpointing_silence_ms` | 200-10000: the response goes out at the first pause this long, without waiting for the end of the body |

Any other parameter is an error.

**Response `200`:** `{"text": "...", "raw_text": "...", "edits"?: [{"kind"}], "uncertain"?: [{"start", "end", "p", "suggestion"?}], "segments": [{"start_ms", "end_ms", "text"}], "complete": true, "reason"?: "..."}`, with the same `text` / `raw_text` / `edits` / `uncertain` / `reason` / `complete` contract as the WebSocket `final` (`text` may differ from the segments; `raw_text` is always there). The server closes the connection after answering. There are no partials, `busy` or `flow_control`: the client cannot read while it uploads, so back-pressure is TCP (the server stops reading while its decode queue is long).

| Status | When |
|---|---|
| `400` `INVALID_CONFIG` | Bad query parameter |
| `401` `AUTH_FAILED` | Missing or wrong token |
| `404` | The HTTP API is off |
| `413` `TOO_LARGE` / `TOO_LONG` | Body over `MAX_UPLOAD_BYTES`, or audio over `MAX_AUDIO_DURATION_SEC` (the connection may close before the client sent everything) |
| `415` | `Content-Type` is not `audio/pcm` |
| `429` `TOO_MANY_SESSIONS` | The token already holds `MAX_SESSIONS_PER_TOKEN` sessions (a stream counts as one) |
| `503` `QUEUE_FULL` | The decode queue is full (`Retry-After`) |

A client that sends nothing for `SESSION_TIMEOUT_SEC` (30 s) has its connection closed without a response.

---

## Learning from corrections: `POST /v1/vocabulary/candidates`

Off by default (`ENABLE_VOCABULARY_API=true` / `--enable-vocabulary-api`). Stateless and CPU only: no model, no GPU queue. It never stores anything; the caller (the gateway) counts how often each candidate repeats and decides what to learn.

**Request** (same token as the rest of the API, `Authorization: Bearer <token>`):

```json
{"dictated": "haz un rebase sobre Mine", "edited": "haz un rebase sobre main",
 "applied": [{"id": "r1", "from": "mina", "to": "main"}]}
```

| Field | Rules |
|---|---|
| `dictated` | What the user saw (the `final` text), at most 2048 bytes. Send the changed fragments with a few words of context, not whole documents |
| `edited` | What the user finally sent, at most 2048 bytes |
| `applied` | Optional. The rules behind `final.applied_replacements`, at most 10, each `{"id" ≤ 64 bytes, "from" ≤ 60, "to" ≤ 60}` (otherwise `400`) |

The whole body may be at most 24 KB (8 KB if this endpoint is off); a larger body closes the connection without an answer.

**Response `200`:**

```json
{"candidates": [{"kind": "vocabulary", "heard": "Mine", "term": "main", "confidence": 0.5}], "undone": []}
```

- A candidate is a change of 1–3 words into 1–3 words (each side at most 40 bytes) that **sounds like** what was transcribed. A changed word (`martes` → `jueves`), very short words (`el` → `en`), a change of only case, accents or punctuation, an insertion or a deletion gives nothing. If more than 30 % of the words changed (counting at least 4 words), it is a rewrite and gives nothing.
- `kind` is `vocabulary` (a term for `start.vocabulary`) or `replacement` (a rule for `start.replacements`). Replacements are only proposed from **one** heard word, when the server has a common-word list (`COMMON_WORDS_PATH`, one lowercase word per line) and that word is not in it: a rule on normal words (`a ver` → `haber`) would rewrite correct text. Without the list, only `vocabulary`.
- `undone` lists the `applied` rules the user reverted: the rule's `to` was in `dictated`, is gone from `edited`, and its `from` is back. Checked even when the rest of the text was rewritten. A revert never becomes a candidate.
- At most 10 candidates, each pair once per request. `confidence` is the sound similarity, 0–1, truncated to 2 decimals.

Errors: `401` (token), `400` (not a JSON object, wrong types, too many `applied`), `413` (a text over 2048 bytes). Error messages never echo the client's text, and the server never logs it.

## Usage data (opt-in): GET and DELETE /v1/data/{subject}

Off unless the operator sets `USAGE_DATA_DIR` (a directory on its own volume). The server then **refuses to start without `USAGE_DATA_TOKEN`** (32+ characters, different from `AUTH_TOKEN`, environment only). Meant for the gateway; the transcriber holds no identity of its own.

**What is stored**, only for sessions whose `start` has `data_consent: true` **and** a valid `subject`: one record per `final` that has text, **never audio**:

```json
{"v": 1, "subject": "…", "timestamp_ms": 1800000000000, "raw_text": "…", "text": "…",
 "edits": ["self_correction"], "vocabulary_used": 3, "complete": true}
```

`edits` are kinds only; the vocabulary terms and the replacements are never stored. The format is open on purpose: readers must ignore unknown fields. The text the user finally sent (what teaches the vocabulary) is known only to the gateway; a later version will add it as a `sent` field next to `text`. Nothing in this server writes it yet.

**Operator settings:** `USAGE_DATA_DIR` (empty = off), `USAGE_DATA_RETENTION_DAYS` (default 90, `0` = keep forever; purged at startup and every hour), `USAGE_DATA_MAX_BYTES` (default 1 GiB, `0` = unlimited; counted in 4 KiB blocks per record, as on disk, but not the directories (one per subject): size the volume above the cap; once reached, new records are dropped and counted in `transcription_rejected_total{reason="usage_store_full"}`, with no subject; records refused because their subject was erased go to `reason="usage_store_erased"`). Files are mode 0600 in directories 0700, written atomically, one directory per subject.

**Endpoints** (`Authorization: Bearer <USAGE_DATA_TOKEN>`; the clients' `AUTH_TOKEN` does **not** open them, so a leaked dictation token cannot read or erase anybody's texts; without a configured token they answer `403`; the token is checked before the subject):

| Request | Answer |
|---|---|
| `GET /v1/data/{subject}` | `200` `{"subject", "records": [...]}`, oldest first, `404` if nothing is stored, `500` if it could not be read |
| `DELETE /v1/data/{subject}` | `204`, or `404` if nothing was stored (a repeat is a `404`); `500` if the deletion failed: **some records may still be there, retry the `DELETE`** |

A `{subject}` that is not 16–128 characters of `A-Z a-z 0-9 _ -` is a `400`; a missing or wrong token is a `401`. Every answer, errors and `204` included, carries `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`.

**Contract for the gateway:**
- `subject` = HMAC(key, user id) in base64url or hex, at least 16 characters; the key never leaves the gateway. **Rotating the key unlinks every stored record at once** (they can no longer be exported or erased by user, only by retention): do it on purpose.
- Send `data_consent: true` only after the user's explicit, revocable opt-in. To revoke: stop sending it and `DELETE` the subject. A `DELETE` is final even for a session that is already open: the transcriber remembers when each subject was erased (in memory, until it restarts) and refuses the records of sessions that started before it; a session started after it stores again. Still close the user's sessions first, then `DELETE`, so nothing keeps dictating into a void.
- `GET` answers the right of access; the whole history comes in one response, bounded by the retention and the store size.
- Not part of this server: the user-facing endpoints and the consent screen (gateway). `POST /v1/audio/stream` takes no `subject` and stores nothing.

## Minimal Python example

```python
import asyncio
import websockets
import json
import numpy as np

async def transcribe(audio_float32: np.ndarray, server="ws://localhost:8003", token=None):
    async with websockets.connect(server) as ws:
        # 1. Start the session
        start = {"type": "start", "protocol": 2, "language": "es"}
        if token:
            start["token"] = token
        await ws.send(json.dumps(start))

        # 2. Wait for ready
        msg = json.loads(await ws.recv())
        assert msg["type"] == "ready", f"Error: {msg}"

        # 3. Send audio in 500 ms chunks
        chunk_size = 8000  # 500 ms @ 16 kHz
        for i in range(0, len(audio_float32), chunk_size):
            chunk = audio_float32[i:i + chunk_size]
            await ws.send(chunk.tobytes())

            # Print segments and partials if any arrive
            try:
                resp = await asyncio.wait_for(ws.recv(), timeout=0.01)
                print(json.loads(resp))
            except asyncio.TimeoutError:
                pass

        # 4. End the utterance
        await ws.send(json.dumps({"type": "commit"}))

        # 5. Wait for the final (skip late segments, partials and status)
        while True:
            msg = json.loads(await ws.recv())
            if msg["type"] == "final":
                return msg["text"]
            if msg["type"] == "error":
                raise RuntimeError(f"{msg['code']}: {msg['message']}")
```

---

## Minimal JavaScript (Node.js) example

```javascript
const WebSocket = require('ws');

async function transcribe(audioFloat32, serverUrl = 'ws://localhost:8003', token = null) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(serverUrl);

    ws.on('open', () => {
      // 1. Start the session
      const start = { type: 'start', protocol: 2, language: 'es' };
      if (token) start.token = token;
      ws.send(JSON.stringify(start));
    });

    let started = false;

    ws.on('message', (data) => {
      const msg = JSON.parse(data);

      if (msg.type === 'ready' && !started) {
        started = true;

        // 2. Send audio in 500 ms chunks (8000 samples)
        const chunkSize = 8000;
        for (let i = 0; i < audioFloat32.length; i += chunkSize) {
          const chunk = audioFloat32.slice(i, i + chunkSize);
          ws.send(Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength));
        }

        // 3. End the utterance
        ws.send(JSON.stringify({ type: 'commit' }));

      } else if (msg.type === 'segment') {
        console.log('Segment:', msg.text);

      } else if (msg.type === 'partial') {
        console.log('Partial:', msg.text);

      } else if (msg.type === 'final') {
        ws.close();
        resolve(msg.text);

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

# Without partials, ending utterances after 1.2 s of silence
python clients/test_client.py --file audio.wav --partials off --endpointing-ms 1200

# Synthetic audio (to test without real audio)
python clients/test_client.py --generate silence --duration 5
```

Without `--url` the client connects to `ws://localhost:9001` (the binary default).
