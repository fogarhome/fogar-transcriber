#!/usr/bin/env python3
"""Benchmark for fogar-transcriber: latency, WER and inference cost per dictation.

Each dictation is streamed over the WebSocket at real-time pace (one chunk per
chunk length of wall time, like a microphone), and `end` is sent right after the
audio (like releasing a push-to-talk key). Per dictation it measures:

  latency_voice_ms  last chunk with voice sent -> final transcript received
  latency_end_ms    `end` sent -> final transcript received
  wer / wer_raw     word error rate, normalized and as-is
  passes, decoded_s, received_s, inference_s   deltas of the server's /metrics

Dataset: a directory with `manifest.jsonl`, one JSON object per line:
  {"id": "...", "audio": "relative/or/absolute.wav", "text": "reference", "speech_end_s": 3.21}
`speech_end_s` is optional (computed from the audio when absent). WAV: 16 kHz mono PCM16.
Keep personal recordings outside the repository; point --dataset at them.

Usage:
  python3 bench/bench.py --url ws://127.0.0.1:8003 --dataset ~/fogar-bench/fleurs-es --out run.json
  TRANSCRIBER_TOKEN=... python3 bench/bench.py ...        # only if the server has AUTH_TOKEN
  ELEVENLABS_API_KEY=... python3 bench/bench.py --provider elevenlabs ...   # reference run

Dependencies: Python >= 3.10 and `websockets` (as clients/test_client.py).
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import datetime as dt
import json
import math
import os
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import wave
from pathlib import Path

SAMPLE_RATE = 16000


# ── Audio ────────────────────────────────────────────────────────────────────

def read_wav(path) -> array.array:
    """16 kHz mono PCM16 WAV (path or binary file) -> int16 samples. Anything else is
    rejected, never resampled."""
    with wave.open(str(path) if isinstance(path, Path) else path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(
                f"{path}: need 16 kHz mono 16-bit PCM, got {w.getframerate()} Hz, "
                f"{w.getnchannels()} ch, {8 * w.getsampwidth()} bit"
            )
        pcm = array.array("h")
        pcm.frombytes(w.readframes(w.getnframes()))
    if sys.byteorder == "big":
        pcm.byteswap()
    return pcm


def speech_end_s(pcm: array.array, frame_ms: int = 20, rel_threshold: float = 0.1) -> float:
    """End of the last frame whose RMS reaches `rel_threshold` x the loudest frame's RMS.

    Good enough for clean read speech; personal datasets can set `speech_end_s` by hand.
    """
    n = SAMPLE_RATE * frame_ms // 1000
    rms = [
        math.sqrt(sum(s * s for s in pcm[i:i + n]) / len(pcm[i:i + n]))
        for i in range(0, len(pcm), n)
    ]
    if not rms or max(rms) == 0:
        return 0.0
    threshold = max(rms) * rel_threshold
    last = max(i for i, r in enumerate(rms) if r >= threshold)
    return min(len(pcm), (last + 1) * n) / SAMPLE_RATE


def to_float32_bytes(pcm: array.array) -> bytes:
    out = array.array("f", (s / 32768.0 for s in pcm))
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def to_pcm16_bytes(pcm: array.array) -> bytes:
    out = array.array("h", pcm)
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


# ── Text and statistics ──────────────────────────────────────────────────────

def normalize(text: str) -> str:
    """Lowercase, drop punctuation (including ¿ and ¡), collapse whitespace. Accents stay."""
    kept = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text.lower())
    return " ".join(kept.split())


def word_errors(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def wer_counts(ref: str, hyp: str, normalized: bool) -> tuple[int, int]:
    """(errors, reference words). Aggregate WER = sum(errors) / sum(words), not a mean of WERs."""
    if normalized:
        ref, hyp = normalize(ref), normalize(hyp)
    r, h = ref.split(), hyp.split()
    return word_errors(r, h), len(r)


def percentile(values: list[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


# ── Server metrics ───────────────────────────────────────────────────────────

COUNTERS = {
    "passes": "transcription_inference_passes_total",
    "inference_s": "transcription_inference_seconds_total",
    "decoded_s": "transcription_decoded_audio_seconds_total",
    "received_s": "transcription_received_audio_seconds_total",
}


def parse_metrics(text: str) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.partition(" ")
            try:
                out[name] = float(value)
            except ValueError:
                pass
    return out


def metrics_url_for(ws_url: str) -> str:
    u = urllib.parse.urlsplit(ws_url)
    scheme = {"ws": "http", "wss": "https"}.get(u.scheme)
    if scheme is None:
        raise ValueError(f"not a ws:// or wss:// URL: {ws_url}")
    return urllib.parse.urlunsplit((scheme, u.netloc, "/metrics", "", ""))


def fetch_metrics(url: str, tries: int = 5) -> dict[str, float]:
    """Retries briefly: right after a dictation the closing WebSocket can still hold the
    server's per-IP connection slot, and the server resets the new connection."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=10) as r:  # noqa: S310 — URL from --url
                return parse_metrics(r.read().decode())
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    return {}


# ── Streaming clients ────────────────────────────────────────────────────────

async def _paced(chunks: list[bytes], chunk_s: float, send, voice_chunk: int) -> float:
    """Send chunk i once (i+1) chunk lengths have elapsed, as a microphone delivers it.
    Returns the monotonic time the chunk holding the end of speech was sent."""
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    t_voice = t0
    for i, chunk in enumerate(chunks):
        await asyncio.sleep(max(0.0, t0 + (i + 1) * chunk_s - loop.time()))
        await send(i, chunk)
        if i == voice_chunk:
            t_voice = time.monotonic()
    return t_voice


def _split(pcm: array.array, chunk_samples: int) -> list[array.array]:
    return [pcm[i:i + chunk_samples] for i in range(0, len(pcm), chunk_samples)]


async def run_fogar(url: str, pcm: array.array, speech_end: float, args) -> dict:
    """One dictation against fogar-transcriber (protocol 2: start -> audio -> commit -> final)."""
    import websockets  # imported here so the pure functions above need no third-party module

    chunk_samples = SAMPLE_RATE * args.chunk_ms // 1000
    chunks = [to_float32_bytes(c) for c in _split(pcm, chunk_samples)]
    voice_chunk = min(len(chunks) - 1, int(speech_end * SAMPLE_RATE) // chunk_samples)
    res = {"partials": 0, "segments": 0, "busy": 0, "buffer_full": 0, "flow_pause": 0, "errors": []}

    async with websockets.connect(url, max_size=2**22, close_timeout=2) as ws:
        cfg = {"type": "start", "protocol": 2, "language": args.language, "partials": args.partials == "on"}
        if args.endpointing_ms:
            cfg["endpointing"] = {"silence_ms": args.endpointing_ms}
        if os.environ.get("TRANSCRIBER_TOKEN"):
            cfg["token"] = os.environ["TRANSCRIBER_TOKEN"]
        await ws.send(json.dumps(cfg))
        ready = json.loads(await asyncio.wait_for(ws.recv(), 30))
        if ready.get("type") != "ready":
            raise RuntimeError(f"no ready: {ready.get('type')} {ready.get('code')}")
        res["beam_size"] = ready.get("config", {}).get("beam_size")

        final: asyncio.Future = asyncio.get_running_loop().create_future()

        async def receive():
            try:
                await _receive_fogar(ws, final, res)
            except Exception as ex:  # bad JSON or a broken socket: fail now, not at the timeout
                if not final.done():
                    final.set_exception(ex)
            if not final.done():
                final.set_exception(ConnectionError("closed without a final transcript"))

        rx = asyncio.create_task(receive())
        try:
            t_voice = await _paced(chunks, args.chunk_ms / 1000,
                                   lambda _i, c: ws.send(c), voice_chunk)
            await ws.send(json.dumps({"type": "commit"}))
            t_end = time.monotonic()
            t_final, msg = await asyncio.wait_for(final, args.final_timeout_s)
        finally:
            rx.cancel()

    res.pop("finals", None)  # transcripts: only the joined text is kept
    res.update(
        text=msg.get("text", ""),
        complete=msg.get("complete", True),
        latency_voice_ms=(t_final - t_voice) * 1000,
        latency_end_ms=(t_final - t_end) * 1000,
    )
    return res


async def _receive_fogar(ws, final: asyncio.Future, res: dict) -> None:
    async for raw in ws:
        if not isinstance(raw, str):
            continue
        m = json.loads(raw)
        t = m.get("type")
        if t == "final":
            # With endpointing, earlier finals may close the dictation in parts: join their text.
            res.setdefault("finals", []).append(m)
            if m.get("reason") in ("endpointing", "silence_timeout"):
                continue
            if not final.done():
                text = "".join(f.get("text", "") for f in res["finals"])
                complete = all(f.get("complete", True) for f in res["finals"])
                final.set_result((time.monotonic(), {**m, "text": text, "complete": complete}))
        elif t == "partial":
            res["partials"] += 1
        elif t == "segment":
            res["segments"] += 1
        elif t == "status" and m.get("state") == "busy":
            res["busy"] += 1
        elif t == "warning" and m.get("code") == "buffer_full":
            res["buffer_full"] += 1
        elif t == "flow_control" and m.get("action") == "pause":
            res["flow_pause"] += 1
        elif t == "error":
            res["errors"].append(m.get("code"))


async def run_fogar_http(url: str, pcm: array.array, speech_end: float, args) -> dict:
    """One dictation through POST /v1/audio/stream: a chunked body at real-time pace,
    the transcript in the response. `url` is the server's ws:// or http:// base."""
    return await asyncio.to_thread(_fogar_http_blocking, url, pcm, speech_end, args)


def _fogar_http_blocking(url: str, pcm: array.array, speech_end: float, args) -> dict:
    import http.client

    u = urllib.parse.urlsplit(url)
    secure = u.scheme in ("https", "wss")
    conn_cls = http.client.HTTPSConnection if secure else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port, timeout=args.final_timeout_s)
    query = {"language": args.language}
    if args.endpointing_ms:
        query["endpointing_silence_ms"] = str(args.endpointing_ms)
    headers = {"Content-Type": "audio/pcm;rate=16000;encoding=float32"}
    if os.environ.get("TRANSCRIBER_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["TRANSCRIBER_TOKEN"]

    chunk_samples = SAMPLE_RATE * args.chunk_ms // 1000
    chunks = [to_float32_bytes(c) for c in _split(pcm, chunk_samples)]
    voice_chunk = min(len(chunks) - 1, int(speech_end * SAMPLE_RATE) // chunk_samples)
    marks = {}

    def body():
        t0 = time.monotonic()
        for i, c in enumerate(chunks):
            time.sleep(max(0.0, t0 + (i + 1) * args.chunk_ms / 1000 - time.monotonic()))
            yield c
            if i == voice_chunk:
                marks["voice"] = time.monotonic()
        marks["end"] = time.monotonic()   # the last chunk is out: the body ends

    conn.request("POST", "/v1/audio/stream?" + urllib.parse.urlencode(query), body=body(),
                 headers=headers, encode_chunked=True)
    resp = conn.getresponse()
    data = resp.read()
    t_final = time.monotonic()
    conn.close()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}")
    msg = json.loads(data)
    return {
        "partials": 0,
        "segments": len(msg.get("segments", [])),
        "busy": 0, "buffer_full": 0, "flow_pause": 0, "errors": [],
        "text": msg.get("text", ""),
        "complete": msg.get("complete", True),
        "latency_voice_ms": (t_final - marks.get("voice", t_final)) * 1000,
        "latency_end_ms": (t_final - marks.get("end", t_final)) * 1000,
    }


async def run_elevenlabs(url: str, pcm: array.array, speech_end: float, args) -> dict:
    """Reference: ElevenLabs realtime STT (the gateway's provider) with a single manual commit."""
    import websockets

    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        raise SystemExit("ELEVENLABS_API_KEY is not set")
    query = urllib.parse.urlencode({
        "model_id": args.elevenlabs_model,
        "audio_format": "pcm_16000",
        "language_code": args.language,
        "commit_strategy": "manual",
    })
    chunk_samples = SAMPLE_RATE * args.chunk_ms // 1000
    chunks = [to_pcm16_bytes(c) for c in _split(pcm, chunk_samples)]
    voice_chunk = min(len(chunks) - 1, int(speech_end * SAMPLE_RATE) // chunk_samples)
    res = {"partials": 0, "busy": 0, "buffer_full": 0, "flow_pause": 0, "errors": []}

    def frame(pcm16: bytes, commit: bool) -> str:
        return json.dumps({
            "message_type": "input_audio_chunk",
            "audio_base_64": base64.b64encode(pcm16).decode(),
            "commit": commit,
            "sample_rate": SAMPLE_RATE,
        })

    async with websockets.connect(
        f"{url}?{query}", additional_headers={"xi-api-key": key}, close_timeout=2
    ) as ws:
        final: asyncio.Future = asyncio.get_running_loop().create_future()

        async def receive():
            try:
                async for raw in ws:
                    m = json.loads(raw)
                    t = m.get("message_type")
                    if t == "committed_transcript" and not final.done():
                        final.set_result((time.monotonic(), m))
                    elif t == "partial_transcript":
                        res["partials"] += 1
                    elif t and "error" in t:
                        res["errors"].append(t)
            except Exception as ex:
                if not final.done():
                    final.set_exception(ex)
            if not final.done():
                final.set_exception(ConnectionError("closed without a committed transcript"))

        rx = asyncio.create_task(receive())
        try:
            # The last chunk carries the commit (like releasing the key), so `end` = that send.
            last = len(chunks) - 1
            t_voice = await _paced(chunks, args.chunk_ms / 1000,
                                   lambda i, c: ws.send(frame(c, i == last)), voice_chunk)
            t_end = time.monotonic()
            t_final, msg = await asyncio.wait_for(final, args.final_timeout_s)
        finally:
            rx.cancel()

    res.update(
        text=msg.get("text", ""),
        complete=True,
        latency_voice_ms=(t_final - t_voice) * 1000,
        latency_end_ms=(t_final - t_end) * 1000,
    )
    return res


# ── Report ───────────────────────────────────────────────────────────────────

def load_manifest(dataset: Path) -> list[dict]:
    entries = []
    with open(dataset / "manifest.jsonl", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                e = json.loads(line)
                if "audio" not in e or "text" not in e:
                    raise ValueError(f"manifest.jsonl line {n}: needs 'audio' and 'text'")
                e.setdefault("id", Path(e["audio"]).stem)
                entries.append(e)
    return entries


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]

    def pct(key, p):
        return percentile([r[key] for r in ok], p)

    def total(key):
        return sum(r.get(key) or 0 for r in ok)

    # Cost per second the server actually received (includes --tail-silence-ms); the WAV
    # length only when /metrics was not read.
    has_received = bool(ok) and all("received_s" in r for r in ok)
    received = total("received_s") if has_received else total("audio_s")
    summary = {
        "dictations": len(rows),
        "failed": len(rows) - len(ok),
        "audio_s": total("audio_s"),
        "latency_voice_ms_p50": pct("latency_voice_ms", 50),
        "latency_voice_ms_p95": pct("latency_voice_ms", 95),
        "latency_end_ms_p50": pct("latency_end_ms", 50),
        "latency_end_ms_p95": pct("latency_end_ms", 95),
        "wer": total("errors") / total("ref_words") if total("ref_words") else None,
        "wer_raw": total("errors_raw") / total("ref_words_raw") if total("ref_words_raw") else None,
        "incomplete": sum(1 for r in ok if r.get("complete") is False),
        "buffer_full": total("buffer_full"),
    }
    if any("passes" in r for r in ok):
        summary.update(
            passes_per_dictation=total("passes") / len(ok) if ok else None,
            overdecode=total("decoded_s") / received if received else None,
            inference_s_per_audio_s=total("inference_s") / received if received else None,
        )
    return summary


def fmt(v, digits=0, pct=False):
    if v is None:
        return "-"
    return f"{v * 100:.1f}%" if pct else f"{v:.{digits}f}"


def print_table(rows: list[dict], summary: dict) -> None:
    print(f"{'id':<28}{'dur s':>7}{'L_voz ms':>10}{'L_end ms':>10}{'WER':>8}{'passes':>8}{'x dec':>7}")
    for r in rows:
        if "error" in r:
            print(f"{r['id'][:27]:<28}{fmt(r['audio_s'], 1):>7}  ERROR {r['error']}")
            continue
        base = r.get("received_s") or r["audio_s"]
        over = r["decoded_s"] / base if r.get("decoded_s") is not None and base else None
        print(f"{r['id'][:27]:<28}{fmt(r['audio_s'], 1):>7}{fmt(r['latency_voice_ms']):>10}"
              f"{fmt(r['latency_end_ms']):>10}{fmt(r['wer'], pct=True):>8}"
              f"{fmt(r.get('passes')):>8}{fmt(over, 1):>7}")
    s = summary
    print(f"\n{s['dictations']} dictations ({s['failed']} failed), {fmt(s['audio_s'], 0)} s of audio")
    print(f"L_voz p50/p95: {fmt(s['latency_voice_ms_p50'])} / {fmt(s['latency_voice_ms_p95'])} ms   "
          f"L_end p50/p95: {fmt(s['latency_end_ms_p50'])} / {fmt(s['latency_end_ms_p95'])} ms")
    print(f"WER: {fmt(s['wer'], pct=True)} (raw {fmt(s['wer_raw'], pct=True)})   "
          f"incomplete: {s['incomplete']}   buffer_full warnings: {s['buffer_full']}")
    if "overdecode" in s:
        print(f"passes/dictation: {fmt(s['passes_per_dictation'], 1)}   "
              f"decoded/received: {fmt(s['overdecode'], 2)}x   "
              f"inference s per audio s: {fmt(s['inference_s_per_audio_s'], 3)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True, help="ws://host:port of the transcriber, or the "
                    "ElevenLabs realtime URL with --provider elevenlabs")
    ap.add_argument("--dataset", required=True, type=Path, help="directory with manifest.jsonl")
    ap.add_argument("--out", type=Path, help="write the full results here (JSON)")
    ap.add_argument("--provider", choices=["fogar", "fogar-http", "elevenlabs"], default="fogar",
                    help="fogar: WebSocket; fogar-http: POST /v1/audio/stream (same --url ws://host:port)")
    ap.add_argument("--elevenlabs-model", default="scribe_v2_realtime")
    ap.add_argument("--language", default="es")
    ap.add_argument("--chunk-ms", type=int, default=100)
    ap.add_argument("--tail-silence-ms", type=int, default=0,
                    help="silence sent after the audio before `commit` (micro left open)")
    ap.add_argument("--partials", choices=["on", "off"], default="on",
                    help="ask fogar-transcriber for partials (its default is on)")
    ap.add_argument("--endpointing-ms", type=int, default=0,
                    help="ask fogar-transcriber to end utterances after this much silence")
    ap.add_argument("--limit", type=int, help="only the first N dictations (quick runs)")
    ap.add_argument("--final-timeout-s", type=float, default=60.0)
    ap.add_argument("--metrics-url", help="default: /metrics on the --url host (fogar only)")
    ap.add_argument("--label", default="", help="free text stored in the results, e.g. 'v2.0.0 beam1'")
    ap.add_argument("--meta", action="append", default=[], metavar="KEY=VALUE",
                    help="extra metadata stored in the results (model, gpu, whisper.cpp ...)")
    args = ap.parse_args(argv)

    entries = load_manifest(args.dataset)[: args.limit]
    run = {"fogar": run_fogar, "fogar-http": run_fogar_http, "elevenlabs": run_elevenlabs}[args.provider]
    metrics_url = None
    if args.provider in ("fogar", "fogar-http"):
        metrics_url = args.metrics_url or metrics_url_for(args.url)

    rows = []
    for e in entries:
        path = Path(e["audio"])
        path = path if path.is_absolute() else args.dataset / path
        pcm = read_wav(path)
        end = e["speech_end_s"] if e.get("speech_end_s") is not None else speech_end_s(pcm)
        row = {"id": e["id"], "audio_s": len(pcm) / SAMPLE_RATE, "speech_end_s": end}
        pcm = pcm + array.array("h", [0] * (SAMPLE_RATE * args.tail_silence_ms // 1000))
        try:  # one failed dictation must not lose the rest of the run
            before = fetch_metrics(metrics_url) if metrics_url else None
            row.update(asyncio.run(run(args.url, pcm, end, args)))
            if before is not None:
                after = fetch_metrics(metrics_url)
                for k, name in COUNTERS.items():
                    if name in before and name in after:
                        row[k] = after[name] - before[name]
        except Exception as ex:
            row["error"] = f"{type(ex).__name__}: {ex}"[:200]
        if "error" not in row:
            row["errors"], row["ref_words"] = wer_counts(e["text"], row["text"], True)
            row["errors_raw"], row["ref_words_raw"] = wer_counts(e["text"], row["text"], False)
            row["wer"] = row["errors"] / row["ref_words"] if row["ref_words"] else None
            row["reference"] = e["text"]
        rows.append(row)
        print(f"  {e['id']}: {'ERROR' if 'error' in row else 'ok'}", file=sys.stderr)

    summary = summarize(rows)
    print_table(rows, summary)
    if args.out:
        meta = dict(kv.split("=", 1) for kv in args.meta if "=" in kv)
        result = {
            "date": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "label": args.label,
            "provider": args.provider,
            "url": args.url,
            "dataset": str(args.dataset),
            "chunk_ms": args.chunk_ms,
            "tail_silence_ms": args.tail_silence_ms,
            "meta": meta,
            "summary": summary,
            "dictations": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
