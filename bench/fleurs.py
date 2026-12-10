#!/usr/bin/env python3
"""Build the public Spanish benchmark set from FLEURS es_419 (Google, CC BY 4.0).

Downloads `test.tsv` and the test audio archive of a pinned dataset revision into a
cache directory (outside the repository), checks their SHA-256, reads only the clips
it needs straight from the archive and writes WAV dictations plus `manifest.jsonl`:

  single-*  10 single sentences                                  (short dictations)
  pauses-*  10 x 3 sentences joined with 0.3-1.5 s pauses         (dictation with pauses)
  long-*     5 x 7 sentences joined with 0.05-0.15 s gaps         (~1 min, nearly continuous)

Each clip is trimmed to its speech (energy) before joining, so the pauses are the ones
chosen here. Sentences in one dictation share the reader's gender. Selection is
deterministic (pinned revision, fixed seed).

Attribution: FLEURS (Conneau et al., 2022), https://huggingface.co/datasets/google/fleurs,
licensed CC BY 4.0. The audio is never committed to this repository.

Usage: python3 -I bench/fleurs.py --cache ~/fogar-bench/cache --out ~/fogar-bench/fleurs-es
"""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import io
import json
import random
import shutil
import struct
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # works under `python3 -I` too
from bench import SAMPLE_RATE, read_wav, speech_end_s  # noqa: E402

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
BASE = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/es_419"
FILES = {
    # name: (url, sha256)
    "test.tsv": (f"{BASE}/test.tsv", "d107a93a4f54a18ac25cd470bb4cdadce14fb075b0c1d1542258e274d209ec09"),
    "test.tar.gz": (f"{BASE}/audio/test.tar.gz", "981802f6c828fd214fcf8bfc1036d80c9184b6eeb5650b3f7882f8affec046c9"),
}
SEED = 2026
PAD_S = 0.1  # audio kept on each side of the trimmed speech


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(cache: Path) -> dict[str, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (url, expected) in FILES.items():
        path = cache / f"{REVISION[:12]}-{name}"
        if not path.exists():
            print(f"downloading {url}", file=sys.stderr)
            part = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:  # noqa: S310
                shutil.copyfileobj(r, f, 1 << 20)
            part.rename(path)
        got = sha256(path)
        if got != expected:
            raise SystemExit(f"{path}: sha256 {got} != expected {expected}; delete it and retry")
        out[name] = path
    return out


def read_float_wav(data: bytes) -> array.array:
    """FLEURS clips are IEEE-float WAV (format 3), which `wave` cannot read.
    Accepts 16 kHz mono float32 (or PCM16 via `wave`) and returns int16 samples."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fmt = None
    i = 12
    while i + 8 <= len(data):
        cid, size = data[i:i + 4], struct.unpack_from("<I", data, i + 4)[0]
        body = data[i + 8:i + 8 + size]
        if cid == b"fmt ":
            if len(body) < 16:
                raise ValueError("truncated fmt chunk")
            fmt = struct.unpack_from("<HHI", body)  # format tag, channels, sample rate
            if fmt[0] == 1:
                return read_wav(io.BytesIO(data))
            bits = struct.unpack_from("<H", body, 14)[0]
            if fmt != (3, 1, SAMPLE_RATE) or bits != 32:
                raise ValueError(f"need 16 kHz mono float32 or PCM16, got {fmt}, {bits} bit")
        elif cid == b"data" and fmt is not None:
            floats = array.array("f")
            floats.frombytes(body[: len(body) // 4 * 4])
            if sys.byteorder == "big":
                floats.byteswap()
            return array.array("h", (max(-32768, min(32767, round(x * 32767))) for x in floats))
        i += 8 + size + (size & 1)
    raise ValueError("no fmt/data chunk")


def trim(pcm: array.array) -> array.array:
    """Keep the speech (first to last loud 20 ms frame) plus PAD_S on each side."""
    end = speech_end_s(pcm)
    if end == 0:
        return array.array("h")
    start = len(pcm) / SAMPLE_RATE - speech_end_s(pcm[::-1])
    a = max(0, int((start - PAD_S) * SAMPLE_RATE))
    b = min(len(pcm), int((end + PAD_S) * SAMPLE_RATE))
    return pcm[a:b]


def join(clips: list[array.array], gaps_s: list[float]) -> array.array:
    out = array.array("h")
    for i, clip in enumerate(clips):
        if i:
            out.extend([0] * int(gaps_s[i - 1] * SAMPLE_RATE))
        out.extend(clip)
    return out


def write_wav(path: Path, pcm: array.array) -> None:
    data = array.array("h", pcm)
    if sys.byteorder == "big":
        data.byteswap()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(data.tobytes())


def plan(rows: list[dict], rng: random.Random) -> list[dict]:
    """[{id, clips: [row...], gaps: [s...]}], no sentence used twice."""
    by_gender: dict[str, list[dict]] = {}
    seen = set()
    for r in sorted(rows, key=lambda r: (r["id"], r["file"])):
        if r["id"] not in seen and 3 * SAMPLE_RATE <= r["samples"] <= 15 * SAMPLE_RATE:
            seen.add(r["id"])  # one reading per sentence
            by_gender.setdefault(r["gender"], []).append(r)
    for pool in by_gender.values():
        rng.shuffle(pool)
    genders = sorted(by_gender)

    def take(n: int, k: int) -> list[dict]:
        pool = by_gender[genders[k % len(genders)]]
        if len(pool) < n:
            raise SystemExit("not enough FLEURS clips for the plan")
        return [pool.pop() for _ in range(n)]

    out = []
    for k in range(10):
        out.append({"id": f"single-{k:02d}", "clips": take(1, k), "gaps": []})
    for k in range(10):
        out.append({"id": f"pauses-{k:02d}", "clips": take(3, k),
                    "gaps": [round(rng.uniform(0.3, 1.5), 2) for _ in range(2)]})
    for k in range(5):
        out.append({"id": f"long-{k:02d}", "clips": take(7, k),
                    "gaps": [round(rng.uniform(0.05, 0.15), 2) for _ in range(6)]})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the FLEURS es_419 benchmark set")
    ap.add_argument("--cache", type=Path, required=True, help="download cache, outside the repo")
    ap.add_argument("--out", type=Path, required=True, help="dataset directory to create")
    args = ap.parse_args(argv)

    files = download(args.cache)
    with open(files["test.tsv"], encoding="utf-8", newline="") as f:
        rows = [
            {"id": r[0], "file": r[1], "text": r[2], "samples": int(r[5]), "gender": r[6]}
            for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        ]
    dictations = plan(rows, random.Random(SEED))
    needed = {c["file"] for d in dictations for c in d["clips"]}

    clips: dict[str, array.array] = {}
    with tarfile.open(files["test.tar.gz"], "r:gz") as tf:
        for m in tf:
            name = m.name.rsplit("/", 1)[-1]
            if m.isfile() and name in needed:  # read in memory: nothing extracted to disk
                clips[name] = trim(read_float_wav(tf.extractfile(m).read()))
    missing = needed - clips.keys()
    if missing:
        raise SystemExit(f"clips not found in the archive: {sorted(missing)[:3]}...")

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "manifest.jsonl", "w", encoding="utf-8") as man:
        for d in dictations:
            pcm = join([clips[c["file"]] for c in d["clips"]], d["gaps"])
            write_wav(args.out / f"{d['id']}.wav", pcm)
            man.write(json.dumps({
                "id": d["id"],
                "audio": f"{d['id']}.wav",
                "text": " ".join(c["text"] for c in d["clips"]),
                "speech_end_s": round(speech_end_s(pcm), 3),
                "source": [c["file"] for c in d["clips"]],
                "license": "FLEURS es_419, CC BY 4.0",
            }, ensure_ascii=False) + "\n")
    print(f"{len(dictations)} dictations written to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
