"""Tests for the benchmark's pure parts. Run: python3 -m unittest discover -s bench
No server, GPU, models or third-party modules needed."""

import array
import asyncio
import io
import math
import struct
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import fleurs  # noqa: E402

SR = bench.SAMPLE_RATE


def tone(seconds: float, amp: int = 8000) -> array.array:
    return array.array("h", (int(amp * math.sin(2 * math.pi * 440 * i / SR)) for i in range(int(seconds * SR))))


def silence(seconds: float) -> array.array:
    return array.array("h", [0] * int(seconds * SR))


class Wer(unittest.TestCase):
    def test_word_errors(self):
        self.assertEqual(bench.word_errors([], []), 0)
        self.assertEqual(bench.word_errors("a b c".split(), "a b c".split()), 0)
        self.assertEqual(bench.word_errors("a b c".split(), "a x c".split()), 1)   # substitution
        self.assertEqual(bench.word_errors("a b c".split(), "a c".split()), 1)     # deletion
        self.assertEqual(bench.word_errors("a b c".split(), "a b b c".split()), 1)  # insertion
        self.assertEqual(bench.word_errors("a b".split(), []), 2)
        self.assertEqual(bench.word_errors([], "a b".split()), 2)

    def test_normalize_drops_case_and_punctuation_but_keeps_accents(self):
        self.assertEqual(bench.normalize("¿Qué tal?  ¡Bien, GRACIAS!"), "qué tal bien gracias")

    def test_wer_counts_normalized_and_raw(self):
        self.assertEqual(bench.wer_counts("Hola, mundo.", "hola mundo", True), (0, 2))
        self.assertEqual(bench.wer_counts("Hola, mundo.", "hola mundo", False), (2, 2))
        self.assertEqual(bench.wer_counts("", "algo", True), (1, 0))

    def test_aggregate_wer_weights_by_reference_words(self):
        rows = [
            {"id": "a", "audio_s": 1, "latency_voice_ms": 1, "latency_end_ms": 1,
             "errors": 1, "ref_words": 1, "errors_raw": 1, "ref_words_raw": 1},
            {"id": "b", "audio_s": 1, "latency_voice_ms": 1, "latency_end_ms": 1,
             "errors": 0, "ref_words": 9, "errors_raw": 0, "ref_words_raw": 9},
        ]
        self.assertAlmostEqual(bench.summarize(rows)["wer"], 0.1)  # not mean(100 %, 0 %)


class Stats(unittest.TestCase):
    def test_percentile(self):
        self.assertIsNone(bench.percentile([], 50))
        self.assertEqual(bench.percentile([5], 95), 5)
        self.assertEqual(bench.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(bench.percentile(list(range(1, 101)), 95), 95.05)

    def test_summary_counts_failures_and_cost(self):
        rows = [
            {"id": "a", "audio_s": 10, "latency_voice_ms": 100, "latency_end_ms": 90,
             "errors": 0, "ref_words": 5, "errors_raw": 0, "ref_words_raw": 5,
             "passes": 4, "decoded_s": 30, "inference_s": 2, "complete": True},
            {"id": "b", "audio_s": 5, "error": "TimeoutError"},
        ]
        s = bench.summarize(rows)
        self.assertEqual((s["dictations"], s["failed"]), (2, 1))
        self.assertEqual(s["passes_per_dictation"], 4)
        self.assertEqual(s["overdecode"], 3)
        self.assertEqual(s["inference_s_per_audio_s"], 0.2)

    def test_cost_uses_audio_the_server_received(self):
        """With --tail-silence-ms the server receives more than the WAV: divide by that."""
        row = {"id": "a", "audio_s": 10, "received_s": 12, "latency_voice_ms": 1,
               "latency_end_ms": 1, "errors": 0, "ref_words": 1, "errors_raw": 0,
               "ref_words_raw": 1, "passes": 1, "decoded_s": 24, "inference_s": 6}
        s = bench.summarize([row])
        self.assertEqual(s["overdecode"], 2)
        self.assertEqual(s["inference_s_per_audio_s"], 0.5)
        self.assertEqual(s["audio_s"], 10)


class Metrics(unittest.TestCase):
    def test_parse_metrics_ignores_comments_and_junk(self):
        text = "# HELP x y\n# TYPE x counter\nx 3\ny 1.5\nbad line\n"
        self.assertEqual(bench.parse_metrics(text), {"x": 3.0, "y": 1.5})

    def test_metrics_url(self):
        self.assertEqual(bench.metrics_url_for("ws://127.0.0.1:8003"), "http://127.0.0.1:8003/metrics")
        self.assertEqual(bench.metrics_url_for("wss://h:1/x?y=1"), "https://h:1/metrics")
        with self.assertRaises(ValueError):
            bench.metrics_url_for("http://h")


class Audio(unittest.TestCase):
    def test_speech_end_finds_last_loud_frame(self):
        pcm = silence(0.5) + tone(1.0) + silence(1.0)
        self.assertAlmostEqual(bench.speech_end_s(pcm), 1.5, delta=0.02)
        self.assertEqual(bench.speech_end_s(silence(1.0)), 0.0)

    def test_read_wav_rejects_other_formats(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(b"\0\0" * 80)
        buf.seek(0)
        with self.assertRaises(ValueError):
            bench.read_wav(buf)

    def test_wav_round_trip_and_float_wav(self):
        pcm = tone(0.2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.wav"
            fleurs.write_wav(path, pcm)
            self.assertEqual(bench.read_wav(path), pcm)
        floats = struct.pack(f"<{len(pcm)}f", *(s / 32767 for s in pcm))
        fmt = struct.pack("<HHIIHH", 3, 1, SR, SR * 4, 4, 32)
        riff = (b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(floats)) + b"WAVE"
                + b"fmt " + struct.pack("<I", len(fmt)) + fmt
                + b"data" + struct.pack("<I", len(floats)) + floats)
        back = fleurs.read_float_wav(riff)
        self.assertEqual(len(back), len(pcm))
        self.assertLessEqual(max(abs(a - b) for a, b in zip(back, pcm)), 1)

    def test_trim_and_join(self):
        clip = silence(1.0) + tone(1.0) + silence(1.0)
        trimmed = fleurs.trim(clip)
        self.assertAlmostEqual(len(trimmed) / SR, 1.0 + 2 * fleurs.PAD_S, delta=0.05)
        joined = fleurs.join([trimmed, trimmed], [0.5])
        self.assertEqual(len(joined), 2 * len(trimmed) + int(0.5 * SR))
        self.assertEqual(len(fleurs.trim(silence(1.0))), 0)


class Pacing(unittest.TestCase):
    def test_audio_is_sent_at_real_time(self):
        """C2: N seconds of audio take N seconds (+-2 %) to send, chunk by chunk."""
        sent = []

        async def send(i, chunk):
            sent.append((i, time.monotonic()))

        chunks = [b"x"] * 20  # 20 x 50 ms = 1 s
        start = time.monotonic()
        t_voice = asyncio.run(bench._paced(chunks, 0.05, send, voice_chunk=9))
        elapsed = time.monotonic() - start
        self.assertAlmostEqual(elapsed, 1.0, delta=0.02)
        self.assertEqual([i for i, _ in sent], list(range(20)))
        self.assertAlmostEqual(sent[0][1] - start, 0.05, delta=0.02)  # first chunk after 50 ms
        self.assertAlmostEqual(t_voice - start, 0.5, delta=0.02)      # chunk 9 ends at 0.5 s


class FleursPlan(unittest.TestCase):
    def test_plan_is_deterministic_and_never_reuses_a_sentence(self):
        import random
        rows = [{"id": str(i), "file": f"{i}.wav", "text": f"t{i}", "samples": 5 * SR,
                 "gender": "FEMALE" if i % 2 else "MALE"} for i in range(200)]
        a = fleurs.plan(rows, random.Random(fleurs.SEED))
        b = fleurs.plan(rows, random.Random(fleurs.SEED))
        self.assertEqual([[c["file"] for c in d["clips"]] for d in a],
                         [[c["file"] for c in d["clips"]] for d in b])
        files = [c["file"] for d in a for c in d["clips"]]
        self.assertEqual(len(files), len(set(files)))
        self.assertEqual(len(a), 25)
        for d in a:
            self.assertEqual(len({c["gender"] for c in d["clips"]}), 1)
            self.assertEqual(len(d["gaps"]), len(d["clips"]) - 1)


if __name__ == "__main__":
    unittest.main()
