#!/usr/bin/env python3
"""Tests of the rules and the HTTP service, with a fake model (no packages, no download)."""
import http.client
import re
import socket
import threading
import unittest

import server


def fake(marks=None, capitals=(), stops=None):
    """A model that gives `marks` {word: mark}, `capitals`, and weak full stops {word: probability}."""
    def predict(bodies):
        out = []
        for b in bodies:
            p = {"0": 1.0}
            if b in (stops or {}):
                p = {"0": 1 - stops[b], ".": stops[b]}
            if b in (marks or {}):
                p = {marks[b]: 0.9, "0": 0.1}
            out.append((p, 1.0 if b in capitals else 0.0))
        return out
    return predict


class Rules(unittest.TestCase):
    def test_adds_marks_and_capitals(self):
        out = server.punctuate("hola ana mañana vamos", fake({"ana": "."}, {"ana"}))
        self.assertEqual(out, "Hola Ana. Mañana vamos.")

    def test_existing_marks_stay(self):
        out = server.punctuate("Sí, claro (o no) vale", fake({"claro": ",", "no": ".", "Sí": "."}))
        self.assertEqual(out, "Sí, claro, (o no) vale.")

    def test_a_question_gets_both_marks(self):
        out = server.punctuate("vale. y qué hacemos luego sigo", fake({"hacemos": "?"}))
        self.assertEqual(out, "Vale. ¿Y qué hacemos? Luego sigo.")
        out = server.punctuate("vale ¿y qué hacemos", fake({"hacemos": "?"}))
        self.assertEqual(out, "Vale ¿y qué hacemos?")

    def test_technical_words_keep_their_form(self):
        out = server.punctuate("llama.cpp va en iOS y v5.5.1", fake(capitals={"iOS", "v5.5.1"}))
        self.assertEqual(out, "llama.cpp va en iOS y v5.5.1.")

    def test_line_breaks_and_spaces_stay(self):
        text = "la compra\n- pan\n- leche\n\ny  luego nada "
        out = server.punctuate(text, fake({"compra": ".", "pan": ","}))
        self.assertEqual(out, "La compra\n- Pan\n- Leche\n\nY  luego nada. ")

    def test_long_sentence_is_split_at_the_likeliest_stop(self):
        words = [f"p{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(40)]
        out = server.punctuate(" ".join(words), fake(stops={words[19]: 0.2, words[10]: 0.1, words[2]: 0.4}))
        self.assertEqual(out.count("."), 2)
        self.assertIn(words[19] + ". ", out)
        # under 30 words, or with no likely stop, nothing is forced
        self.assertEqual(server.punctuate(" ".join(words[:25]), fake(stops={words[12]: 0.4})).count("."), 1)
        self.assertEqual(server.punctuate(" ".join(words), fake(stops={words[19]: 0.01})).count("."), 1)

    def test_no_mark_inside_a_figure(self):
        every = lambda b: [({".": 1.0}, 0.0)] * len(b)
        self.assertEqual(server.punctuate("a las 10 30 o al 3 5 por", every), "A. Las. 10 30. O. Al. 3 5. Por.")
        long = " ".join(["1"] * 40)
        self.assertEqual(server.punctuate(long, every), long + ".")   # nor when a sentence is split

    def test_only_capitals_the_server_accepts(self):
        every = lambda b: [({"0": 1.0}, 1.0)] * len(b)
        self.assertEqual(server.punctuate("łukasz œuvre ñu ßa ÿa él", every), "łukasz œuvre Ñu ßa ÿa Él.")

    def test_nothing_to_do(self):
        for text in ("", "  \n", "- ...", "¿?"):
            self.assertEqual(server.punctuate(text, fake()), text)

    def test_windows_keep_every_token_once(self):
        for n in (1, 399, 400, 401, 750, 751, 5000):
            kept = [i for a, b, lo, hi in server.windows(n) for i in range(lo, hi)]
            self.assertEqual(kept, list(range(n)))
            self.assertTrue(all(b - a <= server.WINDOW for a, b, _, _ in server.windows(n)))

    def test_words_never_change(self):
        text = "el niño dijo «ven aquí» y el 3,5 % de la gente (no toda) fue a las 10:30 l'hospitalet ok"
        for mark in ".,?:-":
            out = server.punctuate(text, lambda b: [({mark: 1.0}, 1.0)] * len(b))
            bare = lambda s: [w.strip(server.EDGE).lower() for w in s.split()]
            self.assertEqual(bare(out), bare(text))
            self.assertEqual(re.findall(r"\s+", out), re.findall(r"\s+", text))


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.Handler.predict = staticmethod(fake())
        cls.server = server.Server((server.HOST, 0), server.Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def ask(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            c.request(method, path, body, headers or {})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def test_requests(self):
        self.assertEqual(self.ask("POST", "/punctuate", "qué tal".encode()), (200, "Qué tal.".encode()))
        self.assertEqual(self.ask("GET", "/health")[0], 200)
        self.assertEqual(self.ask("GET", "/")[0], 404)
        self.assertEqual(self.ask("POST", "/other", b"x")[0], 404)
        self.assertEqual(self.ask("POST", "/punctuate", b"\xff")[0], 400)
        self.assertEqual(self.ask("POST", "/punctuate", headers={"Content-Length": "-1"})[0], 411)
        self.assertEqual(self.ask("POST", "/punctuate", headers={"Content-Length": "99999999999"})[0], 413)

    def test_a_silent_connection_does_not_hold_the_others(self):
        with socket.create_connection(self.server.server_address):
            self.assertEqual(self.ask("POST", "/punctuate", b"hola"), (200, b"Hola."))

    def test_a_busy_model_is_a_503(self):
        wait, server.MAX_WAIT = server.MAX_WAIT, 0.05
        try:
            with server.Handler.model_free:
                self.assertEqual(self.ask("POST", "/punctuate", b"hola")[0], 503)
        finally:
            server.MAX_WAIT = wait
        self.assertEqual(self.ask("POST", "/punctuate", b"hola")[0], 200)

    def test_a_failing_model_is_a_500(self):
        good = server.Handler.predict
        server.Handler.predict = staticmethod(lambda b: 1 / 0)
        try:
            self.assertEqual(self.ask("POST", "/punctuate", b"hola")[0], 500)
        finally:
            server.Handler.predict = staticmethod(good)
        self.assertEqual(self.ask("POST", "/punctuate", b"hola")[0], 200)


if __name__ == "__main__":
    unittest.main()
