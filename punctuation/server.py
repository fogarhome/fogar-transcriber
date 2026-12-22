"""Adds punctuation and capitals to a dictated Spanish text. Never changes a word.

A local HTTP service for fogar-transcriber: POST /punctuate (text/plain, UTF-8) answers the same
text with marks added. The texts are personal data: nothing here logs or stores them.
"""
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "127.0.0.1"
MAX_BYTES = 16 * 1024
MAX_WAIT = 1.5   # seconds for the model to be free: the client gives up by then
WINDOW, OVERLAP = 400, 50   # tokens: a long text runs in pieces, or time and memory explode

# The punctuation around a word: the same set as bodyRange() in src/text/TextPipeline.h.
EDGE = ".,;:!?\"'()¡¿«»…"
SENTENCE_END = ".!?…"
MAX_SENTENCE_WORDS = 30   # a longer sentence is split at its likeliest full stop...
MIN_STOP = 0.05           # ...if the model gives it at least this probability
MIN_SIDE_WORDS = 5        # ...and this many words are left on each side
MIN_COMMA = 0.4


class Word:
    def __init__(self, token, before):
        self.body = token.strip(EDGE)
        at = token.index(self.body) if self.body else len(token)
        self.lead, self.trail = token[:at], token[at + len(self.body):]
        self.spoken = any(c.isalnum() for c in self.body)   # not a lone "-", as in a list
        self.before = before      # the whitespace before it, kept as it is
        self.closed = False       # no mark is added after it: a line break or, after a number, another one follows
        self.line_end = False


def has_digit(s):
    return any(c.isdigit() for c in s)


def split_words(text):
    words, end = [], 0
    for m in re.finditer(r"\S+", text):
        words.append(Word(m.group(), text[end:m.start()]))
        if len(words) > 1:
            prev, word = words[-2:]
            prev.line_end = "\n" in word.before
            # "10 30" or "3 5" may be one figure: a mark inside would change it.
            prev.closed = prev.line_end or (has_digit(prev.body) and has_digit(word.body))
        end = m.end()
    return words, text[end:]


def ends_sentence(word):
    return word.line_end or any(c in SENTENCE_END for c in word.trail)


def choose_marks(words, probs):
    """One mark ('' for none) per word. `probs`: per word, ({mark: probability}, P(capital))."""
    marks = []
    for word, (p, _) in zip(words, probs):
        mark = max(p, key=p.get)
        if mark not in (".", ",", "?", ":"):
            mark = "," if p.get(",", 0) > MIN_COMMA else ""
        marks.append("" if word.trail or word.closed or not word.spoken else mark)

    def split(first, last):
        if last - first + 1 <= MAX_SENTENCE_WORDS:
            return
        free = [i for i in range(first + MIN_SIDE_WORDS, last - MIN_SIDE_WORDS)
                if words[i].spoken and not words[i].trail and not words[i].closed]
        best = max(free, key=lambda i: probs[i][0].get(".", 0), default=None)
        if best is None or probs[best][0].get(".", 0) < MIN_STOP:
            return
        marks[best] = "."
        split(first, best)
        split(best + 1, last)

    first = 0
    for i, word in enumerate(words):
        if ends_sentence(word) or marks[i] in (".", "?") or i == len(words) - 1:
            split(first, i)
            first = i + 1
    if words[-1].spoken and not words[-1].trail and marks[-1] != "?":
        marks[-1] = "."
    return marks


def capitalize(body):
    """With a capital only if the server accepts it: upperFirst() in TextPipeline.h knows ASCII and Latin-1."""
    first = body[0].upper()
    return first + body[1:] if len(first) == 1 and ord(first) <= 0xFF else body


def punctuate(text, predict):
    words, rest = split_words(text)
    if not any(w.spoken for w in words):
        return text
    probs = predict([w.body for w in words])
    marks = choose_marks(words, probs)
    new, first = True, 0
    for i, (word, mark) in enumerate(zip(words, marks)):
        if new:
            first = i
        # Only plain lowercase words get a capital: "llama.cpp", "iOS" and "v5" keep their form.
        if word.body.isalpha() and word.body.islower() and (new or probs[i][1] > 0.5):
            word.body = capitalize(word.body)
        if mark == "?" and not any("¿" in w.lead for w in words[first:i + 1]):
            words[first].lead = "¿" + words[first].lead
        word.trail += mark
        new = ends_sentence(word) if word.spoken else new
    return "".join(w.before + w.lead + w.body + w.trail for w in words) + rest


def windows(n):
    """(start, end, first kept, last kept + 1) of each piece: every token is kept exactly once."""
    a = 0
    while True:
        b = min(n, a + WINDOW)
        yield a, b, a + OVERLAP // 2 if a else 0, b if b == n else b - OVERLAP // 2
        if b == n:
            return
        a = b - OVERLAP


class Model:
    def __init__(self, folder, threads):
        # ONNX Runtime's official builds send usage events to Microsoft unless this is set before the import.
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        # Imported here: the rules above are tested without these packages.
        import numpy
        import onnxruntime
        from tokenizers import Tokenizer
        self.np = numpy
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        labels = [config["id2label"][str(i)].split("|") for i in range(len(config["id2label"]))]
        self.marks = [m for m, _ in labels]
        self.capital = numpy.array([c != "lower" for _, c in labels])
        self.cls, self.sep = config["cls_token_id"], config["sep_token_id"]
        self.tokenizer = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.tokenizer.no_truncation()   # the file cuts at 512 tokens: the rest would get no marks
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")   # idle must cost no CPU
        self.session = onnxruntime.InferenceSession(os.path.join(folder, "model_quantized.onnx"), options,
                                                    providers=["CPUExecutionProvider"])

    def run(self, ids):
        ids = self.np.array([[self.cls] + ids + [self.sep]], dtype=self.np.int64)
        return self.session.run(None, {"input_ids": ids, "attention_mask": self.np.ones_like(ids)})[0][0, 1:-1]

    def __call__(self, bodies):
        np = self.np
        lower = [b.lower() for b in bodies]
        ends, at = {}, 0
        for i, body in enumerate(lower):
            at += len(body)
            if body:
                ends[at] = i
            at += 1
        encoded = self.tokenizer.encode(" ".join(lower), add_special_tokens=False)
        logits = np.concatenate([self.run(encoded.ids[a:b])[lo - a:hi - a]
                                 for a, b, lo, hi in windows(len(encoded.ids))])
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out = [({"0": 1.0}, 0.0) for _ in bodies]   # a word whose end is no token's end gets no mark
        for k, (_, end) in enumerate(encoded.offsets):
            if end in ends:
                marks = {}
                for j, mark in enumerate(self.marks):
                    marks[mark] = marks.get(mark, 0.0) + float(p[k, j])
                out[ends[end]] = (marks, float(p[k, self.capital].sum()))
        return out


class Handler(BaseHTTPRequestHandler):
    timeout = 2   # seconds without bytes from the client
    predict = None
    model_free = threading.Lock()   # one text at a time; a slow connection holds only its own thread

    def reply(self, status, body=b""):
        self.send_response_only(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200 if self.path == "/health" else 404)

    def do_POST(self):
        length = self.headers.get("Content-Length", "")
        if self.path != "/punctuate":
            return self.reply(404)
        if not (length.isascii() and length.isdigit()):
            return self.reply(411)
        if len(length) > 9 or int(length) > MAX_BYTES:
            return self.reply(413)
        try:
            text = self.rfile.read(int(length)).decode("utf-8")
            if not self.model_free.acquire(timeout=MAX_WAIT):
                return self.reply(503)
            try:
                out = punctuate(text, self.predict).encode("utf-8")
            finally:
                self.model_free.release()
        except UnicodeDecodeError:
            return self.reply(400)
        except TimeoutError:
            raise   # the client went silent: http.server closes the connection
        except Exception as e:
            print("punctuation failed:", type(e).__name__, file=sys.stderr, flush=True)   # never the text
            return self.reply(500)
        self.reply(200, out)

    def log_message(self, *args):
        pass   # the request line is the client's


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        print("connection failed:", sys.exc_info()[0].__name__, file=sys.stderr, flush=True)


def main():
    Handler.predict = Model(os.environ.get("PUNCTUATION_MODEL_DIR", "/models"),
                            int(os.environ.get("PUNCTUATION_THREADS", "2")))
    Handler.predict(["hola"])   # loads everything before the first dictation
    port = int(os.environ.get("PUNCTUATION_PORT") or 0) or 8007   # 0 turns the server's side off, not this
    print(f"punctuation ready on {HOST}:{port}", flush=True)
    Server((HOST, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
