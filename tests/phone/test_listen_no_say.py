"""Listen-only never speaks. The sample runs through the helper framing and the real HTTP STT call
against a fake engine, with a fake ear (ear.json in a temp home) that counts every request. The
ear must see none, the engine must see only /transcribe, and no file a voice session owns may appear.
The source of larmor_listen.py is checked too: no /say, no ear client, no ear import. Larmor's Python.
"""
import ast
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

try:
    import larmor_listen as ll
    import fake_listen_helper as fake
    from aiohttp import web
    from fake_engine import FakeEngine, ThreadedEngine
except Exception as exc:  # noqa: BLE001
    ll = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""

import larmor_common as lc  # noqa: E402

SOURCE = HERE.parents[1] / "larmor_listen.py"
HELPER = str(HERE / "fake_listen_helper.py")


class SttEngine(FakeEngine if ll else object):
    """The fake engine plus /transcribe, answering with the tone's text, and a record of every path hit."""

    def __init__(self):
        super().__init__()
        self.paths = []

    async def transcribe(self, request):
        pcm = await request.read()
        return web.json_response({"text": fake.tone_text(pcm), "audio_s": len(pcm) / 32000.0, "ms": 1})

    def app(self):
        @web.middleware
        async def record(request, handler):
            self.paths.append((request.method, request.path))
            return await handler(request)

        app = super().app()
        app.middlewares.append(record)
        app.router.add_post("/transcribe", self.transcribe)
        return app


class CountingEar(BaseHTTPRequestHandler):
    hits = []

    def _any(self):
        type(self).hits.append((self.command, self.path))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    do_GET = do_POST = _any

    def log_message(self, *a):
        pass


@unittest.skipIf(ll is None, SKIP)
class NoSayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        CountingEar.hits = []
        self.ear = ThreadingHTTPServer(("127.0.0.1", 0), CountingEar)
        threading.Thread(target=self.ear.serve_forever, daemon=True).start()
        self.addCleanup(self.ear.server_close)
        self.addCleanup(self.ear.shutdown)
        lc.write_json(lc.ear_info_path(self.home), {"port": self.ear.server_address[1], "pid": 1})
        self.engine = SttEngine()
        self.srv = ThreadedEngine(self.engine)
        self.addCleanup(self.srv.close)

    def run_listen(self):
        stream = self.home / "listen-stream.jsonl"
        writer = ll.StreamWriter(stream)
        source = ll.HelperSource([sys.executable, HELPER], backoff=(0,))
        ll.Pipeline(source, writer, fake.LoudnessScorer,
                    transcribe=lambda pcm: ll.engine_transcribe(pcm, self.srv.url), end_s=0.8).run()
        return lc.read_jsonl(stream)

    def test_the_run_hears_the_sample_and_never_touches_the_ear_or_say(self):
        recs = self.run_listen()
        self.assertEqual(sorted(r["text"] for r in recs if r["type"] == "utterance"),
                         ["five", "four", "one", "three", "two"])
        self.assertEqual(CountingEar.hits, [], "listen-only made a request to the ear")
        self.assertEqual({p for _, p in self.engine.paths}, {"/transcribe"})
        self.assertEqual(self.engine.paths.count(("POST", "/transcribe")), 6)     # five utterances and the dropped "."
        self.assertEqual(self.engine.texts, [])                                    # nothing was sent to speak
        self.assertEqual(sorted(p.name for p in self.home.iterdir()), ["ear.json", "listen-stream.jsonl"])
        for name in ("spoken.jsonl", "turns.jsonl", "session", "paused", "delivered_until"):
            self.assertFalse((self.home / name).exists(), name)

    def test_the_source_has_no_say_no_ear_client_and_no_ear_import(self):
        tree = ast.parse(SOURCE.read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse({"SAY_PATH", "STATE_PATH", "STOP_PATH", "ear_url", "say_request"} & (names | attrs))
        self.assertFalse({"read_ear_port", "ear_alive", "ear_info_path"} & (names | attrs))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                self.assertFalse({a.name for a in n.names} & {"larmor_ear", "larmor_server", "smart_turn"})
            if isinstance(n, ast.ImportFrom):
                self.assertNotIn(n.module, ("larmor_ear", "larmor_server", "smart_turn"))
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                self.assertNotIn("/say", n.value)
                self.assertNotIn("/speak", n.value)
                self.assertNotIn("ear.json", n.value)


if __name__ == "__main__":
    unittest.main()
