"""Regular voice and listen-only never run together, and regular voice comes back with no restart.

One cycle: a regular voice turn works (the real ear main() on fakes, and larmor_server.start_voice against
a fake engine) -> listen-only starts (the real pipeline on the sample, started through listen_ctl.start with
a fake spawn) -> start_voice and voice_ctl.start are refused with the notice, nothing of voice's is written ->
listen_ctl.start is refused while voice is on -> listen_ctl.stop ends it (end line in the stream, marker gone)
-> the same regular turn and start_voice work again, in the same process. A dead listen-only pid never
locks voice out. No pause file at any point. The server module is imported under a temp HOME, so
~/.larmor is never touched. Larmor's Python (mcp, numpy).
"""
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / "app"))
sys.path.insert(0, str(HERE))

from server_home import HOME_DIR as _HOME_DIR, temp_home  # noqa: E402

try:
    with temp_home():                       # larmor_server reads ~/.larmor at import
        import larmor_ear as ear
        import larmor_server as srv
    import larmor_listen as ll
    import fake_listen_helper as fake
    from fake_engine import FakeEngine, ThreadedEngine
    from test_ear_smoke import AlwaysDoneTurn, FakeMicAudio, LoudnessVad, TRANSCRIPT
except Exception as exc:  # noqa: BLE001
    srv = None
    SKIP = "needs Larmor's Python with mcp: %s" % exc
else:
    SKIP = ""

import larmor_common as lc  # noqa: E402
import listen_ctl  # noqa: E402
import voice_ctl  # noqa: E402


class HoldSource:
    """The sample as live capture: its frames, then quiet until close() (stop)."""

    fatal = None

    def __init__(self):
        self.stopping = threading.Event()

    def close(self):
        self.stopping.set()

    def frames(self):
        for ch, pts, pcm in fake.frames():
            yield ll.Frame(ch, pts, pcm)
        self.stopping.wait(20)


@unittest.skipIf(srv is None, SKIP)
class ExclusionTests(unittest.TestCase):
    def setUp(self):
        self.home = srv.HOME
        self.assertTrue(str(self.home).startswith(_HOME_DIR))
        for p in self.home.iterdir():
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        patch = mock.patch.object(lc, "_command_of", lambda pid: "python larmor_listen.py")
        patch.start()                       # the fakes use this test's own pid
        self.addCleanup(patch.stop)
        srv.TURNS.touch()
        srv._state.update(cursor=None, buffered=[], was_away=False)
        self.engine_srv = ThreadedEngine(FakeEngine(seconds=0.3))
        self.addCleanup(self.engine_srv.close)
        saved = srv.ENGINE, srv._ear["proc"]
        self.addCleanup(lambda: (setattr(srv, "ENGINE", saved[0]), srv._ear.update(proc=saved[1])))
        srv.ENGINE = self.engine_srv.url
        srv._ear["proc"] = None
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.stream = Path(self.tmp.name) / "listen-stream.jsonl"
        self.binary = Path(self.tmp.name) / "larmor_listen"
        self.binary.write_text("")
        self.thread = self.source = None
        self.addCleanup(self.finish_listen)

    # ---- a regular voice turn ----
    def regular_turn(self):
        """The ear's real main() hearing a short burst of speech: one turn in turns.jsonl."""
        base = Path(self.tmp.name) / ("ear%d" % time.time_ns())
        base.mkdir()
        names = ("Audio", "Vad", "SmartTurn", "transcribe", "ThreadingHTTPServer", "ENGINE", "OUT", "INFO",
                 "PAUSED", "BASE")
        saved = {n: getattr(ear, n) for n in names}
        servers = []
        real_server = ear.ThreadingHTTPServer

        def tracked(*a, **k):
            servers.append(real_server(*a, **k))
            return servers[-1]

        try:
            ear.Audio, ear.Vad, ear.SmartTurn = FakeMicAudio, LoudnessVad, AlwaysDoneTurn
            ear.transcribe, ear.ThreadingHTTPServer = (lambda audio: TRANSCRIPT), tracked
            ear.ENGINE, ear.OUT, ear.INFO = "http://127.0.0.1:9", base / "turns.jsonl", base / "ear.json"
            ear.PAUSED, ear.BASE = base / "paused", base
            errors = []

            def run():
                try:
                    ear.main()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            t = threading.Thread(target=run, daemon=True)
            t.start()
            t.join(30)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            return [r["text"] for r in lc.read_jsonl(base / "turns.jsonl")]
        finally:
            for s in servers:
                s.shutdown()
                s.server_close()
            for n, v in saved.items():
                setattr(ear, n, v)

    def start_voice_and_end(self):
        with mock.patch.object(srv, "_start_ear", lambda: None), mock.patch.object(srv, "_idle_watch", lambda: None), \
             mock.patch.object(srv, "_wait_quiet", lambda s: None):
            out = srv.start_voice()
            if out.startswith("voice mode ON"):
                self.assertTrue(srv._read_session()["on"])
                srv.end_voice()
        return out

    def assert_regular_voice_works(self):
        self.assertEqual(self.regular_turn(), [TRANSCRIPT])
        self.assertTrue(self.start_voice_and_end().startswith("voice mode ON"))
        self.assertFalse(srv._read_session().get("on"))

    # ---- listen-only, started through listen_ctl with the real pipeline behind a fake spawn ----
    def start_listen(self):
        def spawn(base, out, apps):
            self.source = HoldSource()
            writer = ll.StreamWriter(out)
            pipe = ll.Pipeline(self.source, writer, fake.LoudnessScorer, transcribe=fake.tone_text, end_s=0.8,
                               on_start=lambda: ll_update(base))
            self.thread = threading.Thread(target=pipe.run, daemon=True)
            self.thread.start()
            proc = mock.Mock(pid=os.getpid())
            proc.poll = lambda: None if self.thread.is_alive() else 0
            return proc

        def ll_update(base):
            time.sleep(0.05)                                  # after ctl has written listen.json
            ll.update_info(base, ready=True)

        return listen_ctl.start(base=self.home, out=str(self.stream), ready=lambda: True, spawn=spawn,
                                binary=str(self.binary), sleep=lambda s: time.sleep(0.02), wait_s=10)

    def stop_listen(self):
        return listen_ctl.stop(base=self.home, kill=lambda pid, sig: self.source.close(),
                               alive=lambda pid: self.thread.is_alive(), command_of=lambda pid: "python larmor_listen.py",
                               sleep=lambda s: time.sleep(0.02), wait_s=10)

    def finish_listen(self):
        if self.source:
            self.source.close()
        if self.thread:
            self.thread.join(10)

    # ---- the tests ----
    def test_a_voice_turn_works_before_and_after_a_listen_only_cycle(self):
        self.assert_regular_voice_works()                                         # before
        self.assertEqual(self.start_listen(), "")
        self.assertTrue(lc.listen_only_live(self.home))
        self.assertEqual(self.stop_listen(), "")
        self.assertFalse(lc.listen_only_live(self.home))
        self.assertFalse(lc.listen_info_path(self.home).exists())
        self.assert_regular_voice_works()                                         # after: same process, no restart
        self.assertFalse(srv.PAUSED.exists())

    def test_start_voice_and_the_board_start_are_refused_while_listen_only_runs(self):
        self.assertEqual(self.start_listen(), "")
        before = sorted(p.name for p in self.home.iterdir())
        self.assertEqual(self.start_voice_and_end(), lc.LISTEN_RUNNING_NOTE)
        self.assertIn("Stop it first", lc.LISTEN_RUNNING_NOTE)
        self.assertFalse(srv.SESSION.exists(), "a refused start_voice must not write the session")
        self.assertFalse(srv.PAUSED.exists())
        self.assertEqual(voice_ctl.start(base=self.home, ready=lambda: True), lc.LISTEN_RUNNING_NOTE)
        self.assertEqual(sorted(p.name for p in self.home.iterdir()), before)
        self.assertEqual(self.stop_listen(), "")

    def test_listen_only_start_is_refused_while_voice_is_on_and_writes_nothing(self):
        lc.write_json(srv.SESSION, {"on": True, "owner": os.getpid(), "session_id": "s1", "last_listen": time.time()})
        spawned = []
        why = listen_ctl.start(base=self.home, out=str(self.stream), ready=lambda: True,
                               spawn=lambda *a: spawned.append(a), binary=str(self.binary))
        self.assertIn("Stop voice first", why)
        self.assertEqual(spawned, [])
        self.assertFalse(lc.listen_info_path(self.home).exists())
        self.assertFalse(self.stream.exists())

    def test_stop_writes_the_end_line_and_the_stream_is_complete(self):
        self.assertEqual(self.start_listen(), "")
        deadline = time.time() + 15
        while time.time() < deadline and '"four"' not in (self.stream.read_text() if self.stream.exists() else ""):
            time.sleep(0.05)
        self.assertEqual(self.stop_listen(), "")
        lines = self.stream.read_text().splitlines()
        self.assertEqual((lines[0][:23], lines[-1]), ('{"type":"start","v":1,"', '{"type":"end","t":10240}'))
        self.assertEqual(len(lines), 7)

    def test_a_dead_listen_only_process_does_not_lock_voice_out(self):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        lc.write_json(lc.listen_info_path(self.home), {"pid": gone.pid, "started_at": 1.0})
        self.assertFalse(lc.listen_only_live(self.home))
        self.assertTrue(self.start_voice_and_end().startswith("voice mode ON"))

    def test_no_pause_file_appears_at_any_point(self):
        self.assertEqual(self.start_listen(), "")
        self.assertFalse(srv.PAUSED.exists())
        self.stop_listen()
        self.assertFalse(srv.PAUSED.exists())


if __name__ == "__main__":
    unittest.main()
