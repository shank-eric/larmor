"""Ear side of replies: Mouth with a FakeSink, spoken.jsonl statuses, pause and resume with
rewind, the /say, /state and /stop handler, and hold_released (the pause release of the Mac
audio). Larmor's Python only (the ear needs numpy and soxr); elsewhere these tests skip.

No models load and no real audio device opens: a fake engine streams a sine wave, the
sink is a fake, and every Larmor file lives in a temp dir.
"""
import queue
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np  # noqa: F401
    import requests
    import larmor_ear as ear
except Exception as exc:  # noqa: BLE001
    ear = None
    SKIP = "larmor_ear needs Larmor's Python: %s" % exc
else:
    SKIP = ""

import larmor_common as lc  # noqa: E402
from fake_engine import FakeEngine, ThreadedEngine  # noqa: E402

SENTENCE_S = 0.3


class FakeSink:
    """Records what Mouth sends."""

    def __init__(self, rate=24000):
        self.ref_rate = rate
        self.events = []
        self.flushes = 0

    def play(self, pcm):
        self.events.append(("play", len(pcm) // 2))

    def flush(self):
        self.flushes += 1
        self.events.append(("flush",))

    def samples(self):
        return sum(e[1] for e in self.events if e[0] == "play")


class FakeAudio:
    """Audio's surface for Control and hold_released."""

    def __init__(self, state="up"):
        self.state = state
        self.ref_rate = 48000
        self.mic_rate = 48000
        self.starts = 0
        self.stops = []

    @property
    def up(self):
        return self.state == "up"

    def start(self):
        self.starts += 1
        self.state = "up"

    def stop(self, state="paused"):
        self.stops.append(state)
        self.state = state

    def play(self, pcm):
        pass

    def flush(self):
        pass


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        saved = (ear.ENGINE, ear.OUT, ear.PAUSED, ear.Control.mouth, ear.Control.audio)
        self.addCleanup(self._restore, saved)
        ear.OUT = self.base / "turns.jsonl"
        ear.PAUSED = self.base / "paused"
        ear.ENGINE = "http://127.0.0.1:9"       # never the real engine

    @staticmethod
    def _restore(saved):
        (ear.ENGINE, ear.OUT, ear.PAUSED, ear.Control.mouth, ear.Control.audio) = saved

    def records(self):
        return lc.read_jsonl(lc.spoken_log_path(self.base))

    def status(self, msg_id):
        return lc.last_by_id(self.records()).get(msg_id)

    def wait(self, cond, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.02)
        self.fail("timed out")


@unittest.skipIf(ear is None, SKIP)
class MouthTests(Base):
    def setUp(self):
        super().setUp()
        self.engine = FakeEngine(seconds=SENTENCE_S)
        self.server = ThreadedEngine(self.engine)
        self.addCleanup(self.server.close)
        ear.ENGINE = self.server.url

    def mouth(self, sink):
        return ear.Mouth(sink, self.base)

    def done(self, mouth, msg_id):
        self.wait(lambda: not mouth.speaking and self.status(msg_id)
                  and self.status(msg_id)["status"] != lc.ST_QUEUED)

    def test_frames_reach_the_sink_and_the_status_is_recorded(self):
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("One here. Two here.", msg_id="m1", meta={"wall": 100.0, "session_id": "s1", "project": "p"})
        self.done(m, "m1")
        self.assertEqual(sink.samples(), 2 * int(SENTENCE_S * 24000))
        self.assertEqual(self.engine.texts, ["One here.", "Two here."])
        rec = self.status("m1")
        self.assertEqual(rec["status"], lc.ST_SPOKEN)
        self.assertEqual((rec["wall"], rec["session_id"], rec["project"]), (100.0, "s1", "p"))
        self.assertEqual(set(rec), {"id", "wall", "text", "session_id", "project", "status"})

    def test_engine_failure_is_not_recorded_as_spoken(self):
        self.engine.fail = True
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("One here. Two here.", msg_id="mf", meta={"wall": 100.0})
        self.done(m, "mf")
        self.assertEqual(self.status("mf")["status"], lc.ST_NOT_SPOKEN_FAILED)
        self.assertEqual(sink.samples(), 0)

    def test_stop_flushes_and_cuts_off(self):
        self.engine.seconds, self.engine.pace_s = 0.4, 0.05    # rendered at about real time
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("First one. Second one. Third one.", msg_id="m3")
        self.wait(lambda: sink.samples() > 0)
        self.assertTrue(m.stop())
        n = len(sink.events)
        self.assertEqual(sink.events[-1], ("flush",))
        time.sleep(0.4)
        self.assertEqual(len(sink.events), n, "nothing plays after a flush")
        self.assertEqual(self.status("m3")["status"], lc.ST_CUT_OFF)
        self.assertFalse(m.speaking)

    def test_pause_and_resume_rewinds(self):
        self.engine.seconds = 1.0
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("A long sentence.", msg_id="m4")
        self.wait(lambda: sink.samples() > 0.3 * 24000)
        m.pause()
        self.assertEqual(sink.flushes, 1)
        time.sleep(0.2)
        m.resume()
        self.done(m, "m4")
        extra = sink.samples() - 24000
        self.assertGreaterEqual(extra, int(0.25 * 24000), "the flushed tail plus REWIND_S replays")
        self.assertEqual(self.status("m4")["status"], lc.ST_SPOKEN)

    def test_pause_at_a_sentence_boundary_replays_the_previous_sentence_too(self):
        """Pause just after the second sentence starts: the speaker held about LEAD_S of audio, most
        of it the end of sentence one, so the replay must reach back across the boundary."""
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("First one. Second one.", msg_id="m5")
        self.wait(lambda: sink.samples() >= int(0.4 * 24000))     # 0.3 s of one, a little of two
        m.pause()
        time.sleep(0.1)                                           # a chunk caught mid-hand-over lands first
        handed = sink.samples()
        in_second = handed - int(SENTENCE_S * 24000)
        self.assertLess(in_second, int(SENTENCE_S * 24000), "paused inside sentence two")
        time.sleep(0.2)
        self.assertEqual(sink.samples(), handed, "nothing plays while paused")
        m.resume()
        self.done(m, "m5")
        replayed = sink.samples() - 2 * int(SENTENCE_S * 24000)
        self.assertGreater(replayed, in_second + int(0.1 * 24000), "the replay includes sentence one's tail")
        self.assertLessEqual(replayed, handed)
        self.assertEqual(self.status("m5")["status"], lc.ST_SPOKEN)


    def test_unnamed_message_is_not_recorded(self):
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("No id here.")
        self.wait(lambda: sink.samples() >= SENTENCE_S * 24000 and not m.speaking)
        self.assertEqual(self.records(), [])


@unittest.skipIf(ear is None, SKIP)
class ControlTests(Base):
    """/say, /stop and /state through the real Control handler with a recording mouth."""

    class Mouth:
        def __init__(self):
            self.said = []
            self.stops = 0
            self.speaking = False
            self.lines = queue.Queue()

        def say(self, text, msg_id=None, meta=None):
            self.said.append((text, msg_id, meta))

        def stop(self):
            self.stops += 1
            return False

    def setUp(self):
        super().setUp()
        self.audio = FakeAudio()
        self.mouth = self.Mouth()
        ear.Control.mouth, ear.Control.audio = self.mouth, self.audio
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), ear.Control)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def say(self, **body):
        return requests.post(self.url + "/say", json=dict({"text": "Hello."}, **body), timeout=5).json()

    def test_say_passes_msg_id_and_meta(self):
        body = self.say(msg_id="m1", meta={"wall": 5.0})
        self.assertEqual(body, {"ok": True, "queued": 0})
        self.assertEqual(self.mouth.said[-1], ("Hello.", "m1", {"wall": 5.0}))

    def test_bad_msg_id_is_ignored(self):
        self.say(msg_id="../etc")
        self.assertIsNone(self.mouth.said[-1][1])

    def test_paused_still_wins(self):
        ear.PAUSED.write_text("")
        self.assertTrue(self.say(msg_id="m1")["paused"])

    def test_loading_while_the_audio_is_not_up(self):
        self.audio.state = "starting"
        self.assertEqual(self.say(), {"ok": False, "loading": True, "queued": 0})
        self.assertEqual(self.mouth.said, [])

    def test_state_and_stop(self):
        st = requests.get(self.url + "/state", timeout=5).json()
        self.assertEqual(st, {"speaking": False, "queued": 0, "paused": False, "audio": "up"})
        self.assertEqual(requests.post(self.url + "/stop", json={}, timeout=5).json(),
                         {"ok": True, "was_speaking": False})
        self.assertEqual(self.mouth.stops, 1)

    def test_browser_requests_are_refused(self):
        for headers in ({"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"},
                        {"Host": "evil.example"}):
            r = requests.post(self.url + "/say", json={"text": "Hello."}, headers=headers, timeout=5)
            self.assertEqual(r.status_code, 403, headers)
        self.assertEqual(self.mouth.said, [])


@unittest.skipIf(ear is None, SKIP)
class PauseHoldTests(Base):
    """hold_released, the main loop's release of the Mac audio while paused, run on its own."""

    class Mouth:
        def __init__(self):
            self.stops = 0

        def stop(self):
            self.stops += 1

    def hold(self, audio, mouth, alive=lambda: True):
        out = {}
        th = threading.Thread(target=lambda: out.update(ok=ear.hold_released(audio, mouth, alive)),
                              daemon=True)
        th.start()
        return th, out

    def test_not_paused_releases_nothing(self):
        audio, mouth = FakeAudio(), self.Mouth()
        self.assertTrue(ear.hold_released(audio, mouth))
        self.assertEqual((audio.stops, audio.starts, mouth.stops), ([], 0, 0))

    def test_pause_stops_talking_and_releases_the_audio_then_reopens_it(self):
        audio, mouth = FakeAudio(), self.Mouth()
        ear.PAUSED.write_text("")
        th, out = self.hold(audio, mouth)
        self.wait(lambda: audio.stops)
        self.assertEqual((audio.stops, audio.state, mouth.stops), (["paused"], "paused", 1))
        ear.PAUSED.unlink()
        th.join(5)
        self.assertEqual((out.get("ok"), audio.starts, audio.state), (True, 1, "up"))

    def test_parent_gone_during_a_pause_returns_false(self):
        audio, mouth = FakeAudio(), self.Mouth()
        ear.PAUSED.write_text("")
        th, out = self.hold(audio, mouth, alive=lambda: False)
        self.wait(lambda: audio.stops)
        th.join(6)                              # the parent check runs every 2 s
        self.assertEqual(out.get("ok"), False)
        self.assertEqual(audio.starts, 0)


if __name__ == "__main__":
    unittest.main()
