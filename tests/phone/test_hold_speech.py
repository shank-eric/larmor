"""Hold a queued line while the user is talking (card bl_mvsp68y1aa9df7).

Mouth with a fake sink and engine: a line queued while a Mac-mic segment is open waits, the cap
releases it, a line queued in silence plays at once, and the phone is never held. UserVoice and
/state. Then main() with a fake mic: any voice holds until its segment closes. Larmor's Python 3.12
only (numpy); under Apple's 3.9 these tests skip.
"""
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
    import numpy as np
    import requests
    import larmor_ear as ear
    import test_ear_replies as replies
    import test_ear_smoke as smoke
except Exception as exc:  # noqa: BLE001
    ear = replies = smoke = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

if ear is not None:
    from fake_engine import FakeEngine, ThreadedEngine
    import phone_contracts as pc


@unittest.skipIf(ear is None, SKIP)
class UserVoiceTests(unittest.TestCase):
    def test_a_segment_holds_until_it_closes_or_is_released(self):
        v = ear.UserVoice()
        self.assertFalse(v.holds())
        v.set(True, now=5.0)
        self.assertTrue(v.holds())
        self.assertEqual((v.seg, v.since), (1, 5.0))
        v.set(True)                         # the user is still heard in the same segment
        self.assertTrue(v.holds())
        self.assertEqual(v.seg, 1)
        v.release()
        self.assertFalse(v.holds())
        v.set(False)
        v.set(True)                         # the next segment is held again
        self.assertEqual(v.seg, 2)
        self.assertTrue(v.holds())

@unittest.skipIf(ear is None, SKIP)
class HoldTests(replies.Base if replies is not None else unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.engine = FakeEngine(seconds=replies.SENTENCE_S)
        self.server = ThreadedEngine(self.engine)
        self.addCleanup(self.server.close)
        ear.ENGINE = self.server.url
        self.voice = ear.UserVoice()
        self.sink = replies.FakeSink()
        self.logs = []
        saved = (ear.log, ear.HOLD_MAX_S, ear.Control.voice)
        self.addCleanup(self._put_back, saved)
        ear.log = lambda *a: self.logs.append(" ".join(str(x) for x in a))
        self.mouth = ear.Mouth(self.sink, self.base, self.voice)

    @staticmethod
    def _put_back(saved):
        ear.log, ear.HOLD_MAX_S, ear.Control.voice = saved

    def held_logs(self):
        return [line for line in self.logs if line.startswith("held a line")]

    def finished(self, msg_id):
        self.wait(lambda: not self.mouth.speaking and self.status(msg_id)
                  and self.status(msg_id)["status"] != pc.ST_QUEUED)

    def test_a_line_queued_mid_segment_waits_then_plays(self):
        self.voice.set(True)
        self.mouth.say("One here.", msg_id="m1")
        time.sleep(0.6)                     # long enough to render and start, if it were not held
        self.assertEqual(self.sink.samples(), 0)
        self.assertTrue(self.mouth.holding)
        self.assertTrue(self.mouth.speaking)        # end_voice waits on a held line
        self.voice.set(False)
        self.finished("m1")
        self.assertEqual(self.sink.samples(), int(replies.SENTENCE_S * 24000))
        [line] = self.held_logs()
        self.assertIn("segment closed", line)
        self.assertIn("'One here.'", line)

    def test_the_cap_releases_it_once_per_segment(self):
        ear.HOLD_MAX_S = 0.4
        self.voice.set(True)                # a TV that never pauses
        self.mouth.say("One here.", msg_id="m1")
        self.mouth.say("Two here.", msg_id="m2")
        t0 = time.time()
        self.finished("m2")
        self.assertLess(time.time() - t0, 0.4 + 2.5)
        self.assertEqual(self.sink.samples(), 2 * int(replies.SENTENCE_S * 24000))
        [line] = self.held_logs()           # the second message was not held again
        self.assertIn("cap", line)
        self.assertEqual(self.voice.released, self.voice.seg)

    def test_the_cap_is_8_s(self):
        """Hold a line over a segment that never closes, on a clock the test moves: still held just
        under the cap, started once the clock passes it."""
        self.assertEqual(ear.HOLD_MAX_S, 8.0)
        now = [0.0]
        self.mouth.clock = lambda: now[0]
        self.voice.set(True)
        self.mouth.say("One here.", msg_id="m1")
        self.wait(lambda: self.mouth.holding)
        now[0] = ear.HOLD_MAX_S - 0.1
        time.sleep(0.2)                     # several 20 ms polls of the hold loop
        self.assertTrue(self.mouth.holding, "held until the cap")
        self.assertEqual(self.voice.released, -1)
        now[0] = ear.HOLD_MAX_S + 0.1
        self.finished("m1")
        self.assertIn("cap", self.held_logs()[0])
        self.assertEqual(self.voice.released, self.voice.seg)

    def test_a_line_queued_in_silence_plays_at_once(self):
        self.mouth.say("One here.", msg_id="m1")
        self.finished("m1")
        self.assertEqual(self.sink.samples(), int(replies.SENTENCE_S * 24000))
        self.assertEqual(self.held_logs(), [])

    def test_the_turn_going_out_releases_a_held_line(self):
        self.voice.set(True)
        self.mouth.say("One here.", msg_id="m1")
        time.sleep(0.4)
        self.assertEqual(self.sink.samples(), 0)
        self.voice.release()                # emit_turn: the segment carries on
        self.finished("m1")
        self.assertIn("turn emitted", self.held_logs()[0])

    def test_the_phone_is_not_held(self):
        phone = replies.FakePhone()
        self.voice.set(True)
        self.mouth.say("One here.", msg_id="m1", sink=phone)
        self.wait(lambda: phone.samples() > 0, 5.0)
        self.assertEqual(self.held_logs(), [])

    def test_later_sentences_of_a_playing_message_are_not_held(self):
        self.mouth.say("One here. Two here.", msg_id="m1")
        self.wait(lambda: self.sink.samples() > 0, 5.0)
        self.voice.set(True)                # he starts talking after the first sentence began
        self.finished("m1")
        self.assertEqual(self.sink.samples(), 2 * int(replies.SENTENCE_S * 24000))
        self.assertEqual(self.held_logs(), [])

    def test_stop_while_held_drops_the_line(self):
        self.voice.set(True)
        self.mouth.say("One here.", msg_id="m1")
        time.sleep(0.4)
        self.assertTrue(self.mouth.stop())
        self.wait(lambda: not self.mouth.holding, 2.0)
        self.voice.set(False)
        time.sleep(0.3)
        self.assertEqual(self.sink.samples(), 0)
        self.assertEqual(self.status("m1")["status"], pc.ST_CUT_OFF)

    def test_state_shows_user_speaking(self):
        ear.ROUTER = None
        ear.Control.mouth, ear.Control.audio, ear.Control.voice = self.mouth, replies.FakeAudio(), self.voice
        srv = ThreadingHTTPServer(("127.0.0.1", 0), ear.Control)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = "http://127.0.0.1:%d/state" % srv.server_address[1]
        st = requests.get(url, timeout=5).json()
        self.assertEqual((st["user_speaking"], st["user_speaking_since"]), (False, None))
        self.assertNotIn("other_voices", st)
        self.voice.set(True, now=123.0)
        st = requests.get(url, timeout=5).json()
        self.assertEqual((st["user_speaking"], st["user_speaking_since"]), (True, 123.0))


class SpyVoice(ear.UserVoice if ear is not None else object):
    """UserVoice that notes, as each frame goes by, whether a line would be held."""
    trace = []

    def set(self, open_, now=None):
        super().set(open_, now)
        SpyVoice.trace.append((self.seg, self.open, self.holds()))


@unittest.skipIf(ear is None, SKIP)
class MainHoldTests(unittest.TestCase):
    """main() hearing 1 s quiet, 4 s of voice, 2 s quiet. The trace is (segment, open, holds) at
    every frame, so the checks are in audio time, not wall time."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        names = ("Audio", "Vad", "SmartTurn", "PhoneSink", "transcribe", "ThreadingHTTPServer", "ENGINE",
                 "OUT", "INFO", "PAUSED", "BASE", "ROUTER", "UserVoice")
        self.saved = {name: getattr(ear, name) for name in names}
        self.saved_control = (ear.Control.mouth, ear.Control.audio, ear.Control.voice)
        self.addCleanup(self._restore)
        ear.Vad, ear.SmartTurn, ear.PhoneSink = smoke.LoudnessVad, smoke.AlwaysDoneTurn, smoke.FakePhoneSink
        ear.transcribe = lambda audio: smoke.TRANSCRIPT
        ear.ENGINE = "http://127.0.0.1:9"
        ear.OUT, ear.INFO, ear.PAUSED, ear.BASE = (self.base / "turns.jsonl", self.base / "ear.json",
                                                    self.base / "paused", self.base)
        ear.UserVoice = SpyVoice
        SpyVoice.trace = []
        self.servers = []
        real = ear.ThreadingHTTPServer

        def tracked(*args, **kwargs):
            server = real(*args, **kwargs)
            self.servers.append(server)
            return server

        ear.ThreadingHTTPServer = tracked

        class Audio(smoke.FakeMicAudio):
            def frames(inner):
                chunk = ear.FRAME * smoke.CHUNK_FRAMES
                quiet = np.zeros(chunk, dtype=np.float32)
                loud = (0.3 * np.sin(np.arange(chunk) * 2 * np.pi * 220 / ear.SR)).astype(np.float32)
                per = chunk / ear.SR
                for samples, seconds in ((quiet, 1.0), (loud, 4.0), (quiet, 2.0)):
                    for _ in range(int(seconds / per)):
                        time.sleep(0.002)
                        yield samples

        ear.Audio = Audio

    def _restore(self):
        for name, value in self.saved.items():
            setattr(ear, name, value)
        ear.Control.mouth, ear.Control.audio, ear.Control.voice = self.saved_control
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def run_main(self):
        errors = []

        def run():
            try:
                ear.main()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        return SpyVoice.trace

    def test_a_voice_segment_holds_a_reply_until_it_closes(self):
        trace = self.run_main()
        frames = [holds for seg, is_open, holds in trace if is_open]
        self.assertTrue(frames)
        self.assertTrue(all(frames))
        self.assertGreater(len(frames) * ear.FRAME / ear.SR, 3.5)


if __name__ == "__main__":
    unittest.main()
