"""Hold a queued line while the user is talking (card bl_mvsp68y1aa9df7).

Mouth with a fake sink and engine: a line queued while a Mac-mic segment is open waits, the cap
releases it, a line queued in silence plays at once, and the phone is never held. UserVoice and
/state. Then main() with a fake mic and fake speaker windows: a segment the windows call other
voices (a TV) stops holding at drop_min_s, one they call the user's holds until it closes, and with
no windows any voice holds. Larmor's Python 3.12 only (numpy); under Apple's 3.9 these tests skip.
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
    import speaker_log
    import test_ear_replies as replies
    import test_ear_smoke as smoke
except Exception as exc:  # noqa: BLE001
    ear = replies = smoke = speaker_log = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

if ear is not None:
    from fake_engine import FakeEngine, ThreadedEngine
    import phone_contracts as pc


@unittest.skipIf(ear is None, SKIP)
class UserVoiceTests(unittest.TestCase):
    def test_a_segment_holds_until_it_closes_is_released_or_is_other_voices(self):
        v = ear.UserVoice()
        self.assertFalse(v.holds())
        v.set(True, now=5.0)
        self.assertTrue(v.holds())
        self.assertEqual((v.seg, v.since), (1, 5.0))
        v.set(True, other=True)
        self.assertFalse(v.holds())
        v.set(True)                         # the user is heard again in the same segment
        self.assertTrue(v.holds())
        self.assertEqual(v.seg, 1)
        v.release()
        self.assertFalse(v.holds())
        v.set(False)
        v.set(True)                         # the next segment is held again
        self.assertEqual(v.seg, 2)
        self.assertTrue(v.holds())

    def test_other_is_only_for_an_open_segment(self):
        v = ear.UserVoice()
        v.set(False, other=True)
        self.assertFalse(v.other)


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

    def held_until(self, windowed, cap_at):
        """Hold a line over a segment that never closes, on a clock the test moves; True if the
        cap let it start once the clock read `cap_at` s (False: still held at the end)."""
        now = [0.0]
        self.mouth.clock = lambda: now[0]
        self.voice.set(True, windowed=windowed)
        self.mouth.say("One here.", msg_id="m1")
        self.wait(lambda: self.mouth.holding)
        now[0] = cap_at - 0.1
        time.sleep(0.2)                     # several 20 ms polls of the hold loop
        self.assertTrue(self.mouth.holding, "held until the cap")
        self.assertEqual(self.voice.released, -1)
        now[0] = cap_at + 0.1
        self.finished("m1")
        self.assertIn("cap", self.held_logs()[0])
        self.assertEqual(self.voice.released, self.voice.seg)

    def test_with_no_windows_the_cap_is_8_s(self):
        self.held_until(windowed=False, cap_at=ear.HOLD_NO_WINDOWS_S)
        self.assertEqual(ear.HOLD_NO_WINDOWS_S, 8.0)

    def test_with_windows_the_cap_is_20_s(self):
        self.held_until(windowed=True, cap_at=ear.HOLD_MAX_S)
        self.assertEqual(ear.HOLD_MAX_S, 20.0)

    def test_with_windows_it_is_still_held_at_8_s(self):
        now = [0.0]
        self.mouth.clock = lambda: now[0]
        self.voice.set(True, windowed=True)
        self.mouth.say("One here.", msg_id="m1")
        self.wait(lambda: self.mouth.holding)
        now[0] = ear.HOLD_NO_WINDOWS_S + 1.0
        time.sleep(0.3)
        self.assertTrue(self.mouth.holding)
        self.assertEqual(self.sink.samples(), 0)
        self.voice.set(False)               # release the held line so its thread ends
        self.finished("m1")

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
        self.voice.release()                # emit_turn: the segment carries on over other voices
        self.finished("m1")
        self.assertIn("turn emitted", self.held_logs()[0])

    def test_other_voices_release_a_held_line(self):
        self.voice.set(True)
        self.mouth.say("One here.", msg_id="m1")
        time.sleep(0.4)
        self.voice.set(True, other=True)
        self.finished("m1")
        self.assertIn("other voices", self.held_logs()[0])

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
        self.assertEqual((st["user_speaking"], st["other_voices"], st["user_speaking_since"]), (False, False, None))
        self.voice.set(True, now=123.0)
        st = requests.get(url, timeout=5).json()
        self.assertEqual((st["user_speaking"], st["other_voices"], st["user_speaking_since"]), (True, False, 123.0))
        self.voice.set(True, other=True)
        st = requests.get(url, timeout=5).json()
        self.assertEqual((st["user_speaking"], st["other_voices"]), (False, True))


class FakeWindows:
    """Speaker windows for main(): every frame fed is `label` ("other" or "user")."""
    made = []

    def __init__(self, label):
        self.label = label
        self.n = 0
        self.hop, self.size = 8, 16
        self.probs = []
        self.drop_min_s = speaker_log.DROP_MIN_S
        self.config = {"end_on_other": False, "log_cut_text": False}
        FakeWindows.made.append(self)

    def feed(self, frame, p):
        self.n += 1
        self.probs.append(p)

    def other_run_s(self):
        return self.n * ear.FRAME / ear.SR if self.label == "other" else 0.0

    def has_user(self):
        return self.label == "user"

    def ignorable(self, keep):
        return 0

    def drop_before(self, n):
        pass

    def voiced_s(self, threshold):
        return self.n * ear.FRAME / ear.SR


class FakeSpeaker:
    def __init__(self, label):
        self.label = label
        self.transcribe = None

    def gate_applies(self, away_on):
        return True

    def turn_windows(self, frame):
        return FakeWindows(self.label)

    def decide(self, windows, audio, probs, stt, on_other=False):
        return {"text": "hello", "emit": True, "audio": audio, "wall": time.time(), "job": None}

    def gate(self, audio, wall, text="", interrupted=False):
        return True

    def burst_drop(self, audio, wall, text="", agent_gap=None):
        return False

    def note_other(self, kind, now=None):
        pass

    def barge_check(self, audio, voice_s, now):
        return None

    def after_turn(self, job, emitted):
        pass


class SpyVoice(ear.UserVoice if ear is not None else object):
    """UserVoice that notes, as each segment's frames go by, whether a line would be held."""
    trace = []
    windowed = set()

    def set(self, open_, other=False, now=None, windowed=True):
        super().set(open_, other, now, windowed)
        n = FakeWindows.made[-1].n if FakeWindows.made else 0
        SpyVoice.trace.append((self.seg, self.open, self.holds(), n))
        if open_:
            SpyVoice.windowed.add(self.windowed)


@unittest.skipIf(ear is None, SKIP)
class MainHoldTests(unittest.TestCase):
    """main() hearing 1 s quiet, 4 s of voice, 2 s quiet. The trace is (segment, open, holds, the
    windows' frame count) at every frame, so the checks are in audio time, not wall time."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        names = ("Audio", "Vad", "SmartTurn", "PhoneSink", "transcribe", "ThreadingHTTPServer", "ENGINE",
                 "OUT", "INFO", "PAUSED", "BASE", "ROUTER", "UserVoice")
        self.saved = {name: getattr(ear, name) for name in names}
        self.saved_control = (ear.Control.mouth, ear.Control.audio, ear.Control.voice)
        self.saved_start = speaker_log.start
        self.addCleanup(self._restore)
        ear.Vad, ear.SmartTurn, ear.PhoneSink = smoke.LoudnessVad, smoke.AlwaysDoneTurn, smoke.FakePhoneSink
        ear.transcribe = lambda audio: smoke.TRANSCRIPT
        ear.ENGINE = "http://127.0.0.1:9"
        ear.OUT, ear.INFO, ear.PAUSED, ear.BASE = (self.base / "turns.jsonl", self.base / "ear.json",
                                                    self.base / "paused", self.base)
        ear.UserVoice = SpyVoice
        SpyVoice.trace = []
        SpyVoice.windowed = set()
        FakeWindows.made = []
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
        speaker_log.start = self.saved_start
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def run_main(self, label):
        speaker_log.start = (lambda base=None, log=print: None) if label is None else \
            (lambda base=None, log=print: FakeSpeaker(label))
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

    @staticmethod
    def open_frames(trace):
        return [(holds, n) for seg, is_open, holds, n in trace if is_open]

    def test_a_tv_segment_does_not_hold_a_reply_past_drop_min_s(self):
        trace = self.run_main("other")
        frames = self.open_frames(trace)
        self.assertTrue(frames[0][0], "held at first, before the windows have heard enough")
        first_free = next(n for holds, n in frames if not holds)
        seconds = first_free * ear.FRAME / ear.SR
        self.assertGreaterEqual(seconds, speaker_log.DROP_MIN_S)
        self.assertLess(seconds, speaker_log.DROP_MIN_S + 0.2)
        self.assertFalse(any(holds for holds, n in frames if n >= first_free))

    def test_the_users_own_segment_holds_until_it_closes(self):
        trace = self.run_main("user")
        frames = self.open_frames(trace)
        self.assertTrue(frames)
        self.assertTrue(all(holds for holds, n in frames))
        self.assertGreater(len(frames) * ear.FRAME / ear.SR, 3.5)

    def test_with_no_windows_any_voice_holds(self):
        trace = self.run_main(None)
        frames = self.open_frames(trace)
        self.assertTrue(frames)
        self.assertTrue(all(holds for holds, n in frames))
        self.assertEqual(SpyVoice.windowed, {False})    # so the hold's cap is the short one


if __name__ == "__main__":
    unittest.main()
