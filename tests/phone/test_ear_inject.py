"""Ear side of push-to-talk: POST /inject. Run under Larmor's Python 3.12 only
(the ear needs numpy and onnxruntime; under Apple's 3.9 these tests skip).

Importing larmor_ear loads no models (Vad and SmartTurn are built in main()), so the
real Control handler runs here on a loopback port, with a fake VAD, fake mouth, fake
audio, canned transcripts and every file path pointed at a temp dir. The one real
model is the small Silero VAD, in a silence test.
"""
import json
import queue
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
    import requests
    import larmor_ear as ear
except Exception as exc:  # noqa: BLE001
    ear = None
    SKIP = "larmor_ear needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

import phone_contracts as pc  # noqa: E402

SR = 16000


def pcm_of(x):
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


class FakeVad:
    """Energy detector standing in for Silero: loud frame = speech."""
    def reset(self):
        pass

    def __call__(self, frame):
        return 0.95 if float(np.sqrt(np.mean(frame ** 2))) > 0.05 else 0.02


class FakeMouth:
    def __init__(self):
        self.speaking = False
        self.stops = 0
        self.lines = queue.Queue()

    def stop(self):
        self.stops += 1
        was, self.speaking = self.speaking, False
        return was


class FakeAudio:
    state = "up"


class FakeEngine(BaseHTTPRequestHandler):
    state = "ready"

    def log_message(self, *a):
        pass

    def do_GET(self):
        b = json.dumps({"state": FakeEngine.state}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@unittest.skipIf(ear is None, SKIP)
class InjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tmp = Path(self.tmp.name)
        self.turns = tmp / "turns.jsonl"
        self.paused_file = tmp / "paused"
        saved = (ear.OUT, ear.PAUSED, ear.ENGINE, ear.transcribe,
                 ear.Control.mouth, ear.Control.audio, ear.Control.vad)
        self.addCleanup(self._restore, saved)
        FakeEngine.state = "ready"
        self.engine = ThreadingHTTPServer(("127.0.0.1", 0), FakeEngine)
        threading.Thread(target=self.engine.serve_forever, daemon=True).start()
        self.addCleanup(self.engine.server_close)
        self.addCleanup(self.engine.shutdown)
        ear.OUT, ear.PAUSED = self.turns, self.paused_file
        ear.ENGINE = "http://127.0.0.1:%d" % self.engine.server_address[1]
        self.heard = []
        self.canned = "open the pod bay doors"

        def fake_transcribe(audio):
            self.heard.append(len(audio))
            return self.canned
        ear.transcribe = fake_transcribe
        self.mouth, self.audio = FakeMouth(), FakeAudio()
        ear.Control.mouth, ear.Control.audio = self.mouth, self.audio
        ear.Control.vad = FakeVad()
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), ear.Control)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.port = self.srv.server_address[1]

    @staticmethod
    def _restore(saved):
        (ear.OUT, ear.PAUSED, ear.ENGINE, ear.transcribe,
         ear.Control.mouth, ear.Control.audio, ear.Control.vad) = saved

    def post(self, audio, turn="p1", interrupt=False):
        r = requests.post(pc.inject_url(self.port, interrupt), data=pcm_of(audio),
                          headers={pc.INJECT_TURN_HEADER: turn}, timeout=10)
        self.assertEqual(r.status_code, 200)
        return r.json()

    def lines(self):
        if not self.turns.exists():
            return []
        return [json.loads(x) for x in self.turns.read_text().splitlines()]

    def test_tone_becomes_a_phone_turn(self):
        body = self.post(np.concatenate([silence(0.5), tone(1.0), silence(0.5)]), turn="turn-9")
        self.assertEqual(body, {"ok": True, "text": "open the pod bay doors", "dropped": None})
        (line,) = self.lines()
        self.assertEqual(line["type"], "turn")
        self.assertEqual(line["channel"], "phone")
        self.assertEqual(line["text"], "open the pod bay doors")
        self.assertTrue(line["is_final"] and line["is_turn_end"])
        self.assertFalse(line["interrupted_agent"])
        self.assertEqual(line["turn_id"], "turn-9")
        self.assertIsInstance(line["wall_clock"], float)
        self.assertAlmostEqual(line["dur_s"], len(self.heard) and self.heard[0] / SR, places=2)

    def test_silence_is_dropped_as_too_short(self):
        body = self.post(silence(2.0))
        self.assertEqual(body, {"ok": False, "text": "", "dropped": "too_short"})
        self.assertEqual(self.lines(), [])
        self.assertEqual(self.heard, [])

    def test_too_short_burst_is_dropped(self):
        body = self.post(np.concatenate([silence(0.3), tone(0.15), silence(0.5)]))
        self.assertEqual(body["dropped"], "too_short")
        self.assertEqual(self.lines(), [])

    def test_speech_is_trimmed_before_transcribing(self):
        self.post(np.concatenate([silence(3.0), tone(1.0), silence(3.0)]))
        # 1 s of speech plus the 0.3 s pre-roll and 0.3 s tail, not the 7 s sent
        self.assertLess(self.heard[0] / SR, 1.9)
        self.assertGreater(self.heard[0] / SR, 1.0)

    def test_paused_flag_drops_and_writes_nothing(self):
        self.paused_file.write_text("")
        body = self.post(tone(1.0))
        self.assertEqual(body["dropped"], "paused")
        self.assertEqual((self.lines(), self.heard), ([], []))

    def test_engine_loading_drops(self):
        FakeEngine.state = "loading"
        self.assertEqual(self.post(tone(1.0))["dropped"], "loading")
        FakeEngine.state = "ready"
        self.audio.state = "starting"
        self.assertEqual(self.post(tone(1.0))["dropped"], "loading")
        self.assertEqual(self.lines(), [])

    def test_unreachable_engine_health_does_not_block(self):
        ear.ENGINE = "http://127.0.0.1:9"      # nothing there
        self.assertTrue(self.post(tone(1.0))["ok"])

    def test_press_while_mouth_speaking_stops_it_and_marks_turn(self):
        self.mouth.speaking = True
        body = self.post(tone(1.0))
        self.assertTrue(body["ok"])
        self.assertEqual(self.mouth.stops, 1)
        self.assertTrue(self.lines()[0]["interrupted_agent"])

    def test_interrupt_flag_marks_turn_even_if_already_stopped(self):
        self.post(tone(1.0), interrupt=True)
        self.assertEqual(self.mouth.stops, 1)
        self.assertTrue(self.lines()[0]["interrupted_agent"])

    def test_quiet_press_leaves_the_mouth_alone(self):
        self.post(tone(1.0))
        self.assertEqual(self.mouth.stops, 0)
        self.assertFalse(self.lines()[0]["interrupted_agent"])

    def test_empty_transcript_is_not_a_turn(self):
        self.canned = ""
        self.assertEqual(self.post(tone(1.0))["dropped"], "too_short")
        self.assertEqual(self.lines(), [])

    def test_pause_during_transcription_drops_the_turn(self):
        def pausing(audio):
            self.paused_file.write_text("")
            return "hello"
        ear.transcribe = pausing
        self.assertEqual(self.post(tone(1.0))["dropped"], "paused")
        self.assertEqual(self.lines(), [])

    def test_empty_inject_closes_a_press_and_leaves_a_speaking_mouth_alone(self):
        """The bridge closes an abandoned open-mic press with an empty /inject: the ear marks
        the press over, and does no turn, transcript or Mouth stop."""
        router = ear.Router(self.audio, base=Path(self.tmp.name))
        saved, ear.ROUTER = ear.ROUTER, router
        self.addCleanup(setattr, ear, "ROUTER", saved)
        router.phone_activity("start")                            # the onset's /stop
        self.assertTrue(router.press_open(router.press_at + 1))
        self.mouth.speaking = True
        r = requests.post(pc.inject_url(self.port, False), data=b"",
                          headers={pc.INJECT_TURN_HEADER: "release"}, timeout=10)
        self.assertEqual(r.json()["dropped"], "too_short")
        self.assertFalse(router.press_open(router.press_at + 1))
        self.assertEqual((self.mouth.stops, self.lines(), self.heard), (0, [], []))
        self.assertTrue(self.mouth.speaking)

    def test_browser_requests_are_still_refused(self):
        r = requests.post(pc.inject_url(self.port), data=b"\0\0",
                          headers={"Origin": "https://evil.example"}, timeout=5)
        self.assertEqual(r.status_code, 403)

    def test_real_silero_calls_silence_too_short(self):
        ear.Control.vad = ear.Vad(ear.VAD_MODEL)
        self.assertEqual(self.post(silence(1.5))["dropped"], "too_short")

    def test_json_routes_still_work(self):
        r = requests.get("http://127.0.0.1:%d/state" % self.port, timeout=5).json()
        self.assertEqual(r["audio"], "up")
        r = requests.post("http://127.0.0.1:%d/stop" % self.port, json={}, timeout=5).json()
        self.assertTrue(r["ok"])


if __name__ == "__main__":
    unittest.main()
