"""Ear side of replies: Mouth with a FakeSink, the audio cache, spoken.jsonl statuses,
reply routing, Away mode's release of the Mac audio, the phone echo rules and the
PhoneSink socket. Larmor's Python 3.12 only (the ear needs numpy and soxr); under
Apple's 3.9 these tests skip.

No models load and no real audio device opens: a fake engine streams a sine wave, the
sinks are fakes, and every Larmor file lives in a temp dir.
"""
import asyncio
import json
import os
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
    SKIP = "larmor_ear needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

import phone_contracts as pc  # noqa: E402
from fake_engine import FakeEngine, ThreadedEngine  # noqa: E402

SENTENCE_S = 0.3


class FakeSink:
    """Records what Mouth sends. With phone=True it also has begin/end like PhoneSink."""

    def __init__(self, rate=24000, phone=True):
        self.ref_rate = rate
        self.events = []
        self.flushes = 0
        if phone:
            self.begin = lambda msg_id: self.events.append(("begin", msg_id))
            self.end = lambda msg_id: self.events.append(("end", msg_id))

    def play(self, pcm):
        self.events.append(("play", len(pcm) // 2))

    def flush(self):
        self.flushes += 1
        self.events.append(("flush",))

    def samples(self):
        return sum(e[1] for e in self.events if e[0] == "play")

    def kinds(self):
        out = []
        for e in self.events:
            if not out or out[-1] != e[0]:
                out.append(e[0])
        return out


class FakePhone(FakeSink):
    def __init__(self, connected=True):
        super().__init__()
        self.connected = connected


class SilentVad:
    def reset(self):
        pass

    def __call__(self, frame):
        return 0.0


class FakeAudio:
    """Audio's surface for Control, the Router and hold_released."""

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
        saved = (ear.ENGINE, ear.OUT, ear.PAUSED, ear.ROUTER, ear.Control.mouth, ear.Control.audio,
                 ear.Control.vad)
        self.addCleanup(self._restore, saved)
        ear.OUT = self.base / "turns.jsonl"
        ear.PAUSED = self.base / "paused"
        ear.ROUTER = None
        ear.ENGINE = "http://127.0.0.1:9"       # never the real engine

    @staticmethod
    def _restore(saved):
        (ear.ENGINE, ear.OUT, ear.PAUSED, ear.ROUTER, ear.Control.mouth, ear.Control.audio,
         ear.Control.vad) = saved

    def records(self):
        return pc.read_jsonl(pc.spoken_log_path(self.base))

    def status(self, msg_id):
        return pc.last_by_id(self.records()).get(msg_id)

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
                  and self.status(msg_id)["status"] != pc.ST_QUEUED)

    def test_frames_reach_the_sink_between_begin_and_end(self):
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("One here. Two here.", msg_id="m1", meta={"wall": 100.0, "session_id": "s1", "project": "p"})
        self.done(m, "m1")
        self.assertEqual(sink.kinds(), ["begin", "play", "end"])
        self.assertEqual(sink.events[0], ("begin", "m1"))
        self.assertEqual(sink.events[-1], ("end", "m1"))
        self.assertEqual(sink.samples(), 2 * int(SENTENCE_S * 24000))
        self.assertEqual(self.engine.texts, ["One here.", "Two here."])
        rec = self.status("m1")
        self.assertEqual(rec["status"], pc.ST_SPOKEN)
        self.assertEqual((rec["wall"], rec["session_id"], rec["project"]), (100.0, "s1", "p"))
        self.assertEqual((rec["audio"], rec["complete"], rec["rate"]), ("m1.pcm", True, 24000))

    def test_engine_failure_is_not_recorded_as_spoken(self):
        self.engine.fail = True
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("One here. Two here.", msg_id="mf", meta={"wall": 100.0})
        self.done(m, "mf")
        rec = self.status("mf")
        self.assertEqual(rec["status"], pc.ST_NOT_SPOKEN_FAILED)
        self.assertEqual((rec["audio"], rec["complete"]), (None, False))
        self.assertEqual(sink.samples(), 0)

    def test_cache_part_renamed_to_pcm_when_complete(self):
        m = self.mouth(FakeSink())
        m.say("Alpha. Beta. Gamma.", msg_id="m2")
        self.done(m, "m2")
        pcm = pc.pcm_path("m2", self.base)
        self.assertTrue(pcm.exists())
        self.assertFalse(pc.part_path("m2", self.base).exists())
        self.assertEqual(pcm.stat().st_size, 3 * int(SENTENCE_S * 24000) * 2)

    def test_stop_flushes_and_cuts_off_leaving_the_part(self):
        self.engine.seconds, self.engine.pace_s = 0.4, 0.05    # rendered at about real time
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("First one. Second one. Third one.", msg_id="m3")
        part = pc.part_path("m3", self.base)
        self.wait(part.exists)                                  # the first sentence is cached
        self.assertTrue(m.stop())
        n = len(sink.events)
        self.assertEqual(sink.events[-1], ("flush",))
        time.sleep(0.4)
        self.assertEqual(len(sink.events), n, "nothing plays after a flush")
        rec = self.status("m3")
        self.assertEqual((rec["status"], rec["audio"], rec["complete"]), (pc.ST_CUT_OFF, None, False))
        self.assertTrue(part.exists())
        self.assertFalse(pc.pcm_path("m3", self.base).exists())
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
        self.assertEqual(self.status("m4")["status"], pc.ST_SPOKEN)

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
        self.assertEqual(self.status("m5")["status"], pc.ST_SPOKEN)

    def test_sink_switch_per_message(self):
        mac, phone = FakeSink(rate=48000, phone=False), FakeSink()
        m = self.mouth(mac)
        m.say("For the Mac.", msg_id="a1")
        m.say("For the phone.", msg_id="b1", sink=phone)
        self.done(m, "b1")
        self.assertAlmostEqual(mac.samples(), SENTENCE_S * 48000, delta=200)
        self.assertEqual(phone.samples(), int(SENTENCE_S * 24000))
        self.assertEqual(phone.kinds(), ["begin", "play", "end"])
        self.assertIs(m.cur_sink, phone)
        # both are cached at 24 kHz, whatever rate they played at
        for msg_id in ("a1", "b1"):
            self.assertEqual(pc.pcm_path(msg_id, self.base).stat().st_size, int(SENTENCE_S * 24000) * 2)
        m.stop()
        self.assertEqual(phone.flushes, 1, "stop flushes the sink that was playing")

    def test_keep_20_newest_in_the_cache(self):
        d = pc.spoken_dir(self.base)
        d.mkdir(parents=True)
        old = time.time() - 1000
        for i in range(24):
            name = "old%02d%s" % (i, pc.PCM_EXT if i % 3 else pc.PART_EXT)
            (d / name).write_bytes(b"\0\0")
            os.utime(str(d / name), (old + i, old + i))
        m = self.mouth(FakeSink())
        m.say("New one.", msg_id="new1")
        self.done(m, "new1")
        left = sorted(p.name for p in d.iterdir())
        self.assertEqual(len(left), 20)
        self.assertIn("new1.pcm", left)
        self.assertNotIn("old04.pcm", left)
        self.assertIn("old23.pcm", left)

    def test_unnamed_message_is_not_recorded_or_cached(self):
        sink = FakeSink()
        m = self.mouth(sink)
        m.say("No id here.")
        self.wait(lambda: sink.samples() >= SENTENCE_S * 24000 and not m.speaking)
        self.assertEqual(self.records(), [])
        self.assertFalse(pc.spoken_dir(self.base).exists())


@unittest.skipIf(ear is None, SKIP)
class RouterTests(Base):
    def router(self, phone=None, quiet_s=2.0):
        self.audio = FakeAudio()
        r = ear.Router(self.audio, phone, self.base, quiet_s=quiet_s)
        ear.ROUTER = r
        return r

    def away(self, on=True, keep=False):
        if on:
            pc.write_json(pc.away_path(self.base), pc.away_record(True, by="phone", keep_mac_mic=keep))
        else:
            pc.away_path(self.base).unlink()
        time.sleep(0.12)                    # the router re-reads the flag every 0.1 s

    def turn(self, channel):
        ear.emit({"type": "turn", "channel": channel, "text": "hi", "wall_clock": time.time()})

    def test_reply_where_asked(self):
        phone = FakePhone()
        r = self.router(phone)
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_MAC)
        self.assertEqual(r.pick_sink(), (self.audio, pc.ROUTE_MAC))
        self.turn("phone")
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_PHONE)
        self.assertEqual(r.pick_sink(), (phone, pc.ROUTE_PHONE))
        self.turn("mic")
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_MAC)
        self.assertEqual(r.pick_sink(), (self.audio, pc.ROUTE_MAC))

    def test_phone_turn_with_the_page_closed_plays_on_the_mac(self):
        phone = FakePhone(connected=False)
        r = self.router(phone)
        self.turn("phone")
        self.assertEqual(r.pick_sink(), (self.audio, pc.ROUTE_MAC))

    def test_away_sends_everything_to_the_phone_or_nowhere(self):
        phone = FakePhone()
        r = self.router(phone)
        self.away()
        self.assertEqual(r.pick_sink(), (phone, pc.ROUTE_PHONE))
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_PHONE)
        self.assertTrue(r.mac_released())
        phone.connected = False
        self.assertEqual(r.pick_sink(), (None, pc.ROUTE_PHONE))
        self.away(False)
        self.assertEqual(r.pick_sink(), (self.audio, pc.ROUTE_MAC))
        self.assertFalse(r.mac_released())
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_MAC)

    def test_keep_mac_mic_keeps_the_mic_and_a_mic_turn_does_not_end_away(self):
        phone = FakePhone()
        r = self.router(phone)
        self.away(keep=True)
        self.assertFalse(r.mac_released())
        self.assertEqual(r.effective(), pc.ROUTE_PHONE)
        self.turn("mic")                    # the TV, or the user: only set_away(False) decides
        time.sleep(0.12)
        self.assertTrue(pc.away_path(self.base).exists())
        self.assertEqual(r.effective(), pc.ROUTE_PHONE)
        self.assertEqual(r.pick_sink(), (phone, pc.ROUTE_PHONE))
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_PHONE)

    def test_ending_away_sends_replies_to_the_mac_after_a_phone_turn(self):
        phone = FakePhone()
        r = self.router(phone)
        self.away()
        self.turn("phone")                  # the last turn came from the phone
        self.assertEqual(r.pick_sink(), (phone, pc.ROUTE_PHONE))
        self.away(False)                    # "I'm back": set_away(False) or the phone's button
        self.assertEqual(r.pick_sink(), (self.audio, pc.ROUTE_MAC))
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_MAC)
        self.turn("phone")                  # a phone turn after that still replies on the phone
        self.assertEqual(r.pick_sink(), (phone, pc.ROUTE_PHONE))

    # ── the phone floor: duplicates and echo ──
    def test_no_phone_never_drops_a_mic_turn(self):
        r = self.router(None)
        now = time.time()
        self.assertTrue(r.mic_turn_ok(now - 0.5))
        self.assertTrue(r.mic_barge_in_ok())

    def test_mic_copy_of_a_phone_press_is_dropped_either_order(self):
        r = self.router(FakePhone())
        # press starts (the bridge's /stop), the Mac mic hears the same words
        r.phone_activity("start", now=100.0)
        self.assertFalse(r.mic_turn_ok(100.4, now=101.5), "mic turn lands first: press still open")
        r.phone_activity("end", now=102.0)                  # /inject arrives
        r.phone_activity(now=102.3)                         # the phone turn is written
        self.assertFalse(r.mic_turn_ok(100.4, now=102.4), "mic turn lands 0.1 s after the phone's")
        # a deliberate turn at the Mac once the phone has been quiet for QUIET_S
        self.assertTrue(r.mic_turn_ok(104.5, now=106.0))

    def test_a_press_that_never_reached_the_ear_expires(self):
        r = self.router(FakePhone())
        r.phone_activity("start", now=100.0)               # a tap the bridge dropped as too short
        self.assertFalse(r.mic_turn_ok(110.0, now=111.0))
        self.assertTrue(r.mic_turn_ok(125.0, now=126.0))

    def test_stop_button_is_activity_but_not_a_press(self):
        r = self.router(FakePhone())
        r.phone_activity(None, now=100.0)
        self.assertFalse(r.press_open(101.0))
        self.assertTrue(r.mic_turn_ok(103.0, now=104.0))

    def test_phone_turn_through_emit_drops_the_mic_copy(self):
        r = self.router(FakePhone())
        t_speech = time.time() - 1.5
        self.turn("phone")
        self.assertFalse(r.mic_turn_ok(t_speech))

    def test_phone_playback_blocks_mic_turns_and_barge_in(self):
        phone = FakePhone()
        r = self.router(phone)
        phone_sink = ear.PhoneSink.__new__(ear.PhoneSink)     # no socket: just the activity hook
        phone_sink.on_activity, phone_sink._open, phone_sink.up, phone_sink._q = r.phone_activity, "m", False, None
        self.turn("phone")
        time.sleep(0.05)
        r.last_phone = 0.0
        self.assertTrue(r.mic_turn_ok(time.time() - 0.5))
        phone_sink.play(b"\0\0" * 480)                      # Claude's reply on the phone speaker
        self.assertFalse(r.mic_turn_ok(time.time() - 0.5), "the Mac mic hearing the phone")
        self.assertFalse(r.mic_barge_in_ok(), "no barge-in while the phone plays")
        r.turn = None
        self.turn("mic")
        r.last_phone = 0.0
        self.assertTrue(r.mic_barge_in_ok())


@unittest.skipIf(ear is None, SKIP)
class ControlTests(Base):
    """/say routing, /stop and /inject marking phone activity, /state, through the real
    Control handler with a recording mouth."""

    class Mouth:
        def __init__(self):
            self.said = []
            self.stops = 0
            self.speaking = False
            self.lines = queue.Queue()
            self.cur_sink = None

        def say(self, text, msg_id=None, sink=None, meta=None):
            self.said.append((text, msg_id, sink, meta))

        def stop(self):
            self.stops += 1
            return False

    def setUp(self):
        super().setUp()
        self.audio = FakeAudio()
        self.phone = FakePhone()
        self.mouth = self.Mouth()
        ear.Control.mouth, ear.Control.audio = self.mouth, self.audio
        ear.Control.vad = SilentVad()           # never the real Silero here
        ear.ROUTER = self.r = ear.Router(self.audio, self.phone, self.base)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), ear.Control)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def say(self, **body):
        return requests.post(self.url + "/say", json=dict({"text": "Hello."}, **body), timeout=5).json()

    def test_say_passes_msg_id_and_meta_and_routes(self):
        body = self.say(msg_id="m1", meta={"wall": 5.0})
        self.assertEqual(body, {"ok": True, "queued": 0, "route": "mac"})
        self.assertEqual(self.mouth.said[-1], ("Hello.", "m1", self.audio, {"wall": 5.0}))
        ear.emit({"type": "turn", "channel": "phone", "text": "hi", "wall_clock": time.time()})
        self.assertEqual(self.say(msg_id="m2")["route"], "phone")
        self.assertIs(self.mouth.said[-1][2], self.phone)

    def test_bad_msg_id_is_ignored(self):
        self.say(msg_id="../etc")
        self.assertIsNone(self.mouth.said[-1][1])

    def test_away_with_no_phone_is_refused_and_mac_audio_isnt_needed(self):
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        time.sleep(0.12)
        self.audio.state = "away"
        self.assertEqual(self.say(msg_id="m1")["route"], "phone")
        self.phone.connected = False
        self.assertEqual(self.say(msg_id="m2"), {"ok": False, "away": True, "phone": False, "queued": 0})
        st = requests.get(self.url + "/state", timeout=5).json()
        self.assertEqual((st["audio"], st["away"], st["route"], st["phone"]), ("away", True, "phone", False))

    def test_paused_still_wins(self):
        ear.PAUSED.write_text("")
        self.assertTrue(self.say(msg_id="m1")["paused"])

    def test_stop_and_inject_mark_phone_activity(self):
        requests.post(self.url + "/stop", json={}, timeout=5)
        self.assertTrue(self.r.press_open(time.time()))
        requests.post(self.url + "/stop", json={"why": pc.EAR_STOP_BUTTON}, timeout=5)
        requests.post(pc.inject_url(self.srv.server_address[1]), data=b"", timeout=5)
        self.assertFalse(self.r.press_open(time.time()))
        self.assertTrue(self.r.phone_busy())
        self.assertEqual(self.mouth.stops, 2)

    def test_no_router_means_mac_only_as_before(self):
        ear.ROUTER = None
        self.assertEqual(self.say(msg_id="m1"), {"ok": True, "queued": 0, "route": "mac"})
        self.audio.state = "starting"
        self.assertEqual(self.say(), {"ok": False, "loading": True, "queued": 0})
        self.assertNotIn("route", requests.get(self.url + "/state", timeout=5).json())


@unittest.skipIf(ear is None, SKIP)
class AwayHoldTests(Base):
    """hold_released, the main loop's release of the Mac audio, run on its own."""

    class Mouth:
        def __init__(self, sink):
            self.cur_sink = sink
            self.playing = False
            self.stops = 0

        def stop(self):
            self.stops += 1

    def hold(self, audio, mouth, router):
        out = {}
        th = threading.Thread(target=lambda: out.update(ok=ear.hold_released(audio, mouth, router)),
                              daemon=True)
        th.start()
        return th, out

    def test_away_releases_and_reopens_without_stopping_phone_replies(self):
        audio, phone = FakeAudio(), FakePhone()
        router = ear.Router(audio, phone, self.base)
        mouth = self.Mouth(phone)
        mouth.playing = True                     # a reply is playing on the phone
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        time.sleep(0.12)
        self.assertEqual(ear.mac_audio_released(router), "away")
        th, out = self.hold(audio, mouth, router)
        self.wait(lambda: audio.stops)
        self.assertEqual((audio.stops, audio.state, mouth.stops), (["away"], "away", 0))
        pc.away_path(self.base).unlink()
        th.join(5)
        self.assertEqual((out.get("ok"), audio.starts, audio.state), (True, 1, "up"))

    def test_away_stops_a_line_playing_on_the_mac(self):
        audio = FakeAudio()
        router = ear.Router(audio, FakePhone(), self.base)
        mouth = self.Mouth(audio)
        mouth.playing = True
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        time.sleep(0.12)
        th, out = self.hold(audio, mouth, router)
        self.wait(lambda: audio.stops)
        self.assertEqual(mouth.stops, 1)
        pc.away_path(self.base).unlink()
        th.join(5)

    def test_keep_mac_mic_releases_nothing(self):
        router = ear.Router(FakeAudio(), FakePhone(), self.base)
        pc.write_json(pc.away_path(self.base), pc.away_record(True, keep_mac_mic=True))
        time.sleep(0.12)
        self.assertIsNone(ear.mac_audio_released(router))

    def test_pause_on_top_of_away_stops_talking(self):
        audio, phone = FakeAudio(), FakePhone()
        router = ear.Router(audio, phone, self.base)
        mouth = self.Mouth(phone)
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        time.sleep(0.12)
        th, out = self.hold(audio, mouth, router)
        self.wait(lambda: audio.stops)
        ear.PAUSED.write_text("")
        self.wait(lambda: audio.state == "paused")
        self.assertEqual(mouth.stops, 1)
        ear.PAUSED.unlink()
        self.wait(lambda: audio.state == "away")
        pc.away_path(self.base).unlink()
        th.join(5)
        self.assertEqual((out.get("ok"), audio.state), (True, "up"))


@unittest.skipIf(ear is None, SKIP)
class PhoneSinkTests(unittest.TestCase):
    """PhoneSink against a tiny local sink server (never the live bridge's port)."""

    def setUp(self):
        from aiohttp import web
        self.got = []
        self.loop = asyncio.new_event_loop()
        self.sockets = []
        ready = threading.Event()

        async def sink(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            self.sockets.append(ws)
            await ws.send_str(json.dumps({"type": pc.SINK_PHONE, "connected": True}))
            async for m in ws:
                self.got.append(m.data if m.type == web.WSMsgType.BINARY else json.loads(m.data))
            return ws

        async def serve():
            app = web.Application()
            app.router.add_get(pc.SINK_PATH, sink)
            self.runner = web.AppRunner(app)
            await self.runner.setup()
            site = web.TCPSite(self.runner, "127.0.0.1", 0)
            await site.start()
            self.port = site._server.sockets[0].getsockname()[1]
            ready.set()

        def run():
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(serve())
            self.loop.run_forever()

        threading.Thread(target=run, daemon=True).start()
        ready.wait(5)

    def tearDown(self):
        async def down():
            for ws in self.sockets:
                await ws.close()
            await self.runner.cleanup()
        asyncio.run_coroutine_threadsafe(down(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)

    def wait(self, cond, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end and not cond():
            time.sleep(0.02)
        self.assertTrue(cond())

    def test_frames_and_controls_reach_the_bridge(self):
        hits = []
        s = ear.PhoneSink("ws://127.0.0.1:%d%s" % (self.port, pc.SINK_PATH),
                          on_activity=lambda: hits.append(1), retry_s=0.1)
        self.wait(lambda: s.connected)
        s.begin("m1")
        s.play(b"\1\0" * 480)
        s.end("m1")
        s.play(b"\2\0" * 480)                 # no begin: it opens a stream of its own
        s.flush()
        self.wait(lambda: len(self.got) >= 6)
        kinds = [g if isinstance(g, bytes) else g["type"] for g in self.got]
        self.assertEqual(kinds[0], pc.S_AUDIO_START)
        self.assertEqual(self.got[0]["msg_id"], "m1")
        self.assertEqual(self.got[0]["rate"], 24000)
        self.assertEqual(kinds[1], b"\1\0" * 480)
        self.assertEqual(kinds[2:], [pc.S_AUDIO_END, pc.S_AUDIO_START, b"\2\0" * 480, pc.S_FLUSH])
        self.assertEqual(len(hits), 2)

    def test_no_bridge_drops_quietly(self):
        s = ear.PhoneSink("ws://127.0.0.1:9%s" % pc.SINK_PATH, retry_s=0.1)
        s.begin("x")
        s.play(b"\0\0" * 10)
        s.flush()
        time.sleep(0.2)
        self.assertFalse(s.up or s.connected)


if __name__ == "__main__":
    unittest.main()
