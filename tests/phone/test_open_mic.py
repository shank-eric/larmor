"""Open mic (hands-free): the segmenter, the bridge around it, the echo hold and the config.

The segmenter tests use synthetic int16 frames and no clock. The bridge tests use the fake
ear from test_input.py (plus a /state) and a patched phone_openmic.clock.
"""
import asyncio
import json
import sys
import tempfile
import unittest
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.path.insert(0, str(Path(__file__).resolve().parent))   # test_input, when run by file path

from aiohttp import web  # noqa: E402

import phone_contracts as pc  # noqa: E402
import phone_openmic  # noqa: E402
from test_input import FakeEar, PttBase, FRAME  # noqa: E402

N = pc.PTT_FRAME_SAMPLES


def square(amp):
    """One 20 ms frame, a +-amp square wave: its rms is amp."""
    return array("h", [amp if i % 2 else -amp for i in range(N)]).tobytes()


LOUD = square(3000)
QUIET = square(20)


def feed_all(seg, frames, hold=False):
    return [seg.feed(f, hold) for f in frames]


def events(out):
    return [e for e in out if e]


class SegmenterTests(unittest.TestCase):
    def test_speech_after_room_noise_starts_and_ends_one_segment(self):
        seg = phone_openmic.Segmenter()
        out = feed_all(seg, [QUIET] * 50 + [LOUD] * 20 + [QUIET] * 80)
        self.assertEqual(events(out), ["start", "end"])

    def test_pre_roll_is_kept_and_trailing_silence_trimmed(self):
        seg = phone_openmic.Segmenter()
        out = feed_all(seg, [QUIET] * 50 + [LOUD] * 20 + [QUIET] * 80)
        self.assertEqual(events(out), ["start", "end"])
        # 27 quiet frames before the 8th loud one (the ring), 20 loud, 0.3 s (15 frames) of tail
        self.assertEqual(len(seg.take()), (27 + 20 + 15) * N * 2)

    def test_click_shorter_than_onset_is_ignored(self):
        seg = phone_openmic.Segmenter()
        out = feed_all(seg, [QUIET] * 50 + [LOUD] * 5 + [QUIET] * 100)
        self.assertEqual(events(out), [])

    def test_steady_noise_creeping_up_raises_the_floor_not_a_segment(self):
        seg = phone_openmic.Segmenter()
        out = feed_all(seg, [square(40 + int(460 * i / 1500)) for i in range(1500)])
        self.assertEqual(events(out), [])
        self.assertGreater(seg.floor, 250)

    def test_hold_ignores_frames_and_closes_an_open_segment(self):
        seg = phone_openmic.Segmenter()
        self.assertEqual(events(feed_all(seg, [QUIET] * 40 + [LOUD] * 8)), ["start"])
        feed_all(seg, [LOUD] * 5)
        self.assertEqual(seg.feed(LOUD, hold=True), "end")
        self.assertEqual(len(seg.take()), (27 + 8 + 5) * N * 2)
        self.assertEqual(events(feed_all(seg, [LOUD] * 30, hold=True)), [])

    def test_floor_does_not_learn_from_held_frames(self):
        seg = phone_openmic.Segmenter()
        feed_all(seg, [QUIET] * 50)
        before = seg.floor
        feed_all(seg, [square(2000)] * 200, hold=True)
        self.assertEqual(seg.floor, before)

    def test_segment_capped_at_max_s(self):
        seg = phone_openmic.Segmenter({"max_s": 2.0})
        out = feed_all(seg, [QUIET] * 40 + [LOUD] * 73)
        self.assertEqual(events(out), ["start", "end"])
        self.assertEqual(len(seg.take()), 100 * N * 2)

    def test_default_cap_stays_under_the_ears_open_press_window(self):
        import re
        ear = (Path(__file__).resolve().parents[2] / "larmor_ear.py").read_text()
        press_open = float(re.search(r"^PRESS_OPEN_S = ([0-9.]+)", ear, re.M).group(1))
        self.assertLess(pc.OPEN_MIC_DEFAULTS["max_s"], press_open)

    def test_rms_of_a_square_wave(self):
        self.assertAlmostEqual(phone_openmic.rms(square(1234)), 1234, places=3)
        self.assertEqual(phone_openmic.rms(b""), 0.0)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)

    def test_defaults_present(self):
        self.assertEqual(pc.load_config(self.base, env={})["open_mic"], pc.OPEN_MIC_DEFAULTS)

    def test_saved_block_merges_with_the_defaults(self):
        pc.write_json(pc.config_path(self.base), {"open_mic": {"end_s": 2.0}, "notify": {"include_text": True}})
        cfg = pc.load_config(self.base, env={})
        self.assertEqual(cfg["open_mic"]["end_s"], 2.0)
        self.assertEqual(cfg["open_mic"]["max_s"], pc.OPEN_MIC_DEFAULTS["max_s"])
        self.assertTrue(cfg["notify"]["include_text"])
        self.assertIn("throttle_s", cfg["notify"])

    def test_env_never_replaces_the_block(self):
        cfg = pc.load_config(self.base, env={"LARMOR_PHONE_OPEN_MIC": "x"})
        self.assertEqual(cfg["open_mic"], pc.OPEN_MIC_DEFAULTS)

    def test_open_mic_message_validates(self):
        pc.parse_client_msg(pc.encode_msg(pc.C_OPEN_MIC, on=True))
        with self.assertRaises(pc.ContractError):
            pc.parse_client_msg(pc.encode_msg(pc.C_OPEN_MIC))


class EarWithState(FakeEar):
    def __init__(self):
        super().__init__()
        self.state = {"speaking": False, "route": "phone"}

    async def get_state(self, request):
        return web.json_response(self.state)

    async def start(self, base):
        app = web.Application()
        app.router.add_post("/inject", self.inject)
        app.router.add_post("/stop", self.stop)
        app.router.add_get("/state", self.get_state)
        from aiohttp.test_utils import TestServer
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()
        pc.write_json(pc.ear_info_path(base), {"port": self.server.port, "pid": 1})


class OpenMicBridgeTests(PttBase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.ear.close()
        self.ear = EarWithState()
        await self.ear.start(self.base)
        self.now = 1000.0
        self._clock = phone_openmic.clock
        phone_openmic.clock = lambda: self.now
        self.addCleanup(setattr, phone_openmic, "clock", self._clock)

    async def open(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=True))
        for _ in range(100):                                      # until the bridge has taken both
            if any(c.authed and c.open_mic is not None for c in self.app["conns"]):
                break
            await asyncio.sleep(0.01)
        return ws

    async def speak_turn(self, ws, loud=30, quiet=90):
        for f in [QUIET] * 40 + [LOUD] * loud + [QUIET] * quiet:
            await ws.send_bytes(f)

    async def drain(self, ws, seconds=0.3):
        """Whatever turn messages arrive in `seconds` (the replies side's pushes are skipped)."""
        got = []
        end = asyncio.get_event_loop().time() + seconds
        while True:
            left = end - asyncio.get_event_loop().time()
            if left <= 0:
                return got
            try:
                raw = await ws.receive(timeout=left)
            except asyncio.TimeoutError:
                return got
            if raw.type != web.WSMsgType.TEXT:
                continue                                          # the test's own audio, echoed back
            msg = json.loads(raw.data)
            if msg.get("type") not in (pc.S_SNAPSHOT, pc.S_STATE, pc.S_MESSAGE):
                got.append(msg)

    async def recv(self, ws):
        while True:
            raw = await ws.receive(timeout=5)
            if raw.type != web.WSMsgType.TEXT:
                continue
            msg = json.loads(raw.data)
            if msg.get("type") not in (pc.S_SNAPSHOT, pc.S_STATE, pc.S_MESSAGE, pc.S_FLUSH):
                return msg

    def audio_injects(self):
        """/inject calls that carried audio (an empty one only closes the ear's press)."""
        return [i for i in self.ear.injects if i["body"]]

    def releases(self):
        return [i for i in self.ear.injects if not i["body"]]

    async def start_segment(self, ws, loud=30):
        for f in [QUIET] * 40 + [LOUD] * loud:
            await ws.send_bytes(f)
        for _ in range(100):                                      # until the bridge has opened it
            if any(c.open_press for c in self.app["conns"]):
                return
            await asyncio.sleep(0.01)
        self.fail("no segment started")

    async def settle(self, ws, seconds=0.3):
        await self.drain(ws, seconds)

    def server_conn(self):
        return [c for c in self.app["conns"] if c.authed][0]

    async def test_open_mic_turn_is_injected_once_and_heard_is_sent(self):
        ws = await self.open()
        await self.speak_turn(ws)
        msg = await self.recv(ws)
        self.assertEqual(msg["type"], pc.S_HEARD)
        self.assertTrue(msg["id"].startswith("o"))
        self.assertEqual(len(self.ear.injects), 1)
        self.assertEqual(self.ear.injects[0]["turn"], msg["id"])
        self.assertEqual(self.ear.stops, 1)
        self.assertGreater(len(self.ear.injects[0]["body"]), 30 * N * 2)

    async def test_open_mic_off_sends_nothing(self):
        ws = await self.connect()
        await self.speak_turn(ws)
        self.assertEqual(await self.drain(ws), [])
        self.assertEqual(self.ear.injects, [])
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=True))
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=False))
        await self.speak_turn(ws)
        await self.drain(ws)
        self.assertEqual(self.ear.injects, [])

    async def test_noise_only_makes_no_inject_and_no_error(self):
        ws = await self.open()
        for f in [QUIET] * 150 + [LOUD] * 4 + [QUIET] * 100:
            await ws.send_bytes(f)
        self.assertEqual(await self.drain(ws), [])
        self.assertEqual(self.ear.injects, [])
        self.assertEqual(self.ear.stops, 0)

    async def test_too_short_drop_from_ear_is_quiet_in_open_mic(self):
        self.ear.reply = {"ok": False, "text": "", "dropped": "too_short"}
        ws = await self.open()
        await self.speak_turn(ws)
        self.assertEqual(await self.drain(ws, 0.5), [])
        self.assertEqual(len(self.ear.injects), 1)

    async def test_reply_audio_holds_the_mic_for_its_playing_time_plus_tail(self):
        ws = await self.open()
        conn = self.server_conn()
        await conn.send_audio(b"\0" * (pc.TTS_RATE * 2 * 3))      # a 3 s replay, sent in one burst
        self.assertAlmostEqual(conn.play_until, 1000 + 0.12 + 3, places=3)
        await self.speak_turn(ws)                                 # now = 1000: held
        self.assertEqual(await self.drain(ws), [])
        self.assertEqual(self.ear.injects, [])
        self.now = 1000 + 3.12 + 0.7                              # still inside the 0.8 s tail
        self.assertTrue(phone_input_hold(conn))
        self.now = 1000 + 3.12 + 0.9
        self.assertFalse(phone_input_hold(conn))
        await self.speak_turn(ws)
        self.assertEqual((await self.recv(ws))["type"], pc.S_HEARD)
        self.assertEqual(len(self.ear.injects), 1)

    async def test_flush_releases_the_hold(self):
        ws = await self.open()
        conn = self.server_conn()
        await conn.send_audio(b"\0" * (pc.TTS_RATE * 2 * 3))
        await conn.send(pc.S_FLUSH)
        self.now += 1.0                                           # past the echo tail
        await self.speak_turn(ws)
        self.assertEqual((await self.recv(ws))["type"], pc.S_HEARD)

    async def test_mac_speaker_reply_is_not_a_turn_and_is_not_stopped(self):
        self.ear.state = {"speaking": True, "route": "mac"}
        ws = await self.open()
        await self.speak_turn(ws)
        self.assertEqual(await self.drain(ws), [])
        self.assertEqual(self.ear.stops, 0)                       # the Mac's reply was not killed
        self.assertEqual(self.ear.injects, [])
        self.ear.state = {"speaking": False, "route": "mac"}      # the reply is over
        self.now += 2.0                                           # past the hold
        await self.speak_turn(ws)
        self.assertEqual((await self.recv(ws))["type"], pc.S_HEARD)
        self.assertEqual(self.ear.stops, 1)

    async def test_phone_routed_speech_with_nothing_playing_still_counts(self):
        self.ear.state = {"speaking": True, "route": "phone"}
        ws = await self.open()
        await self.speak_turn(ws)
        self.assertEqual((await self.recv(ws))["type"], pc.S_HEARD)

    async def test_a_ptt_press_during_open_mic_wins_and_is_not_doubled(self):
        ws = await self.open()
        await self.start_segment(ws)                              # a hands-free turn is open
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        for _ in range(40):
            await ws.send_bytes(LOUD)
        await ws.send_str(pc.encode_msg(pc.C_PTT_END, id="t1"))
        self.assertEqual((await self.recv(ws))["id"], "t1")
        for f in [QUIET] * 100:
            await ws.send_bytes(f)
        self.assertEqual(await self.drain(ws), [])
        self.assertEqual([i["turn"] for i in self.ear.injects], ["t1"])

    async def test_paused_refuses_open_mic(self):
        pc.paused_path(self.base).write_text("1")
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=True))
        msg = await self.recv(ws)
        self.assertEqual((msg["type"], msg["code"]), (pc.S_ERROR, pc.ERR_PAUSED))
        await self.speak_turn(ws)
        await self.drain(ws)
        self.assertEqual(self.ear.injects, [])

    async def test_disconnect_mid_segment_drops_it_and_releases_the_ear_floor(self):
        ws = await self.open()
        await self.start_segment(ws)
        self.assertEqual(self.ear.stops, 1)                       # the onset opened the ear's press
        await ws.close()
        await asyncio.sleep(0.3)
        self.assertEqual(self.audio_injects(), [])                # dropped, not sent
        self.assertEqual(len(self.releases()), 1)                 # the press was closed

    async def test_turning_open_mic_off_mid_segment_drops_it_and_releases_the_floor(self):
        ws = await self.open()
        await self.start_segment(ws)
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=False))
        await self.settle(ws)
        self.assertEqual(self.audio_injects(), [])
        self.assertEqual(len(self.releases()), 1)
        self.assertIsNone(self.server_conn().open_mic)

    async def test_off_with_no_segment_open_releases_nothing(self):
        ws = await self.open()
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=False))
        await self.settle(ws)
        self.assertEqual(self.ear.injects, [])

    async def test_a_reply_arriving_mid_segment_keeps_playing(self):
        ws = await self.open()
        conn = self.server_conn()
        await self.start_segment(ws)
        self.assertEqual(self.ear.stops, 1)                       # only the onset's
        await conn.send_audio(b"\0" * (pc.TTS_RATE * 2))          # the reply starts
        for f in [LOUD] * 10 + [QUIET] * 100:
            await ws.send_bytes(f)
        await self.settle(ws)
        self.assertEqual(self.ear.stops, 1)                       # nothing stopped the reply
        self.assertEqual(self.audio_injects(), [])                # no partial turn either
        self.assertEqual(len(self.releases()), 1)                 # and the ear's press is closed
        self.assertEqual(self.releases()[0]["interrupt"], "0")    # an empty close never stops the Mouth

    async def test_a_mac_reply_starting_mid_segment_is_dropped_not_injected(self):
        ws = await self.open()
        await self.start_segment(ws)
        self.ear.state = {"speaking": True, "route": "mac"}
        for f in [QUIET] * 100:
            await ws.send_bytes(f)
        await self.settle(ws)
        self.assertEqual(self.audio_injects(), [])
        self.assertEqual(len(self.releases()), 1)
        self.assertEqual(self.ear.stops, 1)

    async def test_a_segment_too_short_to_send_releases_the_floor(self):
        ws = await self.open()
        conn = self.server_conn()
        await self.start_segment(ws, loud=8)                      # onset, then a reply cuts it
        await conn.send_audio(b"\0" * 4800)
        await ws.send_bytes(QUIET)
        await self.settle(ws)
        self.assertEqual(self.audio_injects(), [])
        self.assertEqual(len(self.releases()), 1)


def phone_input_hold(conn):
    import phone_input
    return phone_input.echo_hold(conn)


if __name__ == "__main__":
    unittest.main()
