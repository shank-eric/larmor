"""Bridge side of replies: snapshot on connect, pushed messages and state, the ear's sink
relay, Play from the cache or by re-synthesis, and the page's stop, pause and away.

Runs under both Pythons (3.9 bridge, 3.12 Larmor). A fake engine streams a sine wave;
a fake ear records /stop; every Larmor file lives in a temp dir.
"""
import asyncio
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aiohttp  # noqa: E402
from aiohttp import web  # noqa: E402
from aiohttp.test_utils import AioHTTPTestCase, TestServer  # noqa: E402

import larmor_phone  # noqa: E402
import phone_contracts as pc  # noqa: E402
import phone_input  # noqa: E402
import phone_replies  # noqa: E402
from fake_engine import FakeEngine, sine  # noqa: E402


class RepliesBase(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.token = phone_input.new_pairing_token(self.base)
        self.engine = FakeEngine(seconds=0.3)
        self.engine_srv = TestServer(self.engine.app(), host="127.0.0.1")
        await self.engine_srv.start_server()
        saved = (phone_replies.ENGINE, phone_replies.TAIL_POLL_S, phone_replies.STATE_POLL_S)
        self.addCleanup(self._restore, saved)
        phone_replies.ENGINE = "http://127.0.0.1:%d" % self.engine_srv.port
        phone_replies.TAIL_POLL_S = phone_replies.STATE_POLL_S = 0.05
        return larmor_phone.make_app(self.base)

    @staticmethod
    def _restore(saved):
        phone_replies.ENGINE, phone_replies.TAIL_POLL_S, phone_replies.STATE_POLL_S = saved

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.sink_srv = TestServer(larmor_phone.make_sink_app(self.app), host="127.0.0.1")
        await self.sink_srv.start_server()
        self.session = aiohttp.ClientSession()

    async def asyncTearDown(self):
        await self.session.close()
        await self.sink_srv.close()
        await self.engine_srv.close()
        await super().asyncTearDown()

    async def phone(self):
        """A paired phone. Returns (ws, snapshot)."""
        ws = await self.client.ws_connect("/ws", headers={"Origin": "https://127.0.0.1:%d" % self.server.port})
        await ws.send_str(pc.encode_msg(pc.C_HELLO, token=self.token))
        return ws, await self.expect(ws, pc.S_SNAPSHOT)

    async def show(self, ws, on=True):
        """The page says it is visible (or hidden). Showing answers with a snapshot."""
        await ws.send_str(pc.encode_msg(pc.C_VISIBLE, on=on))
        return await self.expect(ws, pc.S_SNAPSHOT if on else pc.S_FLUSH)

    async def sink(self):
        """The ear's side of /sink. Returns (ws, first phone-connected message)."""
        ws = await self.session.ws_connect("http://127.0.0.1:%d%s" % (self.sink_srv.port, pc.SINK_PATH))
        return ws, json.loads((await ws.receive(timeout=5)).data)

    async def expect(self, ws, type_, skip=(pc.S_STATE, pc.S_MESSAGE)):
        """The next push of `type_`. Pushes of a type in `skip` are passed over; any other type
        fails. The spoken.jsonl follower broadcasts every record a test writes after app start
        as a `message`, at a time that varies, so waiting for another type must pass it over."""
        while True:
            m = await ws.receive(timeout=5)
            if m.type == aiohttp.WSMsgType.BINARY:
                return m.data
            msg = json.loads(m.data)
            if msg["type"] == type_ or msg["type"] not in skip:
                self.assertEqual(msg["type"], type_, msg)
                return msg

    async def audio(self, ws):
        """audio_start, the frames, audio_end. Returns (start, pcm)."""
        start = await self.expect(ws, pc.S_AUDIO_START)
        pcm = b""
        while True:
            m = await ws.receive(timeout=5)
            if m.type == aiohttp.WSMsgType.BINARY:
                pcm += m.data
                continue
            msg = json.loads(m.data)
            if msg["type"] in (pc.S_STATE, pc.S_MESSAGE):
                continue
            self.assertEqual(msg["type"], pc.S_AUDIO_END)
            return start, pcm

    def record(self, msg_id, text, status, wall):
        pc.append_jsonl(pc.spoken_log_path(self.base),
                        pc.spoken_record(msg_id, text, status, wall=wall, project="ClariFi"))

    def big_log(self, size):
        """Pad spoken.jsonl to about `size` bytes with old filler lines."""
        line = json.dumps(pc.spoken_record("f", "x" * 100, pc.ST_SPOKEN, wall=0.5, project="p")) + "\n"
        with open(str(pc.spoken_log_path(self.base)), "a") as f:
            f.write(line * (size // len(line)))


class SnapshotTests(RepliesBase):
    async def test_snapshot_on_connect_has_latest_message_and_state(self):
        self.record("a", "First.", pc.ST_QUEUED, 10.0)
        self.record("b", "Second.", pc.ST_QUEUED, 20.0)
        self.record("a", "First.", pc.ST_SPOKEN, 10.0)       # a later status, but older message
        self.record("b", "Second.", pc.ST_CUT_OFF, 20.0)
        pc.write_json(pc.session_path(self.base), {"on": True, "owner": 42, "session_id": "s1",
                                                   "project": "ClariFi"})
        pc.write_json(pc.route_path(self.base), pc.route_record(pc.ROUTE_PHONE))
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        _, snap = await self.phone()
        self.assertEqual((snap["last"]["id"], snap["last"]["status"]), ("b", pc.ST_CUT_OFF))
        state = snap["state"]
        self.assertEqual(set(state), set(pc.SERVER_FIELDS[pc.S_STATE]))
        self.assertEqual((state["owner"], state["project"], state["route"], state["away"], state["paused"]),
                         ("s1", "ClariFi", "phone", True, False))

    async def test_empty_snapshot(self):
        _, snap = await self.phone()
        self.assertIsNone(snap["last"])
        self.assertIsNone(snap["state"]["owner"])

    async def test_new_records_are_pushed(self):
        ws, _ = await self.phone()
        self.record("c", "Hello there.", pc.ST_QUEUED, 30.0)
        self.record("c", "Hello there.", pc.ST_SPOKEN, 30.0)
        first = await self.expect(ws, pc.S_MESSAGE)
        second = await self.expect(ws, pc.S_MESSAGE)
        self.assertEqual((first["id"], first["status"], second["status"]), ("c", "queued", "spoken"))
        self.assertEqual(first["text"], "Hello there.")

    def turn(self, wall, kind="turn"):
        pc.append_jsonl(pc.turns_log_path(self.base), {"type": kind, "channel": "mic", "text": "hm",
                                                        "is_turn_end": True, "wall_clock": wall})

    async def test_snapshot_lists_the_lines_since_the_last_turn(self):
        self.record("a", "Before.", pc.ST_SPOKEN, 10.0)
        self.turn(15.0)
        self.record("b", "After one.", pc.ST_SPOKEN, 20.0)
        self.record("c", "After two.", pc.ST_QUEUED, 30.0)
        _, snap = await self.phone()
        self.assertEqual([line["id"] for line in snap["lines"]], ["b", "c"])
        self.assertEqual(snap["last_turn"], 15.0)
        self.assertEqual(snap["last"]["id"], "c")

    async def test_snapshot_reads_only_the_tail_of_a_huge_spoken_log(self):
        self.big_log(20 * 1024 * 1024)
        self.record("z1", "Recent one.", pc.ST_SPOKEN, 9e9)
        self.record("z2", "Recent two.", pc.ST_SPOKEN, 9e9 + 1)
        with mock.patch.object(pc, "read_jsonl", side_effect=AssertionError("whole-file read")):
            _, snap = await self.phone()
        self.assertEqual(snap["last"]["id"], "z2")
        self.assertEqual([line["id"] for line in snap["lines"]][-2:], ["z1", "z2"])

    async def test_snapshot_keeps_the_latest_line_when_nothing_is_newer_than_the_turn(self):
        self.record("a", "Before.", pc.ST_SPOKEN, 10.0)
        self.turn(15.0)
        _, snap = await self.phone()
        self.assertEqual([line["id"] for line in snap["lines"]], ["a"])

    async def test_user_turns_are_pushed_and_barge_ins_are_not(self):
        ws, _ = await self.phone()
        self.turn(50.0, kind="bargein")
        self.turn(60.0)
        msg = await self.expect(ws, pc.S_TURN)
        self.assertEqual(msg["wall"], 60.0)

    async def test_state_changes_are_pushed(self):
        await asyncio.sleep(0.2)                    # the watcher has asked the engine once
        ws, snap = await self.phone()
        self.assertEqual(snap["state"]["engine"], "ready")
        pc.paused_path(self.base).write_text("")
        msg = await self.expect(ws, pc.S_STATE, skip=())
        self.assertTrue(msg["paused"])


class SinkTests(RepliesBase):
    async def test_relay_to_the_phone_in_order(self):
        sink, hello = await self.sink()
        self.assertEqual(hello, {"type": pc.SINK_PHONE, "connected": False})
        phone, _ = await self.phone()
        self.assertFalse(json.loads((await sink.receive(timeout=5)).data)["connected"])   # hidden
        await self.show(phone)
        self.assertTrue(json.loads((await sink.receive(timeout=5)).data)["connected"])
        frame = b"\x01\x00" * pc.TTS_FRAME_SAMPLES
        await sink.send_str(pc.encode_msg(pc.S_AUDIO_START, msg_id="m1", rate=24000))
        await sink.send_bytes(frame)
        await sink.send_bytes(frame)
        await sink.send_str(pc.encode_msg(pc.S_AUDIO_END, msg_id="m1"))
        start, pcm = await self.audio(phone)
        self.assertEqual((start["msg_id"], start["rate"]), ("m1", 24000))
        self.assertEqual(pcm, frame * 2)
        await sink.send_str(pc.encode_msg(pc.S_FLUSH))
        await self.expect(phone, pc.S_FLUSH)
        await phone.close()
        self.assertFalse(json.loads((await sink.receive(timeout=5)).data)["connected"])

    async def test_audio_start_sent_is_logged(self):
        sink, _ = await self.sink()
        phone, _ = await self.phone()
        await self.show(phone)
        await sink.receive(timeout=5)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            await sink.send_str(pc.encode_msg(pc.S_AUDIO_START, msg_id="m1", rate=24000))
            await sink.send_str(pc.encode_msg(pc.S_AUDIO_END, msg_id="m1"))
            await self.audio(phone)
        self.assertIn("[phone] audio_start sent m1 rate 24000", out.getvalue())

    async def test_newest_phone_gets_the_audio(self):
        sink, _ = await self.sink()
        old, _ = await self.phone()
        await self.show(old)
        new, _ = await self.phone()
        await self.show(new)
        await sink.send_str(pc.encode_msg(pc.S_AUDIO_START, msg_id="m2", rate=24000))
        await sink.send_bytes(b"\0\0" * 10)
        await sink.send_str(pc.encode_msg(pc.S_AUDIO_END, msg_id="m2"))
        _, pcm = await self.audio(new)
        self.assertEqual(len(pcm), 20)
        with self.assertRaises(asyncio.TimeoutError):
            while True:
                m = await old.receive(timeout=0.3)
                self.assertNotEqual(m.type, aiohttp.WSMsgType.BINARY)
                self.assertNotIn(json.loads(m.data)["type"], (pc.S_AUDIO_START, pc.S_AUDIO_END))

    async def test_sink_refuses_browsers(self):
        resp = await self.session.get("http://127.0.0.1:%d%s" % (self.sink_srv.port, pc.SINK_PATH),
                                      headers={"Origin": "https://evil.example"})
        self.assertEqual(resp.status, 403)
        self.assertTrue(phone_replies._loopback("127.0.0.1"))
        self.assertTrue(phone_replies._loopback("::1"))
        self.assertFalse(phone_replies._loopback("192.168.86.44"))
        self.assertFalse(phone_replies._loopback(None))


class VisibilityTests(RepliesBase):
    async def announced(self, sink):
        return json.loads((await sink.receive(timeout=5)).data)["connected"]

    async def test_a_hidden_page_is_not_a_connected_phone(self):
        sink, hello = await self.sink()
        self.assertFalse(hello["connected"])
        ws, _ = await self.phone()
        self.assertFalse(await self.announced(sink))        # authed but not yet visible
        await self.show(ws)
        self.assertTrue(await self.announced(sink))
        await self.show(ws, on=False)
        self.assertFalse(await self.announced(sink))
        self.assertFalse(phone_replies.phone_connected(self.app))

    async def test_visible_again_shows_the_latest_message_and_plays_nothing(self):
        self.record("a", "Old news.", pc.ST_SPOKEN, 10.0)
        ws, _ = await self.phone()
        await self.show(ws, on=False)
        self.record("b", "Newer.", pc.ST_NOT_SPOKEN_AWAY, 20.0)
        await self.expect(ws, pc.S_MESSAGE)
        snap = await self.show(ws)
        self.assertEqual(snap["last"]["id"], "b")
        with self.assertRaises(asyncio.TimeoutError):
            while True:
                m = await ws.receive(timeout=0.3)
                self.assertNotEqual(m.type, aiohttp.WSMsgType.BINARY)
                self.assertNotIn(json.loads(m.data)["type"], (pc.S_AUDIO_START, pc.S_AUDIO_END))

    async def test_hiding_mid_line_flushes_and_drops_the_rest(self):
        sink, _ = await self.sink()
        ws, _ = await self.phone()
        await self.show(ws)
        await sink.send_str(pc.encode_msg(pc.S_AUDIO_START, msg_id="m1", rate=24000))
        await self.expect(ws, pc.S_AUDIO_START)
        await sink.send_bytes(b"\x01\x00" * 10)
        await ws.send_str(pc.encode_msg(pc.C_VISIBLE, on=False))
        while True:                                         # the frame, then the flush
            m = await ws.receive(timeout=5)
            if m.type == aiohttp.WSMsgType.TEXT and json.loads(m.data)["type"] == pc.S_FLUSH:
                break
        await sink.send_bytes(b"\x01\x00" * 10)
        await sink.send_str(pc.encode_msg(pc.S_AUDIO_START, msg_id="m2", rate=24000))
        await sink.send_bytes(b"\x01\x00" * 10)
        with self.assertRaises(asyncio.TimeoutError):
            while True:
                m = await ws.receive(timeout=0.3)
                self.assertNotEqual(m.type, aiohttp.WSMsgType.BINARY)
                self.assertNotIn(json.loads(m.data)["type"], (pc.S_AUDIO_START, pc.S_AUDIO_END))


class PlayTests(RepliesBase):
    async def test_play_finds_a_recent_message_in_a_huge_log_without_a_whole_read(self):
        self.big_log(20 * 1024 * 1024)
        self.record("m9", "Recent. Words.", pc.ST_SPOKEN, 9e9)
        ws, _ = await self.phone()
        with mock.patch.object(pc, "read_jsonl", side_effect=AssertionError("whole-file read")):
            await ws.send_str(pc.encode_msg(pc.C_PLAY, msg_id="m9"))
            await self.audio(ws)
        self.assertEqual(self.engine.texts, ["Recent.", "Words."])

    async def test_play_widens_the_search_for_an_old_message(self):
        self.record("old", "Old one.", pc.ST_SPOKEN, 1.0)
        self.big_log(pc.SPOKEN_TAIL_BYTES * 3)
        ws, _ = await self.phone()
        await ws.send_str(pc.encode_msg(pc.C_PLAY, msg_id="old"))
        await self.audio(ws)
        self.assertEqual(self.engine.texts, ["Old one."])

    async def test_play_from_a_complete_cache(self):
        self.record("m1", "Cached.", pc.ST_SPOKEN, 10.0)
        cached = sine(0.5)
        pc.spoken_dir(self.base).mkdir()
        pc.pcm_path("m1", self.base).write_bytes(cached)
        ws, _ = await self.phone()
        await ws.send_str(pc.encode_msg(pc.C_PLAY, msg_id="m1"))
        start, pcm = await self.audio(ws)
        self.assertEqual((start["msg_id"], start["rate"]), ("m1", 24000))
        self.assertEqual(pcm, cached)
        self.assertEqual(self.engine.texts, [])

    async def test_incomplete_cache_is_resynthesized(self):
        self.record("m2", "One here. Two here.", pc.ST_CUT_OFF, 10.0)
        pc.spoken_dir(self.base).mkdir()
        pc.part_path("m2", self.base).write_bytes(b"\0\0" * 100)
        ws, _ = await self.phone()
        await ws.send_str(pc.encode_msg(pc.C_PLAY, msg_id="m2"))
        start, pcm = await self.audio(ws)
        self.assertEqual(start["rate"], 24000)
        self.assertEqual(self.engine.texts, ["One here.", "Two here."])
        self.assertEqual(pcm, sine(0.3) * 2)

    async def test_resynthesis_while_the_engine_is_unloaded_says_loading(self):
        self.record("m3", "Never spoken.", pc.ST_NOT_SPOKEN_AWAY, 10.0)
        self.engine.state = "unloaded"
        ws, _ = await self.phone()
        await ws.send_str(pc.encode_msg(pc.C_PLAY, msg_id="m3"))
        self.assertEqual((await self.expect(ws, pc.S_ERROR))["code"], pc.ERR_LOADING)

    async def test_unknown_or_bad_id(self):
        ws, _ = await self.phone()
        for bad in ("nope", "../x"):
            await ws.send_str(pc.encode_msg(pc.C_PLAY, msg_id=bad))
            self.assertEqual((await self.expect(ws, pc.S_ERROR))["code"], pc.ERR_BAD_MESSAGE)

    async def test_live_reply_cancels_a_replay(self):
        self.engine.seconds, self.engine.pace_s = 2.0, 0.05
        self.record("m4", "Slow.", pc.ST_CUT_OFF, 10.0)
        sink, _ = await self.sink()
        ws, _ = await self.phone()
        await self.show(ws)
        await ws.send_str(pc.encode_msg(pc.C_PLAY, msg_id="m4"))
        await self.expect(ws, pc.S_AUDIO_START)
        await sink.send_str(pc.encode_msg(pc.S_AUDIO_START, msg_id="live", rate=24000))
        while True:                                         # replay frames, then the live start
            m = await ws.receive(timeout=5)
            if m.type == aiohttp.WSMsgType.TEXT and json.loads(m.data)["type"] == pc.S_AUDIO_START:
                self.assertEqual(json.loads(m.data)["msg_id"], "live")
                break


class ControlTests(RepliesBase):
    async def test_away_button_writes_and_clears_the_flag(self):
        ws, _ = await self.phone()
        await ws.send_str(pc.encode_msg(pc.C_AWAY, on=True))
        msg = await self.expect(ws, pc.S_STATE, skip=())
        while not msg["away"]:
            msg = await self.expect(ws, pc.S_STATE, skip=())
        rec = pc.read_json(pc.away_path(self.base))
        self.assertEqual((rec["on"], rec["by"], rec["keep_mac_mic"]), (True, "phone", False))
        await ws.send_str(pc.encode_msg(pc.C_AWAY, on=False))
        while msg["away"]:
            msg = await self.expect(ws, pc.S_STATE, skip=())
        self.assertFalse(pc.away_path(self.base).exists())

    async def test_away_refused_once_unpaired(self):
        ws, _ = await self.phone()
        pc.save_secrets(pc.default_secrets(), self.base)   # forgotten after this socket authed
        await ws.send_str(pc.encode_msg(pc.C_AWAY, on=True))
        self.assertEqual((await self.expect(ws, pc.S_ERROR))["code"], pc.ERR_NO_SESSION)
        self.assertFalse(pc.away_path(self.base).exists())

    async def test_pause_button(self):
        ws, _ = await self.phone()
        await ws.send_str(pc.encode_msg(pc.C_PAUSE, on=True))
        msg = await self.expect(ws, pc.S_STATE, skip=())
        while not msg["paused"]:
            msg = await self.expect(ws, pc.S_STATE, skip=())
        await ws.send_str(pc.encode_msg(pc.C_PAUSE, on=False))
        while msg["paused"]:
            msg = await self.expect(ws, pc.S_STATE, skip=())
        self.assertFalse(pc.paused_path(self.base).exists())
        logged = [json.loads(line) for line in (Path(self.base) / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([(r["kind"], r["by"]) for r in logged], [("pause_cleared", "phone")])

    async def test_stop_flushes_the_phone_and_tells_the_ear(self):
        bodies = []

        async def stop(request):
            bodies.append(await request.json())
            return web.json_response({"ok": True, "was_speaking": True})
        app = web.Application()
        app.router.add_post("/stop", stop)
        ear = TestServer(app, host="127.0.0.1")
        await ear.start_server()
        self.addAsyncCleanup(ear.close)
        pc.write_json(pc.ear_info_path(self.base), {"port": ear.port, "pid": 1})
        ws, _ = await self.phone()
        await ws.send_str(pc.encode_msg(pc.C_STOP))
        await self.expect(ws, pc.S_FLUSH)
        for _ in range(50):
            if bodies:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(bodies, [{"why": pc.EAR_STOP_BUTTON}])


class PruneTests(unittest.TestCase):
    def test_keeps_newest_20_by_mtime(self):
        import os
        import time
        with tempfile.TemporaryDirectory() as tmp:
            d = pc.spoken_dir(tmp)
            d.mkdir()
            now = time.time()
            for i in range(25):
                for ext in ((pc.PCM_EXT,) if i % 2 else (pc.PCM_EXT, pc.PART_EXT)):
                    p = d / ("x%02d%s" % (i, ext))
                    p.write_bytes(b"")
                    os.utime(str(p), (now - 100 + i, now - 100 + i))
            phone_replies.prune_cache(tmp)
            ids = {n.split(".")[0] for n in os.listdir(str(d))}
            self.assertEqual(ids, {"x%02d" % i for i in range(5, 25)})


if __name__ == "__main__":
    unittest.main()
