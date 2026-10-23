"""Bridge side of push-to-talk: auth, Origin, press buffering, the /inject call.

Runs under both Pythons (3.9 bridge, 3.12 Larmor). A fake ear stands in for the
real one: a tiny aiohttp app that records /inject and /stop and answers canned bodies.
"""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aiohttp import web  # noqa: E402
from aiohttp.test_utils import AioHTTPTestCase, TestServer  # noqa: E402

import larmor_phone  # noqa: E402
import phone_contracts as pc  # noqa: E402
import phone_replies  # noqa: E402

phone_replies.ENGINE = "http://127.0.0.1:9"   # the bridge's state watcher never reaches the real engine
import phone_input  # noqa: E402

FRAME = b"\x01\x02" * pc.PTT_FRAME_SAMPLES


class FakeEar:
    def __init__(self):
        self.injects = []
        self.stops = 0
        self.reply = {"ok": True, "text": "hello there", "dropped": None}
        self.was_speaking = False
        self.server = None

    async def inject(self, request):
        body = await request.read()
        self.injects.append({"body": body, "turn": request.headers.get(pc.INJECT_TURN_HEADER),
                             "interrupt": request.query.get("interrupt"),
                             "host": request.headers.get("Host")})
        return web.json_response(self.reply)

    async def stop(self, request):
        self.stops += 1
        return web.json_response({"ok": True, "was_speaking": self.was_speaking})

    async def start(self, base):
        app = web.Application()
        app.router.add_post("/inject", self.inject)
        app.router.add_post("/stop", self.stop)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()
        pc.write_json(pc.ear_info_path(base), {"port": self.server.port, "pid": 1})

    async def close(self):
        if self.server:
            await self.server.close()


class PttBase(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.token = phone_input.new_pairing_token(self.base)
        return larmor_phone.make_app(self.base)

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.ear = FakeEar()
        await self.ear.start(self.base)

    async def asyncTearDown(self):
        await self.ear.close()
        await super().asyncTearDown()

    def origin(self):
        return "https://127.0.0.1:%d" % self.server.port

    async def connect(self, authed=True, origin=None):
        ws = await self.client.ws_connect("/ws", headers={"Origin": origin or self.origin()})
        if authed:
            await ws.send_str(pc.encode_msg(pc.C_HELLO, token=self.token))
        return ws

    async def recv(self, ws):
        """The next push-to-talk message. The replies side's snapshot, state and message
        pushes (a snapshot follows every good hello) are skipped."""
        while True:
            msg = json.loads((await ws.receive(timeout=5)).data)
            if msg.get("type") not in (pc.S_SNAPSHOT, pc.S_STATE, pc.S_MESSAGE):
                return msg

    async def press(self, ws, turn="t1", frames=30):
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id=turn))
        for _ in range(frames):
            await ws.send_bytes(FRAME)
        await ws.send_str(pc.encode_msg(pc.C_PTT_END, id=turn))


class AuthTests(PttBase):
    async def test_missing_origin_refused(self):
        resp = await self.client.get("/ws")
        self.assertEqual(resp.status, 403)

    async def test_foreign_and_malformed_origins_refused(self):
        port = self.server.port
        for origin in ("https://evil.example", "http://127.0.0.1:%d" % port,
                       "https://127.0.0.1:%d" % (port + 1), "https://127.0.0.1",
                       "null", "https://evil.example:%d" % port):
            resp = await self.client.get("/ws", headers={"Origin": origin,
                                                         "Connection": "Upgrade", "Upgrade": "websocket",
                                                         "Sec-WebSocket-Version": "13",
                                                         "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ=="})
            self.assertEqual(resp.status, 403, origin)

    async def test_name_host_must_be_lan_style(self):
        self.assertTrue(phone_input._host_ok("EVERFI-QDL9L1690K.local", {}))
        self.assertTrue(phone_input._host_ok("192.168.86.44", {}))
        self.assertFalse(phone_input._host_ok("evil.example", {}))
        self.assertTrue(phone_input._host_ok("mac.home", {"hosts": ["mac.home"]}))

    async def test_bad_token_gets_error_then_close(self):
        ws = await self.connect(authed=False)
        await ws.send_str(pc.encode_msg(pc.C_HELLO, token="nope"))
        msg = await self.recv(ws)
        self.assertEqual((msg["type"], msg["code"]), (pc.S_ERROR, pc.ERR_BAD_TOKEN))
        closed = await ws.receive(timeout=5)
        self.assertIn(closed.type, (web.WSMsgType.CLOSE, web.WSMsgType.CLOSING, web.WSMsgType.CLOSED))

    async def test_no_token_stored_refuses_everyone(self):
        os.unlink(str(pc.secrets_path(self.base)))
        ws = await self.connect(authed=False)
        await ws.send_str(pc.encode_msg(pc.C_HELLO, token=""))
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_BAD_TOKEN)

    async def test_message_before_hello_refused(self):
        ws = await self.connect(authed=False)
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_BAD_TOKEN)
        await ws.receive(timeout=5)
        self.assertEqual(self.ear.stops, 0)

    async def test_good_path_then_press_works(self):
        ws = await self.connect()
        await self.press(ws)
        msg = await self.recv(ws)
        self.assertEqual(msg["type"], pc.S_HEARD)

    async def test_rotated_token_locks_out_old_one(self):
        phone_input.new_pairing_token(self.base)
        ws = await self.connect()
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_BAD_TOKEN)


class PressTests(PttBase):
    async def test_start_frames_end_reach_inject(self):
        ws = await self.connect()
        await self.press(ws, "turn-abc", frames=30)
        msg = await self.recv(ws)
        self.assertEqual(msg["type"], pc.S_HEARD)
        self.assertEqual((msg["id"], msg["text"]), ("turn-abc", "hello there"))
        self.assertEqual(len(self.ear.injects), 1)
        call = self.ear.injects[0]
        self.assertEqual(call["turn"], "turn-abc")
        self.assertEqual(call["interrupt"], "0")
        self.assertEqual(call["body"], FRAME * 30)
        self.assertTrue(call["host"].startswith("127.0.0.1:"))

    async def test_press_while_mouth_speaks_sends_interrupt(self):
        self.ear.was_speaking = True
        ws = await self.connect()
        await self.press(ws)
        await self.recv(ws)
        self.assertEqual(self.ear.stops, 1)
        self.assertEqual(self.ear.injects[0]["interrupt"], "1")

    async def test_too_short_press_never_reaches_ear(self):
        ws = await self.connect()
        await self.press(ws, frames=3)
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_TOO_SHORT)
        self.assertEqual(self.ear.injects, [])

    async def test_ear_drops_map_to_errors(self):
        ws = await self.connect()
        for dropped, code in (("too_short", pc.ERR_TOO_SHORT), ("paused", pc.ERR_PAUSED),
                              ("loading", pc.ERR_LOADING)):
            self.ear.reply = {"ok": False, "text": "", "dropped": dropped}
            await self.press(ws)
            self.assertEqual((await self.recv(ws))["code"], code)

    async def test_paused_flag_refuses_start_and_ignores_frames(self):
        pc.paused_path(self.base).write_text("")
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_PAUSED)
        await ws.send_bytes(FRAME * 30)
        await ws.send_str(pc.encode_msg(pc.C_PTT_END, id="t1"))
        pc.paused_path(self.base).unlink()
        await self.press(ws, "t2")
        self.assertEqual((await self.recv(ws))["type"], pc.S_HEARD)
        self.assertEqual(len(self.ear.injects), 1)
        self.assertEqual(self.ear.injects[0]["turn"], "t2")

    async def test_frames_outside_a_press_are_ignored(self):
        ws = await self.connect()
        await ws.send_bytes(FRAME * 30)
        await self.press(ws, frames=20)
        await self.recv(ws)
        self.assertEqual(self.ear.injects[0]["body"], FRAME * 20)

    async def test_cancel_discards_the_press(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        for _ in range(30):
            await ws.send_bytes(FRAME)
        await ws.send_str(pc.encode_msg(pc.C_PTT_CANCEL))
        await ws.send_str(pc.encode_msg(pc.C_PTT_END, id="t1"))
        await self.press(ws, "t2", frames=20)
        await self.recv(ws)
        self.assertEqual([c["turn"] for c in self.ear.injects], ["t2"])

    async def test_stale_end_id_ignored(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        for _ in range(30):
            await ws.send_bytes(FRAME)
        await ws.send_str(pc.encode_msg(pc.C_PTT_END, id="other"))
        await ws.send_str(pc.encode_msg(pc.C_PTT_END, id="t1"))
        await self.recv(ws)
        self.assertEqual([c["turn"] for c in self.ear.injects], ["t1"])

    async def test_bad_turn_id_refused(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="../x"))
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_BAD_MESSAGE)

    async def test_disconnect_mid_press_sends_nothing(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        for _ in range(30):
            await ws.send_bytes(FRAME)
        await ws.close()
        await self.press_after_close()
        self.assertEqual(self.ear.injects, [])

    async def press_after_close(self):
        import asyncio
        await asyncio.sleep(0.2)

    async def test_no_ear_running_says_no_session(self):
        os.unlink(str(pc.ear_info_path(self.base)))
        ws = await self.connect()
        await self.press(ws)
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_NO_SESSION)

    async def test_dead_ear_port_says_no_session(self):
        await self.ear.close()
        self.ear.server = None
        ws = await self.connect()
        await self.press(ws)
        self.assertEqual((await self.recv(ws))["code"], pc.ERR_NO_SESSION)


class TokenTests(unittest.TestCase):
    def test_token_stored_as_hash_only_with_mode_600(self):
        with tempfile.TemporaryDirectory() as tmp:
            pc.save_secrets(dict(pc.default_secrets(), vapid_private_key="keep-me"), tmp)
            token = phone_input.new_pairing_token(tmp)
            self.assertGreaterEqual(len(token), 43)       # 256 bits, url-safe
            raw = pc.secrets_path(tmp).read_text()
            self.assertNotIn(token, raw)
            self.assertEqual(stat.S_IMODE(os.stat(str(pc.secrets_path(tmp))).st_mode), 0o600)
            self.assertEqual(pc.load_secrets(tmp)["vapid_private_key"], "keep-me")
            self.assertTrue(phone_input.verify_token(token, tmp))
            self.assertFalse(phone_input.verify_token(token + "x", tmp))
            self.assertFalse(phone_input.verify_token("", tmp))

    def test_rotate_invalidates_old_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = phone_input.new_pairing_token(tmp)
            new = phone_input.new_pairing_token(tmp)
            self.assertNotEqual(old, new)
            self.assertFalse(phone_input.verify_token(old, tmp))
            self.assertTrue(phone_input.verify_token(new, tmp))

    def test_pairing_url_is_https_with_fragment(self):
        url = phone_input.pairing_url({"host": "192.168.86.44", "port": 8443}, "abc")
        self.assertEqual(url, "https://192.168.86.44:8443/#t=abc")

    def test_read_ear_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(phone_input.read_ear_port(tmp))
            pc.write_json(pc.ear_info_path(tmp), {"port": 4242, "pid": 9})
            self.assertEqual(phone_input.read_ear_port(tmp), 4242)
            pc.ear_info_path(tmp).write_text("not json")
            self.assertIsNone(phone_input.read_ear_port(tmp))


if __name__ == "__main__":
    unittest.main()
