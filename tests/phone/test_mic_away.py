"""Open mic and push-to-talk turn Away on (the same write the phone's Away button makes)."""
import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phone_contracts as pc  # noqa: E402
from test_input import PttBase, FRAME  # noqa: E402


class MicAwayTests(PttBase):
    async def pushes(self, ws, seconds=0.4):
        """Every message that arrives in `seconds`."""
        got = []
        end = asyncio.get_event_loop().time() + seconds
        while True:
            left = end - asyncio.get_event_loop().time()
            if left <= 0:
                return got
            try:
                got.append(json.loads((await ws.receive(timeout=left)).data))
            except asyncio.TimeoutError:
                return got

    async def connected(self):
        ws = await self.connect()
        await self.pushes(ws)                         # the hello's snapshot and state
        return ws

    def away_states(self, msgs):
        return [m for m in msgs if m.get("type") == pc.S_STATE and m.get("away")]

    async def test_open_mic_on_turns_away_on(self):
        ws = await self.connected()
        self.assertFalse(pc.read_away(self.base)["on"])
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=True))
        msgs = await self.pushes(ws)
        rec = pc.read_away(self.base)
        self.assertTrue(rec["on"])
        self.assertEqual(rec["by"], "phone")
        self.assertEqual(len(self.away_states(msgs)), 1)

    async def test_ptt_start_turns_away_on(self):
        ws = await self.connected()
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        msgs = await self.pushes(ws)
        self.assertTrue(pc.read_away(self.base)["on"])
        self.assertEqual(len(self.away_states(msgs)), 1)

    async def test_press_keeps_interrupt_when_the_mac_was_speaking_and_stops_before_away(self):
        self.ear.was_speaking = True
        away_at_stop = []
        real_stop = self.ear.stop

        async def stop(request):
            away_at_stop.append(pc.read_away(self.base)["on"])    # the order: /stop, then the away write
            return await real_stop(request)

        await self.ear.close()
        self.ear.stop = stop
        await self.ear.start(self.base)
        ws = await self.connected()
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        await ws.send_bytes(FRAME * 30)
        await ws.send_str(pc.encode_msg(pc.C_PTT_END, id="t1"))
        await self.pushes(ws)
        self.assertEqual(away_at_stop, [False])
        self.assertTrue(pc.read_away(self.base)["on"])
        self.assertEqual(self.ear.injects[0]["interrupt"], "1")

    async def test_already_on_is_unchanged_with_no_notice(self):
        pc.write_json(pc.away_path(self.base), pc.away_record(True, by="menu", since=123.0))
        ws = await self.connected()
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=True))
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        msgs = await self.pushes(ws)
        self.assertEqual([m for m in msgs if m.get("type") == pc.S_STATE], [])
        rec = pc.read_away(self.base)
        self.assertEqual((rec["on"], rec["by"], rec["since"]), (True, "menu", 123.0))

    async def test_open_mic_off_does_not_touch_away(self):
        ws = await self.connected()
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=False))
        await self.pushes(ws)
        self.assertFalse(pc.away_path(self.base).exists())

    async def test_paused_refuses_and_leaves_away_alone(self):
        pc.paused_path(self.base).write_text("1")
        ws = await self.connected()
        await ws.send_str(pc.encode_msg(pc.C_OPEN_MIC, on=True))
        await ws.send_str(pc.encode_msg(pc.C_PTT_START, id="t1"))
        msgs = await self.pushes(ws)
        self.assertEqual([m["code"] for m in msgs if m.get("type") == pc.S_ERROR],
                         [pc.ERR_PAUSED, pc.ERR_PAUSED])
        self.assertFalse(pc.away_path(self.base).exists())


if __name__ == "__main__":
    unittest.main()
