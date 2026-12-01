import json
import os
import stat
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import phone_contracts as pc  # noqa: E402


class TempBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)


class MessageTests(unittest.TestCase):
    def test_round_trip(self):
        text = pc.encode_msg(pc.S_AUDIO_START, msg_id="m1", rate=pc.TTS_RATE)
        msg = pc.parse_server_msg(text)
        self.assertEqual(msg["msg_id"], "m1")
        self.assertEqual(msg["v"], 1)

    def test_client_validation(self):
        pc.parse_client_msg(pc.encode_msg(pc.C_HELLO, token="t"))
        with self.assertRaises(pc.ContractError):
            pc.parse_client_msg(pc.encode_msg(pc.C_HELLO))          # missing token
        with self.assertRaises(pc.ContractError):
            pc.parse_client_msg('{"type": "nope"}')
        with self.assertRaises(pc.ContractError):
            pc.parse_client_msg("not json")
        with self.assertRaises(pc.ContractError):
            pc.parse_client_msg('{"type": "stop", "v": 2}')

    def test_every_type_has_fields_entry(self):
        self.assertEqual(set(pc.CLIENT_TYPES), set(pc.CLIENT_FIELDS))
        self.assertEqual(set(pc.SERVER_TYPES), set(pc.SERVER_FIELDS))

    def test_frame_sizes(self):
        self.assertEqual(pc.PTT_FRAME_BYTES, 640)
        self.assertEqual(pc.TTS_FRAME_BYTES, 960)

    def test_js_constants_match(self):
        js = (Path(__file__).resolve().parents[2] / "phone" / "contracts.js").read_text()
        for name in dir(pc):
            if name.startswith(("C_", "S_", "ERR_", "ST_")) and name not in ("C_",):
                value = getattr(pc, name)
                if isinstance(value, str):
                    self.assertIn('%s: "%s"' % (name, value), js, name)


class InjectTests(unittest.TestCase):
    def test_response(self):
        self.assertEqual(pc.inject_response(True, "hi"), {"ok": True, "text": "hi", "dropped": None})
        self.assertEqual(pc.inject_response(False, dropped="too_short")["dropped"], "too_short")
        with self.assertRaises(pc.ContractError):
            pc.inject_response(False, dropped="nope")

    def test_url(self):
        self.assertEqual(pc.inject_url(5000, True), "http://127.0.0.1:5000/inject?interrupt=1")


class RecordTests(TempBase):
    def test_spoken_round_trip_last_line_wins(self):
        log = pc.spoken_log_path(self.base)
        pc.append_jsonl(log, pc.spoken_record("a", "one", wall=1))
        pc.append_jsonl(log, pc.spoken_record("b", "two", wall=2))
        pc.append_jsonl(log, pc.spoken_record("b", "two", status=pc.ST_SPOKEN, wall=2, audio="b.pcm", complete=True))
        with open(str(log), "a") as f:
            f.write("garbage\n")
        records = pc.read_jsonl(log)
        self.assertEqual(len(records), 3)
        merged = pc.last_by_id(records)
        self.assertEqual(merged["b"]["status"], "spoken")
        self.assertEqual(pc.latest_spoken(records)["id"], "b")
        pc.validate_spoken_record(merged["b"])
        self.assertEqual(merged["b"]["rate"], 24000)

    def test_bad_status(self):
        with self.assertRaises(pc.ContractError):
            pc.spoken_record("a", "x", status="bogus")

    def test_lines_since_the_last_turn_or_else_the_latest_alone(self):
        records = [pc.spoken_record("a", "one", wall=10), pc.spoken_record("c", "three", wall=30),
                   pc.spoken_record("b", "two", wall=20),
                   pc.spoken_record("b", "two", status=pc.ST_SPOKEN, wall=20)]
        since = pc.lines_since(records, 15)
        self.assertEqual([r["id"] for r in since], ["b", "c"])          # oldest first
        self.assertEqual(since[0]["status"], pc.ST_SPOKEN)                # last line wins
        self.assertEqual([r["id"] for r in pc.lines_since(records, 40)], ["c"])
        self.assertEqual([r["id"] for r in pc.lines_since(records, None)], ["a", "b", "c"])
        self.assertEqual([r["id"] for r in pc.lines_since(records, 0, keep=2)], ["b", "c"])
        self.assertEqual(pc.lines_since([], 15), [])

    def test_last_turn_wall_is_the_last_user_turn(self):
        path = pc.turns_log_path(self.base)
        self.assertIsNone(pc.last_turn_wall(self.base))
        pc.append_jsonl(path, {"type": "turn", "channel": "mic", "text": "hi", "is_turn_end": True,
                               "wall_clock": 100.0})
        pc.append_jsonl(path, {"type": "turn", "channel": "phone", "text": "yo", "is_turn_end": True,
                               "wall_clock": 200.0})
        pc.append_jsonl(path, {"type": "bargein", "channel": "mic", "wall_clock": 300.0})
        with open(str(path), "a") as f:
            f.write('{"type": "turn", "wall_clock": 400')           # still being written
        self.assertEqual(pc.last_turn_wall(self.base), 200.0)

    def test_notify_event(self):
        ev = pc.notify_event(pc.N_FINISHED, session_id="s", project="p", msg_id="m")
        self.assertEqual(ev["msg_id"], "m")
        self.assertNotIn("msg_id", pc.notify_event(pc.N_WAITING))
        with self.assertRaises(pc.ContractError):
            pc.notify_event("bogus")

    def test_route_and_away(self):
        self.assertEqual(pc.read_route(self.base), "mac")
        pc.write_json(pc.route_path(self.base), pc.route_record("phone"))
        self.assertEqual(pc.read_route(self.base), "phone")
        self.assertFalse(pc.read_away(self.base)["on"])
        pc.write_json(pc.away_path(self.base), pc.away_record(True, by="phone", keep_mac_mic=True))
        away = pc.read_away(self.base)
        self.assertTrue(away["on"])
        self.assertEqual(away["by"], "phone")
        self.assertTrue(away["keep_mac_mic"])
        with self.assertRaises(pc.ContractError):
            pc.route_record("both")


class CacheTests(TempBase):
    def test_names(self):
        self.assertEqual(pc.pcm_path("abc", self.base), self.base / "spoken" / "abc.pcm")
        self.assertEqual(pc.part_path("abc", self.base), self.base / "spoken" / "abc.pcm.part")
        with self.assertRaises(pc.ContractError):
            pc.pcm_path("../evil", self.base)

    def test_prune_keeps_newest_20(self):
        names = ["m%02d.pcm" % i for i in range(25)] + ["m25.pcm.part", "readme.txt"]
        doomed = pc.cache_names_to_prune(names)
        self.assertEqual(doomed, ["m%02d.pcm" % i for i in range(6)])
        self.assertEqual(pc.cache_names_to_prune(names[:5]), [])

    def test_prune_removes_part_and_pcm_together(self):
        names = ["a.pcm.part", "a.pcm", "b.pcm"]
        self.assertEqual(pc.cache_names_to_prune(names, keep=1), ["a.pcm.part", "a.pcm"])


class PathTests(TempBase):
    def test_helpers_use_base(self):
        for fn in (pc.route_path, pc.away_path, pc.paused_path, pc.spoken_log_path, pc.spoken_dir,
                   pc.notify_log_path, pc.config_path, pc.secrets_path, pc.ear_info_path, pc.session_path):
            self.assertEqual(fn(self.base).parent, self.base, fn.__name__)

    def test_default_home(self):
        old = os.environ.pop("LARMOR_HOME", None)
        try:
            self.assertEqual(pc.home(), Path(os.path.expanduser("~/.larmor")))
        finally:
            if old is not None:
                os.environ["LARMOR_HOME"] = old


class TailReadTests(TempBase):
    def test_tail_keeps_a_whole_first_line_when_the_seek_lands_on_a_line_start(self):
        path = self.base / "spoken.jsonl"
        a, b = '{"id": "a"}\n', '{"id": "b"}\n'
        path.write_text(a + b)
        self.assertEqual(pc.read_jsonl_tail(path, len(b)), [{"id": "b"}])        # starts on b
        self.assertEqual(pc.read_jsonl_tail(path, len(b) + 1), [{"id": "b"}])    # starts at a's newline
        self.assertEqual(pc.read_jsonl_tail(path, len(b) - 3), [])               # starts inside b
        self.assertEqual(pc.read_jsonl_tail(path, 10_000), [{"id": "a"}, {"id": "b"}])

    def test_find_spoken_final_pass_covers_a_file_that_grew_after_getsize(self):
        path = self.base / "spoken.jsonl"
        filler = '{"id": "x", "pad": "%s"}\n' % ("p" * 1000)
        path.write_text('{"id": "first"}\n' + filler * (pc.SPOKEN_TAIL_BYTES // len(filler) + 2))
        stale = lambda _p: 100          # the size seen before other writers appended
        with mock.patch.object(pc.os.path, "getsize", stale):
            self.assertEqual(pc.find_spoken(path, "first"), {"id": "first"})


class ConfigTests(TempBase):
    def test_defaults(self):
        cfg = pc.load_config(self.base, env={})
        self.assertEqual(cfg["port"], 8443)
        self.assertEqual(cfg["sink_port"], 8171)
        self.assertEqual(cfg["cert"], str(self.base / "phone.pem"))
        self.assertEqual(cfg["notify"], {"include_text": False, "mac_idle_s": 120,
                                         "throttle_s": 60, "finished_after_s": 300})

    def test_file_then_env(self):
        pc.write_json(pc.config_path(self.base), {"port": 9000, "notify": {"throttle_s": 30}})
        cfg = pc.load_config(self.base, env={})
        self.assertEqual(cfg["port"], 9000)
        self.assertEqual(cfg["notify"]["throttle_s"], 30)
        self.assertEqual(cfg["notify"]["mac_idle_s"], 120)
        cfg = pc.load_config(self.base, env={"LARMOR_PHONE_PORT": "9100",
                                              "LARMOR_PHONE_NOTIFY_INCLUDE_TEXT": "true",
                                              "LARMOR_PHONE_BIND": "127.0.0.1"})
        self.assertEqual(cfg["port"], 9100)
        self.assertIs(cfg["notify"]["include_text"], True)
        self.assertEqual(cfg["bind"], "127.0.0.1")

    def test_secrets_mode_600(self):
        secrets = pc.load_secrets(self.base)
        self.assertEqual(secrets["subscriptions"], [])
        secrets["token_hash"] = "abc"
        pc.save_secrets(secrets, self.base)
        mode = stat.S_IMODE(os.stat(str(pc.secrets_path(self.base))).st_mode)
        self.assertEqual(mode, 0o600)
        self.assertEqual(pc.load_secrets(self.base)["token_hash"], "abc")


if __name__ == "__main__":
    unittest.main()
