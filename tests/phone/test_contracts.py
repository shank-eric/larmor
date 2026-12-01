import json
import os
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from server_home import temp_home  # noqa: E402

try:
    with temp_home():                       # larmor_server reads ~/.larmor at import
        import larmor_server as srv
except Exception as exc:  # noqa: BLE001
    srv = None
    SKIP = "needs Larmor's Python with mcp: %s" % exc
else:
    SKIP = ""

import larmor_common as lc  # noqa: E402


class TempBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)


class EarApiTests(unittest.TestCase):
    """/say, /state, /stop: the wire format is the one old processes already speak, so each
    record is compared with the exact JSON the hand-built dicts used to produce."""

    def wire(self, obj):
        return json.dumps(json.loads(json.dumps(obj)))     # round trip keeps key order

    def test_urls_and_paths(self):
        self.assertEqual(lc.ear_url(5000, lc.SAY_PATH), "http://127.0.0.1:5000/say")
        self.assertEqual(lc.ear_url(5000, lc.STATE_PATH), "http://127.0.0.1:5000/state")
        self.assertEqual(lc.ear_url(5000, lc.STOP_PATH), "http://127.0.0.1:5000/stop")
        self.assertEqual((lc.SAY_TIMEOUT_S, lc.STATE_TIMEOUT_S), (5, 1))

    def test_say_request(self):
        meta = {"wall": 1.5, "session_id": "s1", "project": "p"}
        self.assertEqual(self.wire(lc.say_request("Hi.", "m1", meta)),
                         '{"text": "Hi.", "msg_id": "m1", "meta": {"wall": 1.5, "session_id": "s1", "project": "p"}}')
        self.assertEqual(self.wire(lc.say_request("Hi.")), '{"text": "Hi.", "msg_id": null, "meta": null}')

    def test_say_responses(self):
        self.assertEqual(self.wire(lc.say_refused(lc.SAY_PAUSED)), '{"ok": false, "paused": true, "queued": 0}')
        self.assertEqual(self.wire(lc.say_refused(lc.SAY_LOADING)), '{"ok": false, "loading": true, "queued": 0}')
        self.assertEqual(self.wire(lc.say_queued(2)), '{"ok": true, "queued": 2}')
        with self.assertRaises(lc.ContractError):
            lc.say_refused("nope")

    def test_stop_response(self):
        self.assertEqual(self.wire(lc.stop_response(True)), '{"ok": true, "was_speaking": true}')

    def test_state_response(self):
        self.assertEqual(self.wire(lc.state_response(False, 0, False, "up")),
                         '{"speaking": false, "queued": 0, "paused": false, "audio": "up"}')
        full = lc.state_response(True, 2, False, "up", (True, 12.5))
        self.assertEqual(self.wire(full),
                         '{"speaking": true, "queued": 2, "paused": false, "audio": "up", '
                         '"user_speaking": true, "user_speaking_since": 12.5}')



@unittest.skipIf(srv is None, SKIP)
class ServerBuildsRequestsThroughContractTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(srv, "_ear_port", return_value=5000)
        patch.start()
        self.addCleanup(patch.stop)

    def test_speak_posts_say_request(self):
        resp = mock.Mock()
        resp.json.return_value = lc.say_queued(0)
        meta = {"wall": 1.0, "session_id": "s1", "project": "p"}
        with mock.patch.object(srv, "_record_spoken", return_value="m1"), \
             mock.patch.dict(srv._spoken_meta, {"m1": meta}), \
             mock.patch.object(srv.requests, "post", return_value=resp) as post:
            srv._speak("Hello.", "m1")
        post.assert_called_once_with(lc.ear_url(5000, lc.SAY_PATH), json=lc.say_request("Hello.", "m1", meta),
                                     timeout=lc.SAY_TIMEOUT_S)
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:5000/say")
        self.assertEqual(post.call_args.kwargs["timeout"], 5)

    def test_state_reads_use_the_state_url_and_timeout(self):
        resp = mock.Mock()
        resp.json.return_value = lc.state_response(False, 0, False, "up")
        with mock.patch.object(srv.requests, "get", return_value=resp) as get, \
             mock.patch.object(srv, "_ear_alive", return_value=True):
            srv._ear_audio_up(1)
            srv._wait_quiet(1)
        self.assertEqual(get.call_count, 2)
        for c in get.call_args_list:
            self.assertEqual(c.args, ("http://127.0.0.1:5000/state",))
            self.assertEqual(c.kwargs, {"timeout": 1})


class RecordTests(TempBase):
    def test_spoken_round_trip_last_line_wins(self):
        log = lc.spoken_log_path(self.base)
        lc.append_jsonl(log, lc.spoken_record("a", "one", wall=1))
        lc.append_jsonl(log, lc.spoken_record("b", "two", wall=2))
        lc.append_jsonl(log, lc.spoken_record("b", "two", status=lc.ST_SPOKEN, wall=2))
        with open(str(log), "a") as f:
            f.write("garbage\n")
        records = lc.read_jsonl(log)
        self.assertEqual(len(records), 3)
        merged = lc.last_by_id(records)
        self.assertEqual(merged["b"]["status"], "spoken")
        self.assertEqual(list(merged), ["a", "b"])
        self.assertEqual(set(merged["b"]), {"id", "wall", "text", "session_id", "project", "status"})

    def test_bad_status(self):
        with self.assertRaises(lc.ContractError):
            lc.spoken_record("a", "x", status="bogus")

    def test_check_id(self):
        self.assertEqual(lc.check_id("m1_a-B"), "m1_a-B")
        for bad in ("../evil", "", "x" * 65, None):
            with self.assertRaises(lc.ContractError):
                lc.check_id(bad)


class PathTests(TempBase):
    def test_helpers_use_base(self):
        for fn in (lc.paused_path, lc.spoken_log_path, lc.ear_info_path):
            self.assertEqual(fn(self.base).parent, self.base, fn.__name__)

    def test_default_home(self):
        old = os.environ.pop("LARMOR_HOME", None)
        try:
            self.assertEqual(lc.home(), Path(os.path.expanduser("~/.larmor")))
        finally:
            if old is not None:
                os.environ["LARMOR_HOME"] = old


class TailReadTests(TempBase):
    def test_tail_keeps_a_whole_first_line_when_the_seek_lands_on_a_line_start(self):
        path = self.base / "spoken.jsonl"
        a, b = '{"id": "a"}\n', '{"id": "b"}\n'
        path.write_text(a + b)
        self.assertEqual(lc.read_jsonl_tail(path, len(b)), [{"id": "b"}])        # starts on b
        self.assertEqual(lc.read_jsonl_tail(path, len(b) + 1), [{"id": "b"}])    # starts at a's newline
        self.assertEqual(lc.read_jsonl_tail(path, len(b) - 3), [])               # starts inside b
        self.assertEqual(lc.read_jsonl_tail(path, 10_000), [{"id": "a"}, {"id": "b"}])


if __name__ == "__main__":
    unittest.main()
