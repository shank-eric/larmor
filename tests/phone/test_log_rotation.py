"""Log rotation under ~/.larmor: phone_contracts.rotate_log / rotate_logs, the readers that
must survive it (the server's turn cursor, read_jsonl_tail, find_spoken, last_turn_wall, the
bridge tailers, voice_status) and the ones that must stop reading whole files (snapshot).

Never imports larmor_ear (its tests are not run from here). larmor_server reads ~/.larmor at
import and rotates logs there, so it is imported under server_home's shared temp HOME.
"""
import asyncio
import builtins
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from server_home import HOME_DIR as _HOME_DIR, temp_home  # noqa: E402

try:
    with temp_home():
        import larmor_server as srv
except Exception as exc:  # noqa: BLE001
    srv = None
    SKIP = "needs Larmor's Python with mcp: %s" % exc
else:
    SKIP = ""

import phone_contracts as pc  # noqa: E402
import phone_notify  # noqa: E402
import phone_replies  # noqa: E402


def rec(i, **extra):
    return dict({"i": i}, **extra)


class TempBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)


class RotateTests(TempBase):
    def fill(self, name, n, **extra):
        for i in range(n):
            pc.append_jsonl(self.base / name, rec(i, pad="x" * 50, **extra))

    def test_append_past_the_cap_leaves_the_file_under_it_with_a_dot_1_beside_it(self):
        self.fill("spoken.jsonl", 40)
        size = (self.base / "spoken.jsonl").stat().st_size
        self.assertEqual(pc.rotate_logs(self.base, {"spoken.jsonl": size // 2}), ["spoken.jsonl"])
        live, old = self.base / "spoken.jsonl", self.base / "spoken.jsonl.1"
        self.assertTrue(live.exists())
        self.assertLessEqual(live.stat().st_size, size // 2)
        self.assertEqual(old.stat().st_size, size)
        self.fill("spoken.jsonl", 1)
        self.assertEqual(len(live.read_text().splitlines()), 1)

    def test_under_the_cap_and_a_missing_file_are_no_ops(self):
        self.fill("notify.jsonl", 3)
        self.assertEqual(pc.rotate_logs(self.base, {"notify.jsonl": 10 ** 6, "turns.jsonl": 1}), [])
        self.assertFalse((self.base / "notify.jsonl.1").exists())
        self.assertFalse((self.base / "turns.jsonl").exists())

    def test_a_second_rotation_overwrites_the_one_older_generation(self):
        self.fill("metrics.jsonl", 10, gen=1)
        self.assertTrue(pc.rotate_log(self.base / "metrics.jsonl", 10))
        self.fill("metrics.jsonl", 10, gen=2)
        self.assertTrue(pc.rotate_log(self.base / "metrics.jsonl", 10))
        old = (self.base / "metrics.jsonl.1").read_text().splitlines()
        self.assertEqual({json.loads(l)["gen"] for l in old}, {2})
        self.assertFalse((self.base / "metrics.jsonl.2").exists())

    def test_the_new_file_exists_empty_and_keeps_the_mode(self):
        path = self.base / "speaker.jsonl"
        fd = os.open(str(path), os.O_CREAT | os.O_WRONLY, 0o600)
        os.write(fd, b"x" * 100)
        os.close(fd)
        self.assertTrue(pc.rotate_log(path, 10))
        self.assertEqual(path.stat().st_size, 0)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(Path(str(path) + ".1").stat().st_mode & 0o777, 0o600)
        with open(str(path), "rb") as f:
            self.assertEqual(f.read(), b"")

    def test_ear_alive_follows_the_pid_in_ear_json(self):
        self.assertFalse(pc.ear_alive(self.base))
        (self.base / "ear.json").write_text(json.dumps({"port": 1, "pid": os.getpid()}))
        self.assertTrue(pc.ear_alive(self.base))
        (self.base / "ear.json").write_text(json.dumps({"port": 1, "pid": 2 ** 22 + 12345}))
        self.assertFalse(pc.ear_alive(self.base))
        (self.base / "ear.json").write_text("not json")
        self.assertFalse(pc.ear_alive(self.base))


@unittest.skipIf(srv is None, SKIP)
class ServerTests(TempBase):
    def setUp(self):
        super().setUp()
        saved = (srv.HOME, srv.TURNS, srv.DELIVERED, srv.METRICS, srv.EAR_LOG, dict(srv._state))
        srv.HOME = self.base
        srv.TURNS = self.base / "turns.jsonl"
        srv.DELIVERED = self.base / "delivered_until"
        srv.METRICS = self.base / "metrics.jsonl"
        srv.EAR_LOG = self.base / "ear.log"
        srv.TURNS.touch()
        srv._state["cursor"] = None
        self.addCleanup(self._restore, saved)

    @staticmethod
    def _restore(saved):
        if srv._state["cursor"] is not None:
            srv._state["cursor"].close()
        srv.HOME, srv.TURNS, srv.DELIVERED, srv.METRICS, srv.EAR_LOG, state = saved
        srv._state.clear()
        srv._state.update(state)

    def turn(self, text, t):
        pc.append_jsonl(srv.TURNS, {"type": "turn", "text": text, "wall_clock": t})

    def test_drain_returns_turns_written_before_and_after_a_rotation_once(self):
        srv._skip_turns()
        self.turn("A", 1.0)
        self.assertEqual([t["text"] for t in srv._drain()], ["A"])
        self.turn("B", 2.0)                      # in the old file, not yet read
        self.assertTrue(pc.rotate_log(srv.TURNS, 1))
        self.turn("C", 3.0)                      # in the new file
        self.assertEqual([t["text"] for t in srv._drain()], ["B", "C"])
        self.assertEqual(srv._drain(), [])
        self.turn("D", 4.0)
        self.assertEqual([t["text"] for t in srv._drain()], ["D"])

    def test_a_line_that_lands_in_the_old_file_after_the_first_pass_is_not_lost(self):
        srv._skip_turns()
        self.turn("A", 1.0)
        real = srv._read_lines
        calls = []

        def racing(f):
            out = real(f)
            calls.append(1)
            if len(calls) == 1:                  # rotation, then a straggler into the old inode
                pc.rotate_log(srv.TURNS, 1)
                with open(str(srv.TURNS) + ".1", "a") as old:
                    old.write(json.dumps({"type": "turn", "text": "late", "wall_clock": 2.0}) + "\n")
            return out

        with mock.patch.object(srv, "_read_lines", racing):
            texts = [t["text"] for t in srv._drain()]
        self.assertEqual(texts, ["A", "late"])

    def test_a_briefly_missing_turns_file_keeps_the_old_cursor(self):
        srv._skip_turns()
        os.replace(str(srv.TURNS), str(srv.TURNS) + ".1")
        self.assertEqual(srv._drain(), [])
        self.assertFalse(srv._turns_rotated())

    def test_skip_turns_after_a_rotation_lands_on_the_new_file(self):
        srv._skip_turns()
        self.turn("old", 1.0)
        pc.rotate_log(srv.TURNS, 1)
        srv._skip_turns()
        self.turn("new", 2.0)
        self.assertEqual([t["text"] for t in srv._drain()], ["new"])

    def test_start_ear_leaves_ear_log_alone_while_another_servers_ear_is_alive(self):
        srv.EAR_LOG.write_text("x" * 100)
        (self.base / "ear.json").write_text(json.dumps({"port": 1, "pid": os.getpid()}))
        with mock.patch.object(srv.pc, "EAR_LOG_CAP", 10), \
                mock.patch.object(srv.subprocess, "Popen") as popen:
            srv._ear["proc"] = None
            srv._start_ear()
            self.assertFalse(Path(str(srv.EAR_LOG) + ".1").exists())
            self.assertEqual(srv.EAR_LOG.stat().st_size, 100)
            (self.base / "ear.json").unlink()
            srv._ear["proc"] = None
            srv._start_ear()
            self.assertEqual(Path(str(srv.EAR_LOG) + ".1").stat().st_size, 100)
            self.assertEqual(srv.EAR_LOG.stat().st_size, 0)
            self.assertEqual(popen.call_count, 2)
        srv._ear["proc"] = None

    def test_voice_status_reads_the_metrics_tail_and_still_reports_p50(self):
        for i in range(3000):
            pc.append_jsonl(srv.METRICS, {"kind": "listen_turn", "total_ms": float(i), "pad": "y" * 40})
        size = srv.METRICS.stat().st_size
        read = count_bytes_read(lambda: json.loads(srv.voice_status()), str(srv.METRICS))
        out, nbytes = read
        self.assertLess(nbytes, 2 * 64 * 1024)
        self.assertLess(nbytes, size)
        self.assertEqual(out["listen_latency_ms"]["n"], 20)
        self.assertEqual(out["listen_latency_ms"]["p50"], 2990.0)


def count_bytes_read(fn, watch):
    """Run fn() and return (its result, bytes read from files whose name starts with `watch`)."""
    total = [0]
    real_open = builtins.open

    class Counting:
        def __init__(self, f):
            self.f = f

        def read(self, *a):
            data = self.f.read(*a)
            total[0] += len(data)
            return data

        def __getattr__(self, name):
            return getattr(self.f, name)

        def __enter__(self):
            self.f.__enter__()
            return self

        def __exit__(self, *exc):
            return self.f.__exit__(*exc)

        def __iter__(self):
            for line in self.f:
                total[0] += len(line)
                yield line

    def opener(file, *args, **kw):
        f = real_open(file, *args, **kw)
        return Counting(f) if str(file).startswith(watch) else f

    with mock.patch("builtins.open", opener):
        result = fn()
    return result, total[0]


class TailReaderTests(TempBase):
    def test_read_jsonl_tail_tops_up_from_dot_1_in_order(self):
        path = self.base / "spoken.jsonl"
        for i in range(5):
            pc.append_jsonl(path, rec(i))
        pc.rotate_log(path, 1)
        for i in range(5, 8):
            pc.append_jsonl(path, rec(i))
        self.assertEqual([r["i"] for r in pc.read_jsonl_tail(path)], list(range(8)))
        # a small budget takes only the newest lines of .1 (a cut first line is dropped)
        live = path.stat().st_size
        got = [r["i"] for r in pc.read_jsonl_tail(path, live + 20)]
        self.assertEqual(got, [3, 4, 5, 6, 7])

    def test_dot_1_without_a_final_newline_does_not_merge_with_the_first_live_line(self):
        path = self.base / "spoken.jsonl"
        with open(str(path) + ".1", "w") as f:
            f.write(json.dumps(rec(1)) + "\n" + json.dumps(rec(2)))     # killed mid-line, whole json
        pc.append_jsonl(path, rec(3))
        self.assertEqual([r["i"] for r in pc.read_jsonl_tail(path)], [1, 2, 3])

    def test_find_spoken_finds_an_id_that_is_only_in_dot_1(self):
        path = self.base / "spoken.jsonl"
        pc.append_jsonl(path, {"id": "m1", "text": "old"})
        for i in range(5):
            pc.append_jsonl(path, {"id": "f%d" % i})
        pc.rotate_log(path, 1)
        pc.append_jsonl(path, {"id": "m2", "text": "new"})
        self.assertEqual(pc.find_spoken(path, "m1")["text"], "old")
        self.assertEqual(pc.find_spoken(path, "m2")["text"], "new")
        self.assertIsNone(pc.find_spoken(path, "nope"))

    def test_find_spoken_reads_a_bounded_tail_of_the_dot_1_after_a_rotation(self):
        path = self.base / "spoken.jsonl"
        for i in range(8000):                       # about 1 MB (over 3x the tail), then rotated away
            pc.append_jsonl(path, {"id": "o%d" % i, "pad": "x" * 100})
        pc.rotate_log(path, 1)
        pc.append_jsonl(path, {"id": "fresh", "text": "new"})
        old_size = Path(str(path) + ".1").stat().st_size
        self.assertGreater(old_size, 2 * pc.SPOKEN_TAIL_BYTES)
        rec_, read = count_bytes_read(lambda: pc.find_spoken(path, "fresh"), str(path))
        self.assertEqual(rec_["text"], "new")
        self.assertLessEqual(read, pc.SPOKEN_TAIL_BYTES + 1024)
        rec_, read = count_bytes_read(lambda: pc.find_spoken(path, "o7999"), str(path))
        self.assertEqual(rec_["id"], "o7999")
        self.assertLessEqual(read, pc.SPOKEN_TAIL_BYTES + 1024)

    def test_last_turn_wall_falls_back_to_dot_1_after_a_rotation(self):
        path = pc.turns_log_path(self.base)
        pc.append_jsonl(path, {"type": "turn", "wall_clock": 42.5})
        pc.rotate_log(path, 1)
        self.assertEqual(pc.last_turn_wall(self.base), 42.5)
        pc.append_jsonl(path, {"type": "turn", "wall_clock": 50.0})
        self.assertEqual(pc.last_turn_wall(self.base), 50.0)

    def test_voice_ctl_tail_records_is_the_shared_tail_reader(self):
        sys.path.insert(0, str(HERE.parents[1] / "app"))
        import voice_ctl
        path = self.base / "notify.jsonl"
        for i in range(4):
            pc.append_jsonl(path, rec(i))
        pc.rotate_log(path, 1)
        pc.append_jsonl(path, rec(4))
        self.assertEqual([r["i"] for r in voice_ctl._tail_records(path)], [0, 1, 2, 3, 4])


class SnapshotTests(TempBase):
    def snapshot(self):
        app = {"base": self.base}
        with mock.patch.object(phone_replies, "build_state", lambda a: {}):
            return count_bytes_read(lambda: phone_replies.build_snapshot(app), str(self.base))

    def test_the_snapshot_reads_only_the_tail_of_a_big_spoken_log(self):
        spoken = self.base / "spoken.jsonl"
        pc.append_jsonl(spoken, {"id": "first", "text": "FIRST", "wall": 1.0})
        with open(str(spoken), "a") as f:
            for i in range(20000):
                f.write(json.dumps({"id": "m%d" % i, "text": "t" * 60, "wall": 2.0 + i}) + "\n")
        pc.append_jsonl(self.base / "turns.jsonl", {"type": "turn", "wall_clock": 1.5})
        self.assertGreater(spoken.stat().st_size, 1024 * 1024)
        with mock.patch.object(pc, "read_jsonl", side_effect=AssertionError("whole read")):
            snap, nbytes = self.snapshot()
        self.assertLessEqual(nbytes, 2 * pc.SPOKEN_TAIL_BYTES + 4096)
        self.assertEqual(snap["last"]["id"], "m19999")
        self.assertNotIn("FIRST", json.dumps(snap))

    def test_the_snapshot_after_a_rotation_still_has_the_recent_lines(self):
        spoken = self.base / "spoken.jsonl"
        turns = self.base / "turns.jsonl"
        pc.append_jsonl(turns, {"type": "turn", "wall_clock": 10.0})
        for i in range(3):
            pc.append_jsonl(spoken, {"id": "m%d" % i, "text": "t", "wall": 11.0 + i})
        pc.rotate_log(spoken, 1)
        pc.rotate_log(turns, 1)
        snap, _ = self.snapshot()
        self.assertEqual(snap["last"]["id"], "m2")
        self.assertEqual([r["id"] for r in snap["lines"]], ["m0", "m1", "m2"])
        self.assertEqual(snap["last_turn"], 10.0)


class TailerTests(TempBase):
    def test_read_new_events_picks_up_a_line_written_after_a_rotation(self):
        path = self.base / "notify.jsonl"
        pc.append_jsonl(path, {"n": 1, "pad": "x" * 40})
        events, pos = phone_notify.read_new_events(path, 0)
        self.assertEqual(events, [{"n": 1, "pad": "x" * 40}])
        pc.rotate_log(path, 1)
        pc.append_jsonl(path, {"n": 2})
        events, pos = phone_notify.read_new_events(path, pos)
        self.assertEqual(events, [{"n": 2}])

    def test_follow_picks_up_a_line_written_after_a_rotation(self):
        path = self.base / "spoken.jsonl"
        pc.append_jsonl(path, {"n": 0, "pad": "x" * 40})
        seen = []

        async def on_record(app, record):
            seen.append(record["n"])

        async def run():
            with mock.patch.object(phone_replies, "TAIL_POLL_S", 0.02):
                task = asyncio.ensure_future(phone_replies._follow(path, on_record, {}))
                await asyncio.sleep(0.1)
                pc.append_jsonl(path, {"n": 1})
                await asyncio.sleep(0.1)
                pc.rotate_log(path, 1)
                pc.append_jsonl(path, {"n": 2})
                await asyncio.sleep(0.2)
                task.cancel()

        asyncio.run(run())
        self.assertEqual(seen, [1, 2])


if __name__ == "__main__":
    unittest.main()
