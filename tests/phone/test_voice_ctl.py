"""app/voice_ctl.py: the one-JSON-line controls the Once Upon board shells out to. A temp Larmor
home, so nothing real is started."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import voice_ctl  # noqa: E402

KEYS = {"ok", "why", "voice"}
EXTRAS = {"since": None, "last_listen": None, "last_speak": None, "name": None, "last_voice": None}


def voice(on, paused, session_id, **extras):
    return dict({"on": on, "paused": paused, "session_id": session_id}, **dict(EXTRAS, **extras))


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        saved = voice_ctl.READY_WAIT_S
        self.addCleanup(lambda: setattr(voice_ctl, "READY_WAIT_S", saved))
        voice_ctl.READY_WAIT_S = 0.0

    def run_cmd(self, command):
        return voice_ctl.run(command, self.base)

    def voice_on(self):
        (self.base / "session").write_text(json.dumps({"on": True, "owner": os.getpid(), "session_id": "s"}))


class RunTests(Env):
    def test_status_shape(self):
        out = self.run_cmd("status")
        self.assertEqual(set(out), KEYS)
        self.assertEqual(out, {"ok": True, "why": "",
                               "voice": voice(False, False, None)})

    def test_status_carries_the_voice_session_id_only_while_voice_is_on(self):
        self.assertIsNone(self.run_cmd("status")["voice"]["session_id"])
        self.voice_on()
        self.assertEqual(self.run_cmd("status")["voice"],
                         voice(True, False, "s"))
        (self.base / "session").write_text(json.dumps({"on": False, "owner": os.getpid(), "session_id": "s"}))
        self.assertIsNone(self.run_cmd("status")["voice"]["session_id"])       # a session that ended isn't reported

    def test_status_with_voice_on_but_no_id_recorded_yet_gives_null(self):
        (self.base / "session").write_text(json.dumps({"on": True, "owner": os.getpid()}))   # start_voice, before the claim hook
        self.assertEqual(self.run_cmd("status")["voice"], voice(True, False, None))

    def test_pause_and_resume(self):
        self.assertEqual(self.run_cmd("pause")["why"], "Voice isn't on")
        self.voice_on()
        self.assertEqual(self.run_cmd("pause")["voice"], voice(True, True, "s"))
        self.assertEqual(self.run_cmd("resume")["voice"], voice(True, False, "s"))

    def test_stop_voice(self):
        self.voice_on()
        self.assertEqual(self.run_cmd("stop")["voice"]["on"], False)         # no ear.json: no wait

    def start(self, session_id=None, **over):
        sess = [{"id": "a", "name": "alpha", "status": "idle"}, {"id": "b", "name": "beta", "status": "busy"}]
        calls = []
        args = dict(ready=lambda: True, sessions=lambda: sess,
                    start_in=lambda s: calls.append(s["id"]) and None,
                    confirm=lambda sid, base=None: True)
        args.update(over)
        return voice_ctl.start(session_id, self.base, **args), calls

    def test_start_types_into_the_chosen_idle_session(self):
        self.assertEqual(self.start("a"), ("", ["a"]))

    def test_start_defaults_to_the_last_voice_session(self):
        (self.base / "last-voice.json").write_text(json.dumps({"session_id": "a", "cwd": "/", "at": 1}))
        self.assertEqual(self.start(), ("", ["a"]))
        (self.base / "last-voice.json").unlink()
        self.assertEqual(self.start(), ("No session to start voice in", []))

    def test_start_refusals_type_nothing(self):
        self.assertIn("is busy", self.start("b")[0])
        self.assertEqual(self.start("zzz"), ("That session has ended", []))
        self.assertEqual(self.start("a", ready=lambda: False), ("Larmor's engine isn't ready yet", []))
        self.voice_on()
        self.assertEqual(self.start("a"), ("Voice is already on in another session", []))

    def test_start_clears_a_pause_left_by_a_dead_session_and_waits_for_the_engine(self):
        (self.base / "paused").touch()
        voice_ctl.READY_WAIT_S = 5.0
        reloads = iter([False, False, True])
        why, calls = self.start("a", ready=lambda: next(reloads))
        self.assertEqual((why, calls), ("", ["a"]))
        self.assertFalse((self.base / "paused").exists())
        log = [json.loads(line) for line in (self.base / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([(r["kind"], r["by"]) for r in log], [("pause_cleared", "voice_ctl_start")])

    def test_start_without_a_pause_does_not_wait_for_the_engine(self):
        self.assertEqual(self.start("a", ready=lambda: False), ("Larmor's engine isn't ready yet", []))

    def test_start_leaves_a_pause_alone_while_voice_is_on(self):
        self.voice_on()
        (self.base / "paused").touch()
        self.assertIn("already on", self.start("a")[0])
        self.assertTrue((self.base / "paused").exists())

    def test_start_says_when_voice_never_came_on(self):
        why, calls = self.start("a", confirm=lambda sid, base=None: False)
        self.assertIn("voice didn't start", why)
        self.assertEqual(calls, ["a"])
        self.assertEqual(self.start("a", start_in=lambda s: "iTerm could not type into the tab")[0],
                         "iTerm could not type into the tab")

    def test_the_state_falls_back_field_by_field(self):
        with mock.patch.object(voice_ctl.voice_start, "voice_state", side_effect=RuntimeError("no")):
            out = voice_ctl.state(self.base, "boom")
        self.assertEqual((out["ok"], out["why"], out["voice"]["on"]), (False, "boom", False))

    def test_an_unknown_command_exits_2_and_the_usage_lists_the_commands(self):
        self.assertNotIn("room-noisy", voice_ctl.COMMANDS)
        self.assertNotIn("phone-on", voice_ctl.COMMANDS)
        with mock.patch("sys.stderr") as err:
            self.assertEqual(voice_ctl.main(["voice_ctl.py", "room-noisy"]), 2)
        self.assertIn("resume", "".join(c.args[0] for c in err.write.call_args_list))


def jsonl(path, records, raw=()):
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + "".join(raw))


def strict(text):
    """json.loads that refuses NaN and Infinity, like JSON.parse in the board."""
    def refuse(name):
        raise ValueError("not JSON: " + name)
    return json.loads(text, parse_constant=refuse)


class StatusExtrasTests(Env):
    def test_status_voice_extras_are_null_with_no_files(self):
        self.assertEqual(self.run_cmd("status")["voice"], voice(False, False, None))

    def test_status_carries_since_listen_speak_name_and_last_voice(self):
        (self.base / "session").write_text(json.dumps({"on": True, "owner": os.getpid(), "session_id": "s",
                                                       "since": 100.5, "last_listen": 200, "last_speak": 150.25}))
        (self.base / "voice-session-name").write_text("development-36\nsecond line\n")
        (self.base / "last-voice.json").write_text(json.dumps({"session_id": "s", "cwd": "/dev", "at": 100.75}))
        self.assertEqual(self.run_cmd("status")["voice"], voice(
            True, False, "s", since=100.5, last_listen=200.0, last_speak=150.25, name="development-36",
            last_voice={"session_id": "s", "cwd": "/dev", "at": 100.75}))

    def test_status_after_voice_ends_keeps_since_name_and_last_voice(self):
        (self.base / "session").write_text(json.dumps({"on": False, "since": 300.0}))
        (self.base / "voice-session-name").write_text("name")
        (self.base / "last-voice.json").write_text(json.dumps({"session_id": "s", "cwd": "/dev", "at": 100}))
        self.assertEqual(self.run_cmd("status")["voice"], voice(
            False, False, None, since=300.0, name="name",
            last_voice={"session_id": "s", "cwd": "/dev", "at": 100.0}))

    def test_status_extras_fall_back_field_by_field(self):
        (self.base / "session").write_text("{not json")
        (self.base / "voice-session-name").write_text("  \n")
        (self.base / "last-voice.json").write_text(json.dumps({"cwd": "/dev", "at": 1}))
        out = self.run_cmd("status")
        self.assertTrue(out["ok"])
        self.assertEqual(out["voice"], voice(False, False, None))
        (self.base / "last-voice.json").write_text(json.dumps({"session_id": "s", "cwd": 5, "at": "x"}))
        (self.base / "voice-session-name").write_text("n")
        self.assertEqual(self.run_cmd("status")["voice"],
                         voice(False, False, None, name="n", last_voice={"session_id": "s", "cwd": None, "at": None}))

    def test_status_non_finite_and_non_number_times_are_null_and_the_line_is_strict_json(self):
        (self.base / "session").write_text('{"on": true, "owner": %d, "since": NaN, "last_listen": Infinity, '
                                           '"last_speak": true}' % os.getpid())
        (self.base / "last-voice.json").write_text('{"session_id": "s", "cwd": "/", "at": -Infinity}')
        out = strict(json.dumps(self.run_cmd("status")))
        self.assertEqual((out["voice"]["since"], out["voice"]["last_listen"], out["voice"]["last_speak"]),
                         (None, None, None))
        self.assertIsNone(out["voice"]["last_voice"]["at"])

    def test_status_listen_and_speak_times_are_null_whenever_voice_is_off(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        (self.base / "session").write_text(json.dumps({"on": True, "owner": dead.pid, "session_id": "s", "since": 100.0,
                                                       "last_listen": 150.0, "last_speak": 160.0}))
        self.assertEqual(self.run_cmd("status")["voice"], voice(False, False, None, since=100.0))   # died without end_voice
        (self.base / "session").write_text(json.dumps({"on": False, "since": 100.0, "last_listen": 150.0, "last_speak": 160.0}))
        self.assertEqual(self.run_cmd("status")["voice"], voice(False, False, None, since=100.0))

    def test_status_reads_no_jsonl(self):
        (self.base / "spoken.jsonl").write_text("{}\n")
        (self.base / "turns.jsonl").write_text("{}\n")
        real_open, real_read = open, Path.read_text

        def guarded_open(file, *a, **k):
            if str(file).endswith((".jsonl",)):
                raise AssertionError("status opened " + str(file))
            return real_open(file, *a, **k)

        def guarded_read(self_, *a, **k):
            if self_.name.endswith(".jsonl"):
                raise AssertionError("status read " + self_.name)
            return real_read(self_, *a, **k)
        with mock.patch("builtins.open", guarded_open), mock.patch.object(Path, "read_text", guarded_read):
            self.assertTrue(self.run_cmd("status")["ok"])


def spoken(i, at, text="hi", session="s", status="spoken", **extra):
    return dict({"id": i, "wall": at, "text": text, "session_id": session, "project": "p", "status": status,
                 "audio": None, "rate": 24000, "complete": True}, **extra)


def turn(at, text="yo", channel="mic", final=True, tid=None):
    return {"type": "turn", "channel": channel, "text": text, "is_final": final, "is_turn_end": True,
            "wall_clock": at, "turn_id": tid or "t%s" % at}


class LogTests(Env):
    def log(self, **kw):
        return voice_ctl.run("log", self.base, arg=kw)

    def lines(self, **kw):
        out = self.log(**kw)
        self.assertEqual((out["ok"], out["why"]), (True, ""))
        return out["lines"]

    def test_log_merges_spoken_and_turns_oldest_first(self):
        jsonl(self.base / "spoken.jsonl", [spoken("a", 10), spoken("b", 30)])
        jsonl(self.base / "turns.jsonl", [turn(20, "hello", "typed", tid="tx"), turn(30, "tie")])
        got = self.lines()
        self.assertEqual([(x["kind"], x["at"]) for x in got], [("spoken", 10.0), ("turn", 20.0), ("spoken", 30.0), ("turn", 30.0)])
        self.assertEqual(got[0], {"kind": "spoken", "at": 10.0, "text": "hi", "id": "a", "session_id": "s",
                                  "status": "spoken"})
        self.assertEqual(got[1], {"kind": "turn", "at": 20.0, "text": "hello", "channel": "typed", "id": "tx"})

    def test_log_collapses_spoken_to_the_last_line_per_id(self):
        jsonl(self.base / "spoken.jsonl", [spoken("a", 10, status="queued"), spoken("b", 11),
                                           spoken("a", 10, status="cut_off")])
        got = self.lines()
        self.assertEqual([(x["id"], x["status"]) for x in got], [("a", "cut_off"), ("b", "spoken")])

    def test_log_keeps_only_final_turns_and_nonblank_text(self):
        jsonl(self.base / "turns.jsonl", [turn(1, final=False), turn(2, "  "), turn(3, "ok"),
                                          dict(turn(4), type="barge"), dict(turn(5), text=7)])
        jsonl(self.base / "spoken.jsonl", [spoken("a", 1, text=" "), spoken("b", 2, text="  hey  ")])
        self.assertEqual([(x["kind"], x["text"]) for x in self.lines()], [("spoken", "hey"), ("turn", "ok")])

    def test_log_since_is_exclusive(self):
        jsonl(self.base / "spoken.jsonl", [spoken("a", 10), spoken("b", 20), spoken("c", 30)])
        self.assertEqual([x["id"] for x in self.lines(since=20.0)], ["c"])

    def test_log_limit_keeps_the_newest_and_defaults_to_20(self):
        jsonl(self.base / "spoken.jsonl", [spoken("m%d" % i, i + 1) for i in range(30)])
        got = self.lines()
        self.assertEqual((len(got), got[0]["id"], got[-1]["id"]), (20, "m10", "m29"))
        self.assertEqual([x["id"] for x in self.lines(limit=2)], ["m28", "m29"])

    def test_log_session_keeps_the_pinned_sessions_lines_when_the_newest_are_another_sessions(self):
        jsonl(self.base / "spoken.jsonl", [spoken("mine1", 10), spoken("mine2", 20)]
              + [spoken("o%d" % i, 100 + i, session="other") for i in range(5)])
        jsonl(self.base / "turns.jsonl", [turn(5, "before"), turn(15, "during"), turn(50, "later")]
              + [turn(101.5, "other1"), turn(103.5, "other2"), turn(120, "other3")])
        newest = self.lines(limit=3)                                  # without --session: the other session's
        self.assertEqual({x["kind"] == "turn" or x["session_id"] for x in newest}, {"other", True})
        got = self.lines(limit=3, session="s")                        # pinned: its lines survive the limit
        self.assertEqual([(x["kind"], x["id"] if x["kind"] == "spoken" else x["text"]) for x in got],
                         [("turn", "during"), ("spoken", "mine2"), ("turn", "later")])
        self.assertEqual([x["at"] for x in self.lines(limit=200, session="s")], [10.0, 15.0, 20.0, 50.0])
        got = self.lines(session="other")                             # the later session keeps its own turns
        self.assertEqual([x["text"] for x in got if x["kind"] == "turn"], ["other1", "other2", "other3"])

    def test_log_session_with_no_spoken_line_has_no_turns(self):
        jsonl(self.base / "spoken.jsonl", [spoken("a", 10, session="other")])
        jsonl(self.base / "turns.jsonl", [turn(20)])
        self.assertEqual(self.lines(session="s"), [])

    def test_log_missing_files_give_empty_lines(self):
        self.assertEqual(self.log(), {"ok": True, "why": "", "lines": []})

    def test_log_skips_corrupt_lines_and_a_cut_last_line(self):
        jsonl(self.base / "spoken.jsonl", [spoken("a", 10)], raw=['{"id": "z", "wall": 5\n', "[1, 2]\n", "\xff\xfe\n",
                                                                  '{"id": "cut", "wall": 9, "text": "x'])
        self.assertEqual([x["id"] for x in self.lines()], ["a"])

    def test_log_skips_non_finite_times_and_the_line_is_strict_json(self):
        (self.base / "spoken.jsonl").write_text('{"id": "n", "wall": NaN, "text": "x", "session_id": "s", "status": "spoken"}\n'
                                                '{"id": "i", "wall": Infinity, "text": "x"}\n' + json.dumps(spoken("ok", 5)) + "\n")
        (self.base / "turns.jsonl").write_text('{"type": "turn", "is_final": true, "text": "x", "wall_clock": NaN}\n'
                                               '{"type": "turn", "is_final": true, "text": "y", "wall_clock": true}\n')
        out = strict(json.dumps(self.log()))
        self.assertEqual([x["id"] for x in out["lines"]], ["ok"])

    def test_log_skips_a_spoken_line_with_an_unhashable_id(self):
        (self.base / "spoken.jsonl").write_text('{"id": ["a"], "wall": 1, "text": "x"}\n{"id": {"b": 1}, "wall": 2, "text": "y"}\n'
                                                + json.dumps(spoken("ok", 3)) + "\n")
        self.assertEqual([x["id"] for x in self.lines()], ["ok"])

    def test_log_reads_only_the_tail(self):
        old = json.dumps(spoken("ancient", 1)) + "\n"
        recent = [spoken("m%d" % i, 1000 + i, text="x" * 300) for i in range(3000)]
        (self.base / "spoken.jsonl").write_text(old + "".join(json.dumps(r) + "\n" for r in recent))
        self.assertGreater((self.base / "spoken.jsonl").stat().st_size, 3 * voice_ctl.LOG_TAIL_BYTES)
        sizes = []
        real_open = open

        def counting(file, *a, **k):
            f = real_open(file, *a, **k)
            if str(file).endswith("spoken.jsonl"):
                real_read = f.read
                f.read = lambda *x: (lambda d: (sizes.append(len(d)), d)[1])(real_read(*x))
            return f
        with mock.patch("builtins.open", counting):
            got = self.lines(limit=200)
        self.assertNotIn("ancient", [x["id"] for x in got])
        self.assertEqual(got[-1]["id"], "m2999")
        self.assertTrue(sizes)
        self.assertLessEqual(sum(sizes), voice_ctl.LOG_TAIL_BYTES + 1)

    def test_log_keeps_the_first_line_when_the_window_starts_exactly_at_a_line_start(self):
        first, rest = json.dumps(spoken("edge", 1)) + "\n", json.dumps(spoken("next", 2)) + "\n"
        (self.base / "spoken.jsonl").write_text(json.dumps(spoken("old", 0)) + "\n" + first + rest)
        for window, kept in ((len(first) + len(rest), ["edge", "next"]),          # starts at a line start
                             (len(first) + len(rest) - 5, ["next"])):             # starts inside the first line: cut, dropped
            with mock.patch.object(voice_ctl, "LOG_TAIL_BYTES", window):
                self.assertEqual([x["id"] for x in self.lines()], kept)

    def test_log_failure_is_ok_false_with_empty_lines(self):
        with mock.patch.object(voice_ctl, "log", side_effect=RuntimeError("boom")), \
                mock.patch.object(sys, "argv", ["voice_ctl.py", "log"]), \
                mock.patch("sys.stdout", new_callable=__import__("io").StringIO) as out:
            self.assertEqual(voice_ctl.main(["voice_ctl.py", "log"]), 0)
        self.assertEqual(json.loads(out.getvalue()), {"ok": False, "why": "RuntimeError: boom", "lines": []})


class MainTests(unittest.TestCase):
    def go(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, HOME=tmp, LARMOR_HOME=str(Path(tmp) / ".larmor"))
            (Path(tmp) / ".larmor").mkdir()
            return subprocess.run([sys.executable, str(ROOT / "app" / "voice_ctl.py"), *args],
                                  capture_output=True, text=True, env=env, timeout=30)

    def test_prints_exactly_one_json_line_and_exits_0(self):
        done = self.go("status")
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = done.stdout.strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(set(json.loads(lines[0])), KEYS)

    def test_a_refusal_is_still_one_line_and_exit_0(self):
        done = self.go("pause")
        self.assertEqual(done.returncode, 0)
        self.assertFalse(json.loads(done.stdout)["ok"])

    def test_an_extra_argument_is_only_for_start(self):
        done = self.go("pause", "x")
        self.assertEqual((done.returncode, done.stdout), (2, ""))

    def test_unknown_command_exits_2_without_json(self):
        done = self.go("nope")
        self.assertEqual((done.returncode, done.stdout), (2, ""))

    def test_log_prints_one_json_line_exit_0(self):
        done = self.go("log", "--limit", "5", "--since", "1.5", "--session", "abc")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout.strip()), {"ok": True, "why": "", "lines": []})
        self.assertEqual(len(done.stdout.strip().splitlines()), 1)

    def test_log_bad_arguments_exit_2_without_json(self):
        for args in (("log", "--limit", "0"), ("log", "--limit", "201"), ("log", "--limit", "x"), ("log", "--since"),
                     ("log", "--since", "nan"), ("log", "--since", "inf"), ("log", "--bogus", "1"),
                     ("log", "--limit", "1", "--limit", "2"), ("log", "--session", "--limit"), ("log", "stray"),
                     ("status", "--limit", "3")):
            done = self.go(*args)
            self.assertEqual((done.returncode, done.stdout), (2, ""), args)


if __name__ == "__main__":
    unittest.main()
