"""The menu bar's Start voice: session listing, the rows, typing /larmor with a fake it2, and
the claim hook's last-voice file. Stdlib only, so it runs on both Pythons."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

import voice_start as vs  # noqa: E402


def session(pid, sid, status="idle", name=None, kind="interactive", updated=1):
    return {"pid": pid, "sessionId": sid, "cwd": "/x/" + sid, "name": name or sid, "status": status,
            "kind": kind, "updatedAt": updated}


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "sessions"
        self.dir.mkdir()
        self.home = Path(self.tmp.name) / "larmor"
        self.home.mkdir()

    def put(self, **kw):
        data = session(**kw)
        (self.dir / ("%s.json" % data["pid"])).write_text(json.dumps(data))

    def fake_it2(self, tabs, run_ok=True):
        log = Path(self.tmp.name) / "it2.log"
        path = Path(self.tmp.name) / "it2"
        path.write_text("#!/bin/sh\necho \"$@\" >> %s\nif [ \"$1 $2\" = \"session list\" ]; then cat <<'EOF'\n%s\nEOF\n"
                        "exit 0; fi\nexit %d\n" % (log, json.dumps(tabs), 0 if run_ok else 1))
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path), log


class ListingTests(Env):
    def test_only_live_interactive_sessions_newest_first(self):
        self.put(pid=os.getpid(), sid="a", updated=1)
        dead = subprocess.Popen(["true"])
        dead.wait()
        self.put(pid=dead.pid, sid="b", updated=2)
        self.put(pid=os.getppid(), sid="c", updated=5, kind="sdk")
        self.put(pid=os.getppid(), sid="d", updated=9)
        (self.dir / "junk.json").write_text("{nope")
        got = [s["id"] for s in vs.live_sessions(self.dir)]
        self.assertEqual(got[:2], ["d", "a"])
        self.assertNotIn("c", got)

    def test_dead_pid_dropped(self):
        proc = subprocess.Popen(["true"])
        proc.wait()
        self.put(pid=proc.pid, sid="gone")
        self.assertEqual(vs.live_sessions(self.dir), [])


class RowsTests(unittest.TestCase):
    S = [dict(id="a", name="alpha", status="idle", pid=1, cwd="", updated=3),
         dict(id="b", name="beta", status="busy", pid=2, cwd="", updated=2),
         dict(id="c", name="gamma", status="idle", pid=3, cwd="", updated=1)]
    OFF = {"on": False, "session_id": None}

    def test_no_it2_says_so(self):
        out = vs.rows(self.S, None, self.OFF, True, None)
        self.assertEqual([(r["title"], r["enabled"]) for r in out], [(vs.NO_IT2, False)])

    def test_engine_not_ready(self):
        self.assertEqual(vs.rows(self.S, None, self.OFF, False, "it2")[0]["title"], vs.NOT_READY)

    def test_last_first_then_idle_only(self):
        out = vs.rows(self.S, {"session_id": "c"}, self.OFF, True, "it2")
        self.assertEqual([r["title"] for r in out], ["Last: gamma", "alpha"])
        self.assertTrue(all(r["enabled"] for r in out))

    def test_busy_last_is_shown_disabled(self):
        out = vs.rows(self.S, {"session_id": "b"}, self.OFF, True, "it2")
        self.assertEqual(out[0]["title"], "Last: beta (busy)")
        self.assertFalse(out[0]["enabled"])
        self.assertEqual([r["title"] for r in out[1:]], ["alpha", "gamma"])

    def test_voice_already_on(self):
        out = vs.rows(self.S, None, {"on": True, "session_id": "a"}, True, "it2")
        self.assertEqual([(r["title"], r["enabled"]) for r in out], [("Voice is already on in alpha", False)])

    def test_nothing_idle(self):
        out = vs.rows([self.S[1]], None, self.OFF, True, "it2")
        self.assertEqual(out[0]["title"], vs.NONE_IDLE)


class VoiceStateTests(Env):
    def write(self, **kw):
        (self.home / "session").write_text(json.dumps(kw))

    def test_on_needs_live_owner_and_recent_listen(self):
        now = time.time()
        self.write(on=True, owner=os.getpid(), last_listen=now, session_id="a")
        self.assertEqual(vs.voice_state(self.home, now), {"on": True, "session_id": "a"})
        self.write(on=True, owner=os.getpid(), last_listen=now - 500, session_id="a")
        self.assertFalse(vs.voice_state(self.home, now)["on"])
        self.write(on=False)
        self.assertFalse(vs.voice_state(self.home, now)["on"])

    def test_missing_file(self):
        self.assertFalse(vs.voice_state(self.home)["on"])

    def test_last_voice(self):
        self.assertIsNone(vs.last_voice(self.home))
        (self.home / "last-voice.json").write_text(json.dumps({"session_id": "z", "cwd": "/q"}))
        self.assertEqual(vs.last_voice(self.home)["session_id"], "z")


class StartInTests(Env):
    def run_start(self, status="idle", tabs=None, run_ok=True, tty="ttys004"):
        self.put(pid=os.getpid(), sid="a", status=status, name="alpha")
        it2, log = self.fake_it2(tabs if tabs is not None else [{"id": "T1", "tty": "/dev/ttys004"}], run_ok)
        why = vs.start_in({"id": "a"}, it2, self.dir, tty_of=lambda pid: tty)
        return why, (log.read_text() if log.exists() else "")

    def test_types_line_into_the_matching_tab(self):
        why, log = self.run_start()
        self.assertIsNone(why)
        self.assertIn("session run /larmor --session T1", log)

    def test_busy_session_is_refused_and_nothing_typed(self):
        why, log = self.run_start(status="busy")
        self.assertIn("busy", why)
        self.assertNotIn("session run", log)

    def test_no_tab_for_tty(self):
        why, log = self.run_start(tabs=[{"id": "T9", "tty": "/dev/ttys099"}])
        self.assertIn("No iTerm tab", why)
        self.assertNotIn("session run", log)

    def test_no_tty(self):
        why, _ = self.run_start(tty="??")
        self.assertIn("No iTerm tab", why)
        why, _ = self.run_start(tty="")
        self.assertIn("terminal", why)

    def test_it2_failure(self):
        why, _ = self.run_start(run_ok=False)
        self.assertIn("could not type", why)

    def test_session_ended(self):
        it2, _ = self.fake_it2([])
        self.assertIn("ended", vs.start_in({"id": "nope"}, it2, self.dir))

    def test_missing_it2(self):
        self.assertEqual(vs.find_it2({"PATH": "/nonexistent", "LARMOR_IT2": "/nonexistent/it2"}), None)
        self.assertEqual(vs.start_in({"id": "a"}, None, self.dir) in (vs.NO_IT2, "That session has ended"), True)

    def test_find_it2_env_override(self):
        it2, _ = self.fake_it2([])
        self.assertEqual(vs.find_it2({"LARMOR_IT2": it2}), it2)

    def test_find_it2_inside_iterm_app(self):
        # iTerm keeps it2 in the app bundle, off PATH: found there with nothing set
        utilities = Path(tempfile.mkdtemp()) / "Applications/iTerm.app/Contents/Resources/utilities"
        utilities.mkdir(parents=True)
        it2 = utilities / "it2"
        it2.write_text("#!/bin/sh\n")
        it2.chmod(0o755)
        home = str(utilities.parents[4])
        old = os.environ.get("HOME")
        os.environ["HOME"] = home
        try:
            self.assertEqual(vs.find_it2({"PATH": "/nonexistent"}), str(it2))
        finally:
            os.environ["HOME"] = old


class ConfirmTests(Env):
    def test_confirmed_when_claimed(self):
        (self.home / "session").write_text(json.dumps(
            {"on": True, "owner": os.getpid(), "last_listen": time.time(), "session_id": "a"}))
        self.assertTrue(vs.confirmed("a", 1, self.home, sleep=lambda s: None))

    def test_not_confirmed_times_out(self):
        self.assertFalse(vs.confirmed("a", 0, self.home, sleep=lambda s: None))


class ClaimHookTests(Env):
    def run_hook(self, payload):
        env = dict(os.environ, HOME=self.tmp.name)
        return subprocess.run([sys.executable, str(ROOT / "hooks" / "larmor_claim_hook.py")],
                              input=json.dumps(payload), capture_output=True, text=True, env=env)

    def test_claim_writes_last_voice(self):
        home = Path(self.tmp.name) / ".larmor"
        home.mkdir()
        (home / "session").write_text(json.dumps({"on": True, "owner": 1}))
        done = self.run_hook({"tool_name": "mcp__larmor__start_voice", "session_id": "sid1", "cwd": "/w",
                              "tool_response": "voice mode ON"})
        self.assertEqual(done.returncode, 0)
        last = json.loads((home / "last-voice.json").read_text())
        self.assertEqual((last["session_id"], last["cwd"]), ("sid1", "/w"))
        self.assertEqual(json.loads((home / "session").read_text())["session_id"], "sid1")

    def test_refused_start_remembers_nothing(self):
        home = Path(self.tmp.name) / ".larmor"
        home.mkdir()
        (home / "session").write_text(json.dumps({"on": True, "owner": 1}))
        self.run_hook({"tool_name": "mcp__larmor__start_voice", "session_id": "sid1",
                       "tool_response": "another agent is actively in voice mode"})
        self.assertFalse((home / "last-voice.json").exists())


if __name__ == "__main__":
    unittest.main()
