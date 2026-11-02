"""The menu bar's Start voice: session listing, the rows, typing /larmor with a fake it2, and
the claim hook's last-voice file. Stdlib only, so it runs on both Pythons."""
import json
import os
import signal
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


class VoiceItemsTests(unittest.TestCase):
    def test_off_shows_start_only(self):
        self.assertEqual(vs.voice_items({"on": False, "paused": False}),
                         {"start": True, "pause": False, "stop": False, "pause_title": "Pause voice"})

    def test_on_shows_pause_and_stop_and_hides_start(self):
        self.assertEqual(vs.voice_items({"on": True, "paused": False}),
                         {"start": False, "pause": True, "stop": True, "pause_title": "Pause voice"})

    def test_on_and_paused_offers_resume(self):
        out = vs.voice_items({"on": True, "paused": True})
        self.assertEqual((out["pause_title"], out["stop"], out["start"]), ("Resume voice", True, False))

    def test_a_pause_that_outlived_voice_keeps_its_resume_row(self):
        out = vs.voice_items({"on": False, "paused": True})
        self.assertEqual((out["pause"], out["pause_title"], out["stop"], out["start"]),
                         (True, "Resume voice", False, True))

    def test_a_stale_session_file_counts_as_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            dead = subprocess.Popen(["true"])
            dead.wait()
            (Path(tmp) / "session").write_text(json.dumps({"on": True, "owner": dead.pid}))
            self.assertFalse(vs.voice_items(vs.voice_state(Path(tmp)))["stop"])


class SetPausedTests(Env):
    def test_pause_needs_voice_on(self):
        self.assertEqual(vs.set_paused(True, self.home), "Voice isn't on")
        self.assertFalse((self.home / "paused").exists())

    def test_pause_and_resume_toggle_the_file(self):
        (self.home / "session").write_text(json.dumps({"on": True, "owner": os.getpid()}))
        self.assertEqual(vs.set_paused(True, self.home), "")
        self.assertTrue((self.home / "paused").exists())
        self.assertEqual(vs.set_paused(False, self.home), "")
        self.assertFalse((self.home / "paused").exists())
        self.assertEqual(vs.set_paused(False, self.home), "")     # safe twice

    def pause_log(self):
        path = self.home / "metrics.jsonl"
        return [(r["kind"], r["by"]) for r in map(json.loads, path.read_text().splitlines())] if path.exists() else []

    def test_each_clear_logs_its_own_path_and_a_missing_flag_logs_nothing(self):
        (self.home / "session").write_text(json.dumps({"on": True, "owner": os.getpid()}))
        vs.set_paused(False, self.home)                           # no flag: nothing to clear
        self.assertEqual(self.pause_log(), [])
        for by_arg, want in (({}, "menu_resume"), ({"by": "voice_ctl"}, "voice_ctl")):
            vs.set_paused(True, self.home)
            vs.set_paused(False, self.home, **by_arg)
            self.assertEqual(self.pause_log()[-1], ("pause_cleared", want))
        (self.home / "paused").touch()
        vs.stop_voice(self.home, grace_s=0)
        self.assertEqual(self.pause_log()[-1], ("pause_cleared", "menu_stop"))
        self.assertEqual(len(self.pause_log()), 3)


class StopVoiceTests(Env):
    """The menu's Stop voice: the session file it writes, and the guard on ending the ear."""
    OWNER = os.getpid()
    EAR = 4242
    EAR_CMD = "/venv/bin/python /x/larmor/larmor_ear.py"

    def setUp(self):
        super().setUp()
        (self.home / "session").write_text(json.dumps(
            {"on": True, "since": 1, "owner": self.OWNER, "last_listen": 5, "session_id": "s1"}))
        (self.home / "paused").touch()
        (self.home / "ear.json").write_text(json.dumps({"port": 1, "pid": self.EAR}))
        self.killed = []
        self.cmd, self.ppid = self.EAR_CMD, self.OWNER

    def stop(self):
        return vs.stop_voice(self.home, now=77.0, grace_s=0, command_of=lambda pid: self.cmd,
                             ppid_of=lambda pid: self.ppid, kill=lambda pid, sig: self.killed.append((pid, sig)))

    def test_writes_off_with_the_menu_marker_keeping_owner_and_session(self):
        self.assertEqual(self.stop(), "")
        data = json.loads((self.home / "session").read_text())
        self.assertEqual(data, {"on": False, "since": 77.0, "stopped_by": "menu",
                                "owner": self.OWNER, "session_id": "s1"})
        self.assertFalse((self.home / "paused").exists())
        self.assertFalse(vs.voice_state(self.home)["on"])

    def test_ends_the_ear_of_the_stopped_session(self):
        self.stop()
        self.assertEqual(self.killed, [(self.EAR, signal.SIGTERM)])

    def test_never_ends_a_process_that_is_not_the_ear(self):
        self.cmd = "/venv/bin/python /x/larmor/engine/larmor_engine.py"      # the engine, or a reused pid
        self.stop()
        self.assertEqual(self.killed, [])

    def test_never_ends_another_sessions_ear(self):
        self.ppid = self.OWNER + 1
        self.stop()
        self.assertEqual(self.killed, [])

    def test_no_ear_file_or_a_dead_ear_ends_nothing(self):
        (self.home / "ear.json").unlink()
        self.stop()
        self.assertEqual(self.killed, [])
        self.assertIsNone(vs._ear_pid(self.home))
        dead = subprocess.Popen(["true"])
        dead.wait()
        (self.home / "ear.json").write_text(json.dumps({"port": 1, "pid": dead.pid}))
        self.assertIsNone(vs._ear_pid(self.home))

    def test_waits_for_the_ear_to_go_by_itself_first(self):
        (self.home / "ear.json").write_text(json.dumps({"port": 1, "pid": os.getpid()}))
        naps = []

        def nap(s):
            naps.append(s)
            (self.home / "ear.json").unlink()                 # a new server shut its ear down

        vs.stop_voice(self.home, grace_s=5, sleep=nap, command_of=lambda pid: self.cmd,
                      ppid_of=lambda pid: self.ppid, kill=lambda pid, sig: self.killed.append(pid))
        self.assertEqual((len(naps), self.killed), (1, []))

    def test_a_marker_undone_by_the_servers_rewrite_is_put_back(self):
        (self.home / "ear.json").write_text(json.dumps({"port": 1, "pid": os.getpid()}))
        naps = []

        def nap(s):
            naps.append(s)
            if len(naps) == 1:                    # the server's _touch rewrote the whole file
                (self.home / "session").write_text(json.dumps({"on": True, "owner": self.OWNER, "last_listen": 9}))
            else:
                (self.home / "ear.json").unlink()  # the ear is gone

        vs.stop_voice(self.home, now=88.0, grace_s=5, sleep=nap, command_of=lambda pid: self.cmd,
                      ppid_of=lambda pid: self.ppid, kill=lambda pid, sig: self.killed.append(pid))
        data = json.loads((self.home / "session").read_text())
        self.assertEqual((data["on"], data["stopped_by"], data["owner"]), (False, "menu", self.OWNER))
        self.assertEqual(self.killed, [])

    def test_paused_is_cleared_only_after_the_ear_is_gone(self):
        (self.home / "ear.json").write_text(json.dumps({"port": 1, "pid": os.getpid()}))
        seen = []
        vs.stop_voice(self.home, grace_s=0, command_of=lambda pid: self.cmd, ppid_of=lambda pid: self.ppid,
                      kill=lambda pid, sig: self.killed.append(pid),
                      sleep=lambda s: (seen.append((self.home / "paused").exists()),
                                       (self.home / "ear.json").unlink(missing_ok=True)))
        self.assertEqual(self.killed, [os.getpid()])
        self.assertEqual(seen, [True])             # still paused while it waited for the ear
        self.assertFalse((self.home / "paused").exists())

    def test_no_shared_temp_name_is_left_behind(self):
        self.stop()
        self.assertEqual([p.name for p in self.home.glob("session*")], ["session"])

    def test_off_or_stale_is_refused_and_untouched(self):
        (self.home / "session").write_text(json.dumps({"on": False, "since": 1}))
        self.assertEqual(self.stop(), "Voice isn't on")
        self.assertEqual(self.killed, [])
        self.assertEqual(json.loads((self.home / "session").read_text()), {"on": False, "since": 1})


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


class BackgroundWorkTests(Env):
    """Claude Code's registry says "shell" (idle, a background shell running) or "busy" (turn over,
    background agents running) for sessions that are at their prompt."""

    def setUp(self):
        super().setUp()
        self.projects = Path(self.tmp.name) / "projects"      # a sibling of sessions, as under ~/.claude
        (self.projects / "-x").mkdir(parents=True)

    def transcript(self, sid, *records, raw=""):
        lines = [json.dumps(r) for r in records]
        (self.projects / "-x" / ("%s.jsonl" % sid)).write_text("\n".join(lines) + "\n" + raw)

    def status_of(self, sid="a"):
        return next(s["status"] for s in vs.live_sessions(self.dir) if s["id"] == sid)

    DONE = [{"type": "user"}, {"type": "assistant"}, {"type": "system", "subtype": "stop_hook_summary"},
            {"type": "system", "subtype": "turn_duration"}]

    def test_shell_is_idle(self):
        self.put(pid=os.getpid(), sid="a", status="shell")
        self.assertEqual(self.status_of(), "idle")

    def test_busy_with_a_finished_turn_is_idle(self):
        self.put(pid=os.getpid(), sid="a", status="busy")
        self.transcript("a", *self.DONE, {"type": "system", "subtype": "away_summary"},
                        {"type": "api-request"}, {"type": "artifact-comment-monitor"})
        self.assertEqual(self.status_of(), "idle")

    def test_busy_with_a_turn_running_stays_busy(self):
        self.put(pid=os.getpid(), sid="a", status="busy")
        for tail in ([{"type": "user"}],                                          # a prompt, or an agent's report
                     [{"type": "assistant"}, {"type": "attachment"}],             # mid-turn
                     [{"type": "system", "subtype": "stop_hook_summary"}]):      # turn ending, no duration yet
            self.transcript("a", *self.DONE, *tail)
            self.assertEqual(self.status_of(), "busy", tail)

    def test_busy_stays_busy_when_the_transcript_cannot_say(self):
        self.put(pid=os.getpid(), sid="a", status="busy")
        self.assertEqual(self.status_of(), "busy")                                # no transcript
        self.transcript("a")
        self.assertEqual(self.status_of(), "busy")                                # empty
        self.transcript("a", {"type": "mode"}, {"type": "last-prompt"})
        self.assertEqual(self.status_of(), "busy")                                # book-keeping only

    def test_waiting_for_a_dialog_is_not_made_idle(self):
        self.put(pid=os.getpid(), sid="a", status="waiting")
        self.transcript("a", *self.DONE)
        self.assertEqual(self.status_of(), "waiting")

    def test_a_long_last_record_and_a_torn_first_line_are_read(self):
        self.put(pid=os.getpid(), sid="a", status="busy")
        big = {"type": "user", "message": {"content": "x" * 300000}}
        self.transcript("a", big, *self.DONE, {"type": "api-request", "pad": "y" * 200000})
        self.assertEqual(self.status_of(), "idle")                                # found past the 64 KB first read
        self.transcript("a", *self.DONE, big)
        self.assertEqual(self.status_of(), "busy")                                # the big record is the last one

    def test_a_session_id_cannot_climb_out_of_the_projects_folder(self):
        self.assertFalse(vs.turn_ended("../x", self.projects))
        self.assertFalse(vs.turn_ended("", self.projects))

    def test_start_in_types_into_a_shell_session(self):
        self.put(pid=os.getpid(), sid="a", status="shell", name="alpha")
        it2, log = self.fake_it2([{"id": "T1", "tty": "/dev/ttys004"}])
        self.assertIsNone(vs.start_in({"id": "a"}, it2, self.dir, tty_of=lambda pid: "ttys004"))
        self.assertIn("session run /larmor --session T1", log.read_text())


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


class ResumeTests(unittest.TestCase):
    OFF = {"on": False, "session_id": None}
    S = [{"id": "a", "name": "alpha", "status": "idle"}, {"id": "b", "name": "beta", "status": "busy"},
         {"id": "c", "name": "gamma", "status": "idle"}]

    def row(self, last="c", voice=None, ready=True, it2="it2", sessions=None):
        return vs.resume_row(self.S if sessions is None else sessions,
                             {"session_id": last} if last else None, voice or self.OFF, ready, it2)

    def test_idle_last_session_is_one_click(self):
        r = self.row()
        self.assertEqual((r["title"], r["busy"], r["session"]["id"]), ("Start voice in gamma", False, "c"))

    def test_busy_last_session_waits(self):
        r = self.row(last="b")
        self.assertEqual((r["title"], r["busy"]), ("Start voice in beta when idle", True))

    def test_no_row_when_it_does_not_apply(self):
        self.assertIsNone(self.row(last=None))
        self.assertIsNone(self.row(last="gone"))
        self.assertIsNone(self.row(ready=False))
        self.assertIsNone(self.row(it2=None))
        self.assertIsNone(self.row(voice={"on": True, "session_id": "a"}))

    def test_other_sessions_exclude_the_last(self):
        out = vs.rows(self.S, {"session_id": "c"}, self.OFF, True, "it2", resume=True)
        self.assertEqual([r["title"] for r in out], ["alpha"])

    def test_only_the_last_session_idle_leaves_no_others(self):
        out = vs.rows([self.S[2]], {"session_id": "c"}, self.OFF, True, "it2", resume=True)
        self.assertEqual([(r["title"], r["enabled"]) for r in out], [(vs.NONE_OTHER, False)])

    def test_ended_last_session_is_said_and_the_idle_ones_stay(self):
        out = vs.rows(self.S, {"session_id": "zzz"}, self.OFF, True, "it2")
        self.assertEqual([r["title"] for r in out], [vs.LAST_ENDED, "alpha", "gamma"])
        self.assertFalse(out[0]["enabled"])

    def test_item_hidden_while_voice_is_on(self):
        # on with a lapsed lease is still on: voice_state no longer looks at last_listen
        self.assertIsNone(self.row(voice={"on": True, "session_id": "c", "paused": False}))

    def test_idle_notice_text(self):
        self.assertEqual(vs.idle_notice("main"), "main is idle \u2014 click to start voice")

    def test_armed_title_says_to_click_to_cancel(self):
        self.assertEqual(vs.armed_title("main"), "Starting voice in main when idle\u2026 (click to cancel)")


class PendingTests(unittest.TestCase):
    def sess(self, status):
        return [{"id": "m", "name": "main", "status": status}]

    def test_waits_while_busy_then_goes_when_idle(self):
        p = vs.Pending(self.sess("busy")[0], 100.0)
        self.assertEqual(p.tick(101.0, self.sess("busy")), "waiting")
        self.assertEqual(p.tick(150.0, self.sess("waiting")), "waiting")
        self.assertEqual(p.tick(151.0, self.sess("idle")), "go")

    def test_gives_up_after_five_minutes(self):
        p = vs.Pending(self.sess("busy")[0], 100.0)
        self.assertEqual(p.tick(100.0 + vs.WAIT_S - 1, self.sess("busy")), "waiting")
        self.assertEqual(p.tick(100.0 + vs.WAIT_S, self.sess("busy")), "timeout")

    def test_idle_at_the_deadline_still_goes(self):
        p = vs.Pending(self.sess("busy")[0], 100.0)
        self.assertEqual(p.tick(100.0 + vs.WAIT_S + 5, self.sess("idle")), "go")

    def test_session_ended_mid_wait(self):
        p = vs.Pending(self.sess("busy")[0], 100.0)
        self.assertEqual(p.tick(110.0, []), "gone")


class VoiceStateTests(Env):
    def write(self, **kw):
        (self.home / "session").write_text(json.dumps(kw))

    def test_on_needs_a_live_owner_not_a_recent_listen(self):
        now = time.time()
        self.write(on=True, owner=os.getpid(), last_listen=now, session_id="a")
        self.assertEqual(vs.voice_state(self.home, now), {"on": True, "session_id": "a", "paused": False})
        # listen() blocks for minutes: a lapsed 90 s lease is still voice on
        self.write(on=True, owner=os.getpid(), last_listen=now - 500, session_id="a")
        self.assertTrue(vs.voice_state(self.home, now)["on"])
        self.write(on=True, owner=2 ** 22 + 12345, last_listen=now, session_id="a")
        self.assertFalse(vs.voice_state(self.home, now)["on"])
        self.write(on=False)
        self.assertFalse(vs.voice_state(self.home, now)["on"])

    def test_paused_file_is_reported(self):
        self.write(on=True, owner=os.getpid(), session_id="a")
        (self.home / "paused").write_text("")
        self.assertTrue(vs.voice_state(self.home)["paused"])
        out = vs.rows([{"id": "a", "name": "alpha", "status": "idle"}], None,
                      vs.voice_state(self.home), True, "it2")
        self.assertEqual(out[0]["title"], "Voice is already on in alpha (paused)")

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


class EngineReadyTests(unittest.TestCase):
    def test_a_port_nothing_listens_on_is_not_ready(self):
        self.assertFalse(vs.engine_ready(port=9))


if __name__ == "__main__":
    unittest.main()
