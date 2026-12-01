"""MCP server side of replies: speak() statuses in spoken.jsonl, the session file, the idle and
silence auto-offs. Larmor's Python only (the server needs mcp, the ear numpy).

speak() runs for real against the real ear Control and Mouth, with a fake sink for the
Mac and a fake engine, so the whole status sequence is the real one. The
server module is imported with HOME pointed at a temp dir, so ~/.larmor is never touched.
"""
import json
import os
import shutil
import socket
import sys
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from server_home import HOME_DIR as _HOME_DIR, temp_home  # noqa: E402

try:
    with temp_home():                       # larmor_server reads ~/.larmor at import
        import larmor_ear as ear
        import larmor_server as srv
except Exception as exc:  # noqa: BLE001
    srv = ear = None
    SKIP = "needs Larmor's Python with mcp: %s" % exc
else:
    SKIP = ""

import larmor_common as lc  # noqa: E402
from fake_engine import FakeEngine, ThreadedEngine  # noqa: E402
from test_ear_replies import FakeAudio, FakeSink  # noqa: E402


class FakeProc:
    def poll(self):
        return None


def use_fake_engine(case):
    """Point the server at a fake engine for the test, so nothing reaches the real one."""
    engine_srv = ThreadedEngine(FakeEngine(seconds=0.3))
    saved = srv.ENGINE
    srv.ENGINE = engine_srv.url
    case.addCleanup(lambda: (setattr(srv, "ENGINE", saved), engine_srv.close()))


@unittest.skipIf(srv is None, SKIP)
class SpeakTests(unittest.TestCase):
    def setUp(self):
        self.home = srv.HOME
        self.assertTrue(str(self.home).startswith(_HOME_DIR))
        for p in self.home.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        srv.TURNS.touch()
        srv._state.update(cursor=None, buffered=[], was_away=False)
        self.engine = FakeEngine(seconds=0.3)
        self.engine_srv = ThreadedEngine(self.engine)
        self.addCleanup(self.engine_srv.close)
        saved = (srv.ENGINE, srv._ear["proc"], ear.ENGINE, ear.PAUSED, ear.OUT,
                 ear.Control.mouth, ear.Control.audio)
        self.addCleanup(self._restore, saved)
        srv.ENGINE = ear.ENGINE = self.engine_srv.url
        ear.PAUSED, ear.OUT = srv.PAUSED, srv.TURNS
        srv._ear["proc"] = FakeProc()
        lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER, "session_id": "s1",
                                    "project": "ClariFi", "last_listen": time.time()})
        # the real ear's Control and Mouth, playing into a fake sink
        self.audio = FakeAudio()
        self.mac = FakeSink(rate=24000)                    # records what the Mac would play
        self.audio.ref_rate, self.audio.play, self.audio.flush = 24000, self.mac.play, self.mac.flush
        self.mouth = ear.Mouth(self.audio, self.home)
        ear.Control.mouth, ear.Control.audio = self.mouth, self.audio
        self.ear_srv = ThreadingHTTPServer(("127.0.0.1", 0), ear.Control)
        threading.Thread(target=self.ear_srv.serve_forever, daemon=True).start()
        self.addCleanup(self.ear_srv.server_close)
        self.addCleanup(self.ear_srv.shutdown)
        lc.write_json(lc.ear_info_path(srv.HOME), {"port": self.ear_srv.server_address[1], "pid": 1})

    @staticmethod
    def _restore(saved):
        (srv.ENGINE, srv._ear["proc"], ear.ENGINE, ear.PAUSED, ear.OUT,
         ear.Control.mouth, ear.Control.audio) = saved

    def statuses(self):
        recs = lc.read_jsonl(lc.spoken_log_path(self.home))
        return [(r["id"], r["status"]) for r in recs], recs

    def wait_status(self, status, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            seq, recs = self.statuses()
            if seq and seq[-1][1] == status:
                return seq, recs
            time.sleep(0.02)
        self.fail("no %s in %r" % (status, self.statuses()[0]))

    def test_spoken_sequence(self):
        out = srv.speak("Hello there. All done.")
        self.assertTrue(out.startswith("queued"), out)
        seq, recs = self.wait_status(lc.ST_SPOKEN)
        msg_id = seq[0][0]
        self.assertEqual(seq, [(msg_id, lc.ST_QUEUED), (msg_id, lc.ST_SPOKEN)])
        self.assertEqual(recs[0]["wall"], recs[1]["wall"])
        self.assertEqual((recs[1]["session_id"], recs[1]["project"]), ("s1", "ClariFi"))
        self.assertEqual(set(recs[1]), {"id", "wall", "text", "session_id", "project", "status"})
        self.assertGreater(self.mac.samples(), 0)

    def test_cut_off_sequence(self):
        self.engine.seconds, self.engine.pace_s = 1.0, 0.05
        srv.speak("A long line that gets cut off.")
        time.sleep(0.3)
        self.mouth.stop()
        seq, recs = self.wait_status(lc.ST_CUT_OFF)
        self.assertEqual([s for _, s in seq], [lc.ST_QUEUED, lc.ST_CUT_OFF])

    def test_paused_and_loading_are_recorded_not_spoken(self):
        srv.PAUSED.write_text("")
        self.assertEqual(srv.speak("Hi."), srv.PAUSED_NOTE)
        srv.PAUSED.unlink()
        self.engine.state = "loading"
        self.assertIn("voice loading", srv.speak("Hi again."))
        seq, _ = self.statuses()
        self.assertEqual([s for _, s in seq], [lc.ST_NOT_SPOKEN_PAUSED, lc.ST_NOT_SPOKEN_LOADING])
        self.assertNotEqual(seq[0][0], seq[1][0])

    # ---- the session file is replaced whole, and only its owner ends it ----
    def test_session_writes_go_through_os_replace(self):
        srv._ear["proc"] = None
        with mock.patch.object(srv, "_wait_quiet", lambda s: None), \
             mock.patch.object(srv, "_start_ear", lambda: None), \
             mock.patch.object(srv, "_idle_watch", lambda: None), \
             mock.patch.object(srv.requests, "get") as get:
            get.return_value.json.return_value = {"state": "ready"}
            for name, call in (("start_voice", srv.start_voice), ("end_voice", srv.end_voice),
                               ("_auto_off", lambda: srv._auto_off("test"))):
                lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
                real = os.replace
                with mock.patch.object(srv.os, "replace", wraps=real) as rep:
                    call()
                self.assertIn(srv.SESSION, [c.args[1] for c in rep.call_args_list], name)
        self.assertEqual([p.name for p in srv.SESSION.parent.glob("session.*.tmp")], [])

    def test_end_voice_from_a_non_owner_leaves_the_live_owners_session_on(self):
        srv._ear["proc"] = None
        owner = os.getppid()                      # another live process
        lc.write_json(srv.SESSION, {"on": True, "owner": owner, "last_listen": time.time()})
        with mock.patch.object(srv, "_wait_quiet", lambda s: None):
            srv.end_voice()
        data = srv._read_session()
        self.assertEqual((data["on"], data["owner"]), (True, owner))

    def test_end_voice_from_a_non_owner_ignores_the_owners_idle_lease(self):
        srv._ear["proc"] = None
        owner = os.getppid()                      # another live process, idle past the lease
        lc.write_json(srv.SESSION, {"on": True, "owner": owner,
                                    "last_listen": time.time() - srv.LEASE_S - 60})
        srv.PAUSED.write_text("")
        with mock.patch.object(srv, "_wait_quiet", lambda s: None):
            self.assertIn("left ON", srv.end_voice())
        data = srv._read_session()
        self.assertEqual((data["on"], data["owner"]), (True, owner))
        self.assertTrue(srv.PAUSED.exists())

    def test_end_voice_waits_past_the_ear_hold_cap_for_a_speaking_ear(self):
        self.assertGreaterEqual(srv.END_DRAIN_S, ear.HOLD_MAX_S + 5)
        now = [1000.0]
        polls = []

        def sleep(s):
            now[0] += s

        class Speaking:
            def json(self):
                polls.append(now[0])
                return {"speaking": True}

        with mock.patch.object(srv.time, "time", lambda: now[0]), \
                mock.patch.object(srv.time, "sleep", sleep), \
                mock.patch.object(srv, "_ear_alive", lambda: True), \
                mock.patch.object(srv, "_ear_port", lambda: 1), \
                mock.patch.object(srv.requests, "get", lambda *a, **k: Speaking()), \
                mock.patch.object(srv, "_stop_ear"):
            srv.end_voice()
        self.assertGreater(polls[-1] - polls[0], ear.HOLD_MAX_S)

    def test_speak_says_speak_failed_on_a_non_json_reply(self):
        resp = mock.Mock()
        resp.json.side_effect = ValueError("not json")
        with mock.patch.object(srv.requests, "post", return_value=resp):
            self.assertTrue(srv.speak("Hello.").startswith("speak failed"))
    # ---- he is talking: speak refuses, listen joins late fragments ----
    def write_turn(self, text, wall):
        if srv._state["cursor"] is None:
            srv._skip_turns()
        with open(srv.TURNS, "a") as f:
            f.write(json.dumps({"type": "turn", "text": text, "wall_clock": wall}) + "\n")

    def test_speak_refuses_while_he_is_talking_and_queues_nothing(self):
        with mock.patch.object(srv, "_user_speaking", lambda *a: True):
            out = srv.speak("Hello there.")
        self.assertIn("he is talking", out)
        self.assertIn("listen(timeout_s=5)", out)
        self.assertEqual(self.engine.texts, [])
        self.assertEqual(self.statuses()[0], [])

    def test_speak_queues_when_state_says_not_talking_or_is_unreachable(self):
        with mock.patch.object(srv, "_user_speaking", lambda *a: False):
            self.assertTrue(srv.speak("Hello.").startswith("queued"))
        with mock.patch.object(srv.requests, "get", side_effect=OSError("down")):
            self.assertFalse(srv._user_speaking())

    def test_user_speaking_reads_state(self):
        with mock.patch.object(srv.requests, "get") as get:
            get.return_value.json.return_value = {"user_speaking": True}
            self.assertTrue(srv._user_speaking())
            get.return_value.json.return_value = {}
            self.assertFalse(srv._user_speaking())

    def test_listen_joins_late_fragments_while_he_talks(self):
        now = time.time()
        self.write_turn("Okay, I think I gave", now - 1)
        calls = [0]

        def talking():
            calls[0] += 1
            if calls[0] == 3:
                self.write_turn("you the whole picture.", now)
            return calls[0] < 5

        with mock.patch.object(srv, "_user_speaking", talking):
            out = srv.listen(timeout_s=5)
        self.assertEqual(out, "Okay, I think I gave\nyou the whole picture.")
        self.assertEqual(srv._delivered(), now)

    def test_listen_join_stops_at_the_cap(self):
        self.write_turn("Still going", time.time())
        t0 = time.time()
        with mock.patch.object(srv, "_user_speaking", lambda *a: True), \
                mock.patch.object(srv, "LISTEN_JOIN_MAX_S", 0.3):
            out = srv.listen(timeout_s=5)
        self.assertEqual(out, "Still going")
        self.assertLess(time.time() - t0, 3)
        self.assertGreaterEqual(srv.LISTEN_JOIN_MAX_S, 65.0)

    def test_listen_returns_the_fragment_written_just_before_the_flag_clears(self):
        now = time.time()
        self.write_turn("Okay, I think I gave", now - 1)
        calls = [0]

        def talking(*a):
            calls[0] += 1
            if calls[0] == 2:                    # last fragment lands, then the flag clears
                self.write_turn("you the whole picture.", now)
                return False
            return True

        with mock.patch.object(srv, "_user_speaking", talking):
            out = srv.listen(timeout_s=5)
        self.assertEqual(out, "Okay, I think I gave\nyou the whole picture.")

    def test_listen_keeps_waiting_while_a_segment_is_open(self):
        t0 = time.time()
        with mock.patch.object(srv, "_user_speaking", lambda *a: time.time() - t0 < 1.0):
            out = srv.listen(timeout_s=0.2)
            self.assertEqual(out, "(silence)")
        self.assertGreaterEqual(time.time() - t0, 1.0)

    def test_listen_open_segment_wait_is_capped(self):
        t0 = time.time()
        with mock.patch.object(srv, "_user_speaking", lambda *a: True), \
                mock.patch.object(srv, "LISTEN_JOIN_MAX_S", 0.5):
            self.assertEqual(srv.listen(timeout_s=0.1), "(silence)")
        self.assertLess(time.time() - t0, 3)

    def test_speak_stops_refusing_once_the_segment_is_older_than_the_hold_cap(self):
        def state(since):
            return mock.Mock(json=lambda: {"user_speaking": True, "user_speaking_since": since,
                                           "audio": "up"})
        with mock.patch.object(srv.requests, "get", return_value=state(time.time() - 5)):
            self.assertTrue(srv._user_speaking(srv.USER_HOLD_MAX_S))
        with mock.patch.object(srv.requests, "get",
                               return_value=state(time.time() - srv.USER_HOLD_MAX_S - 1)):
            self.assertFalse(srv._user_speaking(srv.USER_HOLD_MAX_S))
            self.assertTrue(srv.speak("Hello.").startswith("queued"))

    def test_a_fragment_after_a_refusal_arrives_once(self):
        with mock.patch.object(srv, "_user_speaking", lambda *a: True):
            self.write_turn("and another thing", time.time())
            out = srv.speak("Hello.")
            self.assertIn('"and another thing"', out)
            self.assertEqual(srv.listen(timeout_s=0.1), "(silence)")


class StoppableProc:
    def __init__(self):
        self.stopped = False

    def poll(self):
        return 0 if self.stopped else None

    def terminate(self):
        self.stopped = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.stopped = True


@unittest.skipIf(srv is None, SKIP)
class MenuStopTests(unittest.TestCase):
    """The menu bar's Stop voice marks the session file off (app/voice_start.stop_voice); this
    server lets go of the mic and tells the agent. end_voice and the auto-offs write no owner."""

    def setUp(self):
        use_fake_engine(self)
        saved = (srv._ear["proc"], dict(srv._calls))
        self.addCleanup(lambda: (srv._ear.update(proc=saved[0]), srv._calls.update(saved[1])))
        self.proc = srv._ear["proc"] = StoppableProc()
        srv._calls["off_why"] = None
        srv._menu_check["at"] = 0.0

    def mark(self, **kw):
        data = {"on": False, "since": time.time(), "stopped_by": "menu", "owner": srv.OWNER, "session_id": "s1"}
        data.update(kw)
        lc.write_json(srv.SESSION, data)

    def test_marker_ends_the_ear_and_the_agent_is_told_by_listen_and_speak(self):
        self.mark()
        self.assertTrue(srv._check_menu_stop())
        self.assertTrue(self.proc.stopped)
        self.assertIn("stopped voice from the menu", srv._calls["off_why"])
        self.assertIn("switched itself off", srv.listen(0.1))
        self.assertIn("switched itself off", srv.speak("hello"))
        self.assertFalse(srv._check_menu_stop())                   # once

    def test_listen_notices_it_by_itself(self):
        self.mark()
        out = srv.listen(5.0)
        self.assertIn("stopped voice from the menu", out)
        self.assertTrue(self.proc.stopped)

    def test_the_listen_poll_notices_a_stop_that_comes_mid_listen(self):
        lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER, "session_id": "s1"})
        with mock.patch.object(srv, "_ear_audio_up", lambda s: True), \
                mock.patch.object(srv, "_loading", lambda: False):
            threading.Timer(0.3, self.mark).start()
            t0 = time.time()
            out = srv.listen(5.0)
        self.assertIn("stopped voice from the menu", out)
        self.assertLess(time.time() - t0, 3.0)

    def test_idle_watch_picks_the_marker_up_while_the_agent_works(self):
        self.mark()
        watch = threading.Thread(target=srv._idle_watch, daemon=True)
        watch.start()
        watch.join(5)
        self.assertFalse(watch.is_alive())
        self.assertTrue(self.proc.stopped)

    def test_touch_does_not_undo_a_stop_that_landed_after_its_read(self):
        lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER, "session_id": "s1"})
        real_read = srv._read_session
        calls = []

        def read():
            out = real_read()
            calls.append(1)
            if len(calls) == 1:                    # the first read is _touch's; the Stop lands after it
                self.mark()
            return out

        with mock.patch.object(srv, "_read_session", read):
            srv._touch("last_listen")
        data = real_read()
        self.assertEqual((data["on"], data.get("stopped_by")), (False, "menu"))
        self.assertEqual([p.name for p in srv.SESSION.parent.glob("session.*.tmp")], [])

    def test_touch_still_stamps_a_live_session(self):
        lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        srv._touch("last_listen")
        self.assertGreater(srv._read_session()["last_listen"], 0)

    def test_end_voice_and_auto_off_clear_a_pause(self):
        lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        srv.PAUSED.touch()
        srv._auto_off("test")
        self.assertFalse(srv.PAUSED.exists())
        srv.PAUSED.touch()
        with mock.patch.object(srv, "_wait_quiet", lambda s: None):
            srv.end_voice()
        self.assertFalse(srv.PAUSED.exists())

    def test_end_voice_style_off_and_other_owners_do_not_match(self):
        lc.write_json(srv.SESSION, {"on": False, "since": time.time()})        # end_voice
        self.assertFalse(srv._check_menu_stop())
        self.mark(owner=srv.OWNER + 1)                                          # another session's server
        self.assertFalse(srv._check_menu_stop())
        self.mark(on=True)                                                      # not off
        self.assertFalse(srv._check_menu_stop())
        self.assertFalse(self.proc.stopped)


@unittest.skipIf(srv is None, SKIP)
class PauseIdleTests(unittest.TestCase):
    """A paused session is quiet by design: the idle watch must not end voice (which removes the
    pause) however long the pause lasts, and the resume gets a fresh clock."""

    def setUp(self):
        saved = dict(srv._calls)
        self.addCleanup(lambda: srv._calls.update(saved))
        self.addCleanup(lambda: srv.PAUSED.unlink(missing_ok=True))
        srv.PAUSED.unlink(missing_ok=True)
        srv._calls.update(in_flight=0, last=time.time() - 2 * srv.IDLE_OFF_S, heard=time.time() - 2 * srv.SILENCE_OFF_S)

    def test_quiet_past_the_limit_ends_voice_when_not_paused(self):
        self.assertTrue(srv._idle_due())

    def test_a_pause_is_not_idleness_and_restarts_the_clocks(self):
        srv.PAUSED.touch()
        self.assertFalse(srv._idle_due())
        self.assertLess(time.time() - srv._calls["last"], 5)
        self.assertLess(time.time() - srv._calls["heard"], 5)
        srv.PAUSED.unlink()
        self.assertFalse(srv._idle_due())                       # resumed: a fresh IDLE_OFF_S, not an instant off
        srv._calls["last"] -= srv.IDLE_OFF_S + 1
        self.assertTrue(srv._idle_due())

    def test_a_call_in_flight_is_never_idle(self):
        srv._calls["in_flight"] = 1
        self.assertFalse(srv._idle_due())

    def test_clearing_a_pause_says_which_path_did_it(self):
        srv.PAUSED.touch()
        before = len(lc.read_jsonl(srv.METRICS))
        lc.clear_pause(srv.HOME, "start_voice")
        lc.clear_pause(srv.HOME, "start_voice")                  # nothing left to clear: no second line
        logged = lc.read_jsonl(srv.METRICS)[before:]
        self.assertEqual([(r["kind"], r["by"]) for r in logged], [("pause_cleared", "start_voice")])
        self.assertFalse(srv.PAUSED.exists())

    def test_menu_stop_and_idle_auto_off_are_told_apart(self):
        lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        for why, want in (("idle", "auto_off"), (None, "menu_stop")):
            srv.PAUSED.touch()
            before = len(lc.read_jsonl(srv.METRICS))
            with mock.patch.object(srv, "_stop_ear"):
                if why:
                    srv._auto_off(why)
                else:
                    srv._auto_off("the user stopped voice from the menu", "menu_stop")
            logged = lc.read_jsonl(srv.METRICS)[before:]
            self.assertIn(("pause_cleared", want), [(r["kind"], r.get("by")) for r in logged])
            lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})


@unittest.skipIf(srv is None, SKIP)
class SilenceTests(unittest.TestCase):
    """The 20-minute silence auto-off fires from listen() once nobody has spoken."""

    def setUp(self):
        use_fake_engine(self)
        saved = (srv._ear["proc"], dict(srv._calls))
        self.addCleanup(lambda: (srv._ear.update(proc=saved[0]), srv._calls.update(saved[1])))
        self.addCleanup(lambda: srv.DELIVERED.unlink(missing_ok=True))
        lc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        srv.TURNS.touch()
        srv._state.update(cursor=None, buffered=[], was_away=False)
        self.proc = srv._ear["proc"] = StoppableProc()
        old = time.time() - 2 * srv.SILENCE_OFF_S
        srv._calls.update(off_why=None, in_flight=0, last=time.time(), heard=old)
        srv.DELIVERED.write_text(repr(old))

    def test_listen_after_a_long_silence_ends_voice(self):
        with mock.patch.object(srv, "_ear_audio_up", return_value=True), mock.patch.object(srv, "_metric"):
            self.assertIn("switched itself off", srv._listen(0))
        self.assertTrue(self.proc.stopped)

    def test_listen_after_a_recent_turn_stays_on(self):
        srv._calls["heard"] = time.time()
        with mock.patch.object(srv, "_ear_audio_up", return_value=True):
            self.assertEqual(srv._listen(0), "(silence)")
        self.assertFalse(self.proc.stopped)
        self.assertTrue(srv._read_session()["on"])


if __name__ == "__main__":
    unittest.main()
