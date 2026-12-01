"""MCP server side of replies: speak() statuses in spoken.jsonl and its away notes, and
set_away(). Larmor's Python 3.12 only (the server needs mcp, the ear numpy).

speak() runs for real against the real ear Control and Mouth, with fake sinks for the
Mac and the phone and a fake engine, so the whole status sequence is the real one. The
server module is imported with HOME pointed at a temp dir, so ~/.larmor is never touched.
"""
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

_HOME_DIR = tempfile.mkdtemp(prefix="larmor-server-test-")
_saved_home = os.environ.get("HOME")
os.environ["HOME"] = _HOME_DIR              # larmor_server reads ~/.larmor at import
try:
    import larmor_ear as ear
    import larmor_server as srv
except Exception as exc:  # noqa: BLE001
    srv = ear = None
    SKIP = "needs Larmor's Python 3.12 with mcp: %s" % exc
else:
    SKIP = ""
finally:
    os.environ["HOME"] = _saved_home or ""

import phone_contracts as pc  # noqa: E402
from fake_engine import FakeEngine, ThreadedEngine  # noqa: E402
from test_ear_replies import FakeAudio, FakePhone, FakeSink  # noqa: E402


def tearDownModule():
    shutil.rmtree(_HOME_DIR, ignore_errors=True)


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
        saved = (srv.ENGINE, srv._ear["proc"], ear.ENGINE, ear.PAUSED, ear.OUT, ear.ROUTER,
                 ear.Control.mouth, ear.Control.audio)
        self.addCleanup(self._restore, saved)
        srv.ENGINE = ear.ENGINE = self.engine_srv.url
        ear.PAUSED, ear.OUT = srv.PAUSED, srv.TURNS
        srv._ear["proc"] = FakeProc()
        pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER, "session_id": "s1",
                                    "project": "ClariFi", "last_listen": time.time()})
        # the real ear's Control and Mouth, playing into fake sinks
        self.audio, self.phone = FakeAudio(), FakePhone(connected=False)
        self.mac = FakeSink(rate=24000, phone=False)       # records what the Mac would play
        self.audio.ref_rate, self.audio.play, self.audio.flush = 24000, self.mac.play, self.mac.flush
        self.mouth = ear.Mouth(self.audio, self.home)
        ear.Control.mouth, ear.Control.audio = self.mouth, self.audio
        ear.ROUTER = ear.Router(self.audio, self.phone, self.home)
        self.ear_srv = ThreadingHTTPServer(("127.0.0.1", 0), ear.Control)
        threading.Thread(target=self.ear_srv.serve_forever, daemon=True).start()
        self.addCleanup(self.ear_srv.server_close)
        self.addCleanup(self.ear_srv.shutdown)
        pc.write_json(pc.ear_info_path(srv.HOME), {"port": self.ear_srv.server_address[1], "pid": 1})
        # Away's phone-bridge checks: ready, and a bridge that answers at once, unless a test says
        saved_bridge = (srv.bridge_auto.readiness, srv._wait_bridge, srv.AWAY_BRIDGE_WAIT_S)
        self.addCleanup(self._restore_bridge, saved_bridge)
        self.real_wait_bridge = saved_bridge[1]
        srv.bridge_auto.readiness = lambda base: (True, "")
        srv._wait_bridge = lambda max_s: True

    @staticmethod
    def _restore(saved):
        (srv.ENGINE, srv._ear["proc"], ear.ENGINE, ear.PAUSED, ear.OUT, ear.ROUTER,
         ear.Control.mouth, ear.Control.audio) = saved

    @staticmethod
    def _restore_bridge(saved):
        srv.bridge_auto.readiness, srv._wait_bridge, srv.AWAY_BRIDGE_WAIT_S = saved

    def statuses(self):
        recs = pc.read_jsonl(pc.spoken_log_path(self.home))
        return [(r["id"], r["status"]) for r in recs], recs

    def wait_status(self, status, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end:
            seq, recs = self.statuses()
            if seq and seq[-1][1] == status:
                return seq, recs
            time.sleep(0.02)
        self.fail("no %s in %r" % (status, self.statuses()[0]))

    def away(self, on=True):
        if on:
            pc.write_json(pc.away_path(self.home), pc.away_record(True))
        else:
            pc.away_path(self.home).unlink()
        time.sleep(0.12)

    def test_spoken_sequence(self):
        out = srv.speak("Hello there. All done.")
        self.assertTrue(out.startswith("queued"), out)
        self.assertNotIn("away", out)
        seq, recs = self.wait_status(pc.ST_SPOKEN)
        msg_id = seq[0][0]
        self.assertEqual(seq, [(msg_id, pc.ST_QUEUED), (msg_id, pc.ST_SPOKEN)])
        self.assertEqual(recs[0]["wall"], recs[1]["wall"])
        self.assertEqual((recs[1]["session_id"], recs[1]["project"]), ("s1", "ClariFi"))
        self.assertEqual((recs[1]["audio"], recs[1]["complete"]), (msg_id + ".pcm", True))
        self.assertGreater(self.mac.samples(), 0)

    def test_cut_off_sequence(self):
        self.engine.seconds, self.engine.pace_s = 1.0, 0.05
        srv.speak("A long line that gets cut off.")
        time.sleep(0.3)
        self.mouth.stop()
        seq, recs = self.wait_status(pc.ST_CUT_OFF)
        self.assertEqual([s for _, s in seq], [pc.ST_QUEUED, pc.ST_CUT_OFF])
        self.assertFalse(recs[-1]["complete"])

    def test_paused_and_loading_are_recorded_not_spoken(self):
        srv.PAUSED.write_text("")
        self.assertEqual(srv.speak("Hi."), srv.PAUSED_NOTE)
        srv.PAUSED.unlink()
        self.engine.state = "loading"
        self.assertIn("voice loading", srv.speak("Hi again."))
        seq, _ = self.statuses()
        self.assertEqual([s for _, s in seq], [pc.ST_NOT_SPOKEN_PAUSED, pc.ST_NOT_SPOKEN_LOADING])
        self.assertNotEqual(seq[0][0], seq[1][0])

    def test_away_with_the_phone_disconnected(self):
        self.away()
        self.audio.state = "away"                 # the ear released the Mac audio
        out = srv.speak("Are you there?")
        self.assertTrue(out.startswith(srv.AWAY_NOT_CONNECTED_NOTE), out)
        seq, _ = self.statuses()
        self.assertEqual([s for _, s in seq], [pc.ST_QUEUED, pc.ST_NOT_SPOKEN_AWAY])
        self.assertEqual(self.mac.samples(), 0)

    def test_away_with_a_hidden_phone_page_saves_notifies_and_plays_nothing(self):
        self.pair()
        # The bridge reports a hidden (locked) page as "not connected", so the ear refuses.
        self.away()
        self.audio.state = "away"
        self.phone.connected = False
        out = srv.speak("Are you still there?")
        self.assertTrue(out.startswith(srv.AWAY_NOT_CONNECTED_NOTE), out)
        seq, _ = self.statuses()
        self.assertEqual([s for _, s in seq], [pc.ST_QUEUED, pc.ST_NOT_SPOKEN_AWAY])
        self.assertEqual((self.phone.samples(), self.mac.samples()), (0, 0))
        events = pc.read_jsonl(pc.notify_log_path(self.home))
        self.assertEqual(events[-1]["kind"], "speak")
        self.assertEqual(events[-1]["msg_id"], seq[0][0])

    def test_away_with_the_phone_connected(self):
        self.away()
        self.audio.state = "away"
        self.phone.connected = True
        out = srv.speak("On your phone now.")
        self.assertIn("; " + srv.AWAY_SENT_NOTE, out)
        self.wait_status(pc.ST_SPOKEN)
        self.assertGreater(self.phone.samples(), 0)
        self.assertEqual(self.mac.samples(), 0)

    def test_reply_where_asked_has_no_away_note(self):
        self.phone.connected = True
        ear.emit({"type": "turn", "channel": "phone", "text": "hi", "wall_clock": 1.0})
        out = srv.speak("Back to you.")
        self.assertNotIn("away", out)
        self.wait_status(pc.ST_SPOKEN)
        self.assertGreater(self.phone.samples(), 0)

    def test_set_away_refuses_without_a_paired_phone(self):
        self.assertEqual(srv.set_away(True), srv.AWAY_UNPAIRED_NOTE)
        self.assertFalse(pc.away_path(self.home).exists())

    def test_set_away_waits_for_the_line_then_switches_and_back(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.home)
        self.phone.connected = True
        self.engine.seconds = 0.8
        srv.speak("Okay, I'll talk to you on your phone.")
        time.sleep(0.1)
        out = srv.set_away(True)
        self.assertIn("away mode ON", out)
        self.assertNotIn("isn't connected", out)
        seq, _ = self.statuses()
        self.assertEqual(seq[-1][1], pc.ST_SPOKEN, "the confirmation finished before the switch")
        self.assertGreater(self.mac.samples(), 0)
        rec = pc.read_json(pc.away_path(self.home))
        self.assertEqual((rec["on"], rec["by"]), (True, "voice"))
        self.assertIn("away mode OFF", srv.set_away(False))
        self.assertFalse(pc.away_path(self.home).exists())

    def test_set_away_off_plays_the_welcome_back_on_the_mac(self):
        """After a phone turn the route is the phone; ending Away moves it to the Mac at once,
        so the line spoken right after set_away(False) plays on the Mac."""
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.home)
        self.phone.connected = True
        pc.write_json(pc.away_path(self.home), pc.away_record(True, keep_mac_mic=True))
        time.sleep(0.12)
        self.assertTrue(ear.ROUTER.away_on())   # the ear's main loop has seen Away start
        ear.emit({"type": "turn", "channel": pc.TURN_CHANNEL, "text": "I'm back",
                  "wall_clock": time.time()})
        self.assertEqual(pc.read_route(self.home), pc.ROUTE_PHONE)
        self.assertIn("away mode OFF", srv.set_away(False))
        self.assertEqual(pc.read_route(self.home), pc.ROUTE_MAC)
        out = srv.speak("Welcome back.")
        self.assertTrue(out.startswith("queued"), out)
        self.assertNotIn("away", out)
        self.wait_status(pc.ST_SPOKEN)
        self.assertGreater(self.mac.samples(), 0)
        self.assertEqual(self.phone.samples(), 0)

    def test_set_away_refuses_when_the_phone_could_not_reach_the_mac(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.home)
        srv.bridge_auto.readiness = lambda base: (False, "The Mac isn't on the phone's network.")
        out = srv.set_away(True)
        self.assertIn("not switched", out)
        self.assertIn("isn't on the phone's network", out)
        self.assertFalse(pc.away_path(self.home).exists())

    def test_set_away_waits_for_the_bridge_the_menu_bar_starts(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.home)
        self.phone.connected = True
        srv._wait_bridge = self.real_wait_bridge
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        pc.write_json(pc.config_path(self.home), {"sink_port": port})
        listener = socket.socket()
        self.addCleanup(listener.close)

        def menu_bar_starts_it():
            time.sleep(0.5)
            listener.bind(("127.0.0.1", port))
            listener.listen()

        threading.Thread(target=menu_bar_starts_it, daemon=True).start()
        started = time.time()
        out = srv.set_away(True)
        self.assertIn("away mode ON", out)
        self.assertNotIn("didn't start", out)
        self.assertGreater(time.time() - started, 0.4)

    def test_set_away_says_when_no_bridge_starts_and_stays_away(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.home)
        srv._wait_bridge = self.real_wait_bridge
        srv.AWAY_BRIDGE_WAIT_S = 0.3
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            pc.write_json(pc.config_path(self.home), {"sink_port": probe.getsockname()[1]})
        out = srv.set_away(True)
        self.assertIn("away mode ON", out)
        self.assertIn("phone bridge didn't start", out)
        self.assertTrue(pc.away_path(self.home).exists())

    def test_set_away_says_when_the_phone_page_is_closed(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.home)
        self.assertIn("isn't connected", srv.set_away(True))

    # ---- ending voice turns Away off ----
    def test_end_voice_turns_away_off(self):
        srv._ear["proc"] = None                   # nothing for _stop_ear to terminate
        self.away()
        self.assertIn("voice mode OFF", srv.end_voice())
        self.assertFalse(pc.away_path(self.home).exists())

    def test_auto_off_turns_away_off(self):
        srv._ear["proc"] = None
        self.away()
        srv.SESSION.write_text(json.dumps({"on": True, "owner": srv.OWNER}))
        srv._auto_off("test")
        self.assertFalse(pc.away_path(self.home).exists())

    def test_end_voice_clears_away_after_the_ear_stops(self):
        seen = []
        self.away()
        with mock.patch.object(srv, "_stop_ear", lambda: seen.append(pc.away_path(self.home).exists())):
            srv.end_voice()
        self.assertEqual(seen, [True])            # still set while the ear stops
        self.assertFalse(pc.away_path(self.home).exists())

    def test_auto_off_clears_away_after_the_ear_stops(self):
        seen = []
        self.away()
        srv.SESSION.write_text(json.dumps({"on": True, "owner": srv.OWNER}))
        with mock.patch.object(srv, "_stop_ear", lambda: seen.append(pc.away_path(self.home).exists())):
            srv._auto_off("test")
        self.assertEqual(seen, [True])
        self.assertFalse(pc.away_path(self.home).exists())

    def test_auto_off_leaves_away_to_the_session_that_took_over(self):
        srv._ear["proc"] = None
        self.away()
        srv.SESSION.write_text(json.dumps({"on": True, "owner": srv.OWNER + 1}))
        srv._auto_off("test")
        self.assertTrue(pc.away_path(self.home).exists())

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
                pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
                real = os.replace
                with mock.patch.object(srv.os, "replace", wraps=real) as rep:
                    call()
                self.assertIn(srv.SESSION, [c.args[1] for c in rep.call_args_list], name)
        self.assertEqual([p.name for p in srv.SESSION.parent.glob("session.*.tmp")], [])

    def test_end_voice_from_a_non_owner_leaves_the_live_owners_session_on(self):
        srv._ear["proc"] = None
        owner = os.getppid()                      # another live process
        pc.write_json(srv.SESSION, {"on": True, "owner": owner, "last_listen": time.time()})
        self.away()
        with mock.patch.object(srv, "_wait_quiet", lambda s: None):
            srv.end_voice()
        data = srv._read_session()
        self.assertEqual((data["on"], data["owner"]), (True, owner))
        self.assertTrue(pc.away_path(self.home).exists())

    def test_end_voice_from_a_non_owner_ignores_the_owners_idle_lease(self):
        srv._ear["proc"] = None
        owner = os.getppid()                      # another live process, idle past the lease
        pc.write_json(srv.SESSION, {"on": True, "owner": owner,
                                    "last_listen": time.time() - srv.LEASE_S - 60})
        self.away()
        srv.PAUSED.write_text("")
        with mock.patch.object(srv, "_wait_quiet", lambda s: None):
            self.assertIn("left ON", srv.end_voice())
        data = srv._read_session()
        self.assertEqual((data["on"], data["owner"]), (True, owner))
        self.assertTrue(srv.PAUSED.exists())
        self.assertTrue(pc.away_path(self.home).exists())

    def test_speak_says_speak_failed_on_a_non_json_reply(self):
        resp = mock.Mock()
        resp.json.side_effect = ValueError("not json")
        with mock.patch.object(srv.requests, "post", return_value=resp):
            self.assertTrue(srv.speak("Hello.").startswith("speak failed"))

    # ---- notify.jsonl (stage C): the server only appends, the bridge decides ----
    def notify_lines(self):
        return pc.read_jsonl(pc.notify_log_path(self.home))

    def pair(self):
        pc.save_secrets({**pc.load_secrets(self.home), "token_hash": "h"}, self.home)

    def test_notify_event_appends_a_contract_line(self):
        self.pair()
        srv._notify_event("waiting")
        srv._notify_event("speak", msg_id="m1")
        first, second = self.notify_lines()
        self.assertEqual((first["kind"], first["session_id"], first["project"]), ("waiting", "s1", "ClariFi"))
        self.assertNotIn("msg_id", first)
        self.assertEqual((second["kind"], second["msg_id"]), ("speak", "m1"))
        self.assertAlmostEqual(second["wall"], time.time(), delta=30)

    def test_notify_event_never_raises(self):
        (self.home / "notify.jsonl").mkdir()          # a directory where the file should be
        srv._notify_event("waiting")

    def test_speak_appends_a_speak_event_with_the_message_id(self):
        self.pair()
        srv.speak("Hello there.")
        events = self.notify_lines()
        _, recs = self.statuses()
        self.assertEqual([e["kind"] for e in events], ["speak"])
        self.assertEqual(events[0]["msg_id"], recs[0]["id"])

    def test_not_spoken_away_lines_still_append_a_speak_event(self):
        self.pair()
        self.away()
        srv.speak("Are you there?")
        self.assertEqual(self.statuses()[0][-1][1], pc.ST_NOT_SPOKEN_AWAY)
        self.assertEqual([e["kind"] for e in self.notify_lines()], ["speak"])

    def test_paused_and_loading_lines_append_a_speak_event(self):
        self.pair()
        pc.paused_path(self.home).touch()
        srv.speak("Hi.")
        self.assertEqual([e["kind"] for e in self.notify_lines()], ["speak"])

    def test_listen_appends_a_waiting_event(self):
        self.pair()
        with mock.patch.object(srv, "_listen", return_value="(silence)"):
            srv.listen(timeout_s=0.1)
        self.assertEqual([e["kind"] for e in self.notify_lines()], ["waiting"])

    def test_unpaired_listen_and_speak_append_nothing_to_notify(self):
        with mock.patch.object(srv, "_listen", return_value="(silence)"):
            srv.listen(timeout_s=0.1)
        srv.speak("Hello there.")
        self.assertFalse(pc.notify_log_path(self.home).exists())
        self.assertEqual(len(self.statuses()[1]) > 0, True)       # spoken.jsonl still written

    def test_paired_listen_and_speak_append_to_notify(self):
        self.pair()
        with mock.patch.object(srv, "_listen", return_value="(silence)"):
            srv.listen(timeout_s=0.1)
        srv.speak("Hello there.")
        self.assertEqual([e["kind"] for e in self.notify_lines()], ["waiting", "speak"])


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
        pc.write_json(srv.SESSION, data)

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
        pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER, "session_id": "s1"})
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
        pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER, "session_id": "s1"})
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
        pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        srv._touch("last_listen")
        self.assertGreater(srv._read_session()["last_listen"], 0)

    def test_end_voice_and_auto_off_clear_a_pause(self):
        pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        srv.PAUSED.touch()
        srv._auto_off("test")
        self.assertFalse(srv.PAUSED.exists())
        srv.PAUSED.touch()
        with mock.patch.object(srv, "_wait_quiet", lambda s: None):
            srv.end_voice()
        self.assertFalse(srv.PAUSED.exists())

    def test_end_voice_style_off_and_other_owners_do_not_match(self):
        pc.write_json(srv.SESSION, {"on": False, "since": time.time()})        # end_voice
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
        before = len(pc.read_jsonl(srv.METRICS))
        pc.clear_pause(srv.HOME, "start_voice")
        pc.clear_pause(srv.HOME, "start_voice")                  # nothing left to clear: no second line
        logged = pc.read_jsonl(srv.METRICS)[before:]
        self.assertEqual([(r["kind"], r["by"]) for r in logged], [("pause_cleared", "start_voice")])
        self.assertFalse(srv.PAUSED.exists())

    def test_menu_stop_and_idle_auto_off_are_told_apart(self):
        pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        for why, want in (("idle", "auto_off"), (None, "menu_stop")):
            srv.PAUSED.touch()
            before = len(pc.read_jsonl(srv.METRICS))
            with mock.patch.object(srv, "_stop_ear"):
                if why:
                    srv._auto_off(why)
                else:
                    srv._auto_off("the user stopped voice from the menu", "menu_stop")
            logged = pc.read_jsonl(srv.METRICS)[before:]
            self.assertIn(("pause_cleared", want), [(r["kind"], r.get("by")) for r in logged])
            pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})


@unittest.skipIf(srv is None, SKIP)
class AwaySilenceTests(unittest.TestCase):
    """Away is the user out on their phone, not gone quiet: the 20-minute silence auto-off waits
    until Away ends, and then both clocks start fresh."""

    def setUp(self):
        use_fake_engine(self)
        saved = (srv._ear["proc"], dict(srv._calls))
        self.addCleanup(lambda: (srv._ear.update(proc=saved[0]), srv._calls.update(saved[1])))
        self.addCleanup(lambda: pc.away_path(srv.HOME).unlink(missing_ok=True))
        self.addCleanup(lambda: srv.DELIVERED.unlink(missing_ok=True))
        pc.write_json(srv.SESSION, {"on": True, "owner": srv.OWNER})
        srv.TURNS.touch()
        srv._state.update(cursor=None, buffered=[], was_away=False)
        self.proc = srv._ear["proc"] = StoppableProc()
        old = time.time() - 2 * srv.SILENCE_OFF_S
        srv._calls.update(off_why=None, in_flight=0, last=time.time(), heard=old)
        srv.DELIVERED.write_text(repr(old))
        pc.write_json(pc.away_path(srv.HOME), pc.away_record(True))

    def test_listen_in_away_does_not_auto_off(self):
        with mock.patch.object(srv, "_ear_audio_up", return_value=True):
            self.assertEqual(srv._listen(0), "(silence)")
        self.assertFalse(self.proc.stopped)
        self.assertIsNone(srv._calls["off_why"])
        self.assertTrue(srv._read_session()["on"])

    def test_clock_restarts_when_away_ends(self):
        with mock.patch.object(srv, "_ear_audio_up", return_value=True):
            self.assertEqual(srv._listen(0), "(silence)")
            pc.away_path(srv.HOME).unlink()
            self.assertEqual(srv._listen(0), "(silence)")      # back: a fresh SILENCE_OFF_S, not an instant off
        self.assertFalse(self.proc.stopped)
        self.assertTrue(srv._read_session()["on"])
        srv._calls["heard"] -= srv.SILENCE_OFF_S + 1
        srv.DELIVERED.write_text("0")
        with mock.patch.object(srv, "_ear_audio_up", return_value=True), mock.patch.object(srv, "_metric"):
            self.assertIn("switched itself off", srv._listen(0))   # and it still fires once quiet again
        self.assertTrue(self.proc.stopped)

    def test_idle_watch_restarts_both_clocks_in_away(self):
        srv._calls["last"] = time.time() - 2 * srv.IDLE_OFF_S
        self.assertFalse(srv._idle_due())
        self.assertLess(time.time() - srv._calls["last"], 5)
        self.assertLess(time.time() - srv._calls["heard"], 5)


if __name__ == "__main__":
    unittest.main()
