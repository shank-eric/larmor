"""app/voice_ctl.py: the one-JSON-line controls the Once Upon board shells out to. Stand-in bridge
and a temp Larmor home, so nothing real is started. Runs on both Pythons."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import bridge_auto  # noqa: E402
import firewall  # noqa: E402
import phone_bridge  # noqa: E402
import phone_contracts as pc  # noqa: E402
import voice_ctl  # noqa: E402
from test_away_menu import FakeBridge  # noqa: E402

KEYS = {"ok", "why", "away", "bridge", "voice"}


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        saved = (phone_bridge.PhoneBridge.firewall, bridge_auto.local_ips, voice_ctl.MENU_BAR_WAIT_S,
                 voice_ctl.BRIDGE_WAIT_S, voice_ctl.BRIDGE_STOP_WAIT_S, voice_ctl.READY_WAIT_S)
        phone_bridge.PhoneBridge.firewall = lambda bridge: firewall.Verdict("signed", "/py")
        bridge_auto.local_ips = lambda: set()
        voice_ctl.MENU_BAR_WAIT_S, voice_ctl.BRIDGE_WAIT_S = 0.0, 0.05
        self.addCleanup(lambda: (setattr(phone_bridge.PhoneBridge, "firewall", saved[0]),
                                 setattr(bridge_auto, "local_ips", saved[1]),
                                 setattr(voice_ctl, "MENU_BAR_WAIT_S", saved[2]),
                                 setattr(voice_ctl, "BRIDGE_WAIT_S", saved[3]),
                                 setattr(voice_ctl, "BRIDGE_STOP_WAIT_S", saved[4]),
                                 setattr(voice_ctl, "READY_WAIT_S", saved[5])))
        voice_ctl.BRIDGE_STOP_WAIT_S = 0.05
        voice_ctl.READY_WAIT_S = 0.0
        self.bridge = FakeBridge(self.base)

    def run_cmd(self, command):
        return voice_ctl.run(command, self.base, self.bridge, sleep=lambda s: None)

    def pair(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.base)

    def voice_on(self):
        (self.base / "session").write_text(json.dumps({"on": True, "owner": os.getpid(), "session_id": "s"}))


class RunTests(Env):
    def test_status_shape(self):
        out = self.run_cmd("status")
        self.assertEqual(set(out), KEYS)
        self.assertEqual(out, {"ok": True, "why": "", "away": False, "bridge": False,
                               "voice": {"on": False, "paused": False, "session_id": None}})

    def test_status_carries_the_voice_session_id_only_while_voice_is_on(self):
        self.assertIsNone(self.run_cmd("status")["voice"]["session_id"])
        self.voice_on()
        self.assertEqual(self.run_cmd("status")["voice"],
                         {"on": True, "paused": False, "session_id": "s"})
        (self.base / "session").write_text(json.dumps({"on": False, "owner": os.getpid(), "session_id": "s"}))
        self.assertIsNone(self.run_cmd("status")["voice"]["session_id"])       # a session that ended isn't reported

    def test_status_with_voice_on_but_no_id_recorded_yet_gives_null(self):
        (self.base / "session").write_text(json.dumps({"on": True, "owner": os.getpid()}))   # start_voice, before the claim hook
        self.assertEqual(self.run_cmd("status")["voice"], {"on": True, "paused": False, "session_id": None})

    def test_pause_and_resume(self):
        self.assertEqual(self.run_cmd("pause")["why"], "Voice isn't on")
        self.voice_on()
        self.assertEqual(self.run_cmd("pause")["voice"], {"on": True, "paused": True, "session_id": "s"})
        self.assertEqual(self.run_cmd("resume")["voice"], {"on": True, "paused": False, "session_id": "s"})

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

    def test_phone_on_unpaired_is_refused(self):
        out = self.run_cmd("phone-on")
        self.assertFalse(out["ok"])
        self.assertIn("isn't paired", out["why"])
        self.assertFalse(out["away"])

    def test_phone_on_starts_a_detached_bridge_when_the_menu_bar_does_not(self):
        self.pair()
        out = self.run_cmd("phone-on")
        self.assertEqual((out["ok"], out["away"], out["bridge"]), (True, True, True))
        self.assertEqual(self.bridge.calls, [("start", True)])

    def test_phone_on_leaves_a_running_bridge_alone(self):
        self.pair()
        self.bridge.is_running = True
        self.run_cmd("phone-on")
        self.assertEqual(self.bridge.calls, [])

    def test_phone_on_waits_until_the_bridge_is_listening(self):
        self.pair()
        self.bridge.bind_after = 5                # the process exists a few checks before it binds
        out = self.run_cmd("phone-on")
        self.assertEqual((out["ok"], out["bridge"]), (True, True))
        self.assertTrue(self.bridge.bound)

    def test_phone_on_says_when_the_bridge_never_binds(self):
        self.pair()
        self.bridge.bind_after = None             # spawns, then dies on bind or hangs
        out = self.run_cmd("phone-on")
        self.assertFalse(out["ok"])
        self.assertTrue(out["away"])
        self.assertIn("isn't listening", out["why"])

    def test_phone_on_never_starts_a_second_bridge_while_one_is_starting(self):
        self.pair()
        self.bridge.spawned, self.bridge.bind_after = True, 3        # the menu bar's, still binding
        out = self.run_cmd("phone-on")
        self.assertEqual((out["ok"], self.bridge.calls), (True, []))

    def test_phone_off_and_bridge_stop_end_phone_mode_first(self):
        self.pair()
        self.run_cmd("phone-on")
        self.assertFalse(self.run_cmd("phone-off")["away"])
        self.run_cmd("phone-on")
        self.bridge.calls.clear()
        out = self.run_cmd("bridge-stop")
        self.assertEqual((out["away"], out["bridge"]), (False, False))
        self.assertEqual(self.bridge.calls, [("stop", False)])

    def test_bridge_stop_reports_the_state_after_the_bridge_is_gone(self):
        self.pair()
        self.run_cmd("phone-on")
        self.bridge.stop_lag = 4                  # SIGINT sent, the process takes a moment
        out = self.run_cmd("bridge-stop")
        self.assertEqual((out["ok"], out["bridge"]), (True, False))

    def test_bridge_stop_says_when_it_will_not_go(self):
        self.pair()
        self.run_cmd("phone-on")
        self.bridge.stop_lag = None
        out = self.run_cmd("bridge-stop")
        self.assertEqual((out["ok"], out["bridge"]), (False, True))
        self.assertIn("still running", out["why"])

    def test_the_state_falls_back_field_by_field(self):
        class Broken:
            @property
            def running(self):
                raise RuntimeError("no")
        out = voice_ctl.state(Broken(), self.base, "boom")
        self.assertEqual((out["ok"], out["why"], out["bridge"], out["away"]), (False, "boom", False, False))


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


if __name__ == "__main__":
    unittest.main()
