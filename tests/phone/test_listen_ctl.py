"""app/listen_ctl.py: start, stop and status, with fakes for the capture process, the engine check and
signals (nothing starts a capture, touches ~/.larmor or kills a process), plus one run of the real
larmor_listen.py on a recorded sample to see its start/stop lifecycle. Larmor's Python.
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(HERE))

import larmor_common as lc  # noqa: E402
import listen_ctl  # noqa: E402

try:
    import numpy as np
    import larmor_listen as ll
except Exception as exc:  # noqa: BLE001
    ll = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""

NAP = lambda s: time.sleep(0.01)  # noqa: E731


class FakeProc:
    """What spawn returns. `up` says what the capture process does after it starts."""

    def __init__(self, base, up="ready", pid=None):
        self.pid = pid or os.getpid()
        self.base, self.code = base, None
        if up == "ready":
            ll_update(base, ready=True)
        elif up:                                   # a notice: the process failed and left it in listen.json
            ll_update(base, why=up)
            self.code = 1

    def poll(self):
        return self.code


def ll_update(base, **fields):
    data = lc.read_json(lc.listen_info_path(base)) or {}
    data.update(fields)
    lc.write_json(lc.listen_info_path(base), data)


class CtlCase(unittest.TestCase):
    fake_command = True          # the fakes use this test's own pid: let it pass the larmor_listen check

    def setUp(self):
        if self.fake_command:
            patch = mock.patch.object(lc, "_command_of", lambda pid: "python larmor_listen.py")
            patch.start()
            self.addCleanup(patch.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.binary = self.base / "larmor_listen"
        self.binary.write_text("")
        self.spawned = []
        self.signals = []

    def spawn(self, up="ready"):
        def go(base, out, apps):
            self.spawned.append((base, out, apps))
            proc = FakeProc(base, None, pid=os.getpid())
            self.proc = proc
            # the child's own update arrives after ctl has written listen.json: do it from sleep()
            self.pending = lambda: (ll_update(base, ready=True) if up == "ready" else
                                    (ll_update(base, why=up), setattr(proc, "code", 1)))
            return proc
        return go

    def nap(self, s):
        if getattr(self, "pending", None):
            self.pending()
            self.pending = None
        time.sleep(0.01)

    def start(self, **kw):
        kw.setdefault("ready", lambda: True)
        kw.setdefault("spawn", self.spawn())
        kw.setdefault("kill", lambda pid, sig: self.signals.append((pid, sig)))
        kw.setdefault("binary", str(self.binary))
        kw.setdefault("sleep", self.nap)
        kw.setdefault("wait_s", 2.0)
        return listen_ctl.start(base=self.base, **kw)

    def voice_on(self):
        lc.write_json(self.base / "session", {"on": True, "owner": os.getpid(), "session_id": "s1"})


@unittest.skipIf(ll is None, SKIP)
class StartTests(CtlCase):
    def test_start_spawns_with_the_stream_and_apps_and_reports_listening(self):
        self.assertEqual(self.start(apps=["com.example.app"], out=str(self.base / "x.jsonl")), "")
        self.assertEqual(self.spawned, [(self.base, (self.base / "x.jsonl").resolve(), ["com.example.app"])])
        out = listen_ctl.state(self.base)
        self.assertEqual((out["ok"], out["listening"], out["pid"], out["stream"]),
                         (True, True, os.getpid(), str((self.base / "x.jsonl").resolve())))
        self.assertIsInstance(out["started_at"], float)

    def test_the_default_stream_is_in_the_home_folder(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("LARMOR_LISTEN_STREAM", None)
            self.assertEqual(self.start(), "")
        self.assertEqual(self.spawned[0][1], self.base / "listen-stream.jsonl")

    def test_refused_while_already_running(self):
        self.assertEqual(self.start(), "")
        self.assertEqual(self.start(), "Listen-only is already running")
        self.assertEqual(len(self.spawned), 1)

    def test_refused_while_voice_is_on_and_nothing_is_written(self):
        self.voice_on()
        why = self.start()
        self.assertIn("Stop voice first", why)
        self.assertEqual(self.spawned, [])
        self.assertFalse(lc.listen_info_path(self.base).exists())
        self.assertFalse((self.base / "listen-stream.jsonl").exists())

    def test_a_dead_voice_session_does_not_block(self):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        lc.write_json(self.base / "session", {"on": True, "owner": gone.pid})
        self.assertEqual(self.start(), "")

    def test_refused_when_the_helper_is_not_built(self):
        self.assertIn("isn't built", self.start(binary=str(self.base / "nope")))
        self.assertEqual(self.spawned, [])

    def test_refused_when_the_engine_is_not_ready(self):
        self.assertEqual(self.start(ready=lambda: False), "Larmor's engine isn't ready yet")
        self.assertEqual(self.spawned, [])

    def test_a_stale_pause_file_is_cleared_and_the_engine_checked_before_starting(self):
        (self.base / "paused").write_text("")
        checks = []
        ready = lambda: checks.append(1) or len(checks) > 2    # noqa: E731  (reloading: ready on the 3rd look)
        self.assertEqual(self.start(ready=ready), "")
        self.assertFalse((self.base / "paused").exists())
        self.assertEqual(len(checks), 3)
        logged = lc.read_jsonl(self.base / "metrics.jsonl")
        self.assertEqual([(r["kind"], r["by"]) for r in logged], [("pause_cleared", "listen_ctl_start")])

    def test_a_stale_pause_with_an_engine_that_never_comes_back_refuses_but_stays_cleared(self):
        (self.base / "paused").write_text("")
        with mock.patch.object(listen_ctl, "READY_WAIT_S", 0.05):
            self.assertEqual(self.start(ready=lambda: False), "Larmor's engine isn't ready yet")
        self.assertFalse((self.base / "paused").exists())
        self.assertEqual(self.spawned, [])

    def test_no_pause_file_is_made_or_needed(self):
        self.start()
        self.assertFalse((self.base / "paused").exists())

    def test_a_capture_that_fails_gives_its_notice_and_leaves_no_marker(self):
        notice = ll.NOTICES[2]
        self.assertEqual(self.start(spawn=self.spawn(up=notice)), notice)
        self.assertFalse(lc.listen_info_path(self.base).exists())
        self.assertFalse(lc.listen_only_live(self.base))

    def test_a_capture_that_never_gets_audio_is_ended_after_the_wait(self):
        def silent_spawn(base, out, apps):
            return FakeProc(base, None)

        why = self.start(spawn=silent_spawn, wait_s=0.05)
        self.assertIn("didn't start", why)
        self.assertEqual(self.signals, [(os.getpid(), signal.SIGTERM)])
        self.assertFalse(lc.listen_info_path(self.base).exists())

    def test_voice_coming_on_in_the_same_moment_wins(self):
        def racing_spawn(base, out, apps):
            self.voice_on()                          # the voice server wrote its session after ctl's first check
            return FakeProc(base, None)

        why = self.start(spawn=racing_spawn)
        self.assertIn("Voice came on", why)
        self.assertEqual(self.signals, [(os.getpid(), signal.SIGTERM)])
        self.assertFalse(lc.listen_info_path(self.base).exists())


@unittest.skipIf(ll is None, SKIP)
class StopAndStatusTests(CtlCase):
    def running(self, stream=None):
        lc.write_json(lc.listen_info_path(self.base), {"pid": os.getpid(), "started_at": 1.5,
                                                       "stream": str(stream or self.base / "s.jsonl"), "ready": True})

    def stop(self, **kw):
        kw.setdefault("kill", lambda pid, sig: self.signals.append((pid, sig)))
        kw.setdefault("command_of", lambda pid: "python larmor_listen.py --out x")
        kw.setdefault("sleep", NAP)
        return listen_ctl.stop(base=self.base, **kw)

    def test_stop_sends_sigterm_waits_for_exit_and_removes_the_marker(self):
        self.running()
        gone = []

        def alive(pid):
            return not gone

        def kill(pid, sig):
            self.signals.append((pid, sig))
            gone.append(1)

        self.assertEqual(self.stop(alive=alive, kill=kill), "")
        self.assertEqual(self.signals, [(os.getpid(), signal.SIGTERM)])
        self.assertFalse(lc.listen_info_path(self.base).exists())
        self.assertFalse(lc.listen_only_live(self.base))

    def test_stop_kills_a_capture_that_ignores_sigterm(self):
        self.running()
        self.assertEqual(self.stop(alive=lambda pid: True, wait_s=0.05), "")
        self.assertEqual([s for _, s in self.signals], [signal.SIGTERM, signal.SIGKILL])

    def test_stop_when_nothing_runs(self):
        self.assertEqual(self.stop(), "Listen-only isn't running")
        self.assertEqual(self.signals, [])

    def test_stop_clears_a_stale_marker_without_killing_anything(self):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        lc.write_json(lc.listen_info_path(self.base), {"pid": gone.pid})
        self.assertEqual(self.stop(), "Listen-only isn't running")
        self.assertFalse(lc.listen_info_path(self.base).exists())
        self.assertEqual(self.signals, [])

    def test_stop_never_signals_a_reused_pid(self):
        self.running()
        self.assertEqual(self.stop(command_of=lambda pid: "/Applications/Safari"), "Listen-only isn't running")
        self.assertEqual(self.signals, [])

    def test_status_shape_and_the_last_utterance_t(self):
        stream = self.base / "s.jsonl"
        stream.write_text('{"type":"start","v":1}\n{"type":"utterance","id":1,"t":160,"end":9,"ch":"eric","text":"a"}\n'
                          '{"type":"utterance","id":2,"t":2400,"end":9,"ch":"eric","text":"b"}\n')
        self.running(stream)
        self.assertEqual(listen_ctl.state(self.base),
                         {"ok": True, "why": "", "listening": True, "pid": os.getpid(), "started_at": 1.5,
                          "stream": str(stream), "last_utterance_t": 2400})

    def test_status_when_off(self):
        self.assertEqual(listen_ctl.state(self.base),
                         {"ok": True, "why": "", "listening": False, "pid": None, "started_at": None,
                          "stream": None, "last_utterance_t": None})

    def test_usage_errors_exit_2_and_print_no_json(self):
        with mock.patch.object(sys, "stderr"), mock.patch("builtins.print") as pr:
            for argv in (["x"], ["x", "bogus"], ["x", "stop", "--out", "y"], ["x", "start", "--out"]):
                self.assertEqual(listen_ctl.main(argv), 2, argv)
        self.assertTrue(all("file" in c.kwargs for c in pr.call_args_list))      # usage goes to stderr only

    def test_main_prints_one_json_line_and_exits_1_on_a_refusal(self):
        with mock.patch.object(listen_ctl, "stop", return_value="Listen-only isn't running"), \
             mock.patch.dict(os.environ, {"LARMOR_HOME": self.tmp.name}), \
             mock.patch("builtins.print") as pr:
            self.assertEqual(listen_ctl.main(["x", "stop"]), 1)
        out = json.loads(pr.call_args.args[0])
        self.assertEqual((out["ok"], out["why"]), (False, "Listen-only isn't running"))


@unittest.skipIf(ll is None, SKIP)
class RealProcessTests(CtlCase):
    fake_command = False
    """larmor_listen.py itself, on a recorded 2-second sample (silence and tones), with the real Silero
    model, its own temp LARMOR_HOME and an engine address that goes nowhere."""

    def test_lifecycle_start_marker_sigterm_end_line_marker_gone(self):
        wav = self.base / "sample.wav"
        samples = np.zeros((32000, 2), dtype="<i2")
        samples[8000:16000, 1] = (0.3 * 32767 * np.sin(2 * np.pi * 300 * np.arange(8000) / 16000)).astype("<i2")
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(samples.tobytes())
        stream = self.base / "listen-stream.jsonl"
        env = dict(os.environ, LARMOR_HOME=str(self.base), LARMOR_ENGINE_URL="http://127.0.0.1:9")
        proc = subprocess.Popen([sys.executable, str(ROOT / "larmor_listen.py"), "--sample", str(wav), "--hold",
                                 "--out", str(stream)], env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        end = time.time() + 30
        while time.time() < end and not (lc.read_json(lc.listen_info_path(self.base)) or {}).get("ready"):
            time.sleep(0.1)
        info = lc.read_json(lc.listen_info_path(self.base))
        self.assertTrue(info and info["ready"], "the capture never became ready")
        self.assertEqual((info["pid"], info["stream"]), (proc.pid, str(stream.resolve())))
        self.assertTrue(lc.listen_only_live(self.base))
        time.sleep(1.0)                                         # the sample is fed
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(15), 0)
        lines = stream.read_text().splitlines()
        self.assertEqual(json.loads(lines[0])["type"], "start")
        self.assertEqual(json.loads(lines[-1])["type"], "end")
        self.assertFalse(lc.listen_info_path(self.base).exists())
        self.assertFalse(lc.listen_only_live(self.base))


if __name__ == "__main__":
    unittest.main()
