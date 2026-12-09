"""Listen-only mic-only mode: the Mac mic alone, channel "eric" only, no capture helper.

A fake mic helper process (fake_mic_helper.py: the ear's helper contract, "FORMAT sr=N ch=1" on stderr and
int16 mono PCM on stdout, with the eric channel of the synthetic sample) goes through the real
`larmor_listen.main(["--mic-only"])` with a loudness stub for Silero and a fake STT, and the stream file is
compared line for line. listen_ctl's mic-only start is run on fakes (no capture process, engine or
~/.larmor), and larmor_server.start_voice is shown refused while it runs. Nothing here opens a microphone,
an audio unit or the real helper. Larmor's Python (numpy; mcp for the start_voice test).
"""
import calendar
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
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(HERE))

from server_home import HOME_DIR as _HOME_DIR, temp_home  # noqa: E402
from test_listen_ctl import CtlCase, FakeProc, NAP, ll_update  # noqa: E402

import larmor_common as lc  # noqa: E402
import listen_ctl  # noqa: E402

try:
    import numpy as np
    import larmor_listen as ll
    import fake_listen_helper as fake
except Exception as exc:  # noqa: BLE001
    ll = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""

try:
    with temp_home():                       # larmor_server reads ~/.larmor at import
        import larmor_server as srv
except Exception as exc:  # noqa: BLE001
    srv = None
    SKIP_SRV = "needs Larmor's Python with mcp: %s" % exc
else:
    SKIP_SRV = ""

EPOCH = calendar.timegm((2026, 12, 8, 14, 0, 0))
FAKE_MIC = HERE / "fake_mic_helper.py"
TEXTS = {"one": 1, "two": 2, "five": 3}
EXPECTED = (
    '{"type":"start","v":1,"started_at":"2026-12-08T14:00:00.000Z","source":"larmor"}\n'
    '{"type":"utterance","id":1,"t":160,"end":1440,"ch":"eric","text":"one"}\n'
    '{"type":"utterance","id":2,"t":2400,"end":3040,"ch":"eric","text":"two"}\n'
    '{"type":"utterance","id":3,"t":9600,"end":10240,"ch":"eric","text":"five"}\n'
    '{"type":"end","t":10240}\n'
)


def fake_mic_bin(tmp: Path, *args: str) -> str:
    """An executable stand-in for native/larmor_audio: runs fake_mic_helper.py with `args`."""
    path = tmp / ("larmor_audio_%d" % time.time_ns())
    path.write_text("#!/bin/sh\nexec %s %s %s\n" % (sys.executable, FAKE_MIC, " ".join(args)))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@unittest.skipIf(ll is None, SKIP)
class MicStreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "listen-stream.jsonl"
        for sig in (signal.SIGTERM, signal.SIGINT):          # main() installs its own: put ours back
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))

    def run_main(self, *mic_args, extra=()):
        """The real main(--mic-only) on a fake mic, a loudness scorer, a fake STT and a fixed clock."""
        real_pipeline, real_writer = ll.Pipeline, ll.StreamWriter

        def pipeline(source, writer, make_scorer, **kw):
            return real_pipeline(source, writer, fake.LoudnessScorer, transcribe=fake.tone_text, end_s=0.8, **kw)

        with mock.patch.dict(os.environ, {"LARMOR_HOME": str(self.dir)}), \
             mock.patch.object(ll, "AUDIO_BIN", fake_mic_bin(self.dir, *mic_args)), \
             mock.patch.object(ll, "Pipeline", pipeline), \
             mock.patch.object(ll, "StreamWriter", lambda path: real_writer(path, clock=lambda: EPOCH)), \
             mock.patch.object(ll, "log", lambda *a: None):
            code = ll.main(["--mic-only", "--out", str(self.out), *extra])
        return code, (self.out.read_text() if self.out.exists() else "")

    def test_a_fake_mic_through_main_mic_only_gives_exact_v1_lines_with_eric_only(self):
        code, text = self.run_main("--exit", "0")
        self.assertEqual(code, 0)
        self.assertEqual(text, EXPECTED)
        recs = [json.loads(line) for line in text.splitlines()]
        self.assertEqual({r["ch"] for r in recs if r["type"] == "utterance"}, {"eric"})
        self.assertFalse((self.dir / "listen.json").exists())           # clean end: the marker is gone

    def test_the_marker_names_the_mode_while_it_runs(self):
        seen = []
        real = ll.update_info
        with mock.patch.object(ll, "update_info", lambda base, **f: (seen.append(f), real(base, **f))[1]):
            self.run_main()
        self.assertEqual(seen[0].get("mode"), "mic-only")

    def test_a_48k_mic_is_resampled_to_16k_and_still_gives_eric_lines(self):
        code, text = self.run_main("--rate", "48000")
        self.assertEqual(code, 0)
        recs = [json.loads(line) for line in text.splitlines()]
        utt = [r for r in recs if r["type"] == "utterance"]
        self.assertEqual([(r["id"], r["ch"], r["text"]) for r in utt],
                         [(1, "eric", "one"), (2, "eric", "two"), (3, "eric", "five")])
        for got, want in zip(utt, [json.loads(l) for l in EXPECTED.splitlines()[1:4]]):
            self.assertAlmostEqual(got["t"], want["t"], delta=150)
            self.assertAlmostEqual(got["end"], want["end"], delta=250)
        self.assertEqual((recs[0]["type"], recs[-1]["type"]), ("start", "end"))

    def test_a_mic_that_never_announces_its_format_ends_with_a_notice_and_no_lines(self):
        code, text = self.run_main("--no-format", "--exit", "3")
        self.assertEqual((code, text), (1, ""))
        info = lc.read_json(lc.listen_info_path(self.dir))
        self.assertEqual(info["why"], ll.MIC_FAILED)

    def test_a_mic_that_dies_mid_stream_is_a_fatal_notice(self):
        src = ll.MicSource([sys.executable, str(FAKE_MIC), "--exit", "7"])
        with mock.patch.object(ll, "log", lambda *a: None):
            frames = list(src.frames())
        self.assertTrue(frames and all(f.ch == 0 for f in frames))
        self.assertIn("exit 7", src.fatal)

    def test_close_ends_a_mic_that_is_still_open_without_a_notice(self):
        src = ll.MicSource([sys.executable, str(FAKE_MIC), "--hang"])
        with mock.patch.object(ll, "log", lambda *a: None):
            it = src.frames()
            next(it)
            src.close()
            list(it)
        self.assertIsNone(src.fatal)
        self.assertIsNotNone(src.proc.poll())

    def test_close_before_frames_yields_nothing_and_leaves_no_helper_running(self):
        spawned = []

        def popen(*a, **kw):
            spawned.append(subprocess.Popen(*a, **kw))
            return spawned[-1]

        src = ll.MicSource([sys.executable, str(FAKE_MIC), "--hang"], popen=popen)
        with mock.patch.object(ll, "log", lambda *a: None):
            src.close()
            frames = list(src.frames())
        self.assertEqual(frames, [])
        self.assertIsNone(src.fatal)
        for p in spawned:
            self.assertIsNotNone(p.wait(timeout=5))

    def test_frames_are_16k_int16_for_eric_with_pts_from_the_sample_count(self):
        src = ll.MicSource([sys.executable, str(FAKE_MIC)])
        with mock.patch.object(ll, "log", lambda *a: None):
            frames = list(src.frames())
        pcm = b"".join(f.pcm for f in frames)
        self.assertEqual(pcm, fake.sample()[0].astype("<i2").tobytes())      # odd write sizes lose no byte
        self.assertEqual(frames[0].pts_ms, 0)
        self.assertEqual(frames[1].pts_ms, len(frames[0].pcm) // 2 * 1000 // 16000)
        self.assertEqual(src.format, "FORMAT sr=16000 ch=1")


class MicCtlCase(CtlCase):
    """CtlCase with a spawn that records mic_only."""

    def spawn(self, up="ready"):
        base_go = super().spawn(up)

        def go(base, out, apps, **kw):
            self.spawn_kw = kw
            return base_go(base, out, apps)
        return go


@unittest.skipIf(ll is None, SKIP)
class MicCtlTests(MicCtlCase):
    def test_mic_only_start_needs_no_helper_binary_and_reports_the_mode(self):
        missing = str(self.base / "no-such-helper")
        self.assertEqual(self.start(mic_only=True, binary=missing), "")
        self.assertEqual(self.spawn_kw, {"mic_only": True})
        out = listen_ctl.state(self.base)
        self.assertEqual((out["ok"], out["listening"], out["mode"]), (True, True, "mic-only"))

    def test_meeting_start_still_needs_the_helper_and_has_no_mode(self):
        self.assertIn("isn't built", self.start(binary=str(self.base / "nope")))
        self.assertEqual(self.spawned, [])
        self.assertEqual(self.start(), "")
        self.assertEqual(self.spawn_kw, {})
        self.assertNotIn("mode", listen_ctl.state(self.base))

    def test_mic_only_is_refused_while_voice_is_on_and_nothing_is_written(self):
        self.voice_on()
        self.assertIn("Stop voice first", self.start(mic_only=True))
        self.assertEqual(self.spawned, [])
        self.assertFalse(lc.listen_info_path(self.base).exists())
        self.assertFalse((self.base / "listen-stream.jsonl").exists())

    def test_mic_only_is_refused_when_already_running_or_the_engine_is_not_ready(self):
        self.assertEqual(self.start(mic_only=True), "")
        self.assertEqual(self.start(mic_only=True), "Listen-only is already running")
        self.assertEqual(len(self.spawned), 1)
        lc.listen_info_path(self.base).unlink()
        self.assertEqual(self.start(mic_only=True, ready=lambda: False), "Larmor's engine isn't ready yet")
        self.assertEqual(len(self.spawned), 1)

    def test_mic_only_clears_a_stale_pause_before_the_engine_check(self):
        (self.base / "paused").write_text("{}")
        calls = []
        self.assertEqual(self.start(mic_only=True, ready=lambda: calls.append(1) or True), "")
        self.assertFalse((self.base / "paused").exists())
        self.assertTrue(calls)

    def test_voice_coming_on_after_the_spawn_wins_in_mic_only_too(self):
        def racing(base, out, apps, **kw):
            self.voice_on()
            return FakeProc(base, None)

        self.assertIn("Voice came on", self.start(mic_only=True, spawn=racing))
        self.assertEqual(self.signals, [(os.getpid(), signal.SIGTERM)])
        self.assertFalse(lc.listen_info_path(self.base).exists())

    def test_voice_coming_on_during_the_ready_wait_wins_in_mic_only_too(self):
        def spawn(base, out, apps, **kw):
            self.proc = FakeProc(base, None)
            return self.proc

        def nap(s):
            ll_update(self.base, ready=True)
            self.voice_on()                                   # after the process looked ready, before the re-check
            time.sleep(0.01)

        self.assertIn("Voice came on", self.start(mic_only=True, spawn=spawn, sleep=nap))
        self.assertEqual(self.signals, [(os.getpid(), signal.SIGTERM)])
        self.assertFalse(lc.listen_info_path(self.base).exists())

    def test_main_parses_mic_only_and_the_spawn_command_carries_it(self):
        with mock.patch.object(listen_ctl, "start", return_value="") as st, \
             mock.patch.dict(os.environ, {"LARMOR_HOME": str(self.base)}), mock.patch("builtins.print"):
            self.assertEqual(listen_ctl.main(["x", "start", "--mic-only", "--out", "o.jsonl"]), 0)
            self.assertEqual(st.call_args.kwargs, {"out": "o.jsonl", "apps": [], "mic_only": True})
            listen_ctl.main(["x", "start"])
            self.assertFalse(st.call_args.kwargs["mic_only"])
            with mock.patch.object(sys, "stderr"):
                self.assertEqual(listen_ctl.main(["x", "stop", "--mic-only"]), 2)
        with mock.patch.object(subprocess, "Popen") as popen:
            listen_ctl.spawn_listen(self.base, self.base / "s.jsonl", [], mic_only=True)
            self.assertEqual(popen.call_args.args[0][-1], "--mic-only")
            listen_ctl.spawn_listen(self.base, self.base / "s.jsonl", [])
            self.assertNotIn("--mic-only", popen.call_args.args[0])


@unittest.skipIf(srv is None, SKIP_SRV)
class MicVoiceExclusionTests(unittest.TestCase):
    def test_start_voice_is_refused_while_mic_only_runs(self):
        home = srv.HOME
        self.assertTrue(str(home).startswith(_HOME_DIR))
        with mock.patch.object(lc, "_command_of", lambda pid: "python larmor_listen.py --mic-only"):
            self.addCleanup(lambda: lc.listen_info_path(home).exists() and lc.listen_info_path(home).unlink())
            why = listen_ctl.start(base=home, mic_only=True, ready=lambda: True, binary=str(home / "nope"),
                                   sleep=lambda s: ll_update(home, ready=True), wait_s=2.0, kill=lambda *a: None,
                                   spawn=lambda base, out, apps, **kw: FakeProc(base, None))
            self.assertEqual(why, "")
            self.assertEqual(srv.start_voice(), lc.LISTEN_RUNNING_NOTE)
            self.assertFalse(srv.SESSION.exists(), "a refused start_voice must not write the session")


if __name__ == "__main__":
    unittest.main()
