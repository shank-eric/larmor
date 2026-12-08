"""Listen-only review fixes (card bl_mxf91s6e747567, review of 13e5542): each test pins one finding.

1. a listen.json pid reused by an unrelated process is not live; 2. a crash closes the helper, writes no end
line and drops late utterances; 3. a failed start leaves the previous transcript alone; 4. a helper restart
makes t track the clock; 5. voice coming on while listen_ctl waits for the capture makes listen-only back out;
6. --out is stored absolute. Fakes only: no mic, no screen capture, no engine, no ~/.larmor. Larmor's Python.
"""
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(HERE))

import larmor_common as lc  # noqa: E402
import listen_ctl  # noqa: E402
import test_listen_ctl as tlc  # noqa: E402

try:
    import larmor_listen as ll
    import fake_listen_helper as fake
except Exception as exc:  # noqa: BLE001
    ll = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""

HELPER = str(HERE / "fake_listen_helper.py")


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)


class StalePidTests(TmpCase):
    def sleeper(self):
        p = subprocess.Popen(["sleep", "30"])
        self.addCleanup(lambda: (p.kill(), p.wait()))
        return p

    def test_a_live_pid_that_is_not_larmor_listen_is_not_live(self):
        lc.write_json(lc.listen_info_path(self.base), {"pid": self.sleeper().pid, "started_at": 1.0})
        self.assertFalse(lc.listen_only_live(self.base))

    def test_a_live_larmor_listen_process_is_live(self):
        lc.write_json(lc.listen_info_path(self.base), {"pid": os.getpid()})
        with mock.patch.object(lc, "_command_of", lambda pid: "/x/python /x/larmor_listen.py --out y"):
            self.assertTrue(lc.listen_only_live(self.base))

    def test_ear_alive_still_counts_any_live_pid(self):
        lc.write_json(lc.ear_info_path(self.base), {"pid": self.sleeper().pid})
        self.assertTrue(lc.ear_alive(self.base))
        lc.write_json(lc.ear_info_path(self.base), {"pid": 0})
        self.assertFalse(lc.ear_alive(self.base))


class FakeHelperSource:
    """A source that yields one frame, then raises, and records close()."""

    fatal = None

    def __init__(self, *a, **k):
        self.closed = 0

    def close(self):
        self.closed += 1

    def frames(self):
        yield ll.Frame(1, 0, b"\x00\x10" * 512)
        raise RuntimeError("frame desync")


@unittest.skipIf(ll is None, SKIP)
class CrashTests(TmpCase):
    def run_main(self, source_cls, out):
        sources = []

        def make(*a, **k):
            sources.append(source_cls(*a, **k))
            return sources[-1]

        env = {"LARMOR_HOME": str(self.base)}
        with mock.patch.dict(os.environ, env), mock.patch.object(ll, "HelperSource", make), \
             mock.patch.object(ll.signal, "signal"), mock.patch.object(ll, "Vad", lambda m: fake.LoudnessScorer()):
            code = ll.main(["--out", str(out)])
        return code, sources[0]

    def test_a_crash_closes_the_helper_and_writes_no_end_line(self):
        out = self.base / "s.jsonl"
        code, source = self.run_main(FakeHelperSource, out)
        self.assertEqual(code, 1)
        self.assertEqual(source.closed, 1)
        text = out.read_text()
        self.assertIn('"type":"start"', text)
        self.assertNotIn('"type":"end"', text)

    def test_a_scorer_failure_also_closes_the_helper(self):
        out = self.base / "s.jsonl"
        with mock.patch.object(ll, "Vad", side_effect=RuntimeError("no model")):
            sources = []
            with mock.patch.dict(os.environ, {"LARMOR_HOME": str(self.base)}), \
                 mock.patch.object(ll, "HelperSource", lambda *a, **k: sources.append(FakeHelperSource()) or sources[0]), \
                 mock.patch.object(ll.signal, "signal"):
                self.assertEqual(ll.main(["--out", str(out)]), 1)
        self.assertEqual(sources[0].closed, 1)

    def test_an_utterance_after_the_writer_is_shut_is_dropped_quietly(self):
        w = ll.StreamWriter(self.base / "s.jsonl")
        w.start()
        w.abort()
        self.assertIsNone(w.utterance("eric", 0, 10, "late"))
        self.assertNotIn('"type":"end"', (self.base / "s.jsonl").read_text())

    def test_a_clean_stop_still_writes_the_end_line(self):
        w = ll.StreamWriter(self.base / "s.jsonl")
        w.start()
        w.close(5)
        self.assertEqual((self.base / "s.jsonl").read_text().splitlines()[-1], '{"type":"end","t":5}')


@unittest.skipIf(ll is None, SKIP)
class LazyStartTests(TmpCase):
    def test_a_writer_that_never_got_audio_leaves_the_previous_stream_alone(self):
        path = self.base / "s.jsonl"
        path.write_text("meeting A\n")
        w = ll.StreamWriter(path)
        w.close(0)
        self.assertEqual(path.read_text(), "meeting A\n")
        self.assertFalse(Path(str(path) + ".prev").exists())

    def test_a_failed_start_through_main_leaves_the_previous_stream_alone(self):
        path = self.base / "s.jsonl"
        path.write_text("meeting A\n")
        src = ll.HelperSource([sys.executable, HELPER, "--no-frames", "--exit", "3"], backoff=(0,))
        with mock.patch.dict(os.environ, {"LARMOR_HOME": str(self.base)}), \
             mock.patch.object(ll, "HelperSource", lambda *a, **k: src), mock.patch.object(ll.signal, "signal"):
            self.assertEqual(ll.main(["--out", str(path)]), 1)
        self.assertEqual(path.read_text(), "meeting A\n")
        self.assertFalse(Path(str(path) + ".prev").exists())


@unittest.skipIf(ll is None, SKIP)
class RestartClockTests(unittest.TestCase):
    def test_t_after_a_restart_tracks_the_clock_not_the_last_frame(self):
        def cmd(run):
            args = [("--from-ms", "0", "--to-ms", "3200", "--exit", "1"), ("--from-ms", "3200", "--to-ms", "3500")][run]
            return [sys.executable, HELPER, *args]

        ticks = iter([100.0, 123.2])                 # the first frame, then the restart 20 s later
        src = ll.HelperSource(cmd, backoff=(0,), clock=lambda: next(ticks))
        frames = list(src.frames())
        first_run = [f for f in frames if f.pts_ms < 3200]
        after = [f for f in frames if f.pts_ms >= 3200]
        self.assertTrue(first_run and after)
        self.assertEqual(min(f.pts_ms for f in after), 23200)         # 3.2 s of audio + a 20 s outage

    def test_without_an_outage_t_continues_from_the_last_frame(self):
        def cmd(run):
            args = [("--from-ms", "0", "--to-ms", "3200", "--exit", "1"), ("--from-ms", "3200", "--to-ms", "3500")][run]
            return [sys.executable, HELPER, *args]

        ticks = iter([100.0, 100.0])
        src = ll.HelperSource(cmd, backoff=(0,), clock=lambda: next(ticks))
        frames = list(src.frames())
        self.assertLessEqual(max(f.pts_ms for f in frames), 3500)       # the slice's own end: no jump


@unittest.skipIf(ll is None, SKIP)
class RaceTests(tlc.CtlCase):
    def test_voice_coming_on_while_listen_only_waits_for_the_capture_makes_listen_only_back_out(self):
        spawn = self.spawn()

        def go(base, out, apps):
            proc = spawn(base, out, apps)
            first = self.pending
            self.pending = lambda: (first(), self.voice_on())   # start_voice wrote its session after our check
            return proc

        why = self.start(spawn=go)
        self.assertIn("Voice came on", why)
        self.assertEqual(self.signals, [(os.getpid(), signal.SIGTERM)])
        self.assertFalse(lc.listen_info_path(self.base).exists())


@unittest.skipIf(ll is None, SKIP)
class OutPathTests(tlc.CtlCase):
    def test_a_relative_out_is_stored_absolute_by_listen_ctl(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        work = Path(tempfile.mkdtemp(dir=self.base)).resolve()
        os.chdir(work)
        self.assertEqual(self.start(out="meet.jsonl"), "")
        self.assertEqual(self.spawned[0][1], work / "meet.jsonl")
        self.assertEqual(lc.read_json(lc.listen_info_path(self.base))["stream"], str(work / "meet.jsonl"))

    def test_tilde_is_expanded(self):
        with mock.patch.dict(os.environ, {"HOME": str(self.base)}):
            self.assertEqual(self.start(out="~/m.jsonl"), "")
        self.assertEqual(self.spawned[0][1], (self.base / "m.jsonl").resolve())

    def test_a_relative_out_is_stored_absolute_by_the_capture_process(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        work = Path(tempfile.mkdtemp(dir=self.base)).resolve()
        os.chdir(work)
        src = ll.HelperSource([sys.executable, HELPER, "--no-frames", "--exit", "3"], backoff=(0,))
        seen = []
        real = ll.update_info
        with mock.patch.dict(os.environ, {"LARMOR_HOME": str(self.base)}), \
             mock.patch.object(ll, "HelperSource", lambda *a, **k: src), mock.patch.object(ll.signal, "signal"), \
             mock.patch.object(ll, "update_info", lambda b, **f: (seen.append(f), real(b, **f))[1]):
            ll.main(["--out", "meet.jsonl"])
        self.assertEqual(seen[0]["stream"], str(work / "meet.jsonl"))


if __name__ == "__main__":
    unittest.main()
