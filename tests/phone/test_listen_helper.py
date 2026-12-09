"""Listen-only card B: the Swift capture helper (native/larmor_listen).

Never runs the helper's real capture: only `--synthetic` (a fixed two-channel sample, no ScreenCaptureKit,
no permission call, no mic) and `--help`, so nothing here can raise a macOS privacy prompt. The real binary's
framing goes through HelperSource and gives the same exact stream lines as the fake helper; the source
typechecks when swiftc is there; listen_ctl.start no longer calls the helper missing. Larmor's Python (numpy).
"""
import os
import shutil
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

try:
    import larmor_listen as ll
    import fake_listen_helper as fake
    import listen_ctl
    import test_listen_stream as ts
except Exception as exc:  # noqa: BLE001
    ll = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""

SOURCE = ROOT / "native" / "larmor_listen.swift"
BINARY = ROOT / "native" / "larmor_listen"


@unittest.skipUnless(shutil.which("swiftc"), "no swiftc")
class TypecheckTests(unittest.TestCase):
    def test_the_swift_source_typechecks(self):
        done = subprocess.run(["swiftc", "-typecheck", str(SOURCE)], capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)


class SourceOrderTests(unittest.TestCase):
    def test_synthetic_exits_before_any_capture_or_permission_call(self):
        src = SOURCE.read_text()
        cut = src.index("if synthetic { runSynthetic() }")
        for needle in ("SCShareableContent.get", "CGRequestScreenCaptureAccess(", "CGPreflightScreenCaptureAccess(",
                       "AVCaptureDevice.", "SCStream(", "import ScreenCaptureKit", "import AVFoundation"):
            self.assertGreater(src.index(needle), cut, needle)
        body = src[src.index("func runSynthetic"):src.index("// MARK: args")]
        self.assertNotIn("SCStream", body)
        self.assertNotIn("AVCapture", body)


@unittest.skipIf(ll is None, SKIP)
class UserStopTests(unittest.TestCase):
    """The user ending the share from the macOS screen-sharing indicator (SCStreamError userStopped, -3817)
    makes the helper exit 0, which HelperSource treats as final: no restart, no notice."""

    def run_source(self, codes):
        launched = []

        def cmd(run):
            launched.append(run)
            return [sys.executable, fake.__file__, "--from-ms", "0", "--to-ms", "640", "--exit", str(codes[min(run, len(codes) - 1)])]

        src = ll.HelperSource(cmd, backoff=(60,))       # a restart would sit in a 60 s backoff: the test would time out
        frames = list(src.frames())
        return src, launched, frames

    def test_the_helper_swift_maps_user_stopped_to_the_clean_exit(self):
        body = SOURCE.read_text()
        self.assertIn("-3817", body)
        self.assertIn("finish(isUserStopped(error) ? 0 :", body)

    def test_a_user_stop_exit_is_not_restarted(self):
        src, launched, frames = self.run_source([0, 1])
        self.assertEqual(launched, [0])
        self.assertTrue(frames)
        self.assertIsNone(src.fatal)

    def test_a_stream_error_exit_still_restarts(self):
        with mock.patch.object(ll.threading.Event, "wait", return_value=False):   # skip the backoff sleep
            src, launched, frames = self.run_source([1, 0])
        self.assertEqual(launched, [0, 1])
        self.assertIsNone(src.fatal)


@unittest.skipIf(ll is None, SKIP)
class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "listen-stream.jsonl"

    def test_the_binary_is_built_and_executable(self):
        self.assertTrue(os.access(BINARY, os.X_OK), "build native/larmor_listen (see the header of the .swift)")

    def test_synthetic_through_helper_source_gives_exact_stream_lines(self):
        src = ll.HelperSource([str(BINARY), "--synthetic"], backoff=(0,))
        stt, text = ts.run_pipeline(self.path, src)
        self.assertEqual(text, ts.EXPECTED)
        self.assertEqual(src.format, "FORMAT sr=16000 ch=2")
        self.assertIsNone(src.fatal)
        self.assertEqual(sorted(stt.calls), sorted(ts.FINISH_ORDER))

    def test_synthetic_frames_match_the_fake_helper_frame_for_frame(self):
        proc = subprocess.run([str(BINARY), "--synthetic"], capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0)
        import io
        got = list(ll.read_frames(io.BytesIO(proc.stdout)))
        want = list(fake.frames())
        self.assertEqual([(f.ch, f.pts_ms, len(f.pcm)) for f in got], [(c, p, len(b)) for c, p, b in want])
        import numpy as np
        for f, (_, _, b) in zip(got, want):          # sin() may differ from numpy's in the last bit
            diff = np.abs(np.frombuffer(f.pcm, "<i2").astype(int) - np.frombuffer(b, "<i2").astype(int))
            self.assertLessEqual(int(diff.max()), 1)

    def test_help_exits_zero_without_capture(self):
        proc = subprocess.run([str(BINARY), "--help"], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--synthetic", proc.stdout)
        self.assertEqual(proc.stderr, "")

    def test_an_unknown_argument_exits_one_without_capture(self):
        proc = subprocess.run([str(BINARY), "--nope"], capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 1)


@unittest.skipIf(ll is None, SKIP)
class CtlTests(unittest.TestCase):
    def test_start_no_longer_reports_the_helper_missing_with_the_default_binary(self):
        spawned = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ):
            os.environ.pop("LARMOR_LISTEN_BIN", None)
            base = Path(tmp)

            def spawn(b, out, apps):
                spawned.append(apps)
                raise RuntimeError("stop here: the capture is never started")

            try:
                why = listen_ctl.start(base=base, ready=lambda: True, spawn=spawn, kill=lambda p, s: None,
                                       sleep=lambda s: None, wait_s=0.0)
            except RuntimeError:
                why = ""
            self.assertNotIn("isn't built", why)
            self.assertEqual(spawned, [[]])                # it got as far as spawning


if __name__ == "__main__":
    unittest.main()
