"""The engine's pause watcher: ready -> unloaded -> loading -> ready, with stub workers, and
the streamed render's crossfade and limiter on synthetic pieces.

No model loads and no mlx import: the workers are small threads that follow the real ones'
protocol (set `loaded`, wait for UNLOAD, call the real `_park`, load again), `mlx.core` is a
fake module so `_park` runs without mlx, and the engine's clock sleeps 10 ms instead of 2 s.
"""
import os
import queue
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

try:
    import numpy as np
    import larmor_engine as eng
except Exception as exc:  # noqa: BLE001
    eng = None
    SKIP = "larmor_engine needs numpy and aiohttp: %s" % exc
else:
    SKIP = ""

FAST_CLOCK = types.SimpleNamespace(time=time.time, strftime=time.strftime, sleep=lambda _s: time.sleep(0.01))


@unittest.skipIf(eng is None, SKIP)
class WatchPauseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paused = Path(self.tmp.name) / "paused"
        self.gate = threading.Event()               # holds a reloading worker in "loading"
        self.gate.set()
        self.hold_park = threading.Event()          # holds a worker just before it parks
        self.hold_park.set()
        self.unload_seen = {"stt": 0, "tts": 0}
        self.reloads = {"stt": 0, "tts": 0}         # workers that got past _park
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.core = types.SimpleNamespace(clear_cache=lambda: None)
        patches = [
            mock.patch.object(eng, "PAUSED", self.paused),
            mock.patch.object(eng, "UNLOAD_AFTER_S", 600.0),
            mock.patch.object(eng, "time", FAST_CLOCK),
            mock.patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mlx.core}),
            mock.patch.object(eng, "log", lambda *a: None),
            mock.patch.object(eng, "STATE", dict(eng.STATE, state="ready", stt=True, tts=True)),
            mock.patch.object(eng, "stt_jobs", queue.Queue()),
            mock.patch.object(eng, "tts_jobs", queue.Queue()),
            mock.patch.object(eng, "loaded", {n: threading.Event() for n in ("stt", "tts")}),
            mock.patch.object(eng, "unloaded", {n: threading.Event() for n in ("stt", "tts")}),
            mock.patch.object(eng, "reload", {n: threading.Event() for n in ("stt", "tts")}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.stop_watcher)           # runs before the patches come off
        for name, jobs in (("stt", eng.stt_jobs), ("tts", eng.tts_jobs)):
            eng.loaded[name].set()
            threading.Thread(target=self.worker, args=(name, jobs), daemon=True).start()
        self.watcher = threading.Thread(target=eng.watch_pause, daemon=True)
        self.watcher.start()

    def worker(self, name, jobs):
        """Stands in for stt_worker/tts_worker: serve until UNLOAD, park, load again."""
        while True:
            job = jobs.get()
            if job is eng.UNLOAD:
                self.unload_seen[name] += 1
                self.hold_park.wait()
                eng._park(name)                       # the real one: blocks until `reload` is set
                self.reloads[name] += 1
                self.gate.wait()                      # "loading the model"
                eng.STATE[name] = True
                eng.loaded[name].set()

    def stop_watcher(self):
        self.gate.set()
        self.paused.unlink(missing_ok=True)           # so the last pass, run with the limit at 0, does nothing
        eng.UNLOAD_AFTER_S = 0                        # the loop's exit condition
        self.watcher.join(5)

    def age_pause(self, seconds):
        self.paused.write_text("")
        old = time.time() - seconds
        os.utime(str(self.paused), (old, old))

    def wait(self, cond, what, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.01)
        self.fail("timed out waiting for %s (state %r)" % (what, eng.STATE["state"]))

    def settle(self, seconds=0.3):
        time.sleep(seconds)                           # the watcher polls every 10 ms here

    def test_a_long_pause_unloads_both_models_and_the_end_of_it_loads_them_again(self):
        self.gate.clear()
        self.age_pause(1000)
        self.wait(lambda: eng.STATE["state"] == "unloaded", "unloaded")
        self.assertEqual(self.unload_seen, {"stt": 1, "tts": 1})
        self.assertEqual((eng.STATE["stt"], eng.STATE["tts"]), (False, False))
        self.assertFalse(eng.loaded["stt"].is_set() or eng.loaded["tts"].is_set(), "jobs get a 503 while unloaded")
        self.settle()
        self.assertEqual(eng.STATE["state"], "unloaded", "stays unloaded while the pause lasts")
        self.assertEqual(self.reloads, {"stt": 0, "tts": 0}, "the workers stay parked until the pause ends")

        self.paused.unlink()
        self.wait(lambda: eng.STATE["state"] == "loading", "loading")
        self.settle()
        self.assertEqual(eng.STATE["state"], "loading", "not ready until both workers have loaded")
        self.gate.set()
        self.wait(lambda: eng.STATE["state"] == "ready", "ready")
        self.assertTrue(eng.loaded["stt"].is_set() and eng.loaded["tts"].is_set())
        self.assertEqual((eng.STATE["stt"], eng.STATE["tts"]), (True, True))

    def test_a_pause_shorter_than_the_limit_keeps_the_models(self):
        self.age_pause(10)
        self.settle()
        self.assertEqual(eng.STATE["state"], "ready")
        self.assertEqual(self.unload_seen, {"stt": 0, "tts": 0})

    def test_no_pause_keeps_the_models(self):
        self.settle()
        self.assertEqual(eng.STATE["state"], "ready")
        self.assertEqual(self.unload_seen, {"stt": 0, "tts": 0})

    def test_a_pause_that_is_not_ready_yet_is_left_alone(self):
        eng.STATE["state"] = "loading"
        self.age_pause(1000)
        self.settle()
        self.assertEqual(eng.STATE["state"], "loading")
        self.assertEqual(self.unload_seen, {"stt": 0, "tts": 0})

    def test_it_can_unload_again_after_a_reload(self):
        self.age_pause(1000)
        self.wait(lambda: eng.STATE["state"] == "unloaded", "first unload")
        self.paused.unlink()
        self.wait(lambda: eng.STATE["state"] == "ready", "ready again")
        self.assertEqual(self.reloads, {"stt": 1, "tts": 1})
        self.hold_park.clear()                        # the workers get the second UNLOAD but do not park yet
        self.age_pause(1000)
        self.wait(lambda: self.unload_seen == {"stt": 2, "tts": 2}, "second UNLOAD received")
        self.settle()
        self.assertEqual(eng.STATE["state"], "ready", "not unloaded until the workers have parked again")
        self.hold_park.set()
        self.wait(lambda: eng.STATE["state"] == "unloaded", "second unload")
        self.assertEqual((eng.STATE["stt"], eng.STATE["tts"]), (False, False))
        self.settle()
        self.assertEqual(self.reloads, {"stt": 1, "tts": 1}, "the second park waits for its own reload")

    def test_zero_never_unloads(self):
        eng.UNLOAD_AFTER_S = 0
        self.watcher.join(5)
        self.assertFalse(self.watcher.is_alive(), "the watcher has nothing to do")
        self.age_pause(10 ** 6)
        self.settle()
        self.assertEqual(eng.STATE["state"], "ready")
        self.assertEqual(self.unload_seen, {"stt": 0, "tts": 0})

    def test_paused_for_is_zero_without_the_file(self):
        self.assertEqual(eng._paused_for(), 0.0)
        self.age_pause(100)
        self.assertAlmostEqual(eng._paused_for(), 100, delta=5)


class Loop:
    """Stands in for the asyncio loop: runs what the render thread schedules at once."""

    @staticmethod
    def call_soon_threadsafe(fn, *args):
        fn(*args)


@unittest.skipIf(eng is None, SKIP)
class StreamOneTests(unittest.TestCase):
    SR = 24000
    HOLD = eng.HOLD_TOKENS * SR // 25 if eng else 0         # held back from an early piece
    X = int(eng.XFADE_S * SR) if eng else 0                 # the crossfade

    def setUp(self):
        for name, value in (("STREAM_GAIN", 2.0), ("LIMIT_KNEE", 0.8)):
            p = mock.patch.object(eng, name, value)
            p.start()
            self.addCleanup(p.stop)

    def run_pieces(self, pieces, cancel=False):
        """Render the given (wave, final) pieces; return (samples as floats, seconds returned, closed).

        `closed` is read as _stream_one returns, with the test still holding the generator, so only
        an explicit close() sets it (a dropped generator would be closed by refcounting anyway)."""
        closed, gens = [], []

        def fake_pieces(model, text, first, cancel_ev=None):
            def gen():
                try:
                    yield from pieces
                finally:
                    closed.append(True)
            gens.append(gen())
            return gens[-1]

        sink = {"q": queue.Queue(), "cancel": threading.Event()}
        if cancel:
            sink["cancel"].set()
        with mock.patch.object(eng, "_pieces", fake_pieces):
            dur = eng._stream_one(None, self.SR, "x", sink, Loop())
        closed = bool(closed)
        chunks = []
        while not sink["q"].empty():
            chunks.append(np.frombuffer(sink["q"].get_nowait(), dtype=np.int16))
        out = np.concatenate(chunks).astype(np.float32) / 32767 if chunks else np.zeros(0, dtype=np.float32)
        return out, dur, closed

    def test_the_next_render_crossfades_in_over_the_held_back_tail(self):
        n1, n2 = 12000, 20000
        early = np.full(n1, 0.1, dtype=np.float32)
        final = np.full(n2, 0.3, dtype=np.float32)
        out, dur, closed = self.run_pieces([(early, False), (final, True)])
        join = n1 - self.HOLD - self.X                      # where the early piece stopped
        self.assertEqual(len(out), n2, "every sample of the final render is sent once")
        self.assertAlmostEqual(dur, n2 / self.SR)
        np.testing.assert_allclose(out[:join], 0.2, atol=1e-3)               # 0.1 x gain 2
        ramp = out[join:join + self.X]
        self.assertAlmostEqual(float(ramp[0]), 0.2, delta=0.01)
        self.assertAlmostEqual(float(ramp[-1]), 0.6, delta=0.01)             # 0.3 x gain 2
        self.assertTrue((np.diff(ramp) >= -1e-4).all(), "a ramp from one render to the next, no step")
        np.testing.assert_allclose(out[join + self.X:n2 - int(0.02 * self.SR)], 0.6, atol=1e-3)

    def test_the_final_piece_fades_out_its_last_20_ms(self):
        out, _, _ = self.run_pieces([(np.full(9000, 0.25, dtype=np.float32), True)])
        fade = int(0.02 * self.SR)
        self.assertAlmostEqual(float(out[-fade - 1]), 0.5, delta=0.01)
        self.assertLess(abs(float(out[-1])), 0.01)
        self.assertTrue((np.diff(out[-fade:]) <= 1e-4).all())

    def test_loud_audio_is_limited_softly_not_clipped(self):
        wave = np.full(9000, 0.6, dtype=np.float32)         # x gain 2 = 1.2, past full scale
        out, _, _ = self.run_pieces([(np.concatenate([wave, -wave]), True)])
        peak = float(np.abs(out).max())
        self.assertGreater(peak, 0.9)
        self.assertLess(peak, 0.999, "eased toward full scale, never flat at it")
        self.assertGreater(float(out[100]), 0.0)
        self.assertLess(float(out[-1000]), 0.0, "the sign is kept")

    def test_limit_is_linear_below_the_knee_and_never_passes_full_scale(self):
        a = np.array([0.0, 0.3, 0.8, -0.8, 1.0, 5.0, -5.0], dtype=np.float32)
        lim = eng._limit(a)
        np.testing.assert_allclose(lim[:4], a[:4], atol=1e-6)
        self.assertTrue((np.abs(lim) <= 1.0).all())
        self.assertGreater(lim[4], 0.8)
        self.assertLess(lim[4], lim[5])
        self.assertEqual(np.sign(lim[6]), -1)

    def test_an_early_piece_too_short_to_send_adds_nothing(self):
        tiny = np.full(self.HOLD + self.X - 1, 0.1, dtype=np.float32)
        out, _, _ = self.run_pieces([(tiny, False), (np.full(5000, 0.1, dtype=np.float32), True)])
        self.assertEqual(len(out), 5000)

    def test_a_cancel_stops_the_render_and_closes_the_generator(self):
        out, dur, closed = self.run_pieces([(np.full(9000, 0.1, dtype=np.float32), True)], cancel=True)
        self.assertEqual((len(out), dur), (0, 0.0))
        self.assertTrue(closed, "_stream_one closes the render itself rather than leaving it suspended")


if __name__ == "__main__":
    unittest.main()
