"""speaker_log.py: the fbank front end, the ResNet34 embedder and the background log of
Mac-mic turn embeddings. Uses the real model in models/. Larmor's Python 3.12 only (numpy and
onnxruntime); under Apple's 3.9 these tests skip.
"""
import json
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
    import speaker_log
except Exception as exc:  # noqa: BLE001
    speaker_log = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

SAMPLE_RATE = 16000


def voice_like(seconds, pitch=140.0, seed=0):
    """A buzzy harmonic tone with some noise: enough structure for the model to embed."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    tone = sum(np.sin(2 * np.pi * pitch * harmonic * t) / harmonic for harmonic in range(1, 12))
    return (0.1 * tone + 0.01 * rng.standard_normal(len(t))).astype(np.float32)


@unittest.skipIf(speaker_log is None, SKIP)
class FeatureTests(unittest.TestCase):
    def test_fbank_shape_and_mean_normalized(self):
        features = speaker_log.fbank(voice_like(1.0))
        self.assertEqual(features.shape, (98, 80))       # 25 ms frames every 10 ms
        self.assertLess(float(np.abs(features.mean(axis=0)).max()), 1e-3)

    def test_fbank_of_too_little_audio_is_empty(self):
        self.assertEqual(speaker_log.fbank(np.zeros(100, dtype=np.float32)).shape, (0, 80))

    def test_trim_quiet_keeps_the_speech_and_a_margin(self):
        quiet = np.zeros(SAMPLE_RATE, dtype=np.float32)
        audio = np.concatenate([quiet, voice_like(1.0), quiet])
        trimmed = speaker_log.trim_quiet(audio)
        self.assertAlmostEqual(len(trimmed) / SAMPLE_RATE, 1.1, delta=0.02)
        self.assertEqual(len(speaker_log.trim_quiet(quiet)), 0)


@unittest.skipIf(speaker_log is None, SKIP)
class EmbedderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.embedder = speaker_log.Embedder()

    def test_unit_vector_of_256(self):
        vector = self.embedder(voice_like(2.0))
        self.assertEqual(vector.shape, (256,))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=4)

    def test_same_source_scores_higher_than_a_different_one(self):
        first = self.embedder(voice_like(2.0, pitch=140.0, seed=1))
        again = self.embedder(voice_like(2.0, pitch=140.0, seed=2))
        other = self.embedder(voice_like(2.0, pitch=260.0, seed=3))
        self.assertGreater(float(first @ again), float(first @ other))


class FailingEmbedder:
    def __call__(self, samples):
        raise RuntimeError("model blew up")


@unittest.skipIf(speaker_log is None, SKIP)
class SpeakerLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.messages = []

    def log(self, *parts):
        self.messages.append(" ".join(str(part) for part in parts))

    def lines(self):
        path = self.base / speaker_log.LOG_NAME
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_a_turn_becomes_one_private_line_with_its_wall_clock(self):
        speaker = speaker_log.SpeakerLog(self.base, log=self.log)
        quiet = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        speaker.submit(np.concatenate([quiet, voice_like(2.0), quiet]), 1234.5)
        speaker.turns.join()
        [line] = self.lines()
        self.assertEqual(line["wall_clock"], 1234.5)
        self.assertEqual(line["model"], speaker_log.MODEL_NAME)
        self.assertAlmostEqual(line["speech_s"], 2.1, delta=0.05)
        self.assertEqual(line["dur_s"], 3.0)
        self.assertEqual(len(line["emb"]), 256)
        self.assertGreater(line["embed_ms"], 0)
        mode = stat.S_IMODE(os.stat(self.base / speaker_log.LOG_NAME).st_mode)
        self.assertEqual(mode, 0o600)

    def test_too_little_speech_writes_nothing(self):
        speaker = speaker_log.SpeakerLog(self.base, log=self.log)
        speaker.submit(voice_like(0.3), 1.0)
        speaker.turns.join()
        self.assertEqual(self.lines(), [])

    def test_a_long_turn_embeds_only_its_last_seconds(self):
        speaker = speaker_log.SpeakerLog(self.base, log=self.log)
        line = speaker.line(voice_like(10.0), 1.0)
        self.assertAlmostEqual(line["speech_s"], 10.0, delta=0.1)
        self.assertLess(line["embed_ms"], 2000)

    def test_a_failure_is_logged_and_the_worker_keeps_going(self):
        speaker = speaker_log.SpeakerLog(self.base, embedder=FailingEmbedder(), log=self.log)
        speaker.submit(voice_like(1.0), 1.0)
        speaker.turns.join()
        speaker.embedder = speaker_log.Embedder()
        speaker.submit(voice_like(1.0), 2.0)
        speaker.turns.join()
        self.assertTrue(any("model blew up" in message for message in self.messages))
        self.assertEqual([line["wall_clock"] for line in self.lines()], [2.0])

    def test_start_is_off_by_env_or_without_the_model(self):
        saved_env, saved_model = os.environ.get("LARMOR_SPEAKER_LOG"), speaker_log.MODEL
        try:
            os.environ["LARMOR_SPEAKER_LOG"] = "0"
            self.assertIsNone(speaker_log.start(self.base, log=self.log))
            os.environ.pop("LARMOR_SPEAKER_LOG")
            speaker_log.MODEL = self.base / "missing.onnx"
            self.assertIsNone(speaker_log.start(self.base, log=self.log))
            self.assertTrue(any("no model" in message for message in self.messages))
        finally:
            speaker_log.MODEL = saved_model
            if saved_env is not None:
                os.environ["LARMOR_SPEAKER_LOG"] = saved_env


if __name__ == "__main__":
    unittest.main()
