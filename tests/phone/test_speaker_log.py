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
from unittest import mock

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

    def start_with(self, gate=None, env=None):
        """speaker_log.start in self.base with the model load stubbed (no 26 MB load)."""
        names = ("LARMOR_SPEAKER_LOG", "LARMOR_SPEAKER_GATE")
        saved, saved_embedder = {name: os.environ.pop(name, None) for name in names}, speaker_log.Embedder
        if gate is not None:
            (self.base / speaker_log.GATE_FILE).write_text(json.dumps(gate))
        os.environ.update(env or {})
        speaker_log.Embedder = lambda *args, **kwargs: object()
        try:
            return speaker_log.start(self.base, log=self.log)
        finally:
            speaker_log.Embedder = saved_embedder
            for name in names:
                os.environ.pop(name, None)
                if saved[name] is not None:
                    os.environ[name] = saved[name]

    def test_start_is_off_with_no_gate_file_and_no_env(self):
        self.assertIsNone(self.start_with())

    def test_start_is_off_with_the_gate_mode_off(self):
        self.assertIsNone(self.start_with({"mode": "off"}))

    def test_start_is_on_with_the_gate_on(self):
        for mode in ("on", "away"):
            self.assertIsNotNone(self.start_with({"mode": mode}), mode)

    def test_env_forces_the_log_on_with_the_gate_off(self):
        self.assertIsNotNone(self.start_with({"mode": "off"}, {"LARMOR_SPEAKER_LOG": "1"}))
        self.assertIsNone(self.start_with({"mode": "on"}, {"LARMOR_SPEAKER_LOG": "0"}))

    def test_start_is_off_by_env_or_without_the_model(self):
        saved_env, saved_model = os.environ.get("LARMOR_SPEAKER_LOG"), speaker_log.MODEL
        try:
            os.environ["LARMOR_SPEAKER_LOG"] = "0"
            self.assertIsNone(speaker_log.start(self.base, log=self.log))
            os.environ["LARMOR_SPEAKER_LOG"] = "1"
            speaker_log.MODEL = self.base / "missing.onnx"
            self.assertIsNone(speaker_log.start(self.base, log=self.log))
            self.assertTrue(any("no model" in message for message in self.messages))
        finally:
            speaker_log.MODEL = saved_model
            if saved_env is not None:
                os.environ["LARMOR_SPEAKER_LOG"] = saved_env



@unittest.skipIf(speaker_log is None, SKIP)
class LoadTurnsRotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def write(self, name, records):
        with open(str(self.base / name), "w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

    def test_load_turns_reads_both_generations_in_order_and_never_reads_whole(self):
        import phone_contracts
        import speaker_report

        def line(t, **extra):
            return dict({"kind": "turn", "model": speaker_log.MODEL_NAME, "wall_clock": t,
                         "embedding": [0.0]}, **extra)

        self.write("speaker.jsonl.1", [line(1.0), line(2.0), line(3.0), {"kind": "barge_in", "wall_clock": 3.5}])
        self.write("speaker.jsonl", [line(4.0), line(5.0, model="other"), line(6.0)])
        self.write("turns.jsonl.1", [{"type": "turn", "channel": "mic", "wall_clock": 3.0, "text": "old words"}])
        self.write("turns.jsonl", [{"type": "turn", "channel": "mic", "wall_clock": 6.0, "text": "new words"}])
        with mock.patch.object(phone_contracts, "read_jsonl", side_effect=AssertionError("whole read")):
            turns = speaker_report.load_turns(self.base, 0.0)
            recent = speaker_report.load_turns(self.base, 2.5)
        self.assertEqual([t["wall_clock"] for t in turns], [1.0, 2.0, 3.0, 4.0, 6.0])
        self.assertEqual([t["wall_clock"] for t in recent], [3.0, 4.0, 6.0])
        self.assertEqual(recent[0]["text"], "old words")
        self.assertEqual(recent[-1]["text"], "new words")


@unittest.skipIf(speaker_log is None, SKIP)
class ShadowTests(unittest.TestCase):
    """Shadow mode: score and log, never drop."""

    @classmethod
    def setUpClass(cls):
        cls.embedder = speaker_log.Embedder()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.speaker = speaker_log.SpeakerLog(self.base, embedder=self.embedder, log=lambda *parts: None)
        self.speaker._daily_readiness = lambda: None

    def write_voiceprint(self, audio, threshold, model=None):
        body = {"trial": True, "model": model or speaker_log.MODEL_NAME, "count": 1,
                "threshold": threshold, "vector": [float(v) for v in self.embedder(audio)]}
        path = self.base / speaker_log.VOICEPRINT_NAME
        path.write_text(json.dumps(body))
        os.utime(path, (time.time() + 5, time.time() + 5))        # a new mtime even within a second

    def test_no_voiceprint_means_no_shadow_fields(self):
        line = self.speaker.line(voice_like(2.0), 1.0)
        self.assertNotIn("score", line)
        self.assertNotIn("would_pass", line)

    def test_a_turn_gets_its_score_threshold_and_would_pass(self):
        self.write_voiceprint(voice_like(3.0), 0.5)
        line = self.speaker.line(voice_like(3.0), 1.0)
        self.assertGreater(line["score"], 0.99)
        self.assertEqual(line["threshold"], 0.5)
        self.assertTrue(line["would_pass"])

    def test_below_the_threshold_would_fail_but_short_turns_always_pass(self):
        self.write_voiceprint(voice_like(3.0), 1.5)               # nothing can reach it
        self.assertFalse(self.speaker.line(voice_like(2.0), 1.0)["would_pass"])
        self.assertFalse(self.speaker.line(voice_like(1.0), 1.0)["would_pass"])   # over min_s 0.75
        self.assertTrue(self.speaker.line(voice_like(0.6), 1.0)["would_pass"])

    def test_the_voiceprint_is_reread_when_it_changes_and_a_wrong_model_is_ignored(self):
        self.write_voiceprint(voice_like(3.0), 0.5)
        self.assertEqual(self.speaker.line(voice_like(2.0), 1.0)["threshold"], 0.5)
        self.write_voiceprint(voice_like(3.0), 0.4)
        self.assertEqual(self.speaker.line(voice_like(2.0), 1.0)["threshold"], 0.4)
        self.write_voiceprint(voice_like(3.0), 0.4, model="another_model")
        self.assertNotIn("score", self.speaker.line(voice_like(2.0), 1.0))

    def test_gate_settings_read_the_file_and_the_environment_wins(self):
        saved = {k: os.environ.pop(k, None) for k in ("LARMOR_SPEAKER_GATE", "LARMOR_SPEAKER_THRESHOLD")}
        try:
            self.assertEqual(self.speaker.gate_settings(), ("off", None))
            (self.base / speaker_log.GATE_FILE).write_text('{"mode": "on", "threshold": 0.33}')
            self.assertEqual(self.speaker.gate_settings(), ("on", 0.33))
            os.environ["LARMOR_SPEAKER_GATE"] = "away"
            os.environ["LARMOR_SPEAKER_THRESHOLD"] = "0.4"
            self.assertEqual(self.speaker.gate_settings(), ("away", 0.4))
            os.environ["LARMOR_SPEAKER_GATE"] = "bogus"
            self.assertEqual(self.speaker.gate_settings()[0], "off")
            (self.base / speaker_log.GATE_FILE).write_text("not json")
            os.environ.pop("LARMOR_SPEAKER_GATE")
            os.environ.pop("LARMOR_SPEAKER_THRESHOLD")
            self.assertEqual(self.speaker.gate_settings(), ("off", None))
        finally:
            for key, value in saved.items():
                if value is not None:
                    os.environ[key] = value

    def test_gate_applies_in_on_mode_and_in_away_mode_only_while_away(self):
        path = self.base / speaker_log.GATE_FILE
        saved = os.environ.pop("LARMOR_SPEAKER_GATE", None)
        try:
            self.assertFalse(self.speaker.gate_applies(True))
            path.write_text('{"mode": "away"}')
            self.assertTrue(self.speaker.gate_applies(True))
            self.assertFalse(self.speaker.gate_applies(False))
            path.write_text('{"mode": "on"}')
            self.assertTrue(self.speaker.gate_applies(False))
        finally:
            if saved is not None:
                os.environ["LARMOR_SPEAKER_GATE"] = saved

    def gate_lines(self):
        path = self.base / speaker_log.LOG_NAME
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def test_gate_drops_a_long_turn_under_the_threshold_and_logs_it_with_its_text(self):
        self.write_voiceprint(voice_like(3.0), 1.5)               # nothing can reach it
        self.assertFalse(self.speaker.gate(voice_like(2.0), 5.0, "league commentary"))
        [line] = self.gate_lines()
        self.assertEqual((line["gate"], line["gate_mode"], line["text"]), ("drop", "off", "league commentary"))
        self.assertFalse(line["would_pass"])

    def test_gate_passes_a_matching_turn_a_short_turn_and_a_turn_with_no_voiceprint(self):
        self.assertTrue(self.speaker.gate(voice_like(2.0), 1.0, "no voiceprint yet"))
        self.write_voiceprint(voice_like(3.0), 0.5)
        self.assertTrue(self.speaker.gate(voice_like(3.0), 2.0, "me"))
        self.write_voiceprint(voice_like(3.0), 1.5)
        self.assertTrue(self.speaker.gate(voice_like(0.6), 3.0, "yeah"))
        self.assertEqual([line["gate"] for line in self.gate_lines()], ["pass", "pass", "short"])
        self.assertNotIn("text", self.gate_lines()[1])

    def test_the_threshold_override_replaces_the_voiceprints(self):
        self.write_voiceprint(voice_like(3.0), 1.5)
        saved = os.environ.get("LARMOR_SPEAKER_THRESHOLD")
        os.environ["LARMOR_SPEAKER_THRESHOLD"] = "0.2"
        try:
            self.assertTrue(self.speaker.gate(voice_like(3.0), 1.0, "me"))
            self.assertEqual(self.gate_lines()[0]["threshold"], 0.2)
        finally:
            if saved is None:
                os.environ.pop("LARMOR_SPEAKER_THRESHOLD")
            else:
                os.environ["LARMOR_SPEAKER_THRESHOLD"] = saved

    def test_gate_fails_open_on_an_error_or_a_slow_embedding(self):
        self.write_voiceprint(voice_like(3.0), 1.5)
        messages = []
        speaker = speaker_log.SpeakerLog(self.base, embedder=FailingEmbedder(), log=lambda *p: messages.append(p))
        self.assertTrue(speaker.gate(voice_like(2.0), 1.0, "x"))
        self.assertIn("fail open", messages[-1][0])
        saved = speaker_log.GATE_TIMEOUT_S
        speaker_log.GATE_TIMEOUT_S = 0.05
        try:
            speaker.embedder = lambda samples: time.sleep(0.5)
            self.assertTrue(speaker.gate(voice_like(2.0), 2.0, "x"))
            self.assertIn("took too long", messages[-1][0])
        finally:
            speaker_log.GATE_TIMEOUT_S = saved
        self.assertEqual(self.gate_lines(), [])

    def test_the_readiness_summary_is_attempted_once_a_day(self):
        speaker = speaker_log.SpeakerLog(self.base, embedder=self.embedder, log=lambda *parts: None)
        calls = []
        import speaker_report
        saved = speaker_report.write_readiness
        speaker_report.write_readiness = lambda home, embedder=None: calls.append(home) or "Not yet."
        try:
            speaker._daily_readiness()
            speaker._daily_readiness()
        finally:
            speaker_report.write_readiness = saved
        self.assertEqual(len(calls), 1)


@unittest.skipIf(speaker_log is None, SKIP)
class ReadinessTests(unittest.TestCase):
    """speaker_report.readiness against its up-front criteria, on made-up scores."""

    def turns_and_scores(self, days, per_day, low=0.6):
        import datetime
        turns, scores = [], []
        for day in range(days):
            noon = datetime.datetime(2026, 10, 23 + day, 12).timestamp()
            for index in range(per_day):
                turns.append({"wall_clock": noon + 60 * index, "speech_s": 3.0, "text": "hello"})
                scores.append(low + 0.3 * index / per_day)
        return turns, np.array(scores)

    def test_ready_when_every_criterion_holds(self):
        import speaker_report
        turns, scores = self.turns_and_scores(days=5, per_day=70)
        ready, verdict, text = speaker_report.readiness(turns, scores, 0.55, {1.5: [0.2], 3.0: [0.3]})
        self.assertTrue(ready, verdict)
        self.assertEqual(verdict, "Ready to enforce at 0.55, Away mode first.")
        self.assertIn("| Turns of 1.5 s or more | 300 | 350 | yes |", text)
        self.assertNotIn("Days with", text)

    def test_one_long_day_is_enough_when_the_turns_are_there(self):
        import speaker_report
        turns, scores = self.turns_and_scores(days=1, per_day=320)
        ready, verdict, _ = speaker_report.readiness(turns, scores, 0.55, {1.5: [0.2]})
        self.assertTrue(ready, verdict)

    def test_not_yet_names_each_failed_criterion(self):
        import speaker_report
        turns, scores = self.turns_and_scores(days=2, per_day=30, low=0.3)
        ready, verdict, text = speaker_report.readiness(turns, scores, 0.5, {1.5: [0.45]})
        self.assertFalse(ready)
        for reason in ("60 of 300 such turns", "margin over the TTS voice 0.05",
                       "fall below 0.50"):
            self.assertIn(reason, verdict)
        self.assertIn("## Turns of 1.5 s or more below the threshold", text)

    def test_no_tts_clips_is_not_ready(self):
        import speaker_report
        turns, scores = self.turns_and_scores(days=5, per_day=70)
        ready, verdict, _ = speaker_report.readiness(turns, scores, 0.55, None)
        self.assertFalse(ready)
        self.assertIn("no TTS clips", verdict)


if __name__ == "__main__":
    unittest.main()
