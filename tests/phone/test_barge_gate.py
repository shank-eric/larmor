"""Barge-in after the 10/28 TV test: voice counts only from when a reply is audible, and with the
speaker gate on, barge-in voice is scored against the voiceprint before playback pauses.

ear.Barge runs on synthetic frames with fake checks. speaker_log.BargeCheck and the gate's
`min_s` run with a fake embedder, so no model loads. Larmor's Python 3.12 only (numpy and
onnxruntime); under Apple's 3.9 these tests skip.
"""
import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
    import larmor_ear as ear
    import speaker_log
    import speaker_report
except Exception as exc:  # noqa: BLE001
    ear = speaker_log = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

FRAME_S = 512 / 16000


def frames_for(seconds):
    return int(round(seconds / FRAME_S))


class FakeCheck:
    def __init__(self, verdict=None):
        self.verdict = verdict

    def poll(self):
        return self.verdict


class Player:
    """Feeds frames to a Barge the way the ear loop does, and records when it would pause."""

    def __init__(self, barge, gate_on=False):
        self.barge = barge
        self.gate_on = gate_on
        self.speech = []
        self.held = False
        self.pauses = []                # (frame index, why)

    def run(self, seconds, voiced=True, sounding=True, speaking=True):
        for _ in range(frames_for(seconds)):
            index = len(self.speech)
            self.speech.append(np.full(512, index, dtype=np.float32))
            self.barge.count(index, voiced, sounding, speaking, self.held)
            can_barge = (self.barge.voice_s >= ear.BARGE_IN_S or self.barge.check is not None) \
                and not self.held and speaking
            why = self.barge.step(self.speech, can_barge, lambda: self.gate_on)
            if why:
                self.held = True
                self.pauses.append((index, why))


@unittest.skipIf(ear is None, SKIP)
class BargeTests(unittest.TestCase):
    def test_voice_before_the_reply_is_audible_does_not_count(self):
        player = Player(ear.Barge())
        player.run(2.0, sounding=False)            # the TV, while the reply renders its first audio
        self.assertEqual(player.pauses, [])
        self.assertEqual(player.barge.voice_s, 0.0)
        start = len(player.speech)
        player.run(0.5)
        [(index, why)] = player.pauses
        self.assertEqual(why, "voice")
        self.assertEqual(index - start + 1, math.ceil(ear.BARGE_IN_S / FRAME_S))   # 0.25 s heard: pause
        player.run(1.0)
        self.assertAlmostEqual(player.barge.voice_s, 1.5, delta=FRAME_S)       # from playback only

    def test_the_count_starts_over_when_the_agent_goes_quiet(self):
        player = Player(ear.Barge())
        player.run(0.2)
        player.run(0.1, speaking=False)
        player.run(0.2)
        self.assertEqual(player.pauses, [])
        self.assertAlmostEqual(player.barge.voice_s, 0.2, delta=FRAME_S)

    def test_a_gap_between_sentences_neither_counts_nor_resets(self):
        player = Player(ear.Barge())
        player.run(0.15)
        player.run(0.5, sounding=False)
        player.run(0.15)
        self.assertEqual(len(player.pauses), 1)

    def test_gate_scores_only_voice_from_playback_and_waits_for_the_check(self):
        started = []

        def start_check(audio, voice_s):
            started.append((audio, voice_s))
            return FakeCheck(None)

        player = Player(ear.Barge(start_check), gate_on=True)
        player.run(1.0, sounding=False)
        first_audible = len(player.speech)
        player.run(1.0)
        self.assertEqual(player.pauses, [], "no pause while the check runs: the reply plays on")
        [(audio, voice_s)] = started                # one check at a time
        self.assertEqual(float(audio[0]), first_audible)
        self.assertAlmostEqual(voice_s, speaker_log.BARGE_SCORE_S, delta=FRAME_S)
        self.assertEqual(len(audio), frames_for(voice_s) * 512)

    def test_below_the_threshold_keeps_talking_and_scores_a_fresh_window(self):
        checks = []

        def start_check(audio, voice_s):
            checks.append(FakeCheck("ignore"))
            return checks[-1]

        player = Player(ear.Barge(start_check), gate_on=True)
        player.run(0.6)
        self.assertEqual(len(checks), 1)
        player.run(0.6)
        self.assertEqual(player.pauses, [])
        self.assertEqual(len(checks), 2, "the next half second of voice gets its own check")

    def test_at_or_above_the_threshold_pauses_and_commit_counts_from_that_window(self):
        verdicts = iter(["ignore", "pass"])
        player = Player(ear.Barge(lambda audio, voice_s: FakeCheck(next(verdicts))), gate_on=True)
        player.run(1.2)
        [(_, why)] = player.pauses
        self.assertEqual(why, "their voice")
        self.assertLess(player.barge.voice_s, ear.COMMIT_S, "TV voice before the passing window doesn't commit")

    def test_a_failed_check_pauses_as_without_the_gate(self):
        player = Player(ear.Barge(lambda audio, voice_s: FakeCheck("fail_open")), gate_on=True)
        player.run(0.6)
        [(_, why)] = player.pauses
        self.assertEqual(why, "speaker check failed open")

    def test_gate_off_pauses_at_once_and_never_checks(self):
        started = []
        player = Player(ear.Barge(lambda audio, voice_s: started.append(1)), gate_on=False)
        player.run(0.3)
        self.assertEqual([why for _, why in player.pauses], ["voice"])
        self.assertEqual(started, [])

    def test_a_check_that_answers_after_the_reply_ended_is_dropped(self):
        check = FakeCheck(None)
        player = Player(ear.Barge(lambda audio, voice_s: check), gate_on=True)
        player.run(0.6)
        check.verdict = "pass"
        player.run(0.1, speaking=False)
        self.assertEqual(player.pauses, [])
        self.assertIsNone(player.barge.check)


@unittest.skipIf(ear is None, SKIP)
class MouthSoundingTests(unittest.TestCase):
    def test_sounding_only_while_audio_is_due_or_paused(self):
        class Sink:
            ref_rate = 24000

            def play(self, pcm):
                pass

            def flush(self):
                pass

        saved = ear.ENGINE
        ear.ENGINE = "http://127.0.0.1:9"          # never the real engine
        self.addCleanup(setattr, ear, "ENGINE", saved)
        mouth = ear.Mouth(Sink(), tempfile.mkdtemp())
        self.assertFalse(mouth.sounding)
        mouth.playing = True                        # inside a line, its first audio not here yet
        self.assertTrue(mouth.speaking)
        self.assertFalse(mouth.sounding)
        mouth.play_until = time.time() + 1.0
        self.assertTrue(mouth.sounding)
        mouth.pause()
        self.assertTrue(mouth.sounding)
        mouth.stop()
        self.assertFalse(mouth.sounding)


def unit(index):
    vector = np.zeros(256)
    vector[index] = 1.0
    return vector


def scoring(score):
    """A unit vector whose cosine with unit(0) is `score`."""
    return score * unit(0) + np.sqrt(1 - score * score) * unit(1)


class FakeEmbedder:
    def __init__(self, vector, delay_s=0.0, fail=False):
        self.vector, self.delay_s, self.fail = vector, delay_s, fail

    def __call__(self, samples):
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("model blew up")
        return self.vector


def voice(seconds):
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


@unittest.skipIf(speaker_log is None, SKIP)
class SpeakerSide(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.messages = []
        self.saved_env = {k: os.environ.pop(k, None) for k in ("LARMOR_SPEAKER_GATE", "LARMOR_SPEAKER_THRESHOLD")}
        self.addCleanup(self._restore_env)
        # a check's deadline is real time, and a loaded machine misses it: only the test of the deadline
        # itself (below) may see a fail_open that was not asked for
        self.addCleanup(setattr, speaker_log, "BARGE_TIMEOUT_S", speaker_log.BARGE_TIMEOUT_S)
        speaker_log.BARGE_TIMEOUT_S = 30.0

    def _restore_env(self):
        for key, value in self.saved_env.items():
            if value is not None:
                os.environ[key] = value

    def speaker(self, embedder, voiceprint=True, gate=None):
        if voiceprint:
            (self.base / speaker_log.VOICEPRINT_NAME).write_text(json.dumps(
                {"model": speaker_log.MODEL_NAME, "threshold": 0.33, "vector": list(unit(0))}))
        if gate is not None:
            (self.base / speaker_log.GATE_FILE).write_text(json.dumps(gate))
        speaker = speaker_log.SpeakerLog(self.base, embedder=embedder,
                                         log=lambda *parts: self.messages.append(" ".join(map(str, parts))))
        speaker._daily_readiness = lambda: None
        return speaker

    def lines(self):
        path = self.base / speaker_log.LOG_NAME
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def verdict(self, check, timeout=2.0):
        deadline = time.time() + timeout
        while check.poll() is None and time.time() < deadline:
            time.sleep(0.005)
        while (all(line["wall_clock"] != check.wall_clock for line in self.lines())
               and time.time() < deadline):                     # the verdict is set just before its line is written
            time.sleep(0.005)
        return check.poll()


@unittest.skipIf(speaker_log is None, SKIP)
class BargeCheckTests(SpeakerSide):
    def test_at_or_above_the_barge_threshold_passes_and_is_logged(self):
        speaker = self.speaker(FakeEmbedder(scoring(0.25)), gate={"mode": "on"})
        self.assertEqual(self.verdict(speaker.barge_check(voice(0.6), 0.5, 100.0)), "pass")
        [line] = self.lines()
        self.assertEqual((line["kind"], line["barge"], line["score"], line["barge_threshold"], line["gate_mode"]),
                         ("barge", "pass", 0.25, speaker_log.BARGE_THRESHOLD, "on"))
        self.assertEqual((line["wall_clock"], line["voice_s"]), (100.0, 0.5))
        self.assertIn("latency_ms", line)
        self.assertEqual(len(line["emb"]), 256)
        self.assertTrue(any(m.startswith("barge gate: pass 0.50 s voice score 0.25") for m in self.messages))

    def test_below_the_barge_threshold_is_ignored(self):
        speaker = self.speaker(FakeEmbedder(scoring(0.14)))
        self.assertEqual(self.verdict(speaker.barge_check(voice(0.6), 0.5, 1.0)), "ignore")
        self.assertEqual(self.lines()[0]["barge"], "ignore")

    def test_the_barge_threshold_is_read_from_speaker_gate_json(self):
        speaker = self.speaker(FakeEmbedder(scoring(0.25)), gate={"mode": "on", "barge_threshold": 0.3})
        self.assertEqual(self.verdict(speaker.barge_check(voice(0.6), 0.5, 1.0)), "ignore")
        self.assertEqual(self.lines()[0]["barge_threshold"], 0.3)

    def test_fails_open_on_an_error_or_no_voiceprint(self):
        cases = [(self.speaker(FakeEmbedder(None, fail=True)), voice(0.6), "model blew up"),
                 (self.speaker(FakeEmbedder(scoring(0.0)), voiceprint=False), voice(0.6), "no voiceprint")]
        for index, (speaker, audio, why) in enumerate(cases):
            with self.subTest(why=why):
                if why == "no voiceprint":
                    (self.base / speaker_log.VOICEPRINT_NAME).unlink()
                self.assertEqual(self.verdict(speaker.barge_check(audio, 0.5, float(index))), "fail_open")
                self.assertEqual(self.lines()[-1]["why"], why)

    def test_too_little_audio_keeps_talking(self):
        speaker = self.speaker(FakeEmbedder(scoring(0.9)))
        self.assertEqual(self.verdict(speaker.barge_check(voice(0.1), 0.5, 1.0)), "ignore")
        self.assertEqual(self.lines()[-1]["why"], "too little audio")

    def test_a_slow_check_fails_open_at_the_deadline_and_its_late_answer_is_dropped(self):
        saved = speaker_log.BARGE_TIMEOUT_S
        speaker_log.BARGE_TIMEOUT_S = 0.05
        try:
            speaker = self.speaker(FakeEmbedder(scoring(0.9), delay_s=0.3))
            check = speaker.barge_check(voice(0.6), 0.5, 1.0)
            started = time.perf_counter()
            self.assertEqual(self.verdict(check), "fail_open")
            self.assertLess(time.perf_counter() - started, 0.25)
            time.sleep(0.4)
            self.assertEqual(check.poll(), "fail_open")
        finally:
            speaker_log.BARGE_TIMEOUT_S = saved
        self.assertEqual([line["barge"] for line in self.lines()], ["fail_open"])

    def test_the_report_skips_barge_lines(self):
        speaker = self.speaker(FakeEmbedder(scoring(0.5)))
        self.verdict(speaker.barge_check(voice(0.6), 0.5, 5.0))
        speaker._append({"wall_clock": 6.0, "model": speaker_log.MODEL_NAME, "speech_s": 2.0, "emb": [0.0] * 256})
        self.assertEqual([turn["wall_clock"] for turn in speaker_report.load_turns(self.base, 0.0)], [6.0])


@unittest.skipIf(speaker_log is None, SKIP)
class MinSpeechTests(SpeakerSide):
    def test_the_short_minimum_is_0_75_s_and_settable(self):
        speaker = self.speaker(FakeEmbedder(scoring(0.2)), gate={"mode": "on"})
        self.assertEqual(speaker.gate_config()["min_s"], 0.75)
        self.assertFalse(speaker.gate(voice(1.0), 1.0, "since I've got"))     # 1.0 s at 0.20: dropped
        self.assertTrue(speaker.gate(voice(0.6), 2.0, "yeah"))
        (self.base / speaker_log.GATE_FILE).write_text(json.dumps({"mode": "on", "min_s": 1.5}))
        self.assertTrue(speaker.gate(voice(1.0), 3.0, "since I've got"))
        self.assertEqual([(line["gate"], line["min_s"]) for line in self.lines()],
                         [("drop", 0.75), ("short", 0.75), ("short", 1.5)])

    def test_bad_values_fall_back_to_the_defaults(self):
        speaker = self.speaker(FakeEmbedder(scoring(0.2)),
                               gate={"mode": "on", "min_s": "soon", "barge_threshold": [1]})
        config = speaker.gate_config()
        self.assertEqual((config["min_s"], config["barge_threshold"]),
                         (speaker_log.SHADOW_MIN_SPEECH_S, speaker_log.BARGE_THRESHOLD))
        (self.base / speaker_log.GATE_FILE).write_text(json.dumps({"mode": "on", "min_s": -1}))
        self.assertEqual(speaker.gate_config()["min_s"], speaker_log.SHADOW_MIN_SPEECH_S)


if __name__ == "__main__":
    unittest.main()
