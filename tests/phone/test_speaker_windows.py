"""Speaker windows (speaker_log.plan_turn, TurnWindows, SpeakerLog.decide and the after-turn
work) and the ear loop splitting a turn that mixes the user with a TV. Fake embedders score by
loudness, so a loud "user" and a quieter "TV" can be laid out in time. Larmor's Python 3.12+;
under Apple's 3.9 these tests skip.
"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    import speaker_log
    import larmor_ear as ear
except Exception as exc:  # noqa: BLE001
    speaker_log = ear = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

import phone_contracts as pc  # noqa: E402

FRAME = 512
SR = 16000
USER, TV = 0.3, 0.1                     # amplitudes of the fake voices


def unit(index):
    vector = np.zeros(256)
    vector[index] = 1.0
    return vector


def scoring(score, voice=1):
    """A unit vector scoring `score` against the voiceprint (unit 0). Each voice has its own
    direction off the voiceprint, so two voices are as unlike as real speakers are."""
    return score * unit(0) + np.sqrt(1 - score * score) * unit(voice)


def tone(seconds, amplitude, pitch=200.0):
    t = np.arange(int(round(seconds * SR / FRAME)) * FRAME) / SR
    return (amplitude * np.sin(2 * np.pi * pitch * t)).astype(np.float32)


class LoudEmbedder:
    """Scores the user's loudness as 0.8 and anything quieter as 0.05, a different voice. Records
    its threads."""

    def __init__(self, delay_s=0.0):
        self.delay_s = delay_s
        self.threads = set()
        self.calls = 0

    def __call__(self, samples):
        self.threads.add(threading.get_ident())
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        return scoring(0.8) if rms > 0.14 else scoring(0.05, voice=2)


def seconds_of(audio, amplitude):
    """Seconds of `audio` in frames as loud as a tone of `amplitude`."""
    level = amplitude * 2 / np.pi                # mean |x| of a sine
    return sum(1 for frame in frames_of(audio)
               if abs(float(np.abs(frame).mean()) - level) < level * 0.2) * FRAME / SR


def frames_of(audio):
    return [audio[i:i + FRAME] for i in range(0, len(audio) - FRAME + 1, FRAME)]


@unittest.skipIf(speaker_log is None, SKIP)
class PlanTurnTests(unittest.TestCase):
    HOP = 23                            # what TurnWindows uses at 512-sample frames

    def windows(self, scores):
        return [(k * self.HOP, 2 * self.HOP, s) for k, s in enumerate(scores)]

    def plan(self, scores, probs=None, n=None, **kw):
        n = n if n is not None else (len(scores) + 1) * self.HOP
        probs = probs if probs is not None else [0.9] * n
        return speaker_log.plan_turn(n, self.HOP, self.windows(scores), probs, 0.33, frame=FRAME, **kw)

    def test_all_the_users_passes_whole(self):
        plan = self.plan([0.6, 0.7, 0.5, 0.6])
        self.assertEqual((plan["outcome"], plan["cuts"], plan["keep"]), ("pass", [], [(0, 5 * self.HOP)]))

    def test_all_other_voices_is_dropped(self):
        plan = self.plan([0.1, 0.05, 0.2, 0.1])
        self.assertEqual((plan["outcome"], plan["keep"], plan["kept_s"]), ("drop", [], 0))

    def test_tv_then_user_then_tv_keeps_the_user_with_cuts_snapped_to_a_pause(self):
        scores = [0.1, 0.1, 0.1, 0.6, 0.7, 0.6, 0.1, 0.1, 0.1]
        n = 10 * self.HOP
        probs = [0.9] * n
        probs[3 * self.HOP - 4] = 0.05           # a gap between words near the first cut
        plan = self.plan(scores, probs=probs, n=n)
        self.assertEqual(plan["outcome"], "split")
        self.assertEqual(len(plan["keep"]), 1)
        (lo, hi), = plan["keep"]
        # Slot 3 is covered by a user window, so the TV run is slots 0 to 2. The cut before the
        # user ends inside that run, at the quiet frame, not at the slot edge (69) or the pad (61).
        self.assertEqual(plan["cuts"][0], (0, 3 * self.HOP - 4))
        self.assertEqual(lo, 3 * self.HOP - 4)
        # the user's last window (5) covers slots 5 and 6: the cut after starts inside slot 7
        self.assertGreater(hi, 7 * self.HOP)
        self.assertLess(hi, 8 * self.HOP)
        self.assertEqual(plan["cuts"][1][1], n)

    def test_a_turn_that_ended_on_other_voices_cuts_its_short_tail(self):
        scores = [0.6, 0.6, 0.6, 0.1]
        self.assertEqual(self.plan(scores)["outcome"], "pass")
        plan = self.plan(scores, cut_end=True)
        self.assertEqual(plan["outcome"], "split")
        self.assertEqual(plan["cuts"][-1][1], 5 * self.HOP)

    def test_a_single_low_window_mid_turn_is_not_cut(self):
        plan = self.plan([0.6, 0.6, 0.1, 0.1, 0.6, 0.6])
        # one window low leaves its slots covered by a user window on one side: nothing cut
        self.assertEqual(plan["outcome"], "pass")
        plan = self.plan([0.6, 0.6, 0.1, 0.6, 0.6])
        self.assertEqual(plan["outcome"], "pass")

    def test_drop_min_s_sets_the_shortest_run_that_is_cut(self):
        scores = [0.6, 0.6, 0.1, 0.1, 0.1, 0.6, 0.6]
        self.assertEqual(self.plan(scores)["outcome"], "split")
        self.assertEqual(self.plan(scores, drop_min_s=3.0)["outcome"], "pass")

    def test_unknown_windows_count_as_the_users(self):
        plan = self.plan([0.1, 0.1, speaker_log.UNKNOWN, 0.1, 0.1])
        self.assertNotEqual(plan["outcome"], "drop")
        self.assertIn(speaker_log.UNKNOWN, [label for label, _ in plan["slots"]])

    def test_a_turn_without_a_full_window_or_anything_scored_is_left_to_the_whole_turn_gate(self):
        self.assertIsNone(speaker_log.plan_turn(30, self.HOP, [], [0.9] * 30, 0.33, frame=FRAME))
        self.assertIsNone(self.plan([speaker_log.QUIET, speaker_log.QUIET]))


class SpeakerSide(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.messages = []
        saved = {k: os.environ.pop(k, None) for k in ("LARMOR_SPEAKER_GATE", "LARMOR_SPEAKER_THRESHOLD")}
        self.addCleanup(lambda: [os.environ.__setitem__(k, v) for k, v in saved.items() if v is not None])

    def speaker(self, embedder, gate=None, voiceprint=True):
        if voiceprint:
            (self.base / speaker_log.VOICEPRINT_NAME).write_text(json.dumps(
                {"model": speaker_log.MODEL_NAME, "threshold": 0.33, "vector": list(unit(0))}))
        (self.base / speaker_log.GATE_FILE).write_text(json.dumps(gate or {"mode": "on"}))
        speaker = speaker_log.SpeakerLog(self.base, embedder=embedder,
                                         log=lambda *parts: self.messages.append(" ".join(map(str, parts))))
        speaker._daily_readiness = lambda: None
        return speaker

    def lines(self, kind=None, timeout=5.0):
        path = self.base / speaker_log.LOG_NAME
        deadline = time.time() + timeout
        while True:
            lines = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            if kind is None or any(line.get("kind") == kind for line in lines) or time.time() > deadline:
                return lines
            time.sleep(0.02)

    def fed(self, speaker, audio, gate=None):
        windows = speaker.turn_windows(FRAME)
        for frame in frames_of(audio):
            windows.feed(frame, 0.9 if np.abs(frame).mean() > 0.01 else 0.0)
            time.sleep(0.0005)
        windows.wait(2.0)
        return windows


@unittest.skipIf(speaker_log is None, SKIP)
class ConfigTests(SpeakerSide):
    def test_defaults_and_bad_values(self):
        speaker = self.speaker(LoudEmbedder())
        config = speaker.gate_config()
        self.assertEqual((config["windows"], config["window_threshold"], config["drop_min_s"],
                          config["end_on_other"], config["log_cut_text"], config["save_audio"]),
                         (True, None, 1.5, True, True, False))
        (self.base / speaker_log.GATE_FILE).write_text(json.dumps(
            {"mode": "on", "windows": "off", "window_threshold": 0.25, "drop_min_s": -1,
             "end_on_other": False, "log_cut_text": "nonsense", "save_audio": True}))
        config = speaker.gate_config()
        self.assertEqual((config["windows"], config["window_threshold"], config["drop_min_s"],
                          config["end_on_other"], config["log_cut_text"], config["save_audio"]),
                         (False, 0.25, 1.5, False, True, True))
        self.assertIsNone(speaker.turn_windows(FRAME))

    def test_the_window_threshold_defaults_to_the_turn_threshold(self):
        speaker = self.speaker(LoudEmbedder())
        self.assertEqual(speaker.turn_windows(FRAME).threshold, 0.33)
        speaker = self.speaker(LoudEmbedder(), gate={"mode": "on", "threshold": 0.4})
        self.assertEqual(speaker.turn_windows(FRAME).threshold, 0.4)
        speaker = self.speaker(LoudEmbedder(), gate={"mode": "on", "threshold": 0.4, "window_threshold": 0.2})
        self.assertEqual(speaker.turn_windows(FRAME).threshold, 0.2)


@unittest.skipIf(speaker_log is None, SKIP)
class TurnWindowsTests(SpeakerSide):
    def test_a_window_every_hop_scored_off_the_feeding_thread_and_quiet_ones_skipped(self):
        embedder = LoudEmbedder()
        speaker = self.speaker(embedder)
        audio = np.concatenate([tone(3.0, USER), np.zeros(3 * SR, dtype=np.float32)])
        windows = self.fed(speaker, audio)
        n = len(audio) // FRAME
        self.assertEqual(len(windows.scores), (n - windows.size) // windows.hop + 1)
        self.assertNotIn(threading.get_ident(), embedder.threads)
        self.assertIn(speaker_log.QUIET, windows.scores.values())
        self.assertLess(embedder.calls, len(windows.scores))

    def test_a_backlog_skips_windows_as_unknown(self):
        speaker = self.speaker(LoudEmbedder(delay_s=0.3))
        windows = speaker.turn_windows(FRAME)
        for frame in frames_of(tone(6.0, USER)):
            windows.feed(frame, 0.9)
        self.assertGreater(windows.skipped, 0)
        self.assertIn(speaker_log.UNKNOWN, windows.scores.values())

    def test_other_run_starts_after_the_user_and_resets_when_they_talk_again(self):
        speaker = self.speaker(LoudEmbedder())
        windows = self.fed(speaker, np.concatenate([tone(3.0, USER), tone(3.0, TV)]))
        self.assertTrue(windows.has_user())
        self.assertGreater(windows.other_run_s(), 1.4)
        self.assertLess(windows.other_run_s(), 3.3)       # from the first TV window to now
        for frame in frames_of(tone(2.0, USER)):
            windows.feed(frame, 0.9)
        windows.wait(2.0)
        self.assertEqual(windows.other_run_s(), 0.0)

    def test_only_other_voices_can_be_trimmed_and_the_rest_keeps_its_windows(self):
        speaker = self.speaker(LoudEmbedder())
        windows = self.fed(speaker, tone(10.0, TV))
        self.assertFalse(windows.has_user())
        n = windows.ignorable(windows.size)
        self.assertEqual(n, round(speaker_log.IGNORE_CHUNK_S * SR / FRAME))
        before = len(windows.frames)
        windows.drop_before(n)
        self.assertEqual((len(windows.frames), windows.offset), (before - n, n))
        # windows that still reach into the frames left stay (with clusters off: only those starting there)
        self.assertTrue(all(start + windows.size > n for start in windows.scores))
        self.assertTrue(any(start < n for start in windows.scores))
        self.assertEqual(windows.ignorable(windows.size), 0)     # too little left
        speaker = self.speaker(LoudEmbedder())
        windows = self.fed(speaker, np.concatenate([tone(2.0, USER), tone(10.0, TV)]))
        self.assertEqual(windows.ignorable(windows.size), 0)     # the user was heard

    def test_kept_audio_leaves_out_the_tv(self):
        speaker = self.speaker(LoudEmbedder())
        audio = np.concatenate([tone(4.0, TV), tone(3.0, USER)])
        windows = self.fed(speaker, audio)
        kept = windows.kept_audio(audio)
        self.assertLess(len(kept), len(audio) - 2 * SR)
        self.assertGreater(len(kept), 2.5 * SR)


@unittest.skipIf(speaker_log is None, SKIP)
class DecideTests(SpeakerSide):
    def transcriber(self):
        heard = []

        def transcribe(audio):
            heard.append(audio)
            return "user words" if np.abs(audio).max() > 0.2 else "tv words"
        return transcribe, heard

    def test_a_mixed_turn_transcribes_only_the_user_and_logs_the_cut_text_after(self):
        speaker = self.speaker(LoudEmbedder())
        background, cut_heard = self.transcriber()
        speaker.transcribe = background
        audio = np.concatenate([tone(4.0, TV), tone(3.0, USER), tone(4.0, TV)])
        windows = self.fed(speaker, audio)
        transcribe, heard = self.transcriber()
        result = speaker.decide(windows, audio, windows.probs, transcribe)
        self.assertEqual((result["text"], result["emit"]), ("user words", True))
        self.assertEqual(len(heard), 1)
        tv_in_kept = seconds_of(heard[0], TV)
        self.assertLess(len(heard[0]), 5.5 * SR)
        # of 8 s of TV, at most the slot either side of the user plus the pad stays
        self.assertLess(tv_in_kept, 2.0)
        self.assertEqual(cut_heard, [], "nothing more is transcribed before the turn goes out")
        speaker.after_turn(result["job"], True)
        lines = self.lines(kind="windows")
        windows_line = [line for line in lines if line.get("kind") == "windows"][0]
        self.assertEqual((windows_line["outcome"], windows_line["text"], windows_line["cut_text"]),
                         ("split", "user words", "tv words tv words"))
        self.assertEqual(len(windows_line["cuts"]), 2)
        turn_line = [line for line in lines if "kind" not in line][0]
        self.assertEqual((turn_line["gate"], turn_line["windows"], turn_line["wall_clock"]),
                         ("split", True, windows_line["wall_clock"]))
        self.assertTrue(any("speaker windows: cut: 'tv words" in m for m in self.messages))

    def test_a_turn_of_only_other_voices_is_dropped_without_a_transcript(self):
        speaker = self.speaker(LoudEmbedder())
        speaker.transcribe, _ = self.transcriber()
        audio = tone(5.0, TV)
        windows = self.fed(speaker, audio)
        transcribe, heard = self.transcriber()
        result = speaker.decide(windows, audio, windows.probs, transcribe)
        self.assertEqual((result["emit"], heard), (False, []))
        speaker.after_turn(result["job"], False)
        lines = self.lines(kind="windows")
        self.assertEqual([(line.get("kind"), line.get("gate"), line.get("outcome"), line["text"]) for line in lines],
                         [(None, "drop", None, "tv words"), ("windows", None, "drop", "")])

    def test_a_short_turn_falls_back_to_the_whole_turn_gate(self):
        speaker = self.speaker(LoudEmbedder())
        audio = tone(1.0, USER)
        windows = self.fed(speaker, audio)
        transcribe, heard = self.transcriber()
        result = speaker.decide(windows, audio, windows.probs, transcribe)
        self.assertTrue(result["fallback"])
        self.assertEqual(len(heard), 1)
        self.assertEqual(self.lines(), [])

    def test_log_cut_text_off_transcribes_nothing_more(self):
        speaker = self.speaker(LoudEmbedder(), gate={"mode": "on", "log_cut_text": False})
        speaker.transcribe, cut_heard = self.transcriber()
        audio = np.concatenate([tone(4.0, TV), tone(3.0, USER)])
        windows = self.fed(speaker, audio)
        result = speaker.decide(windows, audio, windows.probs, self.transcriber()[0])
        speaker.after_turn(result["job"], True)
        lines = self.lines(kind="windows")
        self.assertNotIn("cut_text", [line for line in lines if line.get("kind") == "windows"][0])
        self.assertEqual(cut_heard, [])

    def test_save_audio_keeps_the_last_turns_privately(self):
        speaker = self.speaker(LoudEmbedder(), gate={"mode": "on", "save_audio": True})
        speaker.transcribe, _ = self.transcriber()
        audio = np.concatenate([tone(4.0, TV), tone(3.0, USER)])
        windows = self.fed(speaker, audio)
        result = speaker.decide(windows, audio, windows.probs, self.transcriber()[0])
        keep = speaker_log.TURN_AUDIO_KEEP
        speaker_log.TURN_AUDIO_KEEP = 2
        self.addCleanup(setattr, speaker_log, "TURN_AUDIO_KEEP", keep)
        for index in range(3):
            job = dict(result["job"], wall=result["job"]["wall"] + index)
            speaker.after_turn(job, True)
        folder = self.base / speaker_log.TURN_AUDIO_DIR
        deadline = time.time() + 5
        while time.time() < deadline and len([l for l in self.lines() if l.get("kind") == "windows"]) < 3:
            time.sleep(0.02)
        time.sleep(0.1)                 # the third turn's files go after its line
        files = sorted(folder.iterdir())
        self.assertEqual(len(files), 4)
        self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
        self.assertTrue(all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in files))
        meta = json.loads(sorted(folder.glob("*.json"))[-1].read_text())
        self.assertEqual(meta["outcome"], "split")
        self.assertEqual(len(meta["probs"]), len(audio) // FRAME)
        import wave
        with wave.open(str(sorted(folder.glob("*.wav"))[-1])) as saved:
            self.assertEqual((saved.getframerate(), saved.getnframes()), (SR, len(audio)))

    def test_save_audio_keeps_short_turns_from_the_whole_turn_gate_too(self):
        speaker = self.speaker(LoudEmbedder(), gate={"mode": "on", "save_audio": True})
        self.assertTrue(speaker.gate(tone(1.0, USER), 1000.5, "yes"))
        folder = self.base / speaker_log.TURN_AUDIO_DIR
        deadline = time.time() + 5
        while time.time() < deadline and len(list(folder.glob("*.json")) if folder.exists() else []) < 1:
            time.sleep(0.02)
        meta = json.loads(next(folder.glob("*.json")).read_text())
        self.assertEqual((meta["kind"], meta["gate"], meta["text"]), ("gate", "pass", "yes"))
        self.assertNotIn("emb", meta)


class FakeMic:
    """Audio's surface for main(): plays a schedule of (seconds, amplitude) and ends. Paced at
    `pace` of real time, and records which second of the schedule is playing."""

    def __init__(self, schedule, pace=0.25):
        self.schedule, self.pace = schedule, pace
        self.state = "starting"
        self.mic_rate, self.ref_rate = SR, 48000
        self.at_s = 0.0

    @property
    def up(self):
        return self.state == "up"

    def start(self):
        self.state = "up"

    def stop(self, state="paused"):
        self.state = state

    def close(self):
        self.stop("stopped")

    def play(self, pcm):
        pass

    def flush(self):
        pass

    def frames(self):
        chunk = FRAME * 4
        for seconds, amplitude in self.schedule:
            samples = tone(chunk / SR, amplitude) if amplitude else np.zeros(chunk, dtype=np.float32)
            for _ in range(int(round(seconds / (chunk / SR)))):
                time.sleep(chunk / SR * self.pace)
                self.at_s += chunk / SR
                yield samples


class MidSentenceTurn:
    """Smart Turn that hears anything shorter than 9 s as stopping mid-sentence, longer as done."""

    def __init__(self, *args):
        pass

    def p_complete(self, audio):
        return 0.01 if len(audio) / SR < 9.0 else 0.99


@unittest.skipIf(ear is None, SKIP)
class OtherRunCountsTests(unittest.TestCase):
    def test_a_short_run_never_counts(self):
        self.assertFalse(ear.other_run_counts(1.0, None, 2.5))
        self.assertFalse(ear.other_run_counts(1.0, 0.99, 2.5))

    def test_a_run_counts_before_smart_turn_has_judged_or_when_it_says_done(self):
        self.assertTrue(ear.other_run_counts(2.5, None, 2.5))
        self.assertTrue(ear.other_run_counts(2.5, 0.5, 2.5))
        self.assertTrue(ear.other_run_counts(2.5, ear.OTHER_MID_P, 2.5))

    def test_a_run_does_not_count_while_the_users_words_stop_mid_sentence(self):
        self.assertFalse(ear.other_run_counts(2.5, 0.01, 2.5))
        self.assertFalse(ear.other_run_counts(6.0, 0.19, 2.5))

    def test_a_run_counts_at_the_cap_whatever_smart_turn_says(self):
        self.assertTrue(ear.other_run_counts(ear.MAX_OTHER_S, 0.01, 2.5))

    def test_with_his_words_heard_a_run_smart_turn_has_not_judged_yet_waits_for_it(self):
        self.assertFalse(ear.other_run_counts(1.5, None, 1.5, judged=True))
        self.assertFalse(ear.other_run_counts(3.0, None, 2.5, judged=True))
        self.assertFalse(ear.other_run_counts(ear.MAX_OTHER_S - 0.1, None, 2.5, judged=True))
        # judged: the verdict decides, as before
        self.assertTrue(ear.other_run_counts(3.0, 0.5, 2.5, judged=True))
        self.assertFalse(ear.other_run_counts(3.0, 0.01, 2.5, judged=True))

    def test_an_unjudged_run_still_counts_at_the_cap_so_nothing_hangs(self):
        self.assertTrue(ear.other_run_counts(ear.MAX_OTHER_S, None, 2.5, judged=True))
        self.assertTrue(ear.other_run_counts(ear.MAX_OTHER_S, None, 1.5, judged=True))

    def test_with_no_words_of_his_an_unjudged_run_counts_at_the_floor_as_before(self):
        self.assertTrue(ear.other_run_counts(1.5, None, 1.5, judged=False))
        self.assertFalse(ear.other_run_counts(1.4, None, 1.5, judged=False))


@unittest.skipIf(ear is None, SKIP)
class EarLoopTests(unittest.TestCase):
    def setUp(self):
        import test_ear_smoke as smoke
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        names = ("Audio", "Vad", "SmartTurn", "PhoneSink", "transcribe", "ENGINE", "OUT", "INFO",
                 "PAUSED", "BASE", "ROUTER")
        saved = {name: getattr(ear, name) for name in names}
        saved_embedder = speaker_log.Embedder
        saved_control = (ear.Control.mouth, ear.Control.audio)

        def restore():
            for name, value in saved.items():
                setattr(ear, name, value)
            speaker_log.Embedder = saved_embedder
            ear.Control.mouth, ear.Control.audio = saved_control
        self.addCleanup(restore)
        ear.Vad, ear.SmartTurn, ear.PhoneSink = smoke.LoudnessVad, smoke.AlwaysDoneTurn, smoke.FakePhoneSink
        speaker_log.Embedder = LoudEmbedder
        self.heard = []

        def transcribe(audio):
            self.heard.append((self.mic.at_s, audio))
            return "user words" if np.abs(audio).max() > 0.2 else "tv words"
        ear.transcribe = transcribe
        ear.ENGINE = "http://127.0.0.1:9"
        ear.OUT, ear.INFO, ear.PAUSED, ear.BASE = (self.base / "turns.jsonl", self.base / "ear.json",
                                                   self.base / "paused", self.base)
        (self.base / speaker_log.VOICEPRINT_NAME).write_text(json.dumps(
            {"model": speaker_log.MODEL_NAME, "threshold": 0.33, "vector": list(unit(0))}))

    def run_main(self, schedule, gate, pace=0.25):
        (self.base / speaker_log.GATE_FILE).write_text(json.dumps(gate))
        self.mic = FakeMic(schedule, pace)
        ear.Audio = lambda: self.mic
        errors = []

        def run():
            try:
                ear.main()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(120)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        time.sleep(0.5)                 # the after-turn work
        return pc.read_jsonl(ear.OUT)

    def speaker_lines(self):
        return pc.read_jsonl(self.base / speaker_log.LOG_NAME)

    def test_a_turn_between_tv_talk_keeps_only_the_user_and_ends_while_the_tv_goes_on(self):
        turns = self.run_main([(1.0, 0), (4.0, TV), (3.0, USER), (6.0, TV), (2.0, 0)], {"mode": "on"})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])
        at_s, audio = next((at, audio) for at, audio in self.heard if np.abs(audio).max() > 0.2)
        self.assertLess(at_s, 14.0, "the turn ended while the TV was still talking")
        loud = seconds_of(audio, USER)
        tv = seconds_of(audio, TV)
        self.assertGreater(loud, 2.9)
        # of 10 s of TV, at most a slot plus the pad stays at each edge of the user (≈1 s)
        self.assertLess(tv, 2.2)
        windows = [line for line in self.speaker_lines() if line.get("kind") == "windows"]
        self.assertEqual(windows[0]["outcome"], "split")
        self.assertTrue(windows[0]["cut_text"])

    def test_other_voices_in_the_middle_of_a_sentence_do_not_split_the_turn(self):
        # the user, 4 s scored as other voices (their own voice dipping, say), the user again
        ear.SmartTurn = MidSentenceTurn
        turns = self.run_main([(1.0, 0), (3.0, USER), (4.0, TV), (3.0, USER), (2.0, 0)], {"mode": "on"})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])
        audio = next(audio for _, audio in self.heard if np.abs(audio).max() > 0.2)
        self.assertGreater(seconds_of(audio, USER), 5.5)

    def test_other_voices_after_an_unfinished_sentence_end_the_turn_at_the_cap(self):
        ear.SmartTurn = MidSentenceTurn
        turns = self.run_main([(1.0, 0), (3.0, USER), (16.0, TV), (2.0, 0)], {"mode": "on"})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])
        at_s, audio = next((at, audio) for at, audio in self.heard if np.abs(audio).max() > 0.2)
        self.assertGreater(at_s, 4.0 + ear.MAX_OTHER_S - 1.5, "waited out the unfinished sentence")
        self.assertLess(at_s, 4.0 + ear.MAX_OTHER_S + 1.5)

    def record_hold(self):
        """Record each change of UserVoice.other (the hold poll releases a queued line on it)."""
        log = []
        orig = ear.UserVoice.set
        test = self

        def set_(voice, open_, other=False, now=None):
            if bool(open_ and other) != voice.other:
                log.append((round(test.mic.at_s, 2), bool(open_ and other)))
            return orig(voice, open_, other, now)
        ear.UserVoice.set = set_
        self.addCleanup(setattr, ear.UserVoice, "set", orig)
        return log

    def test_a_held_reply_is_not_released_by_other_voices_in_the_middle_of_a_sentence(self):
        ear.SmartTurn = MidSentenceTurn
        flips = self.record_hold()
        turns = self.run_main([(1.0, 0), (3.0, USER), (4.0, TV), (3.0, USER), (2.0, 0)], {"mode": "on"})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])
        self.assertEqual(flips, [], "voice.other flipped True while his words stopped mid-sentence")

    def test_a_held_reply_is_released_after_the_cap_on_an_unfinished_sentence(self):
        ear.SmartTurn = MidSentenceTurn
        flips = self.record_hold()
        self.run_main([(1.0, 0), (3.0, USER), (16.0, TV), (2.0, 0)], {"mode": "on"})
        released = [at for at, other in flips if other]
        self.assertTrue(released, "an unfinished sentence held the reply past MAX_OTHER_S")
        self.assertGreater(released[0], 4.0 + ear.MAX_OTHER_S - 1.5)
        self.assertLess(released[0], 4.0 + ear.MAX_OTHER_S + 1.5)

    def test_a_held_reply_is_released_when_smart_turn_says_the_sentence_is_done(self):
        flips = self.record_hold()           # AlwaysDoneTurn: the run is a real pause
        self.run_main([(1.0, 0), (3.0, USER), (6.0, TV), (2.0, 0)], {"mode": "on"})
        released = [at for at, other in flips if other]
        self.assertTrue(released)
        self.assertLess(released[0], 4.0 + ear.MAX_OTHER_S - 1.5)

    def test_a_held_reply_is_released_by_the_tv_alone_as_before(self):
        flips = self.record_hold()
        self.run_main([(1.0, 0), (6.0, TV), (2.0, 0)], {"mode": "on"})
        released = [at for at, other in flips if other]
        self.assertTrue(released, "a segment of only other voices still held the reply")
        # the first run of drop_min_s (1.5 s) after it opened at 1 s, not the 8 s cap
        self.assertLess(released[0], 1.0 + 1.5 + 2.0)

    def test_a_run_that_jumps_past_the_pause_cap_unjudged_does_not_end_the_turn(self):
        # reclustering can turn a group of his own windows into "other" at once: the run goes from
        # 0 to over MAX_PAUSE_S in one frame, before Smart Turn has judged his words
        ear.SmartTurn = MidSentenceTurn
        real = speaker_log.TurnWindows.other_run_s
        self.addCleanup(setattr, speaker_log.TurnWindows, "other_run_s", real)
        speaker_log.TurnWindows.other_run_s = (
            lambda windows: (lambda run: max(run, ear.MAX_PAUSE_S + 0.5) if run else run)(real(windows)))
        turns = self.run_main([(1.0, 0), (3.0, USER), (4.0, TV), (3.0, USER), (2.0, 0)], {"mode": "on"})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])
        audio = next(audio for _, audio in self.heard if np.abs(audio).max() > 0.2)
        self.assertGreater(seconds_of(audio, USER), 5.5)

    def test_a_minute_of_tv_alone_is_ignored_and_never_reaches_the_turn_cap(self):
        turns = self.run_main([(1.0, 0), (70.0, TV), (3.0, 0)], {"mode": "on"}, pace=0.03)
        self.assertEqual(turns, [])
        ignored = [line for line in self.speaker_lines() if line.get("outcome") == "ignored"]
        self.assertGreaterEqual(len(ignored), 8)
        self.assertTrue(all(len(audio) < (ear.MAX_TURN_S - 30) * SR for _, audio in self.heard))

    def test_windows_off_hears_the_mixed_turn_whole_as_before(self):
        turns = self.run_main([(1.0, 0), (2.0, TV), (3.0, USER), (2.0, 0)],
                              {"mode": "on", "windows": False}, pace=0.25)
        self.assertEqual(len(turns), 1)
        self.assertFalse([line for line in self.speaker_lines() if line.get("kind") == "windows"])
        audio = self.heard[0][1]
        self.assertGreater(seconds_of(audio, TV), 1.9)


if __name__ == "__main__":
    unittest.main()
