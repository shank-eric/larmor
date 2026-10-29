"""The burst guard (SpeakerLog.burst_drop and its hooks in the ear): a Mac-mic turn with under
`short_s` of speech is dropped when the gate or the windows dropped another Mac-mic turn, or the ear
ignored other voices, in the previous `short_tv_s` seconds. Fake embedders score by loudness, as in
test_speaker_windows. The window opens on windows drops and ignored other voices, not on a whole-turn gate
drop, and a reply soon after the agent spoke passes. Larmor's Python 3.12+; under Apple's 3.9 these tests skip.
"""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
    import speaker_log
    import larmor_ear as ear
    import test_speaker_windows as sw
    import test_ear_inject as inject
    import test_ear_smoke as smoke
except Exception as exc:  # noqa: BLE001
    speaker_log = ear = sw = inject = smoke = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

SR, USER, TV = 16000, 0.3, 0.1


@unittest.skipIf(speaker_log is None, SKIP)
class BurstGuardTests(unittest.TestCase if sw is None else sw.SpeakerSide):
    def guard(self, **gate):
        speaker = self.speaker(sw.LoudEmbedder(), gate=dict({"mode": "on"}, **gate))
        speaker.note_other("windows drop", 100.0)       # a TV turn the speaker windows dropped
        return speaker

    def test_a_whole_turn_gate_drop_alone_does_not_open_the_window(self):
        speaker = self.speaker(sw.LoudEmbedder(), gate={"mode": "on"})
        self.assertFalse(speaker.gate(sw.tone(2.0, TV), time.time(), "a wrongly dropped reply"))
        self.assertIsNone(speaker.last_other)
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), time.time() + 1.0, "Yeah"))

    def test_a_short_turn_just_after_the_agent_spoke_passes_inside_an_open_window(self):
        speaker = self.guard()
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=2.0))
        [line] = [m for m in self.messages if "keep short turn" in m]
        self.assertRegex(line, r"^speaker gate: keep short turn 0\.\d s, 2\.0 s after the agent spoke "
                               r"\(reply grace 6 s\), 3\.0 s after other voices \(windows drop\) 'Yes'$")
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=-1.5))   # still talking
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=6.0))    # on the edge

    def test_a_short_turn_outside_the_reply_grace_is_still_dropped(self):
        speaker = self.guard()
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=6.5))
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=40.0))
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=None))

    def test_short_reply_s_is_a_key_and_a_bad_value_fails_toward_keeping(self):
        speaker = self.guard(short_reply_s=2)
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=3.0))
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=1.0))
        speaker = self.guard(short_reply_s=0)               # no grace beyond the agent still talking
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 103.0, "Yes", agent_gap=0.5))
        self.assertEqual(self.guard().gate_config()["short_reply_s"], 6.0)
        for bad in ("junk", -2, "nan"):
            self.assertEqual(self.guard(short_reply_s=bad).gate_config()["short_reply_s"], 6.0, bad)
        self.assertEqual(self.guard(short_reply_s=99).gate_config()["short_reply_s"], 15.0)

    def test_a_short_turn_soon_after_a_drop_is_dropped_and_logged(self):
        speaker = self.guard()
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 101.3, "Quite nice"))
        [line] = [m for m in self.messages if "burst guard" in m]
        self.assertRegex(line, r"^speaker gate: DROP short turn 0\.\d s, 1\.3 s after other voices "
                               r"\(windows drop\), burst guard 10 s 'Quite nice'$")

    def test_a_turn_under_half_a_second_is_dropped_too_though_it_is_never_embedded(self):
        speaker = self.guard()
        calls = speaker.embedder.calls
        self.assertTrue(speaker.burst_drop(sw.tone(0.3, USER), 100.5, "RP4"))
        self.assertEqual(speaker.embedder.calls, calls)

    def test_a_short_turn_outside_the_window_is_kept(self):
        speaker = self.guard()
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 110.5, "Yeah"))
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 109.5, "Yeah"))
        self.assertFalse([m for m in self.messages if "burst guard" in m and "Yeah" not in m])

    def test_a_turn_of_short_s_or_more_is_not_touched_and_takes_the_normal_gate_path(self):
        speaker = self.guard()
        self.assertFalse(speaker.burst_drop(sw.tone(1.0, USER), 101.0, "that's done, thanks"))
        self.assertTrue(speaker.gate(sw.tone(1.0, USER), 101.0, "that's done, thanks"))     # scores 0.8
        self.assertEqual(self.lines()[-1]["gate"], "pass")

    def test_short_s_is_a_key(self):
        speaker = self.guard(short_s=0.4)
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 101.0, "yes"))
        self.assertTrue(speaker.burst_drop(sw.tone(0.25, USER), 101.0, "yes"))

    def test_short_tv_s_0_turns_it_off_and_a_missing_key_means_ten(self):
        speaker = self.guard(short_tv_s=0)
        self.assertEqual(speaker.gate_config()["short_tv_s"], 0)
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 101.0, "yes"))
        speaker = self.guard()
        config = speaker.gate_config()
        self.assertEqual((config["short_s"], config["short_tv_s"]), (0.75, 10.0))

    def test_a_bad_value_turns_the_guard_off_and_a_big_one_is_cut(self):
        for gate in ({"short_tv_s": "junk"}, {"short_tv_s": -3}, {"short_s": -1}, {"short_s": "x"},
                     {"short_tv_s": "nan"}, {"short_s": 0}):
            speaker = self.guard(**gate)
            self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 101.0, "yes"), gate)
        del self.messages[:]
        speaker = self.guard(short_tv_s="junk")
        speaker.gate_config()
        speaker.gate_config()
        self.assertEqual(len([m for m in self.messages if "short_tv_s 'junk'" in m]), 1)     # logged once
        config = self.guard(short_tv_s=500, short_s="inf").gate_config()
        self.assertEqual((config["short_tv_s"], config["short_s"]), (30.0, 1.5))
        self.assertEqual(self.guard(short_tv_s="5").gate_config()["short_tv_s"], 5.0)

    def test_the_file_is_reread_so_the_guard_switches_without_a_restart(self):
        speaker = self.guard()
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 101.0, "yes"))
        (self.base / speaker_log.GATE_FILE).write_text('{"mode": "on", "short_tv_s": 0}')
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 101.0, "yes"))

    def test_no_earlier_drop_means_no_guard(self):
        speaker = self.speaker(sw.LoudEmbedder())
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 100.0, "yes"))

    def test_ignored_other_voices_and_a_windows_drop_start_the_window_too(self):
        speaker = self.speaker(sw.LoudEmbedder())
        speaker.note_other("ignored", 50.0)
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 52.0, "yes"))
        self.assertIn("(ignored)", self.messages[-1])
        speaker.note_other("windows drop", 80.0)
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 85.0, "yes"))
        self.assertIn("5.0 s after other voices (windows drop)", self.messages[-1])

    def test_a_burst_guard_drop_does_not_extend_the_window(self):
        speaker = self.guard()
        self.assertTrue(speaker.burst_drop(sw.tone(0.6, USER), 106.0, "a"))
        self.assertFalse(speaker.burst_drop(sw.tone(0.6, USER), 112.0, "b"))

    def test_a_failure_keeps_the_turn(self):
        speaker = self.guard()
        self.assertFalse(speaker.burst_drop(None, 101.0, "yes"))
        self.assertIn("burst guard failed", self.messages[-1])


@unittest.skipIf(ear is None, SKIP)
class EarBurstGuardTests(sw.EarLoopTests if sw is not None else unittest.TestCase):
    """main() with a fake mic: a TV turn the speaker windows drop, then a short blip a second later."""
    SCHEDULE = [(1.0, 0), (3.0, TV), (1.2, 0), (0.6, USER), (3.0, 0)]

    def test_a_short_blip_right_after_a_dropped_tv_turn_never_reaches_the_agent(self):
        turns = self.run_main(self.SCHEDULE, {"mode": "on"})
        self.assertEqual(turns, [])

    def test_the_same_blip_after_a_whole_turn_gate_drop_alone_is_delivered(self):
        turns = self.run_main(self.SCHEDULE, {"mode": "on", "windows": False})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])

    def test_the_same_blip_right_after_the_agent_spoke_is_delivered(self):
        class Spoke(ear.Mouth):
            """The agent finished speaking two seconds ago, whenever it is asked."""
            play_until = property(lambda self: time.time() - 2.0, lambda self, value: None)
        saved = ear.Mouth
        ear.Mouth = Spoke
        self.addCleanup(setattr, ear, "Mouth", saved)
        turns = self.run_main(self.SCHEDULE, {"mode": "on"})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])

    def test_the_same_blip_with_the_guard_off_is_delivered(self):
        turns = self.run_main(self.SCHEDULE, {"mode": "on", "short_tv_s": 0})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])

    def test_the_blip_is_delivered_when_the_tv_was_long_ago(self):
        # the schedule runs at a quarter of real time, so 1 s of window is 4 s of schedule
        turns = self.run_main([(1.0, 0), (3.0, TV), (14.0, 0), (0.6, USER), (3.0, 0)],
                              {"mode": "on", "short_tv_s": 1.0})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])

    def test_with_windows_on_a_blip_after_a_long_tv_stretch_is_dropped_too(self):
        turns = self.run_main([(1.0, 0), (12.0, TV), (1.2, 0), (0.6, USER), (3.0, 0)], {"mode": "on"})
        self.assertEqual([t["text"] for t in turns if t["text"] == "user words"], [])

    def test_the_reply_gap_counts_from_the_segment_start_when_trailing_tv_was_cut(self):
        """A short reply that runs into TV: the turn ends on the TV, which is cut, so end minus kept length
        reads late. The gap handed to the guard must come from the segment start instead."""
        class Spoke(ear.Mouth):
            play_until = property(lambda self: 1000.0, lambda self, value: None)       # a fixed agent end
        saved = ear.Mouth
        ear.Mouth = Spoke
        self.addCleanup(setattr, ear, "Mouth", saved)
        asked = []
        real = speaker_log.SpeakerLog.burst_drop

        def spy(this, audio, wall_clock, text="", agent_gap=None):
            asked.append((wall_clock - len(audio) / SR - 1000.0, agent_gap, text))
            return real(this, audio, wall_clock, text, agent_gap)
        with __import__("unittest.mock").mock.patch.object(speaker_log.SpeakerLog, "burst_drop", spy):
            self.run_main([(1.0, 0), (0.6, USER), (4.0, TV), (3.0, 0)], {"mode": "on"}, pace=1.0)   # real time
        self.assertTrue(asked, "the reply never reached the guard")
        late, gap, _ = asked[0]
        self.assertLess(gap, late - 0.2, (gap, late))

    def test_ignored_chunks_of_other_voices_open_the_window(self):
        """Only the ear's trimming of a long TV stretch calls note_other("ignored"), so the test fails
        without that call."""
        from unittest import mock
        kinds = []
        real = speaker_log.SpeakerLog.note_other

        def record(this, kind, now=None):
            kinds.append(kind)
            return real(this, kind, now)
        with mock.patch.object(speaker_log.SpeakerLog, "note_other", record):
            self.run_main([(1.0, 0), (12.0, TV), (0.5, 0)], {"mode": "on"}, pace=0.1)
        self.assertIn("ignored", kinds)


@unittest.skipIf(ear is None, SKIP)
class TurnStartTests(unittest.TestCase):
    def test_the_start_is_the_earlier_of_the_end_minus_length_and_the_segment_start(self):
        # a 1 s reply whose trailing TV was cut: the check ended at 110, the kept audio is 1 s, but the
        # segment began at 104.9
        self.assertAlmostEqual(ear.turn_start(110.0, SR, 104.9), 104.9)
        self.assertAlmostEqual(ear.turn_start(110.0, 8 * SR, 104.9), 102.0)       # a long turn: its length wins
        self.assertAlmostEqual(ear.turn_start(110.0, SR, 0.0), 109.0)             # no segment start known

    def test_a_reply_four_seconds_after_the_agent_passes_though_its_trailing_tv_was_cut(self):
        speaker_gap = ear.turn_start(110.0, SR, 104.9) - 101.0          # the agent finished at 101
        self.assertAlmostEqual(speaker_gap, 3.9)
        self.assertGreater(110.0 - 1.0 - 101.0, 6.0)                    # the old estimate: outside the grace


@unittest.skipIf(smoke is None, SKIP)
class BargeInTests(smoke.MainRunTests if smoke is not None else unittest.TestCase):
    """A short interrupting turn (a paused blip that is not a backchannel) is a barge-in: the guard never
    sees it, even in an open window."""

    def test_a_short_barge_in_in_an_open_window_is_delivered_and_the_guard_is_never_asked(self):
        (self.base / speaker_log.VOICEPRINT_NAME).write_text(smoke.json.dumps(
            {"model": speaker_log.MODEL_NAME, "threshold": -2.0, "vector": [1.0] * 256}))
        (self.base / speaker_log.GATE_FILE).write_text(smoke.json.dumps({"mode": "on", "barge_threshold": -2.0}))
        ear.Mouth = smoke.FakeMouth
        ear.transcribe = lambda audio: "Wait, stop."
        asked = []
        saved = speaker_log.SpeakerLog.__init__, speaker_log.SpeakerLog.burst_drop

        def opened(this, *args, **kwargs):
            saved[0](this, *args, **kwargs)
            this.last_other = (time.time() - 1.0, "windows drop")        # the window is open

        def spy(this, *args, **kwargs):
            asked.append(args)
            return saved[1](this, *args, **kwargs)
        speaker_log.SpeakerLog.__init__, speaker_log.SpeakerLog.burst_drop = opened, spy
        self.addCleanup(lambda: (setattr(speaker_log.SpeakerLog, "__init__", saved[0]),
                                 setattr(speaker_log.SpeakerLog, "burst_drop", saved[1])))
        chunk_s = ear.FRAME * smoke.CHUNK_FRAMES / ear.SR

        class Blip(smoke.FakeMicAudio):
            def frames(inner):
                chunk = ear.FRAME * smoke.CHUNK_FRAMES
                quiet = np.zeros(chunk, dtype=np.float32)
                loud = (0.3 * np.sin(np.arange(chunk) * 2 * np.pi * 220 / ear.SR)).astype(np.float32)
                for index, samples in enumerate([quiet] * 8 + [loud] * 5 + [quiet] * 30):
                    mouth = ear.Control.mouth
                    if mouth is not None and not any(kind == "stop" for kind, _ in mouth.events):
                        mouth.chunk = index
                        mouth.speaking = True
                        mouth.sounding = mouth.paused or index >= 4
                    time.sleep(0.02)
                    yield samples
        self.audio = Blip()
        thread, errors = self.start_main()
        self.finish(thread, errors, timeout=30.0)
        turns = [t for t in self.turns() if t.get("type") == "turn"]
        self.assertEqual([(t["text"], t["interrupted_agent"]) for t in turns], [("Wait, stop.", True)])
        self.assertEqual(asked, [])
        self.assertLess(chunk_s * 5, 0.75)                               # the blip was a short turn


@unittest.skipIf(inject is None, SKIP)
class PhoneTurnTests(inject.InjectTests if inject is not None else unittest.TestCase):
    """A phone press (away mode) is a channel "phone" turn that never reaches the speaker gate, so the
    guard cannot touch it however soon after a dropped Mac-mic turn it comes."""

    def test_a_short_phone_press_right_after_a_drop_is_delivered(self):
        speaker = speaker_log.SpeakerLog(self.base, embedder=sw.LoudEmbedder(), log=lambda *parts: None)
        speaker.note_other("windows drop")
        speaker.burst_drop = lambda *args: self.fail("the guard was asked about a phone turn")
        body = self.post(np.concatenate([inject.silence(0.4), inject.tone(0.6), inject.silence(0.4)]))
        self.assertTrue(body["ok"])
        (line,) = self.lines()
        self.assertEqual((line["channel"], line["text"]), ("phone", "open the pod bay doors"))

    @property
    def base(self):
        return Path(self.tmp.name)


for _cls in (EarBurstGuardTests, PhoneTurnTests, BargeInTests):       # only their own tests, not the base class's
    _base = _cls.__mro__[1]
    for _name in dir(_base):
        if _name.startswith("test_") and _name not in _cls.__dict__:
            setattr(_cls, _name, None)
del _cls, _base, _name      # or the loader would find the base class here and run all of it


if __name__ == "__main__":
    unittest.main()
