"""The noisy-room switch (`room` in speaker-gate.json) on SpeakerLog.gate: quiet is the gate as it was;
noisy drops a turn with under `noisy_min_s` of speech unscored and raises the threshold by
`noisy_threshold_add`. A temp Larmor home and fake embedders, never ~/.larmor. Larmor's Python 3.12+;
under Apple's 3.9 these tests skip.
"""
import json
import sys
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
    import test_speaker_windows as sw
except Exception as exc:  # noqa: BLE001
    speaker_log = ear = sw = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

USER, TV = 0.3, 0.1


class Fixed:
    """Scores every turn `score` against the voiceprint."""

    def __init__(self, score):
        self.score = score

    def __call__(self, samples):
        return sw.scoring(self.score)


def write(base, **gate):
    (base / speaker_log.GATE_FILE).write_text(json.dumps(dict({"mode": "on"}, **gate)))


@unittest.skipIf(speaker_log is None, SKIP)
class NoisyGateTests(unittest.TestCase if sw is None else sw.SpeakerSide):
    YES = None

    def rooms(self, embedder=None, **gate):
        return self.speaker(embedder or sw.LoudEmbedder(), gate=dict({"mode": "on"}, **gate))

    def test_defaults_and_bad_values(self):
        config = self.rooms().gate_config()
        self.assertEqual((config["room"], config["noisy_min_s"], config["noisy_threshold_add"]),
                         ("quiet", 0.8, 0.05))
        for junk in ("loud", 5, None, True, ["noisy"], ""):
            self.assertEqual(self.rooms(room=junk).gate_config()["room"], "quiet", junk)
        self.assertEqual(self.rooms(room=" Noisy ").gate_config()["room"], "noisy")
        for bad in ("junk", None, "nan", -1, [1], "inf"):
            config = self.rooms(noisy_min_s=bad, noisy_threshold_add=bad).gate_config()
            if bad == "inf":
                self.assertEqual((config["noisy_min_s"], config["noisy_threshold_add"]), (3.0, 0.3))
            else:
                self.assertEqual((config["noisy_min_s"], config["noisy_threshold_add"]), (0.8, 0.05), bad)
        config = self.rooms(noisy_min_s=99, noisy_threshold_add=5).gate_config()
        self.assertEqual((config["noisy_min_s"], config["noisy_threshold_add"]), (3.0, 0.3))
        config = self.rooms(noisy_min_s=0, noisy_threshold_add=0).gate_config()
        self.assertEqual((config["noisy_min_s"], config["noisy_threshold_add"]), (0, 0))

    def test_quiet_is_the_gate_as_it_was(self):
        speaker = self.rooms()
        self.assertTrue(speaker.gate(sw.tone(0.4, USER), 1.0, "yes"))      # a short "yes"
        self.assertTrue(speaker.gate(sw.tone(0.4, TV), 2.0, "tv"))         # under 0.5 s: never scored
        self.assertFalse(speaker.gate(sw.tone(1.0, TV), 3.0, "tv talk"))
        self.assertTrue(speaker.gate(sw.tone(1.0, USER), 4.0, "user"))
        self.assertNotIn("room", " ".join(self.messages))
        self.assertFalse([line for line in self.lines() if "room" in line])
        self.assertFalse([m for m in self.messages if "noisy" in m])

    def test_noisy_drops_a_short_yes_unscored(self):
        speaker = self.rooms(room="noisy")
        calls = speaker.embedder.calls
        self.assertFalse(speaker.gate(sw.tone(0.4, USER), 1.0, "yes"))
        self.assertEqual(speaker.embedder.calls, calls)
        [line] = [m for m in self.messages if "noisy room" in m]
        self.assertRegex(line, r"^speaker gate: DROP short turn 0\.\d s, noisy room \(needs 0\.8 s\) 'yes'$")
        self.assertFalse((self.base / speaker_log.LOG_NAME).exists())     # no line: it has no embedding
        self.assertIsNone(speaker.last_other)                             # and no burst window opens
        self.assertFalse(speaker.gate(sw.tone(0.4, TV), 2.0, "tv"))

    def test_noisy_drops_a_short_clip_between_half_a_second_and_the_minimum_too(self):
        speaker = self.rooms(room="noisy")
        self.assertFalse(speaker.gate(sw.tone(0.6, USER), 1.0, "yes"))    # scored 0.8 in quiet
        self.assertTrue(self.rooms().gate(sw.tone(0.6, USER), 1.0, "yes"))

    def test_noisy_passes_the_user_and_drops_a_non_user_clip_over_the_minimum(self):
        speaker = self.rooms(room="noisy")
        self.assertTrue(speaker.gate(sw.tone(1.0, USER), 1.0, "that works"))
        self.assertFalse(speaker.gate(sw.tone(1.0, TV), 2.0, "tv"))
        user, drop = self.lines()
        self.assertEqual((user["gate"], user["room"]), ("pass", "noisy"))
        self.assertEqual((drop["gate"], drop["room"], drop["text"]), ("drop", "noisy", "tv"))

    def test_noisy_min_s_is_a_key(self):
        speaker = self.rooms(room="noisy", noisy_min_s=0.3)
        self.assertTrue(speaker.gate(sw.tone(0.6, USER), 1.0, "yes"))
        speaker = self.rooms(room="noisy", noisy_min_s=2.0)
        self.assertFalse(speaker.gate(sw.tone(1.5, USER), 1.0, "yes"))

    def test_noisy_ignores_a_hand_set_min_s(self):
        # quiet: 0.9 s is under min_s 1.0, so a non-user clip passes unscored. Noisy scores it.
        self.assertTrue(self.rooms(min_s=1.0).gate(sw.tone(0.9, TV), 1.0, "tv"))
        speaker = self.rooms(room="noisy", min_s=1.0)
        self.assertFalse(speaker.gate(sw.tone(0.9, TV), 1.0, "tv"))
        self.assertTrue(speaker.gate(sw.tone(0.9, USER), 2.0, "user"))

    def test_the_threshold_is_raised_by_the_add(self):
        quiet = self.rooms(Fixed(0.36))
        self.assertTrue(quiet.gate(sw.tone(1.0, USER), 1.0, "x"))
        speaker = self.rooms(Fixed(0.36), room="noisy")
        self.assertFalse(speaker.gate(sw.tone(1.0, USER), 1.0, "x"))
        line = self.lines()[-1]
        self.assertEqual((line["gate"], line["room"], line["threshold"]), ("drop", "noisy", 0.38))
        self.assertIn("threshold 0.38", self.messages[-1])
        speaker = self.rooms(Fixed(0.36), room="noisy", noisy_threshold_add=0)
        self.assertTrue(speaker.gate(sw.tone(1.0, USER), 2.0, "x"))
        self.assertEqual(self.lines()[-1]["threshold"], 0.33)
        speaker = self.rooms(Fixed(0.40), room="noisy")
        self.assertTrue(speaker.gate(sw.tone(1.0, USER), 3.0, "x"))

    def test_flipping_the_room_changes_the_next_decision_with_no_restart(self):
        speaker = self.rooms()
        yes = sw.tone(0.6, USER)
        self.assertTrue(speaker.gate(yes, 1.0, "yes"))
        write(self.base, room="noisy")
        self.assertFalse(speaker.gate(yes, 2.0, "yes"))
        write(self.base, room="quiet")
        self.assertTrue(speaker.gate(yes, 3.0, "yes"))
        write(self.base, room="noisy")
        self.assertFalse(speaker.gate(yes, 4.0, "yes"))
        (self.base / speaker_log.GATE_FILE).write_text("{not json")        # unreadable: quiet
        self.assertTrue(speaker.gate(yes, 5.0, "yes"))

    def test_a_turn_with_no_score_is_not_dropped_by_the_noisy_rule(self):
        speaker = self.speaker(sw.LoudEmbedder(), gate={"mode": "on", "room": "noisy"}, voiceprint=False)
        self.assertTrue(speaker.gate(sw.tone(1.0, TV), 1.0, "tv"))
        self.assertTrue(speaker.gate(sw.tone(0.4, USER), 2.0, "yes"))      # nothing to score against: kept
        self.assertEqual(self.lines()[-1]["gate"], "pass")
        self.assertNotIn("room", self.lines()[-1])
        self.assertFalse([m for m in self.messages if "noisy" in m])

    def test_a_failure_in_the_noisy_check_lets_the_turn_through(self):
        speaker = self.rooms(room="noisy")
        self.assertTrue(speaker.gate(None, 1.0, "yes"))
        self.assertIn("fail open", self.messages[-1])

    def test_mode_off_and_away_not_on_do_not_gate_whatever_the_room(self):
        speaker = self.rooms(mode="off", room="noisy")
        self.assertFalse(speaker.gate_applies(True))
        speaker = self.rooms(mode="away", room="noisy")
        self.assertFalse(speaker.gate_applies(False))
        self.assertTrue(speaker.gate_applies(True))

    def test_an_interrupted_short_turn_is_not_dropped_by_the_noisy_rule(self):
        # a barge-in ("stop") has already stopped the agent: dropping it would leave the agent silent
        speaker = self.rooms(room="noisy")
        calls = speaker.embedder.calls
        self.assertTrue(speaker.gate(sw.tone(0.6, USER), 1.0, "stop", interrupted=True))
        self.assertGreater(speaker.embedder.calls, calls)                  # scored, not dropped unscored
        self.assertFalse([m for m in self.messages if "noisy room" in m])
        self.assertEqual((self.lines()[-1]["gate"], self.lines()[-1]["room"]), ("pass", "noisy"))
        self.assertFalse(speaker.gate(sw.tone(0.6, USER), 2.0, "stop"))    # the same clip, not interrupted
        self.assertFalse(speaker.gate(sw.tone(0.6, TV), 3.0, "tv", interrupted=True))   # still scored: TV drops
        self.assertEqual(self.lines()[-1]["gate"], "drop")

    def test_barge_in_and_windowed_turns_are_not_touched(self):
        quiet = self.rooms().gate_config()
        noisy = self.rooms(room="noisy").gate_config()
        for key in ("barge_threshold", "window_threshold", "drop_min_s", "short_s", "short_tv_s", "min_s"):
            self.assertEqual(quiet[key], noisy[key], key)


@unittest.skipIf(ear is None, SKIP)
class EarNoisyRoomTests(sw.EarLoopTests if sw is not None else unittest.TestCase):
    """main() with a fake mic: a 0.6 s "yes" three times, the room flipped in the file between them."""
    BLIPS = [(1.0, 0), (0.6, USER), (3.0, 0), (0.6, USER), (3.0, 0), (0.6, USER), (3.0, 0)]

    # reuse EarLoopTests' setup and run_main, but don't re-collect its own tests here
    for _name in dir(sw.EarLoopTests if sw is not None else unittest.TestCase):
        if _name.startswith("test"):
            locals()[_name] = None
    del _name

    def setUp(self):
        super().setUp()
        self.log = []
        saved = ear.log
        ear.log = lambda *parts: self.log.append(" ".join(map(str, parts)))
        self.addCleanup(setattr, ear, "log", saved)

    def ear_log(self):
        return self.log

    def flips(self, steps):
        """steps: [(schedule second, room)]; writes the gate file when the fake mic reaches each."""
        def run():
            for at_s, room in steps:
                while getattr(getattr(self, "mic", None), "at_s", 0.0) < at_s:
                    time.sleep(0.005)
                write(self.base, room=room)
        threading.Thread(target=run, daemon=True).start()

    def test_a_short_yes_is_delivered_in_quiet_dropped_in_noisy_and_delivered_after_flipping_back(self):
        self.flips([(3.0, "noisy"), (7.0, "quiet")])
        turns = self.run_main(self.BLIPS, {"mode": "on", "room": "quiet"})
        self.assertEqual([turn["text"] for turn in turns], ["user words", "user words"])
        log = self.ear_log()
        self.assertEqual(len([m for m in log if "noisy room" in m]), 1, log)
        self.assertEqual(len([m for m in log if "Mac-mic turn dropped, not the user's voice" in m]), 1, log)

    def test_noisy_drops_it_even_right_after_the_agent_spoke(self):
        class Spoke(ear.Mouth):
            play_until = property(lambda self: time.time() - 2.0, lambda self, value: None)
        saved = ear.Mouth
        ear.Mouth = Spoke
        self.addCleanup(setattr, ear, "Mouth", saved)
        turns = self.run_main([(1.0, 0), (0.6, USER), (3.0, 0)], {"mode": "on", "room": "noisy"})
        self.assertEqual(turns, [])


if __name__ == "__main__":
    unittest.main()
