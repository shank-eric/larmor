"""Barge-in after the 10/28 TV test: voice counts only from when a reply is audible, and BARGE_IN_S
of it pauses playback.

ear.Barge runs on synthetic frames, Mouth.sounding on a fake sink. Larmor's Python 3.12 only (numpy
and onnxruntime); under Apple's 3.9 these tests skip.
"""
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
    import larmor_ear as ear
except Exception as exc:  # noqa: BLE001
    ear = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

FRAME_S = 512 / 16000


def frames_for(seconds):
    return int(round(seconds / FRAME_S))


class Player:
    """Feeds frames to a Barge the way the ear loop does, and records when it would pause."""

    def __init__(self, barge):
        self.barge = barge
        self.speech = []
        self.held = False
        self.pauses = []                # (frame index, why)

    def run(self, seconds, voiced=True, sounding=True, speaking=True):
        for _ in range(frames_for(seconds)):
            index = len(self.speech)
            self.speech.append(np.full(512, index, dtype=np.float32))
            self.barge.count(voiced, sounding, speaking, self.held)
            why = self.barge.step(not self.held and speaking)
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

    def test_voice_pauses_at_barge_in_s_with_nothing_else_to_wait_for(self):
        player = Player(ear.Barge())
        player.run(0.3)
        self.assertEqual([why for _, why in player.pauses], ["voice"])

    def test_nothing_pauses_when_the_reply_cannot_be_paused(self):
        barge = ear.Barge()
        barge.count(True, True, True, False)
        barge.voice_s = ear.BARGE_IN_S
        self.assertIsNone(barge.step(False))
        self.assertEqual(barge.step(True), "voice")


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


if __name__ == "__main__":
    unittest.main()
