"""Listen-only segmenter: where utterances start and end (pre-roll, 0.8 s end, 0.3 s minimum, 25 s cut,
a gap in the audio), and that two channels never share state. A loudness stub stands in for Silero.
Larmor's Python (numpy)."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

try:
    import numpy as np
    import larmor_listen as ll
    from fake_listen_helper import LoudnessScorer
except Exception as exc:  # noqa: BLE001
    ll = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""

F = 1024                         # bytes in one 32 ms frame


def tone(frames):
    n = np.arange(frames * ll.FRAME)
    return (0.3 * 32767 * np.sin(2 * np.pi * 440 * n / ll.SR)).astype("<i2").tobytes()


def quiet(frames):
    return bytes(frames * F)


def run(parts, end_s=0.8, feed_bytes=None):
    """Feed back-to-back parts (tone/quiet bytes) from pts 0; the utterances, flushed at the end."""
    seg = ll.ChannelSegmenter(0, LoudnessScorer(), end_s)
    audio = b"".join(parts)
    out, pos = [], 0
    for step in ([len(audio)] if not feed_bytes else [feed_bytes] * (len(audio) // feed_bytes + 1)):
        chunk = audio[pos:pos + step]
        if chunk:
            out += seg.feed(pos // 2 * 1000 // ll.SR, chunk)
        pos += step
    return out + seg.flush()


@unittest.skipIf(ll is None, SKIP)
class BoundaryTests(unittest.TestCase):
    def test_pre_roll_speech_end_and_trailing_silence(self):
        (u,) = run([quiet(30), tone(20), quiet(40)])
        self.assertEqual((u.start_ms, u.end_ms), (30 * 32, 50 * 32))
        self.assertEqual(len(u.pcm), (9 + 20 + 4) * F)         # 9 pre-roll frames, speech, 4 trailing

    def test_pre_roll_is_short_at_the_start_of_the_audio(self):
        (u,) = run([quiet(3), tone(20), quiet(30)])
        self.assertEqual(len(u.pcm), (3 + 20 + 4) * F)

    def test_ends_after_25_silent_frames_not_24(self):
        self.assertEqual(len(run([tone(20), quiet(24), tone(20), quiet(30)])), 1)      # 0.768 s: one utterance
        two = run([tone(20), quiet(25), tone(20), quiet(30)])                           # 0.8 s: two
        self.assertEqual([(u.start_ms, u.end_ms) for u in two], [(0, 640), (45 * 32, 65 * 32)])

    def test_minimum_speech_is_0_3_seconds(self):
        self.assertEqual(run([quiet(5), tone(9), quiet(40)]), [])                       # 288 ms: a click
        self.assertEqual(len(run([quiet(5), tone(10), quiet(40)])), 1)                  # 320 ms

    def test_end_silence_is_configurable(self):
        self.assertEqual(len(run([tone(20), quiet(10), tone(20), quiet(30)], end_s=0.3)), 2)
        self.assertEqual(len(run([tone(20), quiet(10), tone(20), quiet(30)], end_s=0.8)), 1)

    def test_a_long_monologue_is_cut_at_25_seconds_and_goes_on(self):
        out = run([tone(1200)])                                    # 38.4 s of tone
        self.assertEqual([(u.start_ms, u.end_ms) for u in out], [(0, 781 * 32), (781 * 32, 1200 * 32)])
        self.assertEqual(len(out[0].pcm), 781 * F)

    def test_chunks_that_split_samples_and_frames_give_the_same_utterance(self):
        parts = [quiet(30), tone(20), quiet(40)]
        self.assertEqual(run(parts, feed_bytes=333), run(parts))

    def test_a_gap_in_pts_ends_the_open_utterance_and_restarts_the_clock(self):
        seg = ll.ChannelSegmenter(0, LoudnessScorer(), 0.8)
        out = seg.feed(0, tone(20))                                # 640 ms of speech, still open
        self.assertEqual(out, [])
        out = seg.feed(5000, tone(20))                             # the app sent nothing for 4.4 s
        self.assertEqual([(u.start_ms, u.end_ms) for u in out], [(0, 640)])
        (u,) = seg.flush()
        self.assertEqual((u.start_ms, u.end_ms), (5000, 5640))

    def test_a_small_pts_jitter_is_not_a_gap(self):
        seg = ll.ChannelSegmenter(0, LoudnessScorer(), 0.8)
        seg.feed(0, tone(10))
        seg.feed(320 + 100, tone(10))                              # 100 ms late: still one utterance
        (u,) = seg.flush()
        self.assertEqual((u.start_ms, u.end_ms), (0, 640))


@unittest.skipIf(ll is None, SKIP)
class ChannelStateTests(unittest.TestCase):
    def test_channels_do_not_share_a_scorer_or_a_timeline(self):
        scorers = []

        def make():
            scorers.append(LoudnessScorer())
            return scorers[-1]

        got = []

        class Writer:
            started = True

            def start(self):
                pass

            def utterance(self, ch, t, end, text):
                got.append((ch, t, end, text))

            def close(self, t):
                got.append(("end", t))

        class Source:
            fatal = None

            def frames(self):
                yield ll.Frame(0, 0, tone(20) + quiet(40))          # only eric speaks
                yield ll.Frame(1, 0, quiet(60))

        ll.Pipeline(Source(), Writer(), make, transcribe=lambda pcm: "hi", end_s=0.8).run()
        self.assertEqual(len(scorers), 2)
        self.assertIsNot(scorers[0], scorers[1])
        self.assertEqual(got, [("eric", 0, 640, "hi"), ("end", 60 * 32)])


if __name__ == "__main__":
    unittest.main()
