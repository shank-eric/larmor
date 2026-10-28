"""Speaker clusters on top of speaker windows (speaker_log.cluster_windows, cluster_turn, the live
labels in TurnWindows and the ear loop). Synthetic embeddings reproduce the 10/28 TV test: a sports
caster whose single windows score 0.12 to 0.48 against the voiceprint, around a voice of its own,
and the user at 0.5 to 0.7. Larmor's Python 3.12+; under Apple's 3.9 these tests skip.
"""
import json
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_speaker_windows as sw  # noqa: E402

speaker_log, SKIP = sw.speaker_log, sw.SKIP
if speaker_log is not None:
    import numpy as np

FRAME, SR, HOP = sw.FRAME, sw.SR, 23
USER, TV = sw.USER, sw.TV

# The window scores logged at the 10/28 TV test (speaker.jsonl "windows" lines).
FOURTH = [0.3958, 0.2273, 0.3764, 0.4225, 0.3737, 0.4236, 0.2927, 0.255, 0.1982]   # "With your fourth Empor…"
CLUTCH = [0.3462, 0.2061, 0.2115, 0.2147]                                         # "clutch as owner tried"
REMEMBERS = [0.2779, 0.404, 0.1919, 0.2434, 0.2239]                               # "Remembers here…"
VICTOR = [0.2611, 0.2853, 0.271, 0.1196, 0.2708, 0.2829, 0.2395, 0.3442, 0.4822, 0.3198, 0.2352,
          0.2291]                                                                 # "victor and carrier"
ERIC_A = [0.6188, 0.5855, 0.4722, 0.4858, 0.6397, 0.347]
ERIC_B = [0.1688, 0.398, 0.4749, 0.6501, 0.6655, 0.5939, 0.5552]
TV_TURNS = {"fourth": FOURTH, "clutch": CLUTCH, "remembers": REMEMBERS, "victor": VICTOR}


def voice(score, direction, rng, spread=1.2):
    """A window of one voice: exactly `score` against the voiceprint (unit 0), and off it toward the
    voice's own direction plus noise. At spread 1.2 two windows of a voice share ≈0.4 of that
    direction, so they're ≈0.45 to 0.6 alike, as real same-speaker windows are. Two voices on
    orthogonal directions are only as alike as their scores make them (≈0.1 to 0.25)."""
    noise = rng.standard_normal(256)
    noise[0] = 0.0
    noise /= np.linalg.norm(noise)
    off = sw.unit(direction) + spread * noise
    off[0] = 0.0
    off /= np.linalg.norm(off)
    return score * sw.unit(0) + np.sqrt(1 - score * score) * off


ERIC, CASTER = 1, 2


def plan(scores, vectors, cluster=True, threshold=0.33, **kw):
    """plan_turn on windows one hop apart, with cluster labels unless cluster is False."""
    windows = [(k * HOP, 2 * HOP, s) for k, s in enumerate(scores)]
    found = speaker_log.cluster_turn(scores, vectors, threshold) if cluster else None
    if found is not None:
        windows = [w + (label,) for w, label in zip(windows, found["labels"])]
    n = (len(scores) + 1) * HOP
    return speaker_log.plan_turn(n, HOP, windows, [0.9] * n, threshold, frame=FRAME, **kw), found


@unittest.skipIf(speaker_log is None, SKIP)
class ClusterTests(unittest.TestCase):
    def test_tonights_four_tv_turns_are_dropped_where_single_windows_kept_them(self):
        for name, scores in TV_TURNS.items():
            for seed in range(50):
                with self.subTest(turn=name, seed=seed):
                    rng = np.random.default_rng(seed)
                    vectors = [voice(s, CASTER, rng) for s in scores]
                    clustered, found = plan(scores, vectors)
                    self.assertEqual(clustered["outcome"], "drop", found["clusters"])
                    if seed == 0:
                        self.assertNotEqual(plan(scores, vectors, cluster=False)[0]["outcome"], "drop",
                                            "a0fdc8b's per-window rule let it through")

    def test_tonights_user_turns_pass_whole(self):
        for scores in (ERIC_A, ERIC_B):
            for seed in range(50):
                rng = np.random.default_rng(seed)
                vectors = [voice(s, ERIC, rng) for s in scores]
                clustered, found = plan(scores, vectors)
                self.assertEqual(clustered["outcome"], "pass", found["clusters"])
                self.assertEqual(clustered["keep"], plan(scores, vectors, cluster=False)[0]["keep"])

    def test_a_turn_of_only_the_user_never_loses_more_than_the_per_window_rule(self):
        for seed in range(150):
            rng = np.random.default_rng(1000 + seed)
            count = int(rng.integers(3, 81))
            scores = list(np.clip(rng.normal(0.57, 0.07, count), 0.35, 0.8))
            scores[0] = float(rng.uniform(0.15, 0.40))         # edge windows: part silence
            scores[-1] = float(rng.uniform(0.15, 0.40))
            vectors = [voice(s, ERIC, rng, spread=1.6) for s in scores]     # noisier than real
            clustered, found = plan(scores, vectors)
            self.assertEqual(clustered["keep"], plan(scores, vectors, cluster=False)[0]["keep"],
                             found["clusters"])

    def test_a_user_turn_split_into_a_weaker_and_a_stronger_half_keeps_both(self):
        rng = np.random.default_rng(7)
        scores = [0.44] * 6 + [0.60] * 6
        vectors = [voice(s, ERIC, rng) for s in scores[:6]] + [voice(s, 3, rng) for s in scores[6:]]
        clustered, found = plan(scores, vectors)
        self.assertEqual([c[3] for c in found["clusters"]], ["user", "user"])
        self.assertEqual(clustered["outcome"], "pass")

    def test_a_mixed_turn_keeps_the_user_and_cuts_the_casters_high_windows_too(self):
        rng = np.random.default_rng(3)
        user = [0.55, 0.62, 0.66, 0.58, 0.61, 0.57]
        scores = VICTOR[:7] + user + VICTOR[7:]
        vectors = ([voice(s, CASTER, rng) for s in VICTOR[:7]] + [voice(s, ERIC, rng) for s in user]
                   + [voice(s, CASTER, rng) for s in VICTOR[7:]])
        clustered, found = plan(scores, vectors)
        self.assertEqual([c[3] for c in found["clusters"]], ["other", "user"])
        self.assertEqual(clustered["outcome"], "split")
        self.assertEqual(len(clustered["keep"]), 1)
        lo, hi = clustered["keep"][0]
        self.assertLessEqual(lo, 8 * HOP)                       # the user's first window starts at 7
        self.assertLess(hi, 16 * HOP)                           # the 0.48 window (14) is cut
        self.assertGreaterEqual(plan(scores, vectors, cluster=False)[0]["keep"][-1][1], 15 * HOP,
                                "a0fdc8b kept the caster's 0.34 and 0.48 too")

    def test_a_small_cluster_keeps_the_per_window_rule(self):
        rng = np.random.default_rng(5)
        scores = FOURTH[:6] + [0.62, 0.58]
        vectors = [voice(s, CASTER, rng) for s in FOURTH[:6]] + [voice(s, ERIC, rng) for s in (0.62, 0.58)]
        clustered, found = plan(scores, vectors)
        self.assertEqual([c[3] for c in found["clusters"]], ["other", "small"])
        self.assertEqual(found["labels"][-2:], ["user", "user"])
        self.assertEqual(clustered["outcome"], "split")

    def test_under_three_windows_is_left_to_the_per_window_rule(self):
        rng = np.random.default_rng(0)
        self.assertIsNone(speaker_log.cluster_turn([0.4, 0.3], [voice(s, CASTER, rng) for s in (0.4, 0.3)], 0.33))

    def test_clustering_is_deterministic_and_reports_how_near_a_merge_was(self):
        rng = np.random.default_rng(11)
        vectors = [voice(0.3, CASTER, rng) for _ in range(10)] + [voice(0.6, ERIC, rng) for _ in range(10)]
        first = speaker_log.cluster_windows(vectors)
        self.assertEqual(first, speaker_log.cluster_windows(vectors))
        self.assertEqual(first[0], [0] * 10 + [1] * 10)
        self.assertLess(first[1], speaker_log.CLUSTER_LINK)
        self.assertEqual(speaker_log.cluster_windows(vectors, link=-1.0)[0], [0] * 20)

    def test_eighty_windows_cluster_in_a_few_milliseconds(self):
        rng = np.random.default_rng(2)
        scores = [0.3] * 40 + [0.6] * 40
        vectors = [voice(s, CASTER if s < 0.5 else ERIC, rng) for s in scores]
        started = time.perf_counter()
        for _ in range(5):
            speaker_log.cluster_turn(scores, vectors, 0.33)
        self.assertLess((time.perf_counter() - started) / 5, 0.05)


class CasterEmbedder:
    """The user's loudness is the user (0.5 to 0.7). Anything quieter is the caster, cycling through
    tonight's logged window scores. Deterministic in call order."""

    def __init__(self):
        self.calls = 0
        self.tv = FOURTH + VICTOR

    def __call__(self, samples):
        self.calls += 1
        rng = np.random.default_rng(self.calls)
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        if rms > 0.14:
            return voice(float(rng.uniform(0.5, 0.7)), ERIC, rng)
        return voice(self.tv[self.calls % len(self.tv)], CASTER, rng)


@unittest.skipIf(speaker_log is None, SKIP)
class LiveAndDecideTests(sw.SpeakerSide):
    def test_config_defaults_and_bad_values(self):
        speaker = self.speaker(CasterEmbedder())
        config = speaker.gate_config()
        self.assertEqual((config["cluster"], config["cluster_threshold"], config["cluster_link"]), (True, 0.38, 0.30))
        (self.base / speaker_log.GATE_FILE).write_text(json.dumps(
            {"mode": "on", "cluster": "off", "cluster_threshold": "x", "cluster_link": 5}))
        config = speaker.gate_config()
        self.assertEqual((config["cluster"], config["cluster_threshold"], config["cluster_link"]), (False, 0.38, 0.30))

    def test_a_caster_alone_has_no_user_and_can_be_trimmed(self):
        windows = self.fed(self.speaker(CasterEmbedder()), sw.tone(10.0, TV))
        self.assertFalse(windows.has_user())
        self.assertGreater(windows.ignorable(windows.size), 0)
        off = self.fed(self.speaker(CasterEmbedder(), gate={"mode": "on", "cluster": False}), sw.tone(10.0, TV))
        self.assertTrue(off.has_user(), "a0fdc8b: windows over 0.33 count as the user")
        self.assertEqual(off.ignorable(off.size), 0)

    def test_the_caster_after_the_user_counts_toward_turn_end(self):
        audio = np.concatenate([sw.tone(3.0, USER), sw.tone(4.0, TV)])
        on = self.fed(self.speaker(CasterEmbedder()), audio)
        off = self.fed(self.speaker(CasterEmbedder(), gate={"mode": "on", "cluster": False}), audio)
        self.assertTrue(on.has_user())
        self.assertGreater(on.other_run_s(), 2.5)
        self.assertLess(off.other_run_s(), on.other_run_s())

    def transcriber(self):
        heard = []

        def transcribe(audio):
            heard.append(audio)
            return "user words" if np.abs(audio).max() > 0.2 else "tv words"
        return transcribe, heard

    def test_a_mixed_turn_keeps_the_user_and_logs_its_clusters(self):
        speaker = self.speaker(CasterEmbedder())
        speaker.transcribe, _ = self.transcriber()
        audio = np.concatenate([sw.tone(4.0, TV), sw.tone(3.0, USER), sw.tone(4.0, TV)])
        windows = self.fed(speaker, audio)
        transcribe, heard = self.transcriber()
        result = speaker.decide(windows, audio, windows.probs, transcribe)
        self.assertEqual((result["text"], result["emit"]), ("user words", True))
        self.assertLess(sw.seconds_of(heard[0], TV), 2.0)
        self.assertIn("clusters A", result["summary"])
        speaker.after_turn(result["job"], True)
        line = [line for line in self.lines(kind="windows") if line.get("kind") == "windows"][0]
        self.assertEqual(line["outcome"], "split")
        kinds = sorted(c[3] for c in line["clusters"])
        self.assertIn("user", kinds)
        self.assertIn("other", kinds)
        self.assertTrue(all(len(w) == 4 for w in line["windows"]))
        self.assertEqual((line["cluster_threshold"], line["cluster_link"]), (0.38, 0.30))
        self.assertIn("cluster_link_max", line)
        self.assertNotIn('"emb"', json.dumps(line))

    def test_a_turn_dropped_by_its_clusters_still_logs_what_it_said(self):
        speaker = self.speaker(CasterEmbedder())
        speaker.transcribe, _ = self.transcriber()
        audio = sw.tone(6.0, TV)
        windows = self.fed(speaker, audio)
        result = speaker.decide(windows, audio, windows.probs, self.transcriber()[0])
        self.assertFalse(result["emit"])
        self.assertIn("other", result["clusters"])
        speaker.after_turn(result["job"], False)
        lines = self.lines(kind="windows")
        self.assertEqual([(line.get("kind"), line.get("gate"), line.get("outcome")) for line in lines],
                         [(None, "drop", None), ("windows", None, "drop")])
        self.assertTrue(lines[0]["text"].startswith("tv words"))
        self.assertTrue(lines[1]["cut_text"])
        self.assertTrue(any("dropped turn said: 'tv words" in m and "other" in m for m in self.messages))
        off = self.speaker(CasterEmbedder(), gate={"mode": "on", "cluster": False})
        windows = self.fed(off, audio)
        self.assertNotEqual(off.decide(windows, audio, windows.probs, self.transcriber()[0])["job"]["plan"]["outcome"],
                            "drop", "a0fdc8b kept the windows over 0.33")

    def test_cluster_off_is_a0fdc8b(self):
        speaker = self.speaker(CasterEmbedder(), gate={"mode": "on", "cluster": False})
        speaker.transcribe, _ = self.transcriber()
        audio = np.concatenate([sw.tone(4.0, TV), sw.tone(3.0, USER)])
        windows = self.fed(speaker, audio)
        self.assertEqual((windows.vectors, windows.live), ({}, {}))
        result = speaker.decide(windows, audio, windows.probs, self.transcriber()[0])
        self.assertTrue(all(len(w) == 3 for w in result["job"]["listed"]))
        self.assertIsNone(result["job"]["clusters"])
        self.assertNotIn("clusters", result["summary"])
        speaker.after_turn(result["job"], True)
        line = [line for line in self.lines(kind="windows") if line.get("kind") == "windows"][0]
        self.assertNotIn("clusters", line)
        self.assertTrue(all(len(w) == 3 for w in line["windows"]))
        off = self.fed(self.speaker(CasterEmbedder(), gate={"mode": "on", "cluster": False}), sw.tone(10.0, TV))
        off.drop_before(100)
        self.assertTrue(all(start >= 100 for start in off.scores), "a0fdc8b's trim")


@unittest.skipIf(sw.ear is None, SKIP)
class ClusterEarLoopTests(unittest.TestCase):
    setUp = sw.EarLoopTests.setUp
    run_main = sw.EarLoopTests.run_main
    speaker_lines = sw.EarLoopTests.speaker_lines

    def caster(self):
        speaker_log.Embedder = CasterEmbedder

    def test_a_caster_alone_never_becomes_a_turn(self):
        self.caster()
        turns = self.run_main([(1.0, 0), (20.0, TV), (3.0, 0)], {"mode": "on"}, pace=0.1)
        self.assertEqual(turns, [])
        self.caster()
        turns = self.run_main([(1.0, 0), (20.0, TV), (3.0, 0)], {"mode": "on", "cluster": False}, pace=0.1)
        self.assertTrue(turns, "a0fdc8b let the caster through")

    def test_the_user_between_caster_talk_is_kept_alone_and_ends_while_the_tv_goes_on(self):
        self.caster()
        turns = self.run_main([(1.0, 0), (4.0, TV), (3.0, USER), (6.0, TV), (2.0, 0)], {"mode": "on"})
        self.assertEqual([turn["text"] for turn in turns], ["user words"])
        at_s, audio = next((at, audio) for at, audio in self.heard if np.abs(audio).max() > 0.2)
        self.assertLess(at_s, 14.0, "the turn ended while the TV was still talking")
        self.assertGreater(sw.seconds_of(audio, USER), 2.9)
        self.assertLess(sw.seconds_of(audio, TV), 2.2)


if __name__ == "__main__":
    unittest.main()
