"""The running "other voices" print (speaker_log.OtherPrint, print_feed, cluster_turn's `other` rule,
TurnWindows, the after-turn feeding and the barge check). Synthetic embeddings reproduce the 10/28
evening: the casters cut at 0.20 to 0.33 before the leak, the 18:33:35 caster whose 18-window
cluster averaged 0.41 and was kept, and the user's clusters at 0.50, 0.58 and 0.65. Every Mac-mic
window also carries a shared room direction, so the user and a caster are ≈0.25 alike, as tonight's
cluster_link_max values were. Larmor's Python 3.12+; under Apple's 3.9 these tests skip.
"""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_speaker_windows as sw  # noqa: E402

speaker_log, SKIP = sw.speaker_log, sw.SKIP
if speaker_log is not None:
    import numpy as np

FRAME, HOP = sw.FRAME, 23
USER, TV = sw.USER, sw.TV
ERIC, CASTER, ROOM = 1, 2, 5

# Window scores from speaker.jsonl, 10/28 18:32 to 18:34.
TV_BEFORE = [[0.3164, 0.3085, 0.3599, 0.3303, 0.2627, 0.2627],                  # 18:32:34, A 6x0.31
             [0.2597, 0.2653, 0.3326, 0.2562, 0.1768, 0.1768],                  # 18:32:45
             [0.3265, 0.2372, 0.1446, 0.1694, 0.2532, 0.2756, 0.2901, 0.2904]]  # 18:33:19, A 8x0.25
LEAK = [0.267, 0.3778, 0.3784, 0.3797, 0.35, 0.3432, 0.4873, 0.4607, 0.3827, 0.3767, 0.4879, 0.3652,
        0.4611, 0.4489, 0.5627, 0.4601, 0.4473, 0.3308, 0.2472, 0.2297, 0.301]   # 18:33:35, B 18x0.41
ERIC_50 = [0.3058, 0.5569, 0.6369, 0.5484, 0.5687, 0.5399, 0.6379, 0.5428, 0.328, 0.2895]  # 18:32:25 B
ERIC_58 = [0.6325, 0.6213, 0.5001]                                              # 18:34:30
ERIC_65 = [0.5961, 0.6957, 0.7354, 0.668, 0.7315, 0.6525, 0.7294, 0.6668, 0.6446, 0.7023, 0.6738,
           0.6788, 0.5628, 0.5801, 0.5805, 0.6001, 0.6635, 0.6671, 0.5927]       # 18:33:19 B
POISON = [0.25, 0.30, 0.33, 0.28, 0.31, 0.27]     # the user's own voice, scoring like the TV


def direction(name):
    if name == "second caster":     # a second caster, 0.5 alike to the first
        return 0.5 * sw.unit(CASTER) + np.sqrt(0.75) * sw.unit(3)
    return sw.unit(name)


def mic(score, voice, rng, room=0.5, spread=1.2):
    """A Mac-mic window: exactly `score` against the voiceprint (unit 0), and off it toward the
    voice's direction, the room's, and noise."""
    noise = rng.standard_normal(256)
    noise[0] = 0.0
    noise /= np.linalg.norm(noise)
    off = direction(voice) + room * sw.unit(ROOM) + spread * noise
    off[0] = 0.0
    off /= np.linalg.norm(off)
    return score * sw.unit(0) + np.sqrt(1 - score * score) * off


def rule(other, mode="on"):
    return {"mode": mode, "units": other.units(), "margin": 0.05, "window_margin": 0.05, "ceiling": 0.55}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def turn(other, scores, voice, rng, clock=None):
    """Feed one turn of `voice` the way the after-turn worker does. (fed, refused)."""
    if clock is not None:
        clock.now += 10.0
    vectors = [mic(s, voice, rng) for s in scores]
    found = speaker_log.cluster_turn(scores, vectors, 0.33)
    return other.feed(*speaker_log.print_feed(scores, vectors, found), 0.05)


def warmed(rng, anchors=True):
    """The print after the evening's minute before the leak: the user's 0.65 turn, then three TV turns."""
    clock = Clock()
    other = speaker_log.OtherPrint(clock=clock)
    if anchors:
        turn(other, ERIC_65, ERIC, rng, clock)
    for scores in TV_BEFORE:
        turn(other, scores, CASTER, rng, clock)
    return other, clock


def plan(scores, vectors, other=None):
    windows = [(k * HOP, 2 * HOP, s) for k, s in enumerate(scores)]
    found = speaker_log.cluster_turn(scores, vectors, 0.33, 0.38, 0.30, other)
    if found is not None:
        windows = [w + (label,) for w, label in zip(windows, found["labels"])]
    n = (len(scores) + 1) * HOP
    return speaker_log.plan_turn(n, HOP, windows, [0.9] * n, 0.33, frame=FRAME), found


@unittest.skipIf(speaker_log is None, SKIP)
class RuleTests(unittest.TestCase):
    def test_the_041_caster_is_cut_once_the_print_has_heard_the_tv(self):
        for caster in (CASTER, "second caster"):
            for seed in range(50):
                with self.subTest(caster=caster, seed=seed):
                    rng = np.random.default_rng(seed)
                    other, _ = warmed(rng)
                    vectors = [mic(s, caster, rng) for s in LEAK]
                    self.assertNotEqual(plan(LEAK, vectors)[0]["outcome"], "drop", "5901849 kept it")
                    cut, found = plan(LEAK, vectors, rule(other))
                    self.assertEqual(cut["outcome"], "drop", found["clusters"])
                    self.assertTrue(found["print_cut"])

    def test_the_users_clusters_tonight_pass_whole_with_the_print_warm(self):
        for name, scores in (("0.50", ERIC_50), ("0.58", ERIC_58), ("0.65", ERIC_65)):
            for seed in range(50):
                with self.subTest(cluster=name, seed=seed):
                    rng = np.random.default_rng(seed)
                    other, _ = warmed(rng)
                    lead = [0.2882, 0.2914] if name == "0.50" else []       # 18:32:25 opened on the TV
                    vectors = [mic(s, CASTER, rng) for s in lead] + [mic(s, ERIC, rng) for s in scores]
                    with_print, found = plan(lead + scores, vectors, rule(other))
                    self.assertEqual(found["print_cut"], [], found["clusters"])
                    self.assertEqual(found["print_windows"], [])
                    self.assertEqual(with_print["keep"], plan(lead + scores, vectors)[0]["keep"])

    def test_turns_of_only_the_user_lose_nothing_to_the_print(self):
        for seed in range(150):
            rng = np.random.default_rng(2000 + seed)
            other, _ = warmed(rng)
            count = int(rng.integers(1, 81))
            scores = list(np.clip(rng.normal(0.57, 0.07, count), 0.35, 0.8))
            scores[0] = float(rng.uniform(0.15, 0.40))
            scores[-1] = float(rng.uniform(0.15, 0.40))
            vectors = [mic(s, ERIC, rng, spread=1.6) for s in scores]
            found = speaker_log.cluster_turn(scores, vectors, 0.33, 0.38, 0.30, rule(other))
            self.assertEqual(found["print_labels"], found["labels"], found["clusters"])

    def test_shadow_changes_no_label_and_says_what_it_would_cut(self):
        rng = np.random.default_rng(4)
        other, _ = warmed(rng)
        vectors = [mic(s, CASTER, rng) for s in LEAK]
        plain = speaker_log.cluster_turn(LEAK, vectors, 0.33, 0.38, 0.30)
        shadow = speaker_log.cluster_turn(LEAK, vectors, 0.33, 0.38, 0.30, rule(other, "shadow"))
        self.assertEqual(shadow["labels"], plain["labels"])
        self.assertEqual([c[:4] for c in shadow["clusters"]], plain["clusters"])
        self.assertTrue(shadow["print_cut"])
        self.assertNotIn("user", shadow["print_labels"])
        self.assertIn("would cut", speaker_log.describe_clusters(shadow))
        self.assertIn("(print 0.", speaker_log.describe_clusters(shadow))

    def test_short_turns_near_the_print_are_cut_and_the_users_are_kept(self):
        rng = np.random.default_rng(6)
        other, _ = warmed(rng)
        caster = [0.40, 0.36]
        vectors = [mic(s, CASTER, rng) for s in caster]
        self.assertIsNone(speaker_log.cluster_turn(caster, vectors, 0.33), "5901849: per-window rule")
        self.assertEqual(plan(caster, vectors)[0]["outcome"], "pass", "5901849 kept it")
        cut, found = plan(caster, vectors, rule(other))
        self.assertEqual(cut["outcome"], "drop", (found["clusters"], found["s_other"]))
        for scores in ([0.67, 0.61], [0.45, 0.40], [0.52]):
            vectors = [mic(s, ERIC, rng) for s in scores]
            kept, found = plan(scores, vectors, rule(other))
            self.assertEqual(kept["outcome"], "pass", (scores, found["s_other"]))

    def test_no_active_print_is_5901849(self):
        rng = np.random.default_rng(8)
        vectors = [mic(s, CASTER, rng) for s in LEAK]
        empty = speaker_log.OtherPrint()
        self.assertIsNone(empty.units())
        self.assertEqual(speaker_log.cluster_turn(LEAK, vectors, 0.33, 0.38, 0.30, rule(empty)),
                         speaker_log.cluster_turn(LEAK, vectors, 0.33, 0.38, 0.30))


@unittest.skipIf(speaker_log is None, SKIP)
class FeedTests(unittest.TestCase):
    def test_only_clusters_the_voiceprint_cut_well_under_the_threshold_feed_it(self):
        rng = np.random.default_rng(1)
        for tv, fed in (([0.30, 0.31, 0.45, 0.29], [3]),        # the 0.45 window stays out
                        ([0.37, 0.38, 0.36], []),               # a 0.37 cluster stays out
                        ([0.30, 0.31], [])):                    # too small to be a speaker
            scores = tv + ERIC_65[:6]
            vectors = [mic(s, CASTER, rng) for s in tv] + [mic(s, ERIC, rng) for s in ERIC_65[:6]]
            found = speaker_log.cluster_turn(scores, vectors, 0.33)
            feeds, anchors = speaker_log.print_feed(scores, vectors, found)
            self.assertEqual([count for _, count in feeds], fed, found["clusters"])
            self.assertEqual(len(anchors), 1)
            self.assertGreaterEqual(anchors[0][1], speaker_log.ANCHOR_MIN)     # the user's cluster guards it

    def test_a_cluster_the_print_cut_never_feeds_it(self):
        rng = np.random.default_rng(2)
        other, _ = warmed(rng)
        low = [0.33, 0.34, 0.33, 0.34, 0.33]
        vectors = [mic(s, CASTER, rng) for s in low]
        found = speaker_log.cluster_turn(low, vectors, 0.33, 0.30, 0.30, rule(other))
        self.assertEqual(found["print_cut"], [0])
        self.assertEqual(speaker_log.print_feed(low, vectors, found), ([], []))

    def test_the_users_own_voice_is_refused_by_the_anchors(self):
        for seed in range(30):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                other, clock = warmed(rng)
                before = other.units()
                refused = 0
                for _ in range(20):
                    fed, refusal = turn(other, POISON, ERIC, rng, clock)
                    self.assertEqual(fed, 0)
                    refused += refusal
                self.assertGreater(refused, 0)
                after = other.units()
                self.assertEqual(after.shape, before.shape)
                self.assertGreater(float(np.min(np.sum(after * before, axis=1))), 0.99)

    def test_a_poisoned_print_still_cannot_cut_the_users_usual_clusters(self):
        rng = np.random.default_rng(3)
        other, clock = warmed(rng, anchors=False)       # cold: no anchors to refuse it
        for _ in range(20):
            turn(other, POISON, ERIC, rng, clock)
        poisoned = rule(other)
        for scores in (ERIC_58, ERIC_65):
            vectors = [mic(s, ERIC, rng) for s in scores]
            found = speaker_log.cluster_turn(scores, vectors, 0.33, 0.38, 0.30, poisoned)
            self.assertEqual(found["print_cut"], [], "the ceiling holds")

    def test_a_voice_is_forgotten_after_idle_hours_without_a_confident_match(self):
        rng = np.random.default_rng(5)
        other, clock = warmed(rng)
        clock.now += 71 * 3600
        self.assertIsNotNone(other.units(), "still active after 71 idle hours")
        clock.now += 2 * 3600
        self.assertIsNone(other.units())
        self.assertEqual(other.summary(), [])
        self.assertEqual(other.anchors, [], "the anchors go on the same clock")

    def test_voices_are_kept_apart_up_to_three(self):
        rng = np.random.default_rng(9)
        clock = Clock()
        other = speaker_log.OtherPrint(clock=clock)
        for voice in (CASTER, 3, 4, 6):
            for _ in range(2):
                turn(other, [0.30, 0.25, 0.28, 0.31, 0.27, 0.29], voice, rng, clock)
        self.assertEqual(len(other.voices), speaker_log.OTHER_PROTOTYPES)
        self.assertTrue(all(voice["weight"] <= speaker_log.OTHER_MAX_WEIGHT for voice in other.voices))


@unittest.skipIf(speaker_log is None, SKIP)
class SavedPrintTests(unittest.TestCase):
    """The print across ear restarts: ~/.larmor/other-print.json, voices and anchors, mode 600."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / speaker_log.OTHER_PRINT_NAME
        self.messages = []

    def saved(self, seed=0, anchors=True):
        """A print warmed as before the leak, saved, and the clock it was saved on."""
        rng = np.random.default_rng(seed)
        clock = Clock()
        other = speaker_log.OtherPrint(clock=clock, path=self.path, log=self.messages.append)
        if anchors:
            turn(other, ERIC_65, ERIC, rng, clock)
        for scores in TV_BEFORE:
            turn(other, scores, CASTER, rng, clock)
        other._save(clock.now, force=True)
        return other, clock, rng

    def reload(self, clock):
        return speaker_log.OtherPrint(clock=clock, path=self.path, log=self.messages.append)

    def test_a_round_trip_keeps_voices_and_anchors_mode_600(self):
        before, clock, _ = self.saved()
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        self.assertEqual([p.name for p in self.path.parent.iterdir()], [self.path.name], "no temp file left")
        after = self.reload(clock)
        self.assertTrue(np.allclose(after.units(), before.units(), atol=1e-5))
        self.assertEqual(len(after.anchors), len(before.anchors))
        self.assertTrue(np.allclose(after.anchors[0][1], before.anchors[0][1], atol=1e-5))
        self.assertTrue(any(m.startswith("other print: loaded 1 voice") for m in self.messages), self.messages)

    def test_the_file_is_written_at_most_every_thirty_seconds(self):
        other, clock, rng = self.saved()
        written = self.path.read_text()
        clock.now += 1.0
        self.assertGreater(other.feed(*speaker_log.print_feed(
            TV_BEFORE[0], [mic(s, CASTER, rng) for s in TV_BEFORE[0]],
            speaker_log.cluster_turn(TV_BEFORE[0], [mic(s, CASTER, rng) for s in TV_BEFORE[0]], 0.33)))[0], 0)
        self.assertEqual(self.path.read_text(), written)
        clock.now += speaker_log.OTHER_SAVE_S
        turn(other, TV_BEFORE[0], CASTER, rng)
        self.assertNotEqual(self.path.read_text(), written)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)

    def test_idle_expiry_across_a_restart(self):
        _, clock, _ = self.saved()
        clock.now += 71 * 3600
        self.assertIsNotNone(self.reload(clock).units(), "71 idle hours: still active after the restart")
        clock.now += 2 * 3600
        after = self.reload(clock)
        self.assertIsNone(after.units())
        self.assertEqual(after.anchors, [])
        self.assertFalse(self.path.exists(), "an all-idle file is removed")
        self.assertIn("other print: the saved voices had gone idle, starting empty", self.messages)

    def test_a_qualifying_match_renews_the_idle_clock_across_a_restart(self):
        other, clock, rng = self.saved()
        clock.now += 70 * 3600
        renewed = self.reload(clock)
        turn(renewed, TV_BEFORE[2], CASTER, rng)        # the same caster, cut by the voiceprint at 0.25
        self.assertEqual(renewed.voices[0]["renewed"], clock.now)
        renewed._save(clock.now, force=True)
        clock.now += 70 * 3600                          # 140 hours after it was learned
        self.assertIsNotNone(self.reload(clock).units())

    def test_a_cut_made_only_by_the_print_never_renews_or_feeds_it(self):
        other, clock, rng = self.saved()
        clock.now += 70 * 3600
        renewed_at = other.voices[0]["renewed"]
        weight = other.voices[0]["weight"]
        vectors = [mic(s, CASTER, rng) for s in LEAK]
        found = speaker_log.cluster_turn(LEAK, vectors, 0.33, 0.38, 0.30, rule(other))
        self.assertTrue(found["print_cut"])
        feeds, anchors = speaker_log.print_feed(LEAK, vectors, found)
        self.assertEqual(feeds, [], "the print's own cut")
        base = speaker_log.cluster_turn(LEAK, vectors, 0.33, 0.38, 0.30)     # the trim path's recluster
        self.assertEqual(speaker_log.print_feed(LEAK, vectors, base)[0], [], "0.41 is over other_feed_max")
        other.feed(feeds, anchors)
        self.assertEqual((other.voices[0]["renewed"], other.voices[0]["weight"]), (renewed_at, weight))
        clock.now += 3 * 3600
        self.assertIsNone(other.units(), "it went idle all the same")

    def test_a_loose_match_blends_in_without_renewing(self):
        other, clock, rng = self.saved()
        renewed_at = other.voices[0]["renewed"]
        unit = speaker_log._unit(other.voices[0]["sum"])
        loose = 0.55 * unit + np.sqrt(1 - 0.55 ** 2) * sw.unit(7)        # 0.55 alike: joins, doesn't renew
        clock.now += 60.0
        self.assertEqual(other.feed([(loose * 3, 3)], [])[0], 3)
        self.assertEqual(len(other.voices), 1)
        self.assertEqual(other.voices[0]["renewed"], renewed_at)

    def test_a_saved_voice_that_fails_the_reloaded_anchors_is_dropped(self):
        other, clock, rng = self.saved()
        poison = [mic(s, ERIC, rng) for s in POISON]
        other.voices.append({"sum": np.sum(poison, axis=0), "weight": 6.0, "created": clock.now,
                             "renewed": clock.now, "fed": clock.now})      # slipped past the guard
        other._save(clock.now, force=True)
        body = json.loads(self.path.read_text())
        self.assertEqual((len(body["voices"]), len(body["anchors"])), (2, 1))
        after = self.reload(clock)
        self.assertIsNotNone(after.units())
        self.assertEqual(len(after.voices), 1, "the user's own voice is dropped on load")
        self.assertIn("other print: dropped 1 saved voice too close to the user's voice", self.messages)
        self.assertEqual(len(json.loads(self.path.read_text())["voices"]), 1, "and the file rewritten")

    def test_a_corrupt_or_wrong_file_loads_empty(self):
        for body in ("{not json", json.dumps({"model": "other", "voices": []}),
                     json.dumps({"model": speaker_log.MODEL_NAME, "voices": [{"sum": [0.1] * 3, "weight": 6,
                                 "created": 1, "renewed": 1, "fed": 1}]})):
            with self.subTest(body=body[:20]):
                self.messages.clear()
                self.path.write_text(body)
                clock = Clock()
                other = self.reload(clock)
                self.assertIsNone(other.units())
                self.assertEqual(len([m for m in self.messages if "ignored an unreadable" in m]), 1)
                turn(other, TV_BEFORE[0], CASTER, np.random.default_rng(1))
                self.assertEqual(json.loads(self.path.read_text())["model"], speaker_log.MODEL_NAME)

    def test_off_never_reads_or_writes_the_file(self):
        _, clock, _ = self.saved()
        written = self.path.read_text()
        base = Path(self.tmp.name)
        (base / speaker_log.VOICEPRINT_NAME).write_text(json.dumps(
            {"model": speaker_log.MODEL_NAME, "threshold": 0.33, "vector": list(sw.unit(0))}))
        (base / speaker_log.GATE_FILE).write_text(json.dumps({"mode": "on", "other_print": False}))
        speaker = speaker_log.SpeakerLog(base, embedder=LeakEmbedder(), log=self.messages.append)
        speaker._daily_readiness = lambda: None
        speaker.other_print.clock = clock
        self.messages.clear()
        config = speaker.gate_config()
        self.assertIsNone(speaker.other_rule(config))
        self.assertEqual(speaker.feed_other(([(np.ones(256), 6)], []), config), (0, 0))
        self.assertFalse(speaker.other_print.loaded)
        self.assertEqual(self.path.read_text(), written)
        self.assertEqual(self.messages, [])
        (base / speaker_log.GATE_FILE).write_text(json.dumps({"mode": "on"}))
        self.assertIsNotNone(speaker.other_rule(speaker.gate_config())["units"], "shadow loads it")


class LeakEmbedder:
    """Loud audio is the user (0.55 to 0.7). Quieter audio is the caster, scoring first like the TV
    before the leak, then like the leak once `leak` is set."""

    def __init__(self):
        self.calls = 0
        self.leak = False

    def __call__(self, samples):
        self.calls += 1
        rng = np.random.default_rng(self.calls)
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        if rms > 0.14:
            return mic(float(rng.uniform(0.55, 0.7)), ERIC, rng)
        scores = LEAK[1:18] if self.leak else TV_BEFORE[0] + TV_BEFORE[2]
        return mic(scores[self.calls % len(scores)], CASTER, rng)


@unittest.skipIf(speaker_log is None, SKIP)
class SpeakerTests(sw.SpeakerSide):
    def transcribe(self, audio):
        return "user words" if np.abs(audio).max() > 0.2 else "tv words"

    def settle(self, speaker, count=1, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline and len(self.lines(kind="windows")) < count:
            time.sleep(0.02)
        time.sleep(0.1)

    def tv_turn(self, speaker, seconds=6.0):
        audio = sw.tone(seconds, TV)
        windows = self.fed(speaker, audio)
        result = speaker.decide(windows, audio, windows.probs, self.transcribe)
        speaker.after_turn(result["job"], result["emit"])
        return result

    def test_the_default_is_shadow(self):
        config = self.speaker(LeakEmbedder()).gate_config()
        self.assertEqual(config["other_print"], "shadow")
        self.assertEqual((config["other_margin"], config["other_window_margin"], config["other_ceiling"],
                          config["other_feed_max"], config["other_print_idle_h"]), (0.05, 0.05, 0.55, 0.35, 72.0))
        for value, mode in ((True, "on"), (False, "off"), ("on", "on"), ("off", "off"), ("x", "shadow")):
            config = self.speaker(LeakEmbedder(), gate={"mode": "on", "other_print": value,
                                                        "other_print_idle_h": -1}).gate_config()
            self.assertEqual((config["other_print"], config["other_print_idle_h"]), (mode, 72.0))

    def test_shadow_logs_what_the_print_would_cut_and_cuts_nothing(self):
        embedder = LeakEmbedder()
        speaker = self.speaker(embedder)
        speaker.transcribe = self.transcribe
        first = self.tv_turn(speaker)
        self.assertFalse(first["emit"])
        self.settle(speaker, 1)
        self.assertTrue(speaker.other_print.voices, self.messages)
        self.assertTrue(any(m.startswith("other print: fed") for m in self.messages))
        embedder.leak = True
        second = self.tv_turn(speaker)
        self.assertTrue(second["emit"], "shadow: kept, as 5901849 keeps it")
        self.assertIn("would cut", second["summary"])
        self.assertIn("the other print would drop", second["summary"])
        self.settle(speaker, 2)
        line = [line for line in self.lines(kind="windows") if line.get("kind") == "windows"][-1]
        self.assertTrue(line["print_would_cut"]["clusters"])
        self.assertEqual(line["print_would"]["outcome"], "drop")
        self.assertTrue(all(len(c) == 5 for c in line["clusters"]))
        self.assertTrue(all(len(w) == 5 for w in line["windows"] if isinstance(w[2], float)))
        self.assertEqual(line["other_print"]["mode"], "shadow")
        self.assertNotIn('"emb"', json.dumps(line))
        self.assertNotIn("sum", json.dumps(line["other_print"]))

    def test_on_cuts_the_leak_live_and_at_the_end(self):
        embedder = LeakEmbedder()
        speaker = self.speaker(embedder, gate={"mode": "on", "other_print": True})
        speaker.transcribe = self.transcribe
        self.tv_turn(speaker)
        self.settle(speaker, 1)
        embedder.leak = True
        audio = sw.tone(6.0, TV)
        windows = self.fed(speaker, audio)
        self.assertFalse(windows.has_user(), "live labels: the leak is other voices")
        result = speaker.decide(windows, audio, windows.probs, self.transcribe)
        self.assertFalse(result["emit"])
        self.assertIn("cut)", result["clusters"])
        speaker.after_turn(result["job"], False)
        self.settle(speaker, 2)
        line = [line for line in self.lines(kind="windows") if line.get("kind") == "windows"][-1]
        self.assertEqual(line["outcome"], "drop")
        self.assertTrue(line["print_cut"]["clusters"])

    def test_the_user_after_the_tv_passes_with_the_print_on(self):
        embedder = LeakEmbedder()
        speaker = self.speaker(embedder, gate={"mode": "on", "other_print": True})
        speaker.transcribe = self.transcribe
        self.tv_turn(speaker)
        self.settle(speaker, 1)
        audio = np.concatenate([sw.tone(3.0, TV), sw.tone(4.0, USER)])
        windows = self.fed(speaker, audio)
        result = speaker.decide(windows, audio, windows.probs, self.transcribe)
        self.assertEqual((result["text"], result["emit"]), ("user words", True))
        self.assertGreater(sw.seconds_of(result["audio"], USER), 3.5)

    def test_trimmed_tv_feeds_the_print(self):
        speaker = self.speaker(LeakEmbedder(), gate={"mode": "on", "log_cut_text": False})
        windows = self.fed(speaker, sw.tone(14.0, TV))
        n = windows.ignorable(windows.size)
        self.assertGreater(n, 0)
        forgotten = windows.forgotten(n)
        self.assertGreaterEqual(len(forgotten), speaker_log.CLUSTER_MIN)
        speaker.ignored(np.zeros(n * FRAME, dtype=np.float32), FRAME, windows.config, forgotten, windows.threshold)
        deadline = time.time() + 5
        while not speaker.other_print.voices and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(speaker.other_print.voices)
        self.assertFalse(self.lines(), "log_cut_text off: no ignored line, as before")

    def test_other_print_off_is_0a51235(self):
        embedder = LeakEmbedder()
        speaker = self.speaker(embedder, gate={"mode": "on", "other_print": False})
        speaker.transcribe = self.transcribe
        self.tv_turn(speaker)
        self.settle(speaker, 1)
        self.assertEqual(speaker.other_print.voices, [])
        embedder.leak = True
        result = self.tv_turn(speaker)
        self.assertTrue(result["emit"], "5901849 keeps the 0.41 caster")
        self.assertNotIn("print", result["summary"])
        self.settle(speaker, 2)
        line = [line for line in self.lines(kind="windows") if line.get("kind") == "windows"][-1]
        self.assertEqual(sorted(line), sorted(
            ["kind", "wall_clock", "model", "outcome", "emitted", "threshold", "drop_min_s", "speech_s", "kept_s",
             "cut_s", "windows", "keep", "cuts", "text", "clusters", "cluster_link_max", "cluster_ms",
             "cluster_threshold", "cluster_link", "embed_ms", "cut_text"]))
        self.assertTrue(all(len(c) == 4 for c in line["clusters"]))
        self.assertTrue(all(len(w) <= 4 for w in line["windows"]))
        self.assertFalse(any("other print" in m for m in self.messages))


LEAK_TV = 0.15                          # the leaking caster's loudness in the ear-loop test


class LoudnessEmbedder(LeakEmbedder):
    """LeakEmbedder by loudness alone: the user, the leaking caster at LEAK_TV, the earlier TV."""

    def __call__(self, samples):
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        self.leak = 0.09 < rms <= 0.14
        return super().__call__(samples)


@unittest.skipIf(sw.ear is None, SKIP)
class PrintEarLoopTests(unittest.TestCase):
    setUp = sw.EarLoopTests.setUp
    run_main = sw.EarLoopTests.run_main
    speaker_lines = sw.EarLoopTests.speaker_lines

    SCHEDULE = [(1.0, 0), (14.0, TV), (3.0, 0), (8.0, LEAK_TV), (3.0, 0), (3.0, USER), (3.0, 0)]

    def test_tv_trimmed_earlier_teaches_the_print_to_cut_the_leaking_caster(self):
        speaker_log.Embedder = LoudnessEmbedder
        turns = self.run_main(self.SCHEDULE, {"mode": "on", "other_print": True}, pace=0.1)
        self.assertEqual([turn["text"] for turn in turns], ["user words"])
        speaker_log.Embedder = LoudnessEmbedder
        turns = self.run_main(self.SCHEDULE, {"mode": "on", "other_print": "shadow"}, pace=0.1)
        self.assertIn("tv words", [turn["text"] for turn in turns], "shadow keeps it, as 5901849 does")
        lines = [line for line in self.speaker_lines() if line.get("kind") == "windows" and "print_would" in line]
        self.assertTrue(lines)


class BargeEmbedder:
    def __init__(self, vector):
        self.vector = vector

    def __call__(self, samples):
        return self.vector


@unittest.skipIf(speaker_log is None, SKIP)
class BargeTests(sw.SpeakerSide):
    def check(self, mode, score, voice, seed=0):
        rng = np.random.default_rng(seed)
        speaker = self.speaker(BargeEmbedder(mic(score, voice, rng)),
                               gate={"mode": "on", "barge_threshold": 0.4, "other_print": mode})
        other, _ = warmed(rng)
        speaker.other_print = other
        barge = speaker.barge_check(sw.tone(0.6, USER), 0.5, time.time())
        deadline = time.time() + 2
        while barge.poll() is None and time.time() < deadline:
            time.sleep(0.01)
        return barge

    def test_a_caster_clip_near_the_print_is_ignored_when_on_and_flagged_in_shadow(self):
        on = self.check(True, 0.42, CASTER)
        self.assertEqual((on.verdict, on.line["why"]), ("ignore", "closer to other voices"))
        shadow = self.check("shadow", 0.42, CASTER)
        self.assertEqual((shadow.verdict, shadow.line["print_would"]), ("pass", "ignore"))
        self.assertTrue(any("print 0." in m and "would ignore" in m for m in self.messages))
        off = self.check(False, 0.42, CASTER)
        self.assertEqual(off.verdict, "pass")
        self.assertNotIn("s_other", off.line)

    def test_the_users_barge_in_still_pauses(self):
        for seed in range(20):
            barge = self.check(True, 0.53, ERIC, seed)
            self.assertEqual(barge.verdict, "pass", barge.line)
        self.assertEqual(self.check(True, 0.36, ERIC).verdict, "ignore", "under barge_threshold, as before")


if __name__ == "__main__":
    unittest.main()
