"""The stray-window rule of speaker_log.plan_turn (`stray_s`, `stray_margin`): one marginal TV window
inside other voices is relabelled and cut with its unscored quiet tail. Off by default. Scores only, no
embedder; the config and TurnWindows tests use a temp home (never ~/.larmor).
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_speaker_windows as base  # noqa: E402

speaker_log = base.speaker_log
np = base.np
Q, UNKNOWN = "quiet", "unknown"


def labels_of(plan):
    return [label for label, _ in plan["slots"]]


@unittest.skipIf(speaker_log is None, base.SKIP)
class StrayPlanTests(unittest.TestCase):
    HOP = base.PlanTurnTests.HOP
    windows = base.PlanTurnTests.windows
    plan = base.PlanTurnTests.plan

    # window k holds slots k and k+1; a slot is the user's when either covering window is.
    # TV at 0.1, one stray at 0.41 (the 11/17 leak), then the unscored quiet tail.
    SHAPE = [0.6, 0.6, 0.1, 0.1, 0.41, Q, Q, Q, Q, Q]

    def test_off_by_default_so_every_existing_outcome_is_identical(self):
        cases = [[0.6, 0.7, 0.5, 0.6], [0.1, 0.05, 0.2, 0.1], [0.1, 0.1, 0.1, 0.6, 0.7, 0.6, 0.1, 0.1, 0.1],
                 [0.6, 0.6, 0.1, 0.1, 0.6, 0.6], [0.1, 0.1, UNKNOWN, 0.1, 0.1], self.SHAPE,
                 [0.6, 0.6, 0.1, 0.1, 0.1, 0.41, 0.1, 0.1, 0.1, 0.6, 0.6]]
        for scores in cases:
            for kw in ({}, {"cut_end": True}):
                with self.subTest(scores=scores, kw=kw):
                    self.assertEqual(self.plan(scores, **kw), self.plan(scores, stray_s=0, **kw))
                    self.assertEqual(self.plan(scores, **kw), self.plan(scores, stray_s=0.0, stray_margin=0.3, **kw))

    def test_the_stray_pass_leaves_clean_cases_alone_when_on(self):
        for scores in ([0.6, 0.7, 0.5, 0.6], [0.1, 0.05, 0.2, 0.1], [0.6, 0.6, 0.1, 0.1, 0.6, 0.6],
                       [0.1, 0.1, 0.1, 0.6, 0.7, 0.6, 0.1, 0.1, 0.1]):
            with self.subTest(scores=scores):
                self.assertEqual(self.plan(scores), self.plan(scores, stray_s=1.5))

    def test_the_11_17_shape_without_the_rule_keeps_the_stray_and_its_tail(self):
        plan = self.plan(self.SHAPE)
        self.assertEqual(plan["outcome"], "pass")                 # one other slot: under drop_min_s
        self.assertEqual(plan["cuts"], [])

    def test_a_lone_marginal_window_after_other_voices_is_relabelled_and_cut_with_its_tail(self):
        n = (len(self.SHAPE) + 1) * self.HOP
        plan = self.plan(self.SHAPE, stray_s=1.5)
        self.assertEqual(plan["outcome"], "split")
        self.assertEqual(labels_of(plan)[3:6], ["other", "other", "other"])      # slots, logged as relabelled
        self.assertEqual(plan["keep"], [(0, plan["keep"][0][1])])
        self.assertLess(plan["keep"][0][1], 4 * self.HOP)
        self.assertEqual(plan["cuts"][-1][1], n)                                 # the quiet tail goes too
        self.assertLess(plan["kept_s"], self.plan(self.SHAPE, cut_end=True)["kept_s"] + 1e-9)
        self.assertLess(plan["kept_s"], 3 * self.HOP * base.FRAME / base.SR + 0.5)   # the pad keeps a little of the run

    def test_a_marginal_window_amid_other_voices_is_cut_in_one_piece(self):
        scores = [0.6, 0.6, 0.1, 0.1, 0.1, 0.41, 0.1, 0.1, 0.1, 0.6, 0.6]
        before = self.plan(scores)
        self.assertEqual(len(before["cuts"]), 2)                  # the TV runs either side, the stray stays
        after = self.plan(scores, stray_s=1.5)
        self.assertEqual(len(after["cuts"]), 1)
        self.assertLess(after["kept_s"], before["kept_s"])
        self.assertEqual(labels_of(after)[5:7], ["other", "other"])

    def test_relabelling_reaches_the_drop_decision(self):
        scores = [0.1, 0.1, 0.41, Q, Q, Q]
        self.assertEqual(self.plan(scores)["outcome"], "split")
        plan = self.plan(scores, stray_s=1.5)
        self.assertEqual((plan["outcome"], plan["keep"], plan["kept_s"]), ("drop", [], 0))
        self.assertNotIn("user", labels_of(plan))

    def test_a_real_run_of_the_users_words_stays(self):
        scores = [0.1, 0.1, 0.1, 0.6, 0.7, 0.6, Q, Q, Q]
        plan = self.plan(scores, stray_s=3.0, stray_margin=0.3)
        self.assertEqual(plan, self.plan(scores))
        self.assertEqual(labels_of(plan)[3:7], ["user"] * 4)
        # one strong window in a short run is not marginal either
        scores = [0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1]
        self.assertIn("user", labels_of(self.plan(scores, stray_s=3.0)))

    def test_a_marginal_run_with_no_other_slot_in_the_turn_stays(self):
        for scores in ([0.41], [0.41, 0.41, 0.41, Q, Q], [Q, 0.4, 0.4, Q, Q], [0.4, UNKNOWN, 0.4]):
            with self.subTest(scores=scores):
                plan = self.plan(scores, stray_s=3.0)
                self.assertEqual(plan, self.plan(scores))
                self.assertEqual(plan["outcome"], "pass")

    def test_the_score_must_be_under_threshold_plus_margin(self):
        shape = [0.6, 0.6, 0.1, 0.1, 0.1, 0.38, Q, Q, Q]
        shape_high = [0.6, 0.6, 0.1, 0.1, 0.1, 0.5, Q, Q, Q]
        self.assertEqual(self.plan(shape, stray_s=1.5)["outcome"], "split")
        self.assertEqual(self.plan(shape_high, stray_s=1.5), self.plan(shape_high))      # 0.5 >= 0.33 + 0.10
        self.assertEqual(self.plan(shape_high, stray_s=1.5, stray_margin=0.2)["cuts"][-1][1], 10 * self.HOP)
        self.assertEqual(self.plan(shape, stray_s=1.5, stray_margin=0.0), self.plan(shape))

    def test_stray_s_bounds_the_run(self):
        scores = [0.6, 0.6, 0.1, 0.1, 0.1, 0.4, 0.4, Q, Q, Q]      # stray windows 5 and 6: slots 5 to 7
        self.assertEqual(self.plan(scores, stray_s=1.5), self.plan(scores))
        self.assertEqual(labels_of(self.plan(scores, stray_s=1.5))[5:8], ["user"] * 3)
        relabelled = self.plan(scores, stray_s=3.0)
        self.assertEqual(labels_of(relabelled)[5:8], ["other"] * 3)
        self.assertLess(relabelled["kept_s"], self.plan(scores)["kept_s"])

    def test_a_marginal_run_next_to_an_unknown_slot_is_never_relabelled(self):
        scores = [0.6, 0.6, 0.1, 0.1, 0.1, 0.41, UNKNOWN, Q, Q]
        plan = self.plan(scores, stray_s=3.0)
        self.assertEqual(plan, self.plan(scores))
        self.assertEqual(labels_of(plan)[5], "user")
        self.assertIn(UNKNOWN, labels_of(plan))

    def test_a_marginal_run_next_to_the_users_strong_words_is_kept(self):
        # adjacent user slots are one run, so a marginal window right before strong ones is part of
        # a run whose best score is strong
        scores = [0.1, 0.1, 0.1, 0.41, 0.6, 0.7, 0.6, 0.6]
        self.assertEqual(self.plan(scores, stray_s=1.5), self.plan(scores))

    def test_quiet_slots_are_skipped_when_looking_for_the_neighbour_but_never_join_the_run(self):
        # the marginal word, a quiet gap, then TV: TV is the neighbour across the gap
        scores = [0.1, 0.1, 0.41, Q, Q, 0.1, 0.1, 0.1]
        self.assertEqual(labels_of(self.plan(scores))[2:5], ["user", "user", Q])
        plan = self.plan(scores, stray_s=3.0)
        self.assertEqual(labels_of(plan)[2:5], ["other", "other", Q])
        # ... but the user's own marginal word between quiet and the turn's edge, no TV: untouched
        scores = [Q, Q, 0.41, Q, Q]
        self.assertEqual(self.plan(scores, stray_s=3.0), self.plan(scores))

    def test_the_users_own_dips_just_under_the_threshold_are_never_cut(self):
        # Eric alone, no TV: scores dipping to 0.30 (threshold 0.33) around a marginal 0.40 / 0.38. Neither
        # neighbour is a clear other (0.23 or less), so nothing is relabelled and nothing is cut.
        for scores in ([0.5, 0.30, 0.30, 0.40, 0.30, 0.30, 0.5, 0.6],        # a dip either side of a marginal run
                       [0.38, 0.30, 0.30, 0.5, 0.6, 0.6],                      # marginal opening, then a dip
                       [0.6, 0.6, 0.30, 0.30, 0.40, Q, Q],                     # a dip, a marginal word, a quiet end
                       [0.5, 0.30, 0.40, 0.30, 0.40, 0.30, 0.5]):              # runs between short dips (chain)
            for kw in ({}, {"cut_end": True}):
                with self.subTest(scores=scores, kw=kw):
                    plan = self.plan(scores, stray_s=1.5, **kw)
                    self.assertEqual(plan, self.plan(scores, **kw))
                    self.assertEqual(plan["cuts"], [] if not kw else plan["cuts"])
                    if not kw:
                        self.assertEqual(plan["outcome"], "pass")

    def test_one_clear_other_slot_beside_the_stray_is_enough(self):
        # TV at 0.1 on one side, Eric's dip (0.30) on the other: still a stray next to a TV
        scores = [0.6, 0.6, 0.30, 0.30, 0.1, 0.1, 0.40, 0.1, 0.1, 0.1]
        before = self.plan(scores)
        after = self.plan(scores, stray_s=1.5)
        self.assertLess(after["kept_s"], before["kept_s"])
        # the same run with both neighbours at 0.30 stays
        scores = [0.6, 0.6, 0.30, 0.30, 0.30, 0.30, 0.40, 0.30, 0.30, 0.30]
        self.assertEqual(self.plan(scores, stray_s=1.5), self.plan(scores))

    def test_runs_are_judged_before_any_is_relabelled(self):
        # marginal runs separated by single clear-other slots: each is a stray beside a TV slot, and the
        # result must not depend on a neighbour having just been turned into "other"
        scores = [0.1, 0.1, 0.41, 0.1, 0.1, 0.1, 0.41, 0.1, 0.1, 0.1]
        plan = self.plan(scores, stray_s=1.5)
        reversed_plan = self.plan(scores[::-1], stray_s=1.5)
        self.assertEqual(labels_of(plan), labels_of(reversed_plan)[::-1])
        # a marginal run between two dips of the user's (ambiguous) is not turned into a chain of cuts
        labels = ["user", "other", "user", "other", "user"]
        best = [0.5, None, 0.40, None, 0.40]
        speaker_log._relabel_strays(labels, best, [0.5, 0.3, 0.4, 0.3, 0.4], 3.0, 0.43, 0.23, 0.736)
        self.assertEqual(labels, ["user", "other", "user", "other", "user"])
        # ... but with a clear other beside each, each is relabelled exactly once
        labels = ["other", "user", "other", "user", "other"]
        speaker_log._relabel_strays(labels, [None, 0.40, None, 0.40, None], [0.1, 0.4, 0.1, 0.4, 0.1], 3.0, 0.43,
                                    0.23, 0.736)
        self.assertEqual(labels, ["other"] * 5)

    def test_cluster_labels_keep_their_slots_unless_marginal_and_the_marginal_test_uses_the_best_user_score(self):
        h = self.HOP
        quiet = [(5 * h, 2 * h, Q), (6 * h, 2 * h, Q), (7 * h, 2 * h, Q)]

        def plan(user_score, other_score, **kw):
            windows = [(0, 2 * h, 0.1, "other"), (h, 2 * h, 0.1, "other"), (2 * h, 2 * h, 0.1, "other"),
                       (3 * h, 2 * h, user_score, "user"), (4 * h, 2 * h, other_score, "other")] + quiet
            n = 9 * h
            return speaker_log.plan_turn(n, h, windows, [0.9] * n, 0.33, frame=base.FRAME, **kw)

        # a 0.8 window labelled other beside a 0.41 window labelled user: the user label's own score counts
        stray = plan(0.41, 0.8, stray_s=1.5)
        self.assertEqual(stray["outcome"], "drop")
        self.assertEqual(plan(0.41, 0.8)["outcome"], "split")
        # a high-scoring window the clusters call the user's stays
        self.assertEqual(plan(0.7, 0.1, stray_s=1.5), plan(0.7, 0.1))
        self.assertNotEqual(plan(0.7, 0.1, stray_s=1.5)["outcome"], "drop")


@unittest.skipIf(speaker_log is None, base.SKIP)
class StrayConfigTests(base.SpeakerSide):
    def config(self, **body):
        return self.speaker(base.LoudEmbedder(), gate=dict({"mode": "on"}, **body)).gate_config()

    def test_defaults_are_off(self):
        config = self.config()
        self.assertEqual((config["stray_s"], config["stray_margin"]), (0.0, speaker_log.STRAY_MARGIN))
        windows = self.speaker(base.LoudEmbedder()).turn_windows(base.FRAME)
        self.assertEqual((windows.stray_s, windows.stray_margin), (0.0, speaker_log.STRAY_MARGIN))

    def test_values_are_read_and_carried_to_turn_windows(self):
        speaker = self.speaker(base.LoudEmbedder(), gate={"mode": "on", "stray_s": 1.5, "stray_margin": 0.2})
        windows = speaker.turn_windows(base.FRAME)
        self.assertEqual((windows.stray_s, windows.stray_margin), (1.5, 0.2))

    def test_bad_values_take_the_defaults_or_the_bound(self):
        for body, want in (({"stray_s": "x", "stray_margin": "y"}, (0.0, 0.10)),
                           ({"stray_s": -1, "stray_margin": -1}, (0.0, 0.10)),
                           ({"stray_s": float("nan"), "stray_margin": float("nan")}, (0.0, 0.10)),
                           ({"stray_s": 99, "stray_margin": 5}, (3.0, 0.3)),
                           ({"stray_s": None, "stray_margin": ""}, (0.0, 0.10)),
                           ({"stray_s": 3, "stray_margin": 0}, (3.0, 0.0))):
            with self.subTest(body=body):
                config = self.config(**body)
                self.assertEqual((config["stray_s"], config["stray_margin"]), want)


@unittest.skipIf(speaker_log is None, base.SKIP)
class StrayCallersTests(base.SpeakerSide):
    """kept_audio (Smart Turn's input), decide and its print shadow all run plan_turn: same rule."""
    HOP_FRAMES = 23

    def windows(self, extra=0, **gate):
        speaker = self.speaker(base.LoudEmbedder(), gate=dict({"mode": "on", "cluster": False}, **gate))
        windows = speaker.turn_windows(base.FRAME)
        h = windows.hop
        self.assertEqual(h, self.HOP_FRAMES)
        scores = [0.6, 0.6, 0.1, 0.1, 0.41, Q, Q, Q, Q, Q]
        windows.scores = {k * h: s for k, s in enumerate(scores)}
        n = (len(scores) + 1) * h + extra
        windows.probs = [0.9] * n
        if extra:
            for f in range(n - 2 * h, n):          # the unscored tail is quiet: the tail window is QUIET
                windows.probs[f] = 0.0
        windows.next_start = len(scores) * h
        audio = np.full(n * base.FRAME, 0.1, dtype=np.float32)
        return speaker, windows, audio, n

    def kept_frames(self, speaker, windows, audio):
        result = speaker.decide(windows, audio, windows.probs, lambda a: "words", on_other=True)
        return result, sum(hi - lo for lo, hi in result["job"]["plan"]["keep"])

    def test_off_kept_audio_and_decide_agree_and_keep_the_stray(self):
        speaker, windows, audio, n = self.windows()
        result, kept = self.kept_frames(speaker, windows, audio)
        self.assertEqual(result["job"]["plan"]["outcome"], "pass")       # one other slot: nothing cut
        self.assertEqual(len(windows.kept_audio(audio)), kept * base.FRAME)
        self.assertEqual(kept, n)

    def test_on_all_three_callers_cut_the_stray_and_its_tail(self):
        off_speaker, off_windows, audio, n = self.windows()
        _, off_kept = self.kept_frames(off_speaker, off_windows, audio)
        speaker, windows, audio, n = self.windows(stray_s=1.5)
        result, kept = self.kept_frames(speaker, windows, audio)
        plan = result["job"]["plan"]
        self.assertLess(kept, off_kept)
        self.assertEqual(labels_of(plan)[3:6], ["other"] * 3)
        self.assertEqual(len(windows.kept_audio(audio)), kept * base.FRAME)
        self.assertLess(len(windows.kept_audio(audio)), len(off_windows.kept_audio(audio)))
        self.assertEqual(result["text"], "words")

    def test_kept_audio_cuts_the_same_stray_when_n_is_not_a_multiple_of_hop(self):
        # live windows have no tail window: the last slot has no window, but a quiet tail is listed as quiet
        for extra in (1, 10, 22):
            with self.subTest(extra=extra):
                off_speaker, off_windows, audio, n = self.windows(extra=extra)
                _, off_kept = self.kept_frames(off_speaker, off_windows, audio)
                speaker, windows, audio, n = self.windows(extra=extra, stray_s=1.5)
                result, kept = self.kept_frames(speaker, windows, audio)
                self.assertEqual(result["job"]["plan"]["outcome"], "split")
                self.assertLess(kept, off_kept)
                self.assertEqual(len(windows.kept_audio(audio)), kept * base.FRAME)

    def test_off_kept_audio_with_a_partial_last_slot_is_what_it_was(self):
        speaker, windows, audio, n = self.windows(extra=10)
        plan = speaker_log.plan_turn(n, windows.hop, windows.listed(n, live=windows.cluster), windows.probs[:n],
                                     windows.threshold, windows.drop_min_s, windows.frame, cut_end=True)
        expected = audio if plan is None or plan["outcome"] != "split" else np.concatenate(
            [audio[lo * base.FRAME: hi * base.FRAME] for lo, hi in plan["keep"]])
        self.assertEqual(len(windows.kept_audio(audio)), len(expected))
        self.assertEqual(windows.listed(n), windows.listed(n, quiet_tail=False))

    def test_a_voiced_unscored_tail_stays_unlisted_in_kept_audio(self):
        speaker, windows, audio, n = self.windows(extra=10, stray_s=1.5)
        windows.probs = [0.9] * n
        self.assertEqual(windows.listed(n, quiet_tail=True), windows.listed(n))

    def test_the_print_shadow_gets_the_parameters_too(self):
        speaker, windows, audio, n = self.windows(stray_s=1.5)
        calls = []
        real = speaker_log.plan_turn

        def spy(*args, **kw):
            calls.append((kw.get("stray_s"), kw.get("stray_margin")))
            return real(*args, **kw)
        speaker_log.plan_turn = spy
        self.addCleanup(setattr, speaker_log, "plan_turn", real)
        windows.cluster = True
        windows.clustered = lambda listed, vectors: (listed, {"print_listed": listed, "clusters": []})
        speaker.decide(windows, audio, windows.probs, lambda a: "words", on_other=True)
        windows.kept_audio(audio)
        self.assertEqual(calls, [(1.5, speaker_log.STRAY_MARGIN)] * 3)


if __name__ == "__main__":
    unittest.main()
