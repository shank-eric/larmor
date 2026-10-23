"""Trial voiceprint and score report from the logged speaker embeddings. Read-only analysis.

Stage 3 of speaker verification (see ClariFi notes/2026-10-23-larmor-speaker-verification.md):
nothing reads the voiceprint yet and no turn is ever dropped by this script.

    .venv-app/bin/python speaker_report.py [--since YYYY-MM-DD] [--no-tts] [--readiness]

1. Fit: average the normalized embeddings of turns with at least FIT_MIN_SPEECH_S of speech,
   then drop turns far below the median (median - 4 robust standard deviations) and refit,
   until nothing changes. Most Mac-mic turns are the user's, so the centroid is theirs.
2. Score every turn against the centroid (leave-one-out for turns in the fit), grouped by
   speech length, and list the lowest ones with their transcript from turns.jsonl.
3. Impostor check: score Larmor's own TTS clips in ~/.larmor/spoken/ (the other voice the Mac
   mic hears most), cut to 1.5 s, 3 s and 6 s.
4. Propose a threshold the plan's way: under 1 % of the user's turns of at least
   GATE_MIN_SPEECH_S fall below it, minus THRESHOLD_MARGIN.

Writes ~/.larmor/voiceprint-trial.json (mode 600): the centroid, the proposed threshold, its
turn count and the model. speaker_log.py scores live turns against it in shadow mode (logs the
score and whether the turn would pass, never drops one). It's biometric data: keep it out of
anything synced and out of logs. Prints a Markdown report.

--readiness writes ~/.larmor/speaker-readiness.md instead (mode 600; the ear also rewrites it
once a day) and leaves the voiceprint alone: whether enforcing could start, judged against
the READY_* criteria below, which were set before any of the data was in.
"""
import argparse
import datetime
import json
import os
from pathlib import Path

import numpy as np

import phone_contracts
import speaker_log

FIT_MIN_SPEECH_S = 2.0            # turns long enough to trust for the centroid
GATE_MIN_SPEECH_S = 1.5           # the plan never drops turns shorter than this
OUTLIER_SPREADS = 4.0             # robust standard deviations below the median
THRESHOLD_MARGIN = 0.05
LENGTH_BUCKETS = [(0.0, 1.5), (1.5, 3.0), (3.0, 6.0), (6.0, float("inf"))]
TTS_CUTS_S = [1.5, 3.0, 6.0]
TTS_RATE = 24000
LOWEST_SHOWN = 15
VOICEPRINT_NAME = speaker_log.VOICEPRINT_NAME
READINESS_NAME = "speaker-readiness.md"

# Readiness to enforce: all of these must hold. Set up front, on 10/23, before any day of data
# beyond the first. A "gated" turn has at least GATE_MIN_SPEECH_S of speech (shorter ones
# always pass, so they don't count either way).
READY_MIN_DAYS = 5                # days with at least READY_MIN_DAY_TURNS gated turns
READY_MIN_DAY_TURNS = 20
READY_MIN_TURNS = 300             # gated turns in all
READY_MIN_MARGIN = 0.10           # proposed threshold minus the highest TTS-voice score
READY_MAX_DAY_BELOW = 0.03        # on every day, at most 3 % of gated turns below the threshold
REVIEW_SHOWN = 10                 # gated turns below the threshold listed for a look


def load_turns(home: Path, since: float):
    """Speaker lines since `since`, each with its transcript from turns.jsonl when it matches."""
    texts = {}
    for record in phone_contracts.read_jsonl(home / "turns.jsonl"):
        if record.get("type") == "turn" and record.get("channel") == "mic":
            texts[round(record.get("wall_clock", 0), 3)] = record.get("text", "")
    turns = []
    for record in phone_contracts.read_jsonl(home / speaker_log.LOG_NAME):
        if record.get("model") != speaker_log.MODEL_NAME or record.get("wall_clock", 0) < since:
            continue
        record["text"] = texts.get(round(record["wall_clock"], 3))
        turns.append(record)
    return turns


def normalized(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def fit_centroid(embeddings: np.ndarray, speech_s: np.ndarray):
    """The robust centroid and the mask of turns it was fitted on."""
    in_fit = speech_s >= FIT_MIN_SPEECH_S
    while True:
        centroid = normalized(embeddings[in_fit].mean(axis=0))
        scores = embeddings @ centroid
        median = np.median(scores[in_fit])
        spread = 1.4826 * np.median(np.abs(scores[in_fit] - median))
        refit = (speech_s >= FIT_MIN_SPEECH_S) & (scores > median - OUTLIER_SPREADS * spread)
        if np.array_equal(refit, in_fit):
            return centroid, in_fit
        in_fit = refit


def leave_one_out_scores(embeddings: np.ndarray, centroid: np.ndarray, in_fit: np.ndarray) -> np.ndarray:
    """Each turn's cosine to the centroid, refitted without that turn when it was in the fit."""
    scores = embeddings @ centroid
    total = embeddings[in_fit].sum(axis=0)
    for index in np.where(in_fit)[0]:
        scores[index] = embeddings[index] @ normalized(total - embeddings[index])
    return scores


def tts_scores(home: Path, centroid: np.ndarray, embedder):
    """{cut seconds: [scores]} for Larmor's cached TTS clips, resampled to 16 kHz."""
    import soxr                    # only needed for this check
    results = {cut: [] for cut in TTS_CUTS_S}
    for clip in sorted((home / "spoken").glob("*.pcm")):
        samples = np.frombuffer(clip.read_bytes(), dtype="<i2").astype(np.float32) / 32768.0
        speech = speaker_log.trim_quiet(soxr.resample(samples, TTS_RATE, speaker_log.SAMPLE_RATE))
        for cut in TTS_CUTS_S:
            length = int(cut * speaker_log.SAMPLE_RATE)
            if len(speech) >= length:
                results[cut].append(float(embedder(speech[:length]) @ centroid))
    return results


def proposed_threshold(scores: np.ndarray, speech_s: np.ndarray) -> float:
    gated = scores[speech_s >= GATE_MIN_SPEECH_S]
    return float(np.percentile(gated, 1)) - THRESHOLD_MARGIN


def write_voiceprint(home: Path, centroid: np.ndarray, count: int, threshold: float) -> Path:
    path = home / VOICEPRINT_NAME
    body = {"trial": True, "model": speaker_log.MODEL_NAME, "count": count,
            "threshold": round(threshold, 3),
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "vector": [round(float(value), 6) for value in centroid]}
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(body, handle)
    return path


def clock(wall: float) -> str:
    return datetime.datetime.fromtimestamp(wall).strftime("%-m/%-d %-I:%M %p")


def report(turns, scores, in_fit, threshold, tts) -> str:
    speech_s = np.array([turn["speech_s"] for turn in turns])
    lines = ["## Trial voiceprint", "",
             "- Turns: %d (%s to %s), %.0f min of speech. Fitted on %d turns of at least %.0f s."
             % (len(turns), clock(turns[0]["wall_clock"]), clock(turns[-1]["wall_clock"]),
                speech_s.sum() / 60, in_fit.sum(), FIT_MIN_SPEECH_S),
             "- Proposed threshold: %.2f (1st percentile of turns of %.1f s or more, minus %.2f)."
             % (threshold, GATE_MIN_SPEECH_S, THRESHOLD_MARGIN), "",
             "| Speech length | Turns | Min | 1st pct | 5th pct | Median |",
             "|---|---|---|---|---|---|"]
    for low, high in LENGTH_BUCKETS:
        mask = (speech_s >= low) & (speech_s < high)
        if mask.any():
            label = "%.1f s or more" % low if high == float("inf") else "%.1f to %.1f s" % (low, high)
            picked = scores[mask]
            lines.append("| %s | %d | %.2f | %.2f | %.2f | %.2f |" % (
                label, mask.sum(), picked.min(), np.percentile(picked, 1),
                np.percentile(picked, 5), np.median(picked)))
    if tts:
        lines += ["", "Larmor's TTS voice against the voiceprint (the impostor check):", "",
                  "| Clip length | Clips | Max | Median |", "|---|---|---|---|"]
        for cut, values in tts.items():
            if values:
                lines.append("| %.1f s | %d | %.2f | %.2f |" % (cut, len(values), max(values), np.median(values)))
    lines += ["", "Lowest-scoring turns:", "", "| Score | Speech | Time | Text |", "|---|---|---|---|"]
    for index in np.argsort(scores)[:LOWEST_SHOWN]:
        turn = turns[index]
        text = (turn["text"] or "(no transcript)").replace("|", "/")[:80]
        lines.append("| %.2f | %.1f s | %s | %s |" % (scores[index], turn["speech_s"], clock(turn["wall_clock"]), text))
    return "\n".join(lines)


def day_of(wall: float) -> str:
    return datetime.datetime.fromtimestamp(wall).strftime("%Y-%m-%d")


def readiness(turns, scores, threshold, tts):
    """(ready, verdict, Markdown) against the READY_* criteria."""
    speech_s = np.array([turn["speech_s"] for turn in turns])
    gated = speech_s >= GATE_MIN_SPEECH_S
    days = {}
    for index in np.where(gated)[0]:
        days.setdefault(day_of(turns[index]["wall_clock"]), []).append(index)
    full_days = [day for day, picked in days.items() if len(picked) >= READY_MIN_DAY_TURNS]
    tts_max = max((value for values in (tts or {}).values() for value in values), default=None)
    margin = None if tts_max is None else threshold - tts_max
    worst_day, worst_rate = None, 0.0
    for day, picked in days.items():
        rate = float(np.mean(scores[picked] < threshold))
        if rate >= worst_rate:
            worst_day, worst_rate = day, rate
    shadow = [turn for turn in turns if "would_pass" in turn]
    shadow_failed = [turn for turn in shadow if not turn["would_pass"]]

    reasons = []
    if len(full_days) < READY_MIN_DAYS:
        reasons.append("%d of %d days with %d+ turns of %.1f s or more"
                       % (len(full_days), READY_MIN_DAYS, READY_MIN_DAY_TURNS, GATE_MIN_SPEECH_S))
    if gated.sum() < READY_MIN_TURNS:
        reasons.append("%d of %d such turns" % (gated.sum(), READY_MIN_TURNS))
    if margin is None:
        reasons.append("no TTS clips to measure the margin against")
    elif margin < READY_MIN_MARGIN:
        reasons.append("margin over the TTS voice %.2f, under %.2f" % (margin, READY_MIN_MARGIN))
    if worst_rate > READY_MAX_DAY_BELOW:
        reasons.append("%.0f %% of %s's turns fall below %.2f, over %.0f %%"
                       % (100 * worst_rate, worst_day, threshold, 100 * READY_MAX_DAY_BELOW))
    ready = not reasons
    verdict = ("Ready to enforce at %.2f, Away mode first." % threshold if ready
               else "Not yet: " + "; ".join(reasons) + ".")

    lines = ["# Voiceprint readiness", "",
             "Updated %s. **%s**" % (datetime.datetime.now().strftime("%-m/%-d %-I:%M %p"), verdict), "",
             "## Criteria (set 10/23, before the data)", "",
             "| Criterion | Needed | Now | Met |", "|---|---|---|---|",
             "| Days with %d+ turns of %.1f s or more | %d | %d | %s |" % (
                 READY_MIN_DAY_TURNS, GATE_MIN_SPEECH_S, READY_MIN_DAYS, len(full_days),
                 "yes" if len(full_days) >= READY_MIN_DAYS else "no"),
             "| Turns of %.1f s or more | %d | %d | %s |" % (
                 GATE_MIN_SPEECH_S, READY_MIN_TURNS, gated.sum(), "yes" if gated.sum() >= READY_MIN_TURNS else "no"),
             "| Threshold minus the TTS voice's highest score | %.2f | %s | %s |" % (
                 READY_MIN_MARGIN, "n/a" if margin is None else "%.2f" % margin,
                 "yes" if margin is not None and margin >= READY_MIN_MARGIN else "no"),
             "| Worst day's share of turns below the threshold | %.0f %% | %.0f %% (%s) | %s |" % (
                 100 * READY_MAX_DAY_BELOW, 100 * worst_rate, worst_day or "n/a",
                 "yes" if worst_rate <= READY_MAX_DAY_BELOW else "no"), "",
             "Proposed threshold %.2f: the 1st percentile of turns of %.1f s or more, minus %.2f."
             % (threshold, GATE_MIN_SPEECH_S, THRESHOLD_MARGIN), "",
             "Turns with less than %.1f s of speech always pass by design (`would_pass` is true "
             "whatever their score), since a short clip scores low even for Eric. They don't count "
             "toward any criterion." % GATE_MIN_SPEECH_S, "",
             "## Days covered", "", "| Day | Turns | Of %.1f s or more | Hours | Below threshold |" % GATE_MIN_SPEECH_S,
             "|---|---|---|---|---|"]
    for day in sorted({day_of(turn["wall_clock"]) for turn in turns}):
        everyone = [i for i, turn in enumerate(turns) if day_of(turn["wall_clock"]) == day]
        picked = days.get(day, [])
        hours = [datetime.datetime.fromtimestamp(turns[i]["wall_clock"]) for i in everyone]
        lines.append("| %s | %d | %d | %s to %s | %d |" % (
            day, len(everyone), len(picked), min(hours).strftime("%-I %p"), max(hours).strftime("%-I %p"),
            int(np.sum(scores[picked] < threshold)) if picked else 0))
    if shadow:
        lines += ["", "Live shadow mode: %d turns scored as they happened, %d would have been dropped."
                  % (len(shadow), len(shadow_failed))]
    below = [i for i in np.argsort(scores) if gated[i] and scores[i] < threshold][:REVIEW_SHOWN]
    lines += ["", "## Turns of %.1f s or more below the threshold" % GATE_MIN_SPEECH_S, ""]
    if not below:
        lines.append("None.")
    else:
        lines += ["If any of these are Eric, the threshold is too high. If they're the TV or someone "
                  "else, the gate would have done its job.", "",
                  "| Score | Speech | Time | Text |", "|---|---|---|---|"]
        for index in below:
            turn = turns[index]
            text = (turn["text"] or "(no transcript)").replace("|", "/")[:80]
            lines.append("| %.2f | %.1f s | %s | %s |" % (scores[index], turn["speech_s"], clock(turn["wall_clock"]), text))
    return ready, verdict, "\n".join(lines) + "\n"


def analyze(home: Path, since: float = 0.0, embedder=None, with_tts: bool = True):
    """Load, fit and score. Returns (turns, centroid, in_fit, scores, threshold, tts)."""
    turns = load_turns(home, since)
    if len(turns) < 6:
        raise ValueError("only %d logged turns: need at least 6" % len(turns))
    embeddings = normalized(np.array([turn["emb"] for turn in turns], dtype=np.float64))
    speech_s = np.array([turn["speech_s"] for turn in turns])
    centroid, in_fit = fit_centroid(embeddings, speech_s)
    scores = leave_one_out_scores(embeddings, centroid, in_fit)
    tts = tts_scores(home, centroid, embedder or speaker_log.Embedder()) if with_tts else None
    return turns, centroid, in_fit, scores, proposed_threshold(scores, speech_s), tts


def write_private(path: Path, text: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(text)


def write_readiness(home: Path, embedder=None) -> str:
    """Rewrite ~/.larmor/speaker-readiness.md from every logged turn. Returns the verdict.
    The ear calls this once a day; the voiceprint is left alone."""
    turns, _, _, scores, threshold, tts = analyze(home, embedder=embedder)
    _, verdict, text = readiness(turns, scores, threshold, tts)
    write_private(home / READINESS_NAME, text)
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", help="only turns on or after this date (YYYY-MM-DD)")
    parser.add_argument("--no-tts", action="store_true", help="skip the TTS impostor check")
    parser.add_argument("--readiness", action="store_true",
                        help="write speaker-readiness.md from every turn; leave the voiceprint alone")
    parser.add_argument("--home", help="Larmor home dir (default ~/.larmor)")
    args = parser.parse_args()
    home = phone_contracts.home(args.home)
    try:
        if args.readiness:
            write_readiness(home)
            print((home / READINESS_NAME).read_text())
            print("Written to %s (mode 600)." % (home / READINESS_NAME))
            return
        since = datetime.datetime.strptime(args.since, "%Y-%m-%d").timestamp() if args.since else 0.0
        turns, centroid, in_fit, scores, threshold, tts = analyze(home, since, with_tts=not args.no_tts)
    except ValueError as exc:
        raise SystemExit(str(exc))
    path = write_voiceprint(home, centroid, int(in_fit.sum()), threshold)
    print(report(turns, scores, in_fit, threshold, tts))
    print("\nVoiceprint written to %s (mode 600)." % path)


if __name__ == "__main__":
    main()
