"""Trial voiceprint and score report from the logged speaker embeddings. Read-only analysis.

Stage 3 of speaker verification (see ClariFi notes/2026-10-23-larmor-speaker-verification.md):
nothing reads the voiceprint yet and no turn is ever dropped by this script.

    .venv-app/bin/python speaker_report.py [--since YYYY-MM-DD] [--no-tts]

1. Fit: average the normalized embeddings of turns with at least FIT_MIN_SPEECH_S of speech,
   then drop turns far below the median (median - 4 robust standard deviations) and refit,
   until nothing changes. Most Mac-mic turns are the user's, so the centroid is theirs.
2. Score every turn against the centroid (leave-one-out for turns in the fit), grouped by
   speech length, and list the lowest ones with their transcript from turns.jsonl.
3. Impostor check: score Larmor's own TTS clips in ~/.larmor/spoken/ (the other voice the Mac
   mic hears most), cut to 1.5 s, 3 s and 6 s.
4. Propose a threshold the plan's way: under 1 % of the user's turns of at least
   GATE_MIN_SPEECH_S fall below it, minus THRESHOLD_MARGIN.

Writes ~/.larmor/voiceprint-trial.json (mode 600): the centroid, its turn count and the model.
It's biometric data: keep it out of anything synced and out of logs. Prints a Markdown report.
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
VOICEPRINT_NAME = "voiceprint-trial.json"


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


def write_voiceprint(home: Path, centroid: np.ndarray, count: int) -> Path:
    path = home / VOICEPRINT_NAME
    body = {"trial": True, "model": speaker_log.MODEL_NAME, "count": count,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--since", help="only turns on or after this date (YYYY-MM-DD)")
    parser.add_argument("--no-tts", action="store_true", help="skip the TTS impostor check")
    parser.add_argument("--home", help="Larmor home dir (default ~/.larmor)")
    args = parser.parse_args()
    home = phone_contracts.home(args.home)
    since = datetime.datetime.strptime(args.since, "%Y-%m-%d").timestamp() if args.since else 0.0
    turns = load_turns(home, since)
    if len(turns) < 6:
        raise SystemExit("Only %d logged turns: need at least 6." % len(turns))
    embeddings = normalized(np.array([turn["emb"] for turn in turns], dtype=np.float64))
    speech_s = np.array([turn["speech_s"] for turn in turns])
    centroid, in_fit = fit_centroid(embeddings, speech_s)
    scores = leave_one_out_scores(embeddings, centroid, in_fit)
    tts = None if args.no_tts else tts_scores(home, centroid, speaker_log.Embedder())
    path = write_voiceprint(home, centroid, int(in_fit.sum()))
    print(report(turns, scores, in_fit, proposed_threshold(scores, speech_s), tts))
    print("\nVoiceprint written to %s (mode 600)." % path)


if __name__ == "__main__":
    main()
