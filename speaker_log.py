"""Speaker embeddings of Mac-mic turns, logged for building a voiceprint later. Log only.

Stage 1 of speaker verification (see ClariFi notes/2026-10-23-larmor-speaker-verification.md):
every Mac-mic turn the ear emits is embedded with WeSpeaker ResNet34 (VoxCeleb, CC-BY-4.0
weights) in a background thread, and one line goes to ~/.larmor/speaker.jsonl:

    {"wall_clock": <same as the turn in turns.jsonl>, "speech_s": 2.4, "dur_s": 3.1,
     "model": "wespeaker_en_voxceleb_resnet34", "embed_ms": 140.2, "emb": [256 floats]}

Shadow mode: when ~/.larmor/voiceprint-trial.json exists (made by speaker_report.py), each line
also gets its cosine `score` against it, the voiceprint's `threshold` and `would_pass` (turns
under the short minimum, `min_s`, always pass). It's only logged. Once a day, on the first logged turn
of the day, speaker_report.write_readiness rewrites ~/.larmor/speaker-readiness.md.

Gate (off unless asked): LARMOR_SPEAKER_GATE=on|away, or {"mode": "on"} in ~/.larmor/speaker-gate.json
(optional "threshold", also LARMOR_SPEAKER_THRESHOLD), makes the ear call SpeakerLog.gate for each Mac-mic
turn before emitting it: the turn is embedded at once, and one with at least `min_s` of speech (file only,
default 0.75 s) scoring under the threshold is dropped. Every decision is logged to speaker.jsonl (`gate`:
pass, short or drop; a drop also keeps its text) and to the ear log. Any failure lets the turn through.
"away" gates only while Away mode is on.

Barge-in check (same modes): before the ear pauses a reply for voice it hears, SpeakerLog.barge_check
scores the first BARGE_SCORE_S of that voice against the voiceprint, off the audio thread, while the
reply keeps playing. Under `barge_threshold` (file only, default 0.20) the reply carries on. An error, no
voiceprint or no answer within BARGE_TIMEOUT_S fails open: the reply pauses as it would without the gate.
Each decision is an ear-log "barge gate" line and a speaker.jsonl line with "kind": "barge" (`barge`:
pass, ignore or fail_open, with its score, latency and embedding). speaker_report skips those lines.
Windows (same modes, on unless "windows": false): a Mac-mic segment is also scored in WINDOW_HOP_S * 2
windows every WINDOW_HOP_S on its own thread (TurnWindows), so a turn that mixes the user with a TV is split:
plan_turn cuts each run of at least `drop_min_s` (default 1.5 s) of non-user voice and only the rest is
transcribed. A turn with no full window keeps the whole-turn gate. The ear also treats a run of non-user
windows like silence when deciding the turn is over (`end_on_other`, default true). After the turn is
emitted, the cut audio is transcribed in the background, when no turn is being transcribed, and logged as
`cut_text` (`log_cut_text`, default true) on a speaker.jsonl line with "kind": "windows". `window_threshold`
defaults to the turn threshold. `save_audio` (default false) keeps the last TURN_AUDIO_KEEP gated turns'
audio and window scores in ~/.larmor/turn-audio/ for replaying offline.
Without the gate, nothing is dropped or changed: turns reach the agent exactly as before. Unless save_audio is on, no audio is kept,
only the 256 numbers per turn, in a file only the user can read (mode 600). Phone turns
are not logged (only the Mac mic hears the room). LARMOR_SPEAKER_LOG=0 turns it off, and
it stays off when the model file is missing.

Features: Kaldi-style 80-bin log mel filterbank (25 ms frames, 10 ms shift, Povey window,
no dither), the input WeSpeaker was trained on, then the mean over time is subtracted.
"""
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

import phone_contracts

HERE = Path(__file__).resolve().parent
MODEL_NAME = "wespeaker_en_voxceleb_resnet34"
MODEL = Path(os.getenv("LARMOR_SPEAKER_MODEL", str(HERE / "models" / (MODEL_NAME + ".onnx"))))
LOG_NAME = "speaker.jsonl"
SAMPLE_RATE = 16000
MAX_SECONDS = 6.0                 # longer turns: embed their last 6 s of speech
MIN_SECONDS = 0.5                 # shorter than this after trimming: not worth a line
QUEUE_SIZE = 8                    # turns waiting to be embedded; more than that are skipped
VOICEPRINT_NAME = "voiceprint-trial.json"
READINESS_NAME = "speaker-readiness.md"
SHADOW_MIN_SPEECH_S = 0.75        # shorter turns always pass (`min_s` in speaker-gate.json)
GATE_FILE = "speaker-gate.json"
GATE_MODES = ("off", "away", "on")
GATE_TIMEOUT_S = 2.0              # a turn whose embedding takes longer than this passes
BARGE_THRESHOLD = 0.20            # barge-in voice scoring under this doesn't pause the reply
BARGE_SCORE_S = 0.5               # seconds of barge-in voice the check scores
BARGE_MIN_AUDIO_S = 0.3           # less audio than this after trimming: fail open
BARGE_TIMEOUT_S = 0.5             # no answer by then: fail open
WINDOW_HOP_S = 0.75               # windows of twice this, one starting every hop
WINDOW_MIN_VOICE_S = 0.5          # a window with less voice than this is quiet, not scored
WINDOW_BACKLOG = 2                # windows waiting to be scored; more than that are skipped (unknown)
WINDOW_WAIT_S = 0.2               # at turn end, how long to wait for windows still being scored
DROP_MIN_S = 1.5                  # the shortest run of non-user voice that is cut (`drop_min_s`)
CUT_PAD_S = 0.25                  # a cut starts and ends this far inside the non-user run...
CUT_SNAP_S = 0.3                  # ...then moves to the quietest frame within this much
JOIN_SILENCE_S = 0.3              # silence between the kept spans of a split turn
VOICED_P = 0.35                   # the ear's END_P: a frame at or above it is voice
CUT_CHUNK_S = 6.0                 # cut audio is transcribed in pieces of at most this
IGNORE_CHUNK_S = 6.0              # a segment of only other voices is trimmed this much at a time
AFTER_QUEUE = 8                   # turns waiting for their after-turn work; more are skipped
TURN_AUDIO_DIR = "turn-audio"
TURN_AUDIO_KEEP = 30              # save_audio keeps this many turns
QUIET, UNKNOWN = "quiet", "unknown"

FRAME_LENGTH = 400                # 25 ms at 16 kHz
FRAME_SHIFT = 160                 # 10 ms
FFT_SIZE = 512
MEL_BINS = 80
LOW_HZ, HIGH_HZ = 20.0, 8000.0
PREEMPHASIS = 0.97
LOG_FLOOR = np.finfo(np.float32).eps


def _mel(hz):
    return 1127.0 * np.log(1.0 + hz / 700.0)


def _mel_filterbank() -> np.ndarray:
    """(MEL_BINS, FFT_SIZE // 2) triangular filters, spaced evenly on Kaldi's mel scale."""
    bin_hz = SAMPLE_RATE / FFT_SIZE
    fft_mels = _mel(bin_hz * np.arange(FFT_SIZE // 2))
    edges = np.linspace(_mel(LOW_HZ), _mel(HIGH_HZ), MEL_BINS + 2)
    filters = np.zeros((MEL_BINS, FFT_SIZE // 2), dtype=np.float64)
    for index in range(MEL_BINS):
        left, center, right = edges[index], edges[index + 1], edges[index + 2]
        rising = (fft_mels - left) / (center - left)
        falling = (right - fft_mels) / (right - center)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))
    return filters


MEL_FILTERS = _mel_filterbank()
POVEY_WINDOW = np.power(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME_LENGTH) / (FRAME_LENGTH - 1)), 0.85)


def fbank(samples: np.ndarray) -> np.ndarray:
    """(frames, 80) log mel energies of float32 16 kHz audio in [-1, 1], mean-normalized."""
    signal = samples.astype(np.float64) * 32768.0
    frame_count = 1 + (len(signal) - FRAME_LENGTH) // FRAME_SHIFT
    if frame_count < 1:
        return np.zeros((0, MEL_BINS), dtype=np.float32)
    starts = np.arange(frame_count) * FRAME_SHIFT
    frames = signal[starts[:, None] + np.arange(FRAME_LENGTH)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    previous = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = (frames - PREEMPHASIS * previous) * POVEY_WINDOW
    power = np.abs(np.fft.rfft(frames, n=FFT_SIZE)[:, : FFT_SIZE // 2]) ** 2
    energies = np.log(np.maximum(power @ MEL_FILTERS.T, LOG_FLOOR))
    energies -= energies.mean(axis=0, keepdims=True)
    return energies.astype(np.float32)


def trim_quiet(samples: np.ndarray, threshold: float = 0.01) -> np.ndarray:
    """Drop the quiet before and after the speech (the ear's pre-roll and closing pause)."""
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if len(loud) == 0:
        return samples[:0]
    margin = SAMPLE_RATE // 20
    return samples[max(0, loud[0] - margin): loud[-1] + margin]


class Embedder:
    def __init__(self, model_path: Path = MODEL):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, samples: np.ndarray) -> np.ndarray:
        features = fbank(samples)[None]
        vector = self.session.run(None, {self.input_name: features})[0].reshape(-1)
        return vector / np.linalg.norm(vector)


class SpeakerLog:
    """Embeds turns on one background thread and appends their lines to speaker.jsonl."""

    def __init__(self, base=None, embedder=None, log=print):
        self.home = phone_contracts.home(base)
        self.path = self.home / LOG_NAME
        self.embedder = embedder if embedder is not None else Embedder()
        self.log = log
        self.voiceprint = None      # (vector, threshold) from voiceprint-trial.json, or None
        self.voiceprint_mtime = None
        self.readiness_tried = None   # the day the summary was last attempted
        self.turns = queue.Queue(maxsize=QUEUE_SIZE)
        self.windows = queue.Queue()            # (TurnWindows, start, audio), see TurnWindows
        self.after = queue.Queue(maxsize=AFTER_QUEUE)
        self.transcribe = None                  # set by the ear: the background transcriber for cut text
        threading.Thread(target=self._work, daemon=True).start()
        threading.Thread(target=self._window_work, daemon=True).start()
        threading.Thread(target=self._after_work, daemon=True).start()

    def submit(self, audio: np.ndarray, wall_clock: float) -> None:
        try:
            self.turns.put_nowait((audio, wall_clock))
        except queue.Full:
            self.log("speaker log: busy, skipped a turn")

    def _work(self):
        while True:
            audio, wall_clock = self.turns.get()
            try:
                line = self.line(audio, wall_clock)
                if line is not None:
                    self._append(line)
                    self._daily_readiness()
            except Exception as e:  # noqa: BLE001  (never take the ear down)
                self.log("speaker log failed:", e)
            finally:
                self.turns.task_done()

    def line(self, audio: np.ndarray, wall_clock: float):
        speech = trim_quiet(audio)
        speech_s = len(speech) / SAMPLE_RATE
        if speech_s < MIN_SECONDS:
            return None
        speech = speech[-int(MAX_SECONDS * SAMPLE_RATE):]
        started = time.perf_counter()
        vector = self.embedder(speech)
        line = {"wall_clock": wall_clock, "speech_s": round(speech_s, 2),
                "dur_s": round(len(audio) / SAMPLE_RATE, 2), "model": MODEL_NAME,
                "embed_ms": round((time.perf_counter() - started) * 1000, 1),
                "emb": [round(float(value), 5) for value in vector]}
        line.update(self.shadow(vector, speech_s))
        return line

    def gate_config(self) -> dict:
        """{mode, threshold (override or None), barge_threshold, min_s}. The environment wins over
        speaker-gate.json for mode and threshold. The file is reread on every call, so the gate can
        be switched without restarting the ear. Bad values fall back to the defaults."""
        try:
            body = json.loads((self.home / GATE_FILE).read_text())
            if not isinstance(body, dict):
                body = {}
        except (OSError, ValueError):
            body = {}
        mode = os.getenv("LARMOR_SPEAKER_GATE")
        threshold = os.getenv("LARMOR_SPEAKER_THRESHOLD")
        mode = body.get("mode") if mode is None else mode
        threshold = body.get("threshold") if threshold is None else threshold
        mode = (mode if isinstance(mode, str) else "off").strip().lower()

        def number(value, default):
            try:
                return default if value in (None, "") else float(value)
            except (TypeError, ValueError):
                return default

        def flag(value, default):
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().lower() in ("true", "on", "yes", "1", "false", "off", "no", "0"):
                return value.strip().lower() in ("true", "on", "yes", "1")
            return default

        min_s = number(body.get("min_s"), SHADOW_MIN_SPEECH_S)
        drop_min_s = number(body.get("drop_min_s"), DROP_MIN_S)
        return {"mode": mode if mode in GATE_MODES else "off", "threshold": number(threshold, None),
                "barge_threshold": number(body.get("barge_threshold"), BARGE_THRESHOLD),
                "min_s": min_s if min_s >= 0 else SHADOW_MIN_SPEECH_S,
                "windows": flag(body.get("windows"), True),
                "window_threshold": number(body.get("window_threshold"), None),
                "drop_min_s": drop_min_s if drop_min_s > 0 else DROP_MIN_S,
                "end_on_other": flag(body.get("end_on_other"), True),
                "log_cut_text": flag(body.get("log_cut_text"), True),
                "save_audio": flag(body.get("save_audio"), False)}

    def gate_settings(self):
        """(mode, threshold override or None)."""
        config = self.gate_config()
        return config["mode"], config["threshold"]

    def gate_applies(self, away_on: bool) -> bool:
        mode, _ = self.gate_settings()
        return mode == "on" or (mode == "away" and bool(away_on))

    def gate(self, audio: np.ndarray, wall_clock: float, text: str = "") -> bool:
        """Embed this Mac-mic turn now and log the decision. False means drop it: it had `min_s`
        or more of speech and scored under the threshold. Anything that goes wrong is True."""
        mode, _ = self.gate_settings()
        result = {}

        def work():
            try:
                result["line"] = self.line(audio, wall_clock)
            except Exception as e:  # noqa: BLE001
                result["error"] = e

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        worker.join(GATE_TIMEOUT_S)
        if worker.is_alive() or "error" in result:
            self.log("speaker gate: pass (fail open: %s)" % (result.get("error") or "embedding took too long"))
            return True
        line = result.get("line")
        if line is None:
            self.log("speaker gate: pass (under %.1f s of speech)" % MIN_SECONDS)
            return True
        if "score" not in line:
            line["gate"] = "pass"
            self.log("speaker gate: pass (no voiceprint)")
            self._finish(line, mode)
            return True
        drop = not line["would_pass"]
        line["gate"] = "drop" if drop else ("short" if line["speech_s"] < line["min_s"] else "pass")
        if drop:
            line["text"] = text
        self.log("speaker gate: %s %.1f s score %.2f threshold %.2f%s"
                 % (line["gate"].upper() if drop else line["gate"], line["speech_s"], line["score"],
                    line["threshold"], " " + repr(text[:80]) if drop else ""))
        self._finish(line, mode)
        config = self.gate_config()
        if config["save_audio"]:        # a turn too short for windows: its audio and decision
            meta = {key: value for key, value in line.items() if key != "emb"}
            meta.update(kind="gate", text=text)
            self.after_turn({"kind": "save", "audio": audio, "wall": wall_clock, "meta": meta, "config": config})
        return not drop

    def _finish(self, line: dict, mode: str) -> None:
        line["gate_mode"] = mode
        try:
            self._append(line)
        except Exception as e:  # noqa: BLE001  (the decision stands even when the log fails)
            self.log("speaker gate: log write failed:", e)
        threading.Thread(target=self._daily_readiness, daemon=True).start()

    def _load_voiceprint(self):
        """The trial voiceprint as (vector, threshold), reread when the file changes."""
        path = self.home / VOICEPRINT_NAME
        try:
            mtime = path.stat().st_mtime
        except OSError:
            self.voiceprint = self.voiceprint_mtime = None
            return None
        if mtime != self.voiceprint_mtime:
            self.voiceprint_mtime = mtime
            self.voiceprint = None
            try:
                body = json.loads(path.read_text())
                vector = np.asarray(body["vector"], dtype=np.float64)
                if body.get("model") == MODEL_NAME and vector.shape == (256,) and "threshold" in body:
                    self.voiceprint = (vector / np.linalg.norm(vector), float(body["threshold"]))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return self.voiceprint

    def shadow(self, vector: np.ndarray, speech_s: float) -> dict:
        """{score, threshold, would_pass} against the trial voiceprint, or {} without one."""
        voiceprint = self._load_voiceprint()
        if voiceprint is None:
            return {}
        centroid, threshold = voiceprint
        config = self.gate_config()
        if config["threshold"] is not None:
            threshold = config["threshold"]
        score = float(np.dot(vector, centroid))
        return {"score": round(score, 4), "threshold": threshold, "min_s": config["min_s"],
                "would_pass": bool(speech_s < config["min_s"] or score >= threshold)}

    def turn_windows(self, frame: int, config=None):
        """A TurnWindows for a new Mac-mic segment, or None when windows are off. The caller has
        already checked that the gate applies."""
        config = config or self.gate_config()
        if not config["windows"]:
            return None
        threshold = config["window_threshold"]
        if threshold is None:
            threshold = config["threshold"]
        if threshold is None:
            voiceprint = self._load_voiceprint()
            threshold = voiceprint[1] if voiceprint is not None else 0.0
        return TurnWindows(self, threshold, frame, config)

    def window_score(self, audio: np.ndarray):
        """One window's cosine score, QUIET when there's too little audio after trimming, or
        UNKNOWN with no voiceprint or on an error."""
        try:
            speech = trim_quiet(audio)
            if len(speech) < BARGE_MIN_AUDIO_S * SAMPLE_RATE:
                return QUIET, None
            voiceprint = self._load_voiceprint()
            if voiceprint is None:
                return UNKNOWN, None
            started = time.perf_counter()
            vector = self.embedder(speech)
            return float(np.dot(vector, voiceprint[0])), (time.perf_counter() - started) * 1000
        except Exception as e:  # noqa: BLE001  (never take the ear down)
            self.log("speaker windows: a window failed:", e)
            return UNKNOWN, None

    def _window_work(self):
        while True:
            windows, start, audio = self.windows.get()
            score, embed_ms = self.window_score(audio)
            windows._result(start, score, embed_ms)

    def decide(self, windows: "TurnWindows", audio: np.ndarray, probs, transcribe, on_other=False) -> dict:
        """The speaker decision for one candidate turn, made on the candidate's own thread (never
        the audio loop): wait briefly for windows still being scored, score the tail, split the
        turn with plan_turn and transcribe what's kept. Returns {text, emit, audio, wall, job,
        summary}: `audio` is what was transcribed, `job` goes to after_turn and `summary` to the
        ear log once the ear emits the turn (a candidate it drops leaves no trace). A turn the
        windows can't judge (no full window) comes back with "fallback": the ear gates it whole,
        as before, when it emits it. `on_other`: the turn ended on other voices, so the run of
        them at its end is cut however short."""
        n = len(audio) // windows.frame
        windows.wait(WINDOW_WAIT_S)
        listed = windows.listed(n, tail_audio=audio)
        probs = list(probs[:n])
        plan = plan_turn(n, windows.hop, listed, probs, windows.threshold, windows.drop_min_s, windows.frame,
                         cut_end=on_other)
        if plan is None:
            return {"text": transcribe(audio), "fallback": True, "audio": audio}
        frame = windows.frame
        if plan["outcome"] == "drop":
            kept, text = audio[:0], ""
        elif plan["outcome"] == "pass":
            kept = audio
            text = transcribe(kept)
        else:
            silence = np.zeros(int(JOIN_SILENCE_S * SAMPLE_RATE), dtype=np.float32)
            pieces = []
            for lo, hi in plan["keep"]:
                pieces += [audio[lo * frame: hi * frame], silence]
            kept = np.concatenate(pieces[:-1])
            text = transcribe(kept)
        wall = time.time()
        scores = " ".join("%.2f" % w[2] if isinstance(w[2], float) else w[2][0] for w in listed)
        summary = ("speaker windows: %s, kept %.1f of %.1f s%s (threshold %.2f, windows %s)"
                   % (plan["outcome"].upper() if plan["outcome"] == "drop" else plan["outcome"],
                      plan["kept_s"], n * frame / SAMPLE_RATE,
                      ", cut %d run%s" % (len(plan["cuts"]), "" if len(plan["cuts"]) == 1 else "s")
                      if plan["outcome"] == "split" else "", windows.threshold, scores))
        return {"text": text, "emit": plan["outcome"] != "drop" and bool(text), "audio": kept, "wall": wall,
                "summary": summary,
                "job": {"kind": "windows", "audio": audio, "kept": kept, "wall": wall, "text": text,
                        "plan": plan, "listed": listed, "probs": probs, "frame": frame,
                        "threshold": windows.threshold, "config": windows.config,
                        "embed_ms": list(windows.embed_ms)}}

    def ignored(self, audio: np.ndarray, frame: int, config: dict) -> None:
        """A stretch of a segment that only ever scored as other voices, trimmed by the ear."""
        self.after_turn({"kind": "ignored", "audio": audio, "wall": time.time(), "frame": frame,
                         "config": config})

    def after_turn(self, job: dict, emitted: bool = True) -> None:
        """Queue the slow, after-the-fact work for a decided turn: its speaker.jsonl lines, the
        cut text and the saved audio. Nothing waits on it."""
        job["emitted"] = emitted
        try:
            self.after.put_nowait(job)
        except queue.Full:
            self.log("speaker windows: busy, skipped the log for a turn")

    def _after_work(self):
        while True:
            job = self.after.get()
            try:
                self._after(job)
            except Exception as e:  # noqa: BLE001  (never take the ear down)
                self.log("speaker windows: after-turn work failed:", e)

    def _cut_text(self, audio: np.ndarray, spans, frame: int) -> str:
        """The cut audio's transcript, piece by piece through the ear's background transcriber,
        which waits until no turn is being transcribed."""
        if self.transcribe is None:
            return ""
        chunk = int(CUT_CHUNK_S * SAMPLE_RATE)
        texts = []
        for lo, hi in spans:
            piece = audio[lo * frame: hi * frame]
            for start in range(0, len(piece), chunk):
                part = piece[start: start + chunk]
                if len(part) >= MIN_SECONDS * SAMPLE_RATE:
                    text = (self.transcribe(part) or "").strip()
                    if text:
                        texts.append(text)
        return " ".join(texts)

    def _after(self, job: dict) -> None:
        config = job["config"]
        kind = job["kind"]
        if kind == "save":
            self._save_audio(job, job["meta"])
            return
        frame = job["frame"]
        audio = job["audio"]
        if kind == "ignored":
            n = len(audio) // frame
            line = {"kind": "windows", "wall_clock": job["wall"], "model": MODEL_NAME, "outcome": "ignored",
                    "speech_s": round(len(audio) / SAMPLE_RATE, 2), "cut_s": round(len(audio) / SAMPLE_RATE, 2)}
            if config["log_cut_text"]:
                line["cut_text"] = self._cut_text(audio, [(0, n)], frame)
                if line["cut_text"]:
                    self.log("speaker windows: cut (other voices): %r" % line["cut_text"][:80])
            self._append(line)
            return
        plan = job["plan"]
        cut_text = ""
        if config["log_cut_text"] and plan["cuts"]:
            cut_text = self._cut_text(audio, plan["cuts"], frame)
            if cut_text:
                self.log("speaker windows: cut: %r" % cut_text[:80])
        # The turn's own line, as the whole-turn gate writes it, so readiness keeps counting
        # turns: from the kept audio for a pass or a split, from all of it for a drop.
        turn_line = self.line(job["kept"] if plan["outcome"] != "drop" else audio, job["wall"])
        if turn_line is not None:
            turn_line["gate"] = {"pass": "pass", "split": "split", "drop": "drop"}[plan["outcome"]]
            turn_line["gate_mode"] = config["mode"]
            turn_line["windows"] = True
            if plan["outcome"] == "drop":
                turn_line["text"] = cut_text
            self._append(turn_line)
            self._daily_readiness()
        fs = frame / SAMPLE_RATE
        line = {"kind": "windows", "wall_clock": job["wall"], "model": MODEL_NAME, "outcome": plan["outcome"],
                "emitted": job.get("emitted", True), "threshold": job["threshold"],
                "drop_min_s": config["drop_min_s"], "speech_s": round(len(audio) / SAMPLE_RATE, 2),
                "kept_s": plan["kept_s"], "cut_s": plan["cut_s"],
                "windows": [[round(start * fs, 2), round(size * fs, 2),
                             round(score, 4) if isinstance(score, float) else score]
                            for start, size, score in job["listed"]],
                "keep": [[round(lo * fs, 2), round(hi * fs, 2)] for lo, hi in plan["keep"]],
                "cuts": [[round(lo * fs, 2), round(hi * fs, 2)] for lo, hi in plan["cuts"]],
                "text": job["text"]}
        if job["embed_ms"]:
            line["embed_ms"] = round(float(np.median(job["embed_ms"])), 1)
        if config["log_cut_text"]:
            line["cut_text"] = cut_text
        self._append(line)
        if config["save_audio"]:
            saved = dict(line)
            saved["probs"] = _rounded(job["probs"])
            self._save_audio(job, saved)

    def _save_audio(self, job: dict, meta: dict) -> None:
        """save_audio: the turn as 16 kHz WAV plus its decision as JSON, both mode 600, in a mode
        700 folder that keeps the last TURN_AUDIO_KEEP turns."""
        import wave
        folder = self.home / TURN_AUDIO_DIR
        folder.mkdir(mode=0o700, exist_ok=True)
        os.chmod(folder, 0o700)
        wall = job["wall"]
        stem = time.strftime("%Y%m%d-%H%M%S", time.localtime(wall)) + "-%03d" % int((wall % 1) * 1000)
        pcm = (np.clip(job["audio"], -1, 1) * 32767).astype("<i2").tobytes()
        descriptor = os.open(folder / (stem + ".wav"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            with wave.open(handle, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(SAMPLE_RATE)
                out.writeframes(pcm)
        descriptor = os.open(folder / (stem + ".json"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w") as handle:
            handle.write(json.dumps(meta))
        stems = sorted({path.stem for path in folder.iterdir() if path.suffix in (".wav", ".json")})
        for old in stems[:-TURN_AUDIO_KEEP]:
            for suffix in (".wav", ".json"):
                try:
                    (folder / (old + suffix)).unlink()
                except OSError:
                    pass

    def barge_check(self, audio: np.ndarray, voice_s: float, wall_clock: float) -> "BargeCheck":
        """Start scoring this barge-in voice on its own thread. The ear polls the result."""
        return BargeCheck(self, audio, voice_s, wall_clock)

    def _daily_readiness(self) -> None:
        """Rewrite speaker-readiness.md on the first logged turn of a new day."""
        path = self.home / READINESS_NAME
        today = time.strftime("%Y-%m-%d")
        if self.readiness_tried == today:
            return                  # once a day, even when it failed
        self.readiness_tried = today
        try:
            if time.strftime("%Y-%m-%d", time.localtime(path.stat().st_mtime)) == today:
                return
        except OSError:
            pass
        import speaker_report       # here, not at the top: it imports this module
        try:
            self.log("speaker readiness:", speaker_report.write_readiness(self.home, self.embedder))
        except ValueError:
            pass                    # too few turns yet

    def _append(self, line: dict) -> None:
        self.path.parent.mkdir(exist_ok=True)
        descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(descriptor, "a") as handle:
            handle.write(json.dumps(line) + "\n")


class BargeCheck:
    """One barge-in speaker check. poll() is None while the embedding runs, then "pass",
    "ignore" (under barge_threshold) or "fail_open" (an error, no voiceprint, too little audio,
    or no answer within BARGE_TIMEOUT_S). The decision is logged once, whichever comes first."""

    def __init__(self, speaker: SpeakerLog, audio: np.ndarray, voice_s: float, wall_clock: float):
        self.speaker = speaker
        self.voice_s = voice_s
        self.wall_clock = wall_clock
        self.started = time.perf_counter()
        self.deadline = self.started + BARGE_TIMEOUT_S
        self.lock = threading.Lock()
        self.verdict = None
        self.line = None
        threading.Thread(target=self._run, args=(audio,), daemon=True).start()

    def poll(self):
        if self.verdict is None and time.perf_counter() >= self.deadline:
            self._decide("fail_open", {}, "no answer in %.1f s" % BARGE_TIMEOUT_S)
        return self.verdict

    def _run(self, audio):
        fields, why = {}, ""
        try:
            config = self.speaker.gate_config()
            speech = trim_quiet(audio)
            fields = {"speech_s": round(len(speech) / SAMPLE_RATE, 2), "gate_mode": config["mode"],
                      "barge_threshold": config["barge_threshold"]}
            if len(speech) < BARGE_MIN_AUDIO_S * SAMPLE_RATE:
                verdict, why = "fail_open", "too little audio"
            else:
                voiceprint = self.speaker._load_voiceprint()
                embedded = time.perf_counter()
                vector = self.speaker.embedder(speech)
                fields["embed_ms"] = round((time.perf_counter() - embedded) * 1000, 1)
                fields["emb"] = [round(float(value), 5) for value in vector]
                if voiceprint is None:
                    verdict, why = "fail_open", "no voiceprint"
                else:
                    fields["score"] = round(float(np.dot(vector, voiceprint[0])), 4)
                    verdict = "pass" if fields["score"] >= config["barge_threshold"] else "ignore"
        except Exception as e:  # noqa: BLE001  (never take the ear down)
            verdict, why = "fail_open", str(e) or type(e).__name__
        self._decide(verdict, fields, why)

    def _decide(self, verdict, fields, why):
        with self.lock:
            if self.verdict is not None:
                return                  # the deadline already decided; drop the late answer
            latency_ms = round((time.perf_counter() - self.started) * 1000, 1)
            self.line = {"kind": "barge", "wall_clock": self.wall_clock, "model": MODEL_NAME,
                         "voice_s": round(self.voice_s, 2), "barge": verdict, "latency_ms": latency_ms}
            self.line.update(fields)
            if why:
                self.line["why"] = why
            self.verdict = verdict
        score = self.line.get("score")
        self.speaker.log("barge gate: %s %.2f s voice%s threshold %.2f, %.0f ms%s"
                         % (verdict, self.voice_s, "" if score is None else " score %.2f" % score,
                            self.line.get("barge_threshold", BARGE_THRESHOLD), latency_ms,
                            " (%s)" % why if why else ""))
        try:
            self.speaker._append(self.line)
        except Exception as e:  # noqa: BLE001
            self.speaker.log("barge gate: log write failed:", e)


def _rounded(values):
    return [round(float(value), 3) for value in values]


def _label(score, threshold):
    if score == UNKNOWN or score == QUIET:
        return score
    return "user" if score >= threshold else "other"


def plan_turn(n_frames, hop, windows, probs, threshold, drop_min_s=DROP_MIN_S, frame=512, cut_end=False):
    """Split one turn of `n_frames` frames by its windows. `windows` is [(start, size, score)] in
    frames, score a float, QUIET or UNKNOWN. None means windows can't judge it (no full window, or
    nothing voiced was scored) and the whole-turn gate should. Otherwise {outcome, slots, keep,
    cuts, kept_s, cut_s}, with keep and cuts as [(lo, hi)] frame ranges.

    The turn is cut into `hop`-long slots. A slot takes the best score of the windows covering at
    least half of it, so a word across a window edge is credited by the window holding more of it.
    It is "user" at or above the threshold, "other" below, "quiet" with only quiet windows and
    "unknown" with an unknown or no window (treated as the user's). A run of other and quiet slots
    is cut only when it holds `drop_min_s` of other slots; shorter dips stay. Each cut that borders
    kept audio starts CUT_PAD_S inside the run and moves to the quietest frame within CUT_SNAP_S.
    With cut_end (the turn ended on other voices), the run at the very end is cut whatever its
    length. Outcome: "drop" when no slot is the user's (or unknown), "pass" when nothing is cut,
    else "split"."""
    fs = frame / SAMPLE_RATE
    if n_frames <= 0 or not any(start + size <= n_frames for start, size, _ in windows):
        return None
    slots = []
    for k in range(int(math.ceil(n_frames / hop))):
        lo, hi = k * hop, min(n_frames, (k + 1) * hop)
        cover = [score for start, size, score in windows
                 if min(hi, start + size) - max(lo, start) >= (hi - lo) / 2.0]
        numbers = [score for score in cover if isinstance(score, float)]
        if not cover or UNKNOWN in cover:
            slots.append((lo, hi, UNKNOWN, max(numbers) if numbers else None))
        elif numbers:
            best = max(numbers)
            slots.append((lo, hi, _label(best, threshold), best))
        else:
            slots.append((lo, hi, QUIET, None))
    labels = [slot[2] for slot in slots]
    if "other" not in labels and "user" not in labels and UNKNOWN not in labels:
        return None                     # nothing voiced was scored
    if "other" not in labels:
        cuts = []
    elif "user" not in labels and UNKNOWN not in labels:
        cuts = [(0, n_frames)]
    else:
        need = max(1, int(round(drop_min_s / (hop * fs))))
        cuts, index = [], 0
        while index < len(slots):
            if labels[index] not in ("other", QUIET):
                index += 1
                continue
            end = index
            while end < len(slots) and labels[end] in ("other", QUIET):
                end += 1
            others = sum(1 for label in labels[index:end] if label == "other")
            if others >= need or (cut_end and end == len(slots) and others):
                cuts.append((slots[index][0], slots[end - 1][1]))
            index = end
        pad, snap = int(round(CUT_PAD_S / fs)), int(round(CUT_SNAP_S / fs))

        def quietest(target, lo, hi):
            lo, hi = max(lo, target - snap), min(hi, target + snap)
            if lo > hi:
                return target
            return min(range(lo, hi + 1), key=lambda f: (probs[f] if f < len(probs) else 0.0, abs(f - target)))

        snapped = []
        for lo, hi in cuts:
            run_lo, run_hi = lo, hi
            if lo > 0:
                lo = quietest(min(run_hi, lo + pad), run_lo, run_hi)
            if hi < n_frames:
                hi = quietest(max(run_lo, hi - pad), run_lo, run_hi)
            if hi > lo:
                snapped.append((lo, hi))
        cuts = snapped
    keep, at = [], 0
    for lo, hi in cuts:
        if lo > at:
            keep.append((at, lo))
        at = hi
    if at < n_frames:
        keep.append((at, n_frames))
    kept = sum(hi - lo for lo, hi in keep)
    if not keep or ("user" not in labels and UNKNOWN not in labels):
        outcome, keep, kept = "drop", [], 0
        cuts = [(0, n_frames)]
    else:
        outcome = "split" if cuts else "pass"
    return {"outcome": outcome, "slots": [(slot[2], slot[3]) for slot in slots], "keep": keep,
            "cuts": cuts, "kept_s": round(kept * fs, 2), "cut_s": round((n_frames - kept) * fs, 2)}


class TurnWindows:
    """Speaker windows of one Mac-mic segment. The ear's loop feeds every frame with its VAD
    probability, and each WINDOW_HOP_S a window of twice that goes to SpeakerLog's window thread
    (a quiet one isn't sent). Results come back under a lock, and the loop only reads them:
    other_run_s() for turn end, has_user() and ignorable() for trimming a segment of other voices,
    kept_audio() for Smart Turn. decide() on the candidate's thread uses listed(). Frame indexes
    are absolute; drop_before() trims the front without renumbering what's left."""

    def __init__(self, speaker: SpeakerLog, threshold: float, frame: int = 512, config=None):
        self.speaker = speaker
        self.threshold = float(threshold)
        self.frame = frame
        self.config = config or speaker.gate_config()
        self.drop_min_s = self.config["drop_min_s"]
        self.hop = max(1, int(round(WINDOW_HOP_S * SAMPLE_RATE / frame)))
        self.size = 2 * self.hop
        self.frames, self.probs = [], []
        self.offset = 0                 # absolute index of frames[0]
        self.next_start = 0             # absolute start of the next window
        self.scores = {}                # absolute start -> score, QUIET or UNKNOWN
        self.pending = 0
        self.skipped = 0
        self.embed_ms = []
        self.lock = threading.Condition()

    @property
    def end(self) -> int:
        return self.offset + len(self.frames)

    def feed(self, frame: np.ndarray, p: float) -> None:
        self.frames.append(frame)
        self.probs.append(float(p))
        if self.end - self.next_start >= self.size:
            self._submit(self.next_start)
            self.next_start += self.hop

    def _submit(self, start: int) -> None:
        lo = start - self.offset
        voiced = sum(1 for q in self.probs[lo: lo + self.size] if q >= VOICED_P) * self.frame / SAMPLE_RATE
        with self.lock:
            if voiced < WINDOW_MIN_VOICE_S:
                self.scores[start] = QUIET
                return
            if self.pending >= WINDOW_BACKLOG:
                self.scores[start] = UNKNOWN
                self.skipped += 1
                return
            self.pending += 1
        self.speaker.windows.put((self, start, np.concatenate(self.frames[lo: lo + self.size])))

    def _result(self, start, score, embed_ms) -> None:
        with self.lock:
            self.pending -= 1
            if start >= self.offset:
                self.scores[start] = score
            if embed_ms is not None:
                self.embed_ms.append(embed_ms)
            self.lock.notify_all()

    def wait(self, timeout: float) -> bool:
        with self.lock:
            return self.lock.wait_for(lambda: self.pending <= 0, timeout)

    def _label(self, score):
        return _label(score, self.threshold)

    def has_user(self) -> bool:
        with self.lock:
            return any(self._label(score) in ("user", UNKNOWN) for score in self.scores.values())

    def other_run_s(self) -> float:
        """How long the segment has heard only other voices: from the start of the earliest window
        in the newest run of scored windows that are other (or quiet, with at least one other) to
        now. 0 when the newest scored window is the user's or unknown."""
        with self.lock:
            starts = sorted(self.scores, reverse=True)
            run_start, other = None, False
            for start in starts:
                label = self._label(self.scores[start])
                if label in ("user", UNKNOWN):
                    break
                run_start = start
                other = other or label == "other"
            if run_start is None or not other:
                return 0.0
            return (self.end - run_start) * self.frame / SAMPLE_RATE

    def listed(self, n_frames: int, tail_audio=None):
        """[(start, size, score)] relative to the current front, for the windows that end within
        the first n_frames. With tail_audio (the turn's audio), the part after the last full window
        is scored too, here on the caller's thread."""
        with self.lock:
            listed = [(start - self.offset, self.size, score) for start, score in sorted(self.scores.items())
                      if start + self.size - self.offset <= n_frames]
        covered = max((start + size for start, size, _ in listed), default=0)
        if tail_audio is not None and n_frames - covered > 0 and n_frames >= self.size:
            lo = n_frames - self.size
            voiced = sum(1 for q in self.probs[lo:n_frames] if q >= VOICED_P) * self.frame / SAMPLE_RATE
            if voiced < WINDOW_MIN_VOICE_S:
                score = QUIET
            else:
                score, embed_ms = self.speaker.window_score(tail_audio[lo * self.frame: n_frames * self.frame])
                if embed_ms is not None:
                    self.embed_ms.append(embed_ms)
            listed.append((lo, self.size, score))
        return listed

    def kept_audio(self, audio: np.ndarray) -> np.ndarray:
        """The audio without the non-user runs found so far, the one at the end however short (no
        waiting, no tail): while other voices go on, Smart Turn judges the user's own words."""
        n = len(audio) // self.frame
        plan = plan_turn(n, self.hop, self.listed(n), self.probs[:n], self.threshold, self.drop_min_s, self.frame,
                         cut_end=True)
        if plan is None or plan["outcome"] != "split":
            return audio
        return np.concatenate([audio[lo * self.frame: hi * self.frame] for lo, hi in plan["keep"]])

    def ignorable(self, keep_frames: int) -> int:
        """Frames at the front the ear may drop: none unless the segment has no window of the
        user's (nor unknown), nothing is still being scored, and it has heard drop_min_s of other
        voices. Then everything but the last keep_frames, in IGNORE_CHUNK_S pieces."""
        chunk = int(round(IGNORE_CHUNK_S * SAMPLE_RATE / self.frame))
        if len(self.frames) - keep_frames < chunk:
            return 0
        need = max(1, int(round(self.drop_min_s / (self.hop * self.frame / SAMPLE_RATE))))
        with self.lock:
            if self.pending > 0:
                return 0
            labels = [self._label(score) for score in self.scores.values()]
        if "user" in labels or UNKNOWN in labels or labels.count("other") < need:
            return 0
        return chunk

    def drop_before(self, n: int) -> None:
        """Forget the first n frames (and every window that starts in them)."""
        n = max(0, min(n, len(self.frames)))
        with self.lock:
            del self.frames[:n]
            del self.probs[:n]
            self.offset += n
            for start in [start for start in self.scores if start < self.offset]:
                del self.scores[start]
            self.next_start = max(self.next_start, self.offset)

    def voiced_s(self, threshold: float) -> float:
        return sum(1 for q in self.probs if q >= threshold) * self.frame / SAMPLE_RATE


def start(base=None, log=print):
    """The ear's SpeakerLog, or None when it's turned off or can't load."""
    if os.getenv("LARMOR_SPEAKER_LOG", "1") == "0":
        return None
    if not MODEL.exists():
        log(f"speaker log off: no model at {MODEL}")
        return None
    try:
        return SpeakerLog(base, log=log)
    except Exception as e:  # noqa: BLE001
        log("speaker log off:", e)
        return None
