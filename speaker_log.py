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
Without it, nothing is dropped or changed: turns reach the agent exactly as before. No audio is kept,
only the 256 numbers per turn, in a file only the user can read (mode 600). Phone turns
are not logged (only the Mac mic hears the room). LARMOR_SPEAKER_LOG=0 turns it off, and
it stays off when the model file is missing.

Features: Kaldi-style 80-bin log mel filterbank (25 ms frames, 10 ms shift, Povey window,
no dither), the input WeSpeaker was trained on, then the mean over time is subtracted.
"""
import json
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
        threading.Thread(target=self._work, daemon=True).start()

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

        min_s = number(body.get("min_s"), SHADOW_MIN_SPEECH_S)
        return {"mode": mode if mode in GATE_MODES else "off", "threshold": number(threshold, None),
                "barge_threshold": number(body.get("barge_threshold"), BARGE_THRESHOLD),
                "min_s": min_s if min_s >= 0 else SHADOW_MIN_SPEECH_S}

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
