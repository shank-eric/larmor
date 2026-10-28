"""Speaker embeddings of Mac-mic turns, logged for building a voiceprint later. Log only.

Stage 1 of speaker verification (see ClariFi notes/2026-10-23-larmor-speaker-verification.md):
every Mac-mic turn the ear emits is embedded with WeSpeaker ResNet34 (VoxCeleb, CC-BY-4.0
weights) in a background thread, and one line goes to ~/.larmor/speaker.jsonl:

    {"wall_clock": <same as the turn in turns.jsonl>, "speech_s": 2.4, "dur_s": 3.1,
     "model": "wespeaker_en_voxceleb_resnet34", "embed_ms": 140.2, "emb": [256 floats]}

Shadow mode: when ~/.larmor/voiceprint-trial.json exists (made by speaker_report.py), each line
also gets its cosine `score` against it, the voiceprint's `threshold` and `would_pass` (turns
under SHADOW_MIN_SPEECH_S always pass). It's only logged. Once a day, on the first logged turn
of the day, speaker_report.write_readiness rewrites ~/.larmor/speaker-readiness.md.

Gate (off unless asked): LARMOR_SPEAKER_GATE=on|away, or {"mode": "on"} in ~/.larmor/speaker-gate.json
(optional "threshold", also LARMOR_SPEAKER_THRESHOLD), makes the ear call SpeakerLog.gate for each Mac-mic
turn before emitting it: the turn is embedded at once, and one of 1.5 s or more scoring under the
threshold is dropped. Every decision is logged to speaker.jsonl (`gate`: pass, short or drop; a drop also
keeps its text) and to the ear log. Any failure lets the turn through. "away" gates only while Away mode is on.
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
SHADOW_MIN_SPEECH_S = 1.5         # shorter turns would always pass (the plan never drops them)
GATE_FILE = "speaker-gate.json"
GATE_MODES = ("off", "away", "on")
GATE_TIMEOUT_S = 2.0              # a turn whose embedding takes longer than this passes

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

    def gate_settings(self):
        """(mode, threshold override or None). The environment wins over speaker-gate.json, which
        is reread on every call, so the gate can be switched without restarting the ear."""
        mode = os.getenv("LARMOR_SPEAKER_GATE")
        threshold = os.getenv("LARMOR_SPEAKER_THRESHOLD")
        if mode is None or threshold is None:
            try:
                body = json.loads((self.home / GATE_FILE).read_text())
                if mode is None:
                    mode = body.get("mode")
                if threshold is None:
                    threshold = body.get("threshold")
            except (OSError, ValueError, AttributeError):
                pass
        mode = (mode or "off").strip().lower()
        try:
            threshold = None if threshold in (None, "") else float(threshold)
        except (TypeError, ValueError):
            threshold = None
        return (mode if mode in GATE_MODES else "off"), threshold

    def gate_applies(self, away_on: bool) -> bool:
        mode, _ = self.gate_settings()
        return mode == "on" or (mode == "away" and bool(away_on))

    def gate(self, audio: np.ndarray, wall_clock: float, text: str = "") -> bool:
        """Embed this Mac-mic turn now and log the decision. False means drop it: it had 1.5 s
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
        line["gate"] = "drop" if drop else ("short" if line["speech_s"] < SHADOW_MIN_SPEECH_S else "pass")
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
        override = self.gate_settings()[1]
        if override is not None:
            threshold = override
        score = float(np.dot(vector, centroid))
        return {"score": round(score, 4), "threshold": threshold,
                "would_pass": bool(speech_s < SHADOW_MIN_SPEECH_S or score >= threshold)}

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
