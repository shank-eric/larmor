"""Speaker embeddings of Mac-mic turns: logged for building a voiceprint, and, with the gate on, used to drop TV and other voices.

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
Clusters (on unless "cluster": false): the windows of a turn are also grouped into speakers by their
embeddings (cluster_windows, average linkage on cosine, `cluster_link` default 0.30), and a speaker of at
least CLUSTER_MIN windows whose mean window score is under `cluster_threshold` (default 0.38) is cut as a
whole, however its single windows score. Smaller clusters keep the per-window rule. Clustering only ever
labels more windows as other voices, never fewer, both live (turn end, trimming) and in plan_turn.
Other print (`other_print`, default "shadow"): clusters the voiceprint alone cut, averaging at most
`other_feed_max` (0.35), feed a running print of up to OTHER_PROTOTYPES decaying centroids (OtherPrint,
kept in ~/.larmor/other-print.json, each voice until `other_print_idle_h` (72) without a confident
match). A user cluster under `other_ceiling` (0.55) that doesn't
beat its print score by `other_margin` (0.05) is cut, as is a short turn's window, or a small
cluster's, whose print score beats its own by `other_window_margin` (0.05), and a barge-in like it.
"shadow" only logs what it would cut, true enforces it, false leaves 0a51235's behavior.
Burst guard (on unless "short_tv_s": 0): a Mac-mic turn with under `short_s` (default 0.75, at most 1.5) of
speech, scored or not, is dropped when the windows dropped another Mac-mic turn as other voices, or the ear
ignored other voices, in the previous `short_tv_s` (default 10, at most 30) seconds. A whole-turn gate drop does
not open the window. A short turn that starts within `short_reply_s` (default 6, at most 15, 0 = no grace) of the
agent finishing its speech is a reply and always passes (logged as "keep short turn"). A value that is not a positive
number turns the guard off (logged once): a bad setting keeps turns. The short turns it drops are the tails
of a TV burst. Longer turns, barge-ins and phone turns are not touched, and a burst-guard drop does not start a window of its own. Each one is an ear-log
"speaker gate: DROP short turn" line with the seconds since the last cut and what it was.
Noisy room (`"room": "noisy"` in speaker-gate.json, default "quiet", reread on every turn so it switches
without a restart; app/room_ctl.py and the menu bar toggle it): the whole-turn gate (turns under one window,
or windows off) drops a turn with under `noisy_min_s` (default 0.8, 0 to 3) of speech without scoring it, however
soon after the agent spoke, and scores the rest against the threshold plus `noisy_threshold_add` (default 0.05,
0 to 0.3), ignoring `min_s`. Bad values of the two keys take the defaults. A turn with no score (no voiceprint)
still passes. Windowed turns, barge-in checks and the burst guard are unchanged.
Stray windows (`stray_s`, default 0 = off, 0 to 3; `stray_margin`, default 0.10, 0 to 0.3; bad values take the defaults): one TV
window scoring just over the threshold makes its slots the user's, and the unscored quiet tail after it is never cut. With
`stray_s` above 0, plan_turn relabels a run of consecutive "user" slots as "other" when the run is at most `stray_s` long, no
window labelled "user" in it scores `threshold + stray_margin` or more, and the nearest slot on at least one side (quiet slots skipped)
is "other" with only "other" or the turn's edge on the other side, and one such "other" slot scores `threshold - stray_margin`
or less (dips of the user's own voice just under the threshold are not a TV). Unknown slots (treated as the user's) and quiet slots end a run
and are never part of one, so a stray next to an unknown is kept; a turn with no "other" slot is untouched. Cluster-labelled
windows count on their score. Risk: a soft word of the user's at 0.33 to 0.43 at the start or end of a turn, next to a TV, is cut
(barge-in checks don't use plan_turn). A stray is cut only with a clear TV slot (score at most `threshold - stray_margin`) beside it,
so the user's own scores dipping just under the threshold are left alone. Check any non-zero values by replaying the logged windows first.
Without the gate, nothing is dropped or changed: turns reach the agent exactly as before. Unless save_audio is on, no audio is kept,
only the 256 numbers per turn, in a file only the user can read (mode 600). Phone turns
are not logged (only the Mac mic hears the room). The log (and the 26 MB model load) is off unless the
gate is on, or LARMOR_SPEAKER_LOG=1 forces it; LARMOR_SPEAKER_LOG=0 turns it off, and it stays off when
the model file is missing. start() reads the gate mode once, so turning the gate on needs a voice restart.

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
BARGE_MIN_AUDIO_S = 0.3           # less audio than this after trimming: keep talking, score the next window
BARGE_TIMEOUT_S = 0.5             # no answer by then: fail open
WINDOW_HOP_S = 0.75               # windows of twice this, one starting every hop
WINDOW_MIN_VOICE_S = 0.5          # a window with less voice than this is quiet, not scored
WINDOW_BACKLOG = 2                # windows waiting to be scored; more than that are skipped (unknown)
WINDOW_WAIT_S = 0.2               # at turn end, how long to wait for windows still being scored
SHORT_TV_MAX_S = 30.0             # the burst window is never longer than this, whatever the file says
SHORT_MAX_S = 1.5                 # nor is `short_s`: the guard only ever holds short fragments
SHORT_REPLY_S = 6.0               # a short turn starting this soon after the agent stopped talking passes (`short_reply_s`)
SHORT_REPLY_MAX_S = 15.0
SHORT_TV_S = 10.0                 # burst guard: a short turn this soon after other voices were cut is dropped (`short_tv_s`, 0 = off)
ROOMS = ("quiet", "noisy")        # `room` in speaker-gate.json: noisy is the stricter whole-turn gate
NOISY_MIN_S = 0.8                 # noisy room: a whole-turn with less speech than this is dropped unscored (`noisy_min_s`)
NOISY_MIN_S_MAX = 3.0
NOISY_THRESHOLD_ADD = 0.05        # noisy room: added to the whole-turn threshold (`noisy_threshold_add`)
NOISY_THRESHOLD_ADD_MAX = 0.3
STRAY_S_MAX = 3.0                 # `stray_s` (0 = off) can't be set above this
STRAY_MARGIN = 0.10               # a stray run's best user score is under threshold + this (`stray_margin`)
STRAY_MARGIN_MAX = 0.3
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
CLUSTER_MIN = 3                   # windows a cluster needs to count as a speaker
CLUSTER_THRESHOLD = 0.38          # a speaker's mean window score under this is other voices (`cluster_threshold`)
CLUSTER_LINK = 0.30               # clusters less alike than this on average stay apart (`cluster_link`)
OTHER_MODES = ("off", "shadow", "on")    # `other_print`: the running print of other voices
OTHER_MARGIN = 0.05               # a cluster is the user's only if it beats the other print by this
OTHER_WINDOW_MARGIN = 0.05        # a single window is other when the other print beats it by this
OTHER_CEILING = 0.55              # at or above this voiceprint score, the other print never cuts
OTHER_FEED_MAX = 0.35             # only clusters and windows at or under this feed the other print
OTHER_IDLE_H = 72.0               # a voice not renewed for this many hours is forgotten (`other_print_idle_h`)
OTHER_RENEW = 0.6                 # a qualifying feed this alike to a voice renews its idle clock
OTHER_PROTOTYPES = 3              # voices the other print keeps apart
OTHER_ACTIVE_WEIGHT = 6.0         # windows' worth a voice needs before it's used
OTHER_MAX_WEIGHT = 60.0           # a voice's weight is capped here, so new feeds keep blending in
OTHER_JOIN = 0.5                  # a feed this alike to a voice joins it, else starts a new one
ANCHOR_MIN = 0.50                 # user clusters at or above this guard the other print...
ANCHORS = 8                       # ...the last this many of them (kept on the same idle clock):
ANCHOR_MARGIN = 0.15              # a feed that brings one within this of the print (or other_margin) is refused
OTHER_PRINT_NAME = "other-print.json"   # voices and anchors across ear restarts, mode 600
OTHER_SAVE_S = 30.0               # the file is rewritten at most this often, after a feed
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
        self._warned = set()                    # bad settings already logged
        self.last_other = None                  # (wall time, kind) of the last Mac-mic turn cut or other voices ignored
        # other voices recently cut, saved to other-print.json across restarts (anchors never are)
        self.other_print = OtherPrint(path=self.home / OTHER_PRINT_NAME, log=log)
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
        """{mode, threshold (override or None), barge_threshold, min_s, room, noisy_min_s, noisy_threshold_add, stray_s, stray_margin}. The environment wins over
        speaker-gate.json for mode and threshold. The file is reread on every call, so the mode and
        threshold can be changed without restarting the ear, but only while the speaker log is
        running: start() skips it unless the mode is on/away or LARMOR_SPEAKER_LOG=1 forces it, so
        turning the gate on from off needs a voice restart. Bad values fall back to the defaults."""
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
        link = number(body.get("cluster_link"), CLUSTER_LINK)
        short_s = self._guard_number(body, "short_s", SHADOW_MIN_SPEECH_S, SHORT_MAX_S)
        short_tv_s = self._guard_number(body, "short_tv_s", SHORT_TV_S, SHORT_TV_MAX_S)
        short_reply_s = self._reply_number(body)
        idle_h = number(body.get("other_print_idle_h"), OTHER_IDLE_H)
        room = body.get("room")
        room = room.strip().lower() if isinstance(room, str) else "quiet"
        noisy_min_s = number(body.get("noisy_min_s"), NOISY_MIN_S)
        noisy_add = number(body.get("noisy_threshold_add"), NOISY_THRESHOLD_ADD)
        stray_s = number(body.get("stray_s"), 0.0)
        stray_margin = number(body.get("stray_margin"), STRAY_MARGIN)
        if not 0 <= stray_s <= STRAY_S_MAX:
            stray_s = 0.0 if not stray_s >= 0 else STRAY_S_MAX
        if not 0 <= stray_margin <= STRAY_MARGIN_MAX:
            stray_margin = STRAY_MARGIN if not stray_margin >= 0 else STRAY_MARGIN_MAX
        if not 0 <= noisy_min_s <= NOISY_MIN_S_MAX:     # nan fails the test too
            noisy_min_s = NOISY_MIN_S if not noisy_min_s >= 0 else NOISY_MIN_S_MAX
        if not 0 <= noisy_add <= NOISY_THRESHOLD_ADD_MAX:
            noisy_add = NOISY_THRESHOLD_ADD if not noisy_add >= 0 else NOISY_THRESHOLD_ADD_MAX
        return {"mode": mode if mode in GATE_MODES else "off", "threshold": number(threshold, None),
                "room": room if room in ROOMS else "quiet",
                "noisy_min_s": noisy_min_s,
                "noisy_threshold_add": noisy_add,
                "stray_s": stray_s,
                "stray_margin": stray_margin,
                "barge_threshold": number(body.get("barge_threshold"), BARGE_THRESHOLD),
                "min_s": min_s if min_s >= 0 else SHADOW_MIN_SPEECH_S,
                "short_s": short_s,
                "short_tv_s": short_tv_s,
                "short_reply_s": short_reply_s,
                "windows": flag(body.get("windows"), True),
                "window_threshold": number(body.get("window_threshold"), None),
                "drop_min_s": drop_min_s if drop_min_s > 0 else DROP_MIN_S,
                "end_on_other": flag(body.get("end_on_other"), True),
                "log_cut_text": flag(body.get("log_cut_text"), True),
                "save_audio": flag(body.get("save_audio"), False),
                "cluster": flag(body.get("cluster"), True),
                "cluster_threshold": number(body.get("cluster_threshold"), CLUSTER_THRESHOLD),
                "cluster_link": link if -1.0 <= link <= 1.0 else CLUSTER_LINK,
                "other_print": _other_mode(body.get("other_print")),
                "other_margin": number(body.get("other_margin"), OTHER_MARGIN),
                "other_window_margin": number(body.get("other_window_margin"), OTHER_WINDOW_MARGIN),
                "other_ceiling": number(body.get("other_ceiling"), OTHER_CEILING),
                "other_feed_max": number(body.get("other_feed_max"), OTHER_FEED_MAX),
                "other_print_idle_h": idle_h if idle_h > 0 else OTHER_IDLE_H}

    def _guard_number(self, body: dict, key: str, default: float, ceiling: float) -> float:
        """A burst guard setting. It only ever drops turns, so a bad value fails toward keeping them: a
        missing key means the default, but a value that is not a finite number, or is 0 or less, turns the
        guard off (0.0; logged once), and a big one is cut to `ceiling`."""
        value = body.get(key)
        if value in (None, ""):
            return default
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if number != number or number <= 0:
            if (key, repr(value)) not in self._warned:
                self._warned.add((key, repr(value)))
                self.log("speaker gate: %s %r is not a positive number, burst guard off" % (key, value))
            return 0.0
        return min(number, ceiling)

    def _reply_number(self, body: dict) -> float:
        """`short_reply_s`, the grace after the agent stops talking. More grace keeps more turns, so a bad
        value (not a number, nan or negative) means the default, logged once. 0 is a real setting (no grace)
        and a big one is cut to SHORT_REPLY_MAX_S."""
        value = body.get("short_reply_s")
        if value in (None, ""):
            return SHORT_REPLY_S
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if number != number or number < 0:
            if ("short_reply_s", repr(value)) not in self._warned:
                self._warned.add(("short_reply_s", repr(value)))
                self.log("speaker gate: short_reply_s %r is not a number of seconds, using %g" % (value, SHORT_REPLY_S))
            return SHORT_REPLY_S
        return min(number, SHORT_REPLY_MAX_S)

    def gate_settings(self):
        """(mode, threshold override or None)."""
        config = self.gate_config()
        return config["mode"], config["threshold"]

    def gate_applies(self, away_on: bool) -> bool:
        mode, _ = self.gate_settings()
        return mode == "on" or (mode == "away" and bool(away_on))

    def note_other(self, kind: str, now=None) -> None:
        """The windows dropped a Mac-mic turn as other voices (`kind` "windows drop"), or the ear ignored
        other voices ("ignored"): starts the burst guard's window. A whole-turn gate drop does not, since a
        wrong one would then take the user's repeat with it."""
        self.last_other = (time.time() if now is None else now, kind)

    def burst_drop(self, audio: np.ndarray, wall_clock: float, text: str = "", agent_gap=None) -> bool:
        """The burst guard. True (and logged) when this Mac-mic turn has under `short_s` of speech and other
        voices were cut or ignored within the previous `short_tv_s` seconds. `agent_gap`: seconds from the
        agent's speech ending to this turn's start (negative while it was still talking, None if unknown): a
        gap within `short_reply_s` is a reply to the agent, which passes (logged). Never raises: any failure
        keeps the turn."""
        try:
            last = self.last_other
            if last is None:
                return False
            config = self.gate_config()
            if config["short_tv_s"] <= 0 or config["short_s"] <= 0:
                return False
            speech_s = len(trim_quiet(audio)) / SAMPLE_RATE
            if speech_s >= config["short_s"]:
                return False
            since = max(0.0, wall_clock - last[0])
            if since > config["short_tv_s"]:
                return False
            if agent_gap is not None and agent_gap <= config["short_reply_s"]:
                self.log("speaker gate: keep short turn %.1f s, %.1f s after the agent spoke (reply grace %g s), "
                         "%.1f s after other voices (%s)%s"
                         % (speech_s, max(0.0, agent_gap), config["short_reply_s"], since, last[1],
                            " " + repr(text[:80]) if text else ""))
                return False
            self.log("speaker gate: DROP short turn %.1f s, %.1f s after other voices (%s), burst guard %g s%s"
                     % (speech_s, since, last[1], config["short_tv_s"], " " + repr(text[:80]) if text else ""))
            return True
        except Exception as e:  # noqa: BLE001
            self.log("speaker gate: burst guard failed, keeping the turn:", e)
            return False

    def gate(self, audio: np.ndarray, wall_clock: float, text: str = "", interrupted: bool = False) -> bool:
        """Embed this Mac-mic turn now and log the decision. False means drop it: it had `min_s`
        or more of speech and scored under the threshold. Anything that goes wrong is True.
        `interrupted`: a barge-in already stopped the agent's speech, so the noisy room's short-turn drop
        is skipped (the turn is still scored like any other)."""
        mode, _ = self.gate_settings()
        noisy = {}      # the noisy-room rule, from one read of the file for this whole decision
        result = {}

        def work():
            try:
                config = self.gate_config()
                if config["room"] == "noisy" and self._load_voiceprint() is not None:   # nothing to score against: pass
                    noisy.update(min_s=config["noisy_min_s"], add=config["noisy_threshold_add"])
                    speech_s = len(trim_quiet(audio)) / SAMPLE_RATE
                    if speech_s < noisy["min_s"] and not interrupted:
                        result["short_s"] = speech_s        # dropped unscored: no line, no embedding to log
                        return
                result["line"] = self.line(audio, wall_clock)
            except Exception as e:  # noqa: BLE001
                result["error"] = e

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        worker.join(GATE_TIMEOUT_S)
        if worker.is_alive() or "error" in result:
            self.log("speaker gate: pass (fail open: %s)" % (result.get("error") or "embedding took too long"))
            return True
        if "short_s" in result:
            self.log("speaker gate: DROP short turn %.1f s, noisy room (needs %g s)%s"
                     % (result["short_s"], noisy["min_s"], " " + repr(text[:80]) if text else ""))
            return False
        line = result.get("line")
        if line is None:
            self.log("speaker gate: pass (under %.1f s of speech)" % MIN_SECONDS)
            return True
        if "score" not in line:
            line["gate"] = "pass"
            self.log("speaker gate: pass (no voiceprint)")
            self._finish(line, mode)
            return True
        if noisy:       # replaces `would_pass` and `min_s`: every scored turn needs the raised threshold
            line["threshold"] = round(line["threshold"] + noisy["add"], 4)
            line["room"] = "noisy"
            drop = not line["score"] >= line["threshold"]
            line["gate"] = "drop" if drop else "pass"
        else:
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

    def other_rule(self, config):
        """The other print's rule for cluster_turn and the barge check: {mode, units (None while no
        voice is active), margin, window_margin, ceiling}, or None when `other_print` is off."""
        mode = config.get("other_print", "off")
        if mode == "off":
            return None
        return {"mode": mode, "units": self.other_print.units(config["other_print_idle_h"] * 3600.0),
                "margin": config["other_margin"], "window_margin": config["other_window_margin"],
                "ceiling": config["other_ceiling"]}

    def feed_other(self, feed, config):
        """Feed the other print one turn's (feeds, anchors) from print_feed. (fed, refused) windows."""
        if not feed or config.get("other_print", "off") == "off":
            return 0, 0
        feeds, anchors = feed
        idle_s = config["other_print_idle_h"] * 3600.0
        fed, refused = self.other_print.feed(feeds, anchors, config["other_margin"], idle_s)
        if fed:
            voices = self.other_print.summary(idle_s)
            self.log("other print: fed %d windows (%d voice%s: %s)"
                     % (fed, len(voices), "" if len(voices) == 1 else "s",
                        " + ".join("%.0f" % weight for weight, _ in voices)))
        if refused:
            self.log("other print: refused %d windows, too close to the user's recent voice" % refused)
        return fed, refused

    def _print_fields(self, config, fed, refused):
        return {"mode": config["other_print"],
                "voices": self.other_print.summary(config["other_print_idle_h"] * 3600.0),
                "fed": fed, "refused": refused}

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
        score, embed_ms, _ = self.window_embed(audio)
        return score, embed_ms

    def window_embed(self, audio: np.ndarray):
        """(score, embed_ms, vector) of one window: window_score plus its embedding, None when it
        wasn't scored. The vector stays in memory for clustering and is never logged."""
        try:
            speech = trim_quiet(audio)
            if len(speech) < BARGE_MIN_AUDIO_S * SAMPLE_RATE:
                return QUIET, None, None
            voiceprint = self._load_voiceprint()
            if voiceprint is None:
                return UNKNOWN, None, None
            started = time.perf_counter()
            vector = self.embedder(speech)
            return (float(np.dot(vector, voiceprint[0])), (time.perf_counter() - started) * 1000,
                    np.asarray(vector, dtype=np.float64))
        except Exception as e:  # noqa: BLE001  (never take the ear down)
            self.log("speaker windows: a window failed:", e)
            return UNKNOWN, None, None

    def _window_work(self):
        while True:
            windows, start, audio = self.windows.get()
            score, embed_ms, vector = self.window_embed(audio)
            windows._result(start, score, embed_ms, vector)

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
        vectors = {} if windows.cluster else None
        listed = windows.listed(n, tail_audio=audio, vectors=vectors)
        clusters = None
        feed = would = None
        if vectors is not None:
            started = time.perf_counter()
            listed, clusters = windows.clustered(listed, vectors)
            if clusters is not None:
                clusters["cluster_ms"] = round((time.perf_counter() - started) * 1000, 2)
                feed = clusters.pop("feed", None)
        probs = list(probs[:n])
        plan = plan_turn(n, windows.hop, listed, probs, windows.threshold, windows.drop_min_s, windows.frame,
                         cut_end=on_other, stray_s=windows.stray_s, stray_margin=windows.stray_margin)
        if plan is None:
            return {"text": transcribe(audio), "fallback": True, "audio": audio}
        if clusters is not None and "print_listed" in clusters:     # shadow: what the print would do
            shadow = plan_turn(n, windows.hop, clusters.pop("print_listed"), probs, windows.threshold,
                               windows.drop_min_s, windows.frame, cut_end=on_other,
                               stray_s=windows.stray_s, stray_margin=windows.stray_margin)
            if shadow is not None and (shadow["outcome"], shadow["keep"]) != (plan["outcome"], plan["keep"]):
                would = {"outcome": shadow["outcome"], "kept_s": shadow["kept_s"]}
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
        described = describe_clusters(clusters)
        summary = ("speaker windows: %s, kept %.1f of %.1f s%s (threshold %.2f, windows %s%s)"
                   % (plan["outcome"].upper() if plan["outcome"] == "drop" else plan["outcome"],
                      plan["kept_s"], n * frame / SAMPLE_RATE,
                      ", cut %d run%s" % (len(plan["cuts"]), "" if len(plan["cuts"]) == 1 else "s")
                      if plan["outcome"] == "split" else "", windows.threshold, scores,
                      ", clusters " + described if described else ""))
        if would is not None:
            summary += "; the other print would %s, kept %.1f s" % (would["outcome"], would["kept_s"])
        return {"text": text, "emit": plan["outcome"] != "drop" and bool(text), "audio": kept, "wall": wall,
                "summary": summary, "clusters": described,
                "job": {"kind": "windows", "audio": audio, "kept": kept, "wall": wall, "text": text,
                        "plan": plan, "listed": listed, "probs": probs, "frame": frame,
                        "threshold": windows.threshold, "config": windows.config,
                        "embed_ms": list(windows.embed_ms), "clusters": clusters,
                        "other_feed": feed, "would": would}}

    def ignored(self, audio: np.ndarray, frame: int, config: dict, forgotten=None, threshold=None) -> None:
        """A stretch of a segment that only ever scored as other voices, trimmed by the ear.
        `forgotten`: its windows' [(score, vector)] (TurnWindows.forgotten), which feed the other print."""
        self.after_turn({"kind": "ignored", "audio": audio, "wall": time.time(), "frame": frame,
                         "config": config, "forgotten": forgotten, "threshold": threshold})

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
            printed = None
            if config.get("other_print", "off") != "off":
                forgotten = job.get("forgotten") or []
                scores = [score for score, _ in forgotten]
                vectors = [vector for _, vector in forgotten]
                threshold = job.get("threshold")
                found = cluster_turn(scores, vectors, threshold if threshold is not None else 0.0,
                                     config["cluster_threshold"], config["cluster_link"])
                printed = self._print_fields(config, *self.feed_other(
                    print_feed(scores, vectors, found, config["other_feed_max"]), config))
            if not config["log_cut_text"]:
                return
            n = len(audio) // frame
            line = {"kind": "windows", "wall_clock": job["wall"], "model": MODEL_NAME, "outcome": "ignored",
                    "speech_s": round(len(audio) / SAMPLE_RATE, 2), "cut_s": round(len(audio) / SAMPLE_RATE, 2)}
            if printed is not None:
                line["other_print"] = printed
            if config["log_cut_text"]:
                line["cut_text"] = self._cut_text(audio, [(0, n)], frame)
                if line["cut_text"]:
                    self.log("speaker windows: cut (other voices): %r" % line["cut_text"][:80])
            self._append(line)
            return
        plan = job["plan"]
        clusters = job.get("clusters")
        printed = None
        if config.get("other_print", "off") != "off" and config.get("cluster"):
            printed = self._print_fields(config, *self.feed_other(job.get("other_feed"), config))
        cut_text = ""
        if config["log_cut_text"] and plan["cuts"]:
            cut_text = self._cut_text(audio, plan["cuts"], frame)
            if plan["outcome"] == "drop":       # a dropped turn's words, so a wrong drop shows
                self.log("speaker windows: dropped turn said: %r%s"
                         % (cut_text[:120], " (clusters %s)" % describe_clusters(clusters) if clusters else ""))
            elif cut_text:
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
                "windows": [[round(w[0] * fs, 2), round(w[1] * fs, 2),
                             round(w[2], 4) if isinstance(w[2], float) else w[2]]
                            + ([clusters["ids"][index]] if clusters else [])
                            + ([clusters["s_other"][index]] if clusters and "s_other" in clusters else [])
                            for index, w in enumerate(job["listed"])],
                "keep": [[round(lo * fs, 2), round(hi * fs, 2)] for lo, hi in plan["keep"]],
                "cuts": [[round(lo * fs, 2), round(hi * fs, 2)] for lo, hi in plan["cuts"]],
                "text": job["text"]}
        if clusters:
            line.update(clusters=clusters["clusters"], cluster_link_max=clusters["link_max"],
                        cluster_ms=clusters.get("cluster_ms"), cluster_threshold=config["cluster_threshold"],
                        cluster_link=config["cluster_link"])
            if "print_cut" in clusters:     # what the other print cut, or would cut in shadow
                verb = "print_cut" if clusters["print_mode"] == "on" else "print_would_cut"
                line[verb] = {"clusters": clusters["print_cut"], "windows": clusters["print_windows"]}
        if job.get("would"):
            line["print_would"] = job["would"]
        if printed is not None:
            line["other_print"] = printed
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
    "ignore" (under barge_threshold, or too little audio after trimming to judge: a TV that never
    pauses leaves such windows, and failing open on them cut replies off) or "fail_open" (an error,
    no voiceprint, or no answer within BARGE_TIMEOUT_S). The decision is logged once, whichever comes first."""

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
                verdict, why = "ignore", "too little audio"
            else:
                voiceprint = self.speaker._load_voiceprint()
                embedded = time.perf_counter()
                vector = self.speaker.embedder(speech)
                fields["embed_ms"] = round((time.perf_counter() - embedded) * 1000, 1)
                fields["emb"] = [round(float(value), 5) for value in vector]
                if voiceprint is None:
                    verdict, why = "fail_open", "no voiceprint"
                else:
                    score = float(np.dot(vector, voiceprint[0]))
                    fields["score"] = round(score, 4)
                    verdict = "pass" if fields["score"] >= config["barge_threshold"] else "ignore"
                    rule = self.speaker.other_rule(config)
                    if rule is not None and rule["units"] is not None:
                        s_other = float(np.max(rule["units"] @ np.asarray(vector, dtype=np.float64)))
                        fields["s_other"] = round(s_other, 4)
                        if (verdict == "pass" and score < rule["ceiling"]
                                and s_other - score >= rule["window_margin"]):
                            if rule["mode"] == "on":
                                verdict, why = "ignore", "closer to other voices"
                            else:
                                fields["print_would"] = "ignore"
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
        s_other = self.line.get("s_other")
        self.speaker.log("barge gate: %s %.2f s voice%s threshold %.2f%s, %.0f ms%s"
                         % (verdict, self.voice_s, "" if score is None else " score %.2f" % score,
                            self.line.get("barge_threshold", BARGE_THRESHOLD),
                            "" if s_other is None else " print %.2f%s" % (
                                s_other, " (would ignore)" if self.line.get("print_would") else ""),
                            latency_ms, " (%s)" % why if why else ""))
        try:
            self.speaker._append(self.line)
        except Exception as e:  # noqa: BLE001
            self.speaker.log("barge gate: log write failed:", e)


def _other_mode(value) -> str:
    """`other_print`: "shadow" (the default), "on" or "off". true is "on", false is "off"."""
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("true", "on", "yes", "1"):
            return "on"
        if value in ("false", "off", "no", "0"):
            return "off"
        if value == "shadow":
            return "shadow"
    return "shadow"


def _unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


class OtherPrint:
    """The running print of other voices: up to OTHER_PROTOTYPES centroids of the windows the voiceprint
    alone cut, one per recurring voice (the casters of a TV game), kept for days.

    feed() takes each cut cluster's summed window vectors, only from clusters that already qualify
    (print_feed: cut by the voiceprint alone at `other_feed_max` or less, never by the print). A feed
    joins the voice it is at least OTHER_JOIN alike to, or starts a new one (replacing the one renewed
    longest ago). A voice's weight counts its windows, capped at OTHER_MAX_WEIGHT so new feeds keep
    blending in, and it is used once it weighs OTHER_ACTIVE_WEIGHT. Its idle clock is renewed only by
    a feed at least OTHER_RENEW alike to it; after `idle_s` without one it is forgotten. A cut made by
    the print never feeds or renews it, so it can't keep itself alive on what it cut.

    Anchors, the mean vectors of the user's recent strong clusters (the last ANCHORS, on the same idle
    clock), guard it: a feed after which any anchor's voiceprint score would beat its print score by
    less than ANCHOR_MARGIN (or `margin` if larger) is refused, and a new anchor drops any voice already
    that close, so the print never comes to resemble the user.

    With a `path`, voices and anchors are kept in that file (as sensitive as voiceprint-trial.json:
    mode 600, written atomically, at most every OTHER_SAVE_S unless a voice was dropped). It's read on
    first use: what has gone idle is dropped, and every voice is checked again against the anchors.
    Nothing is read or written until the print is used, so with `other_print` off the file is ignored.
    An unreadable file is ignored with one log line and replaced at the next save."""

    def __init__(self, clock=time.time, path=None, log=print):
        self.clock = clock
        self.path = Path(path) if path is not None else None
        self.log = log
        self.lock = threading.Lock()
        self.voices = []                # {"sum", "weight", "created", "renewed", "fed"}, wall-clock times
        self.anchors = []               # (time, mean vector, voiceprint score)
        self.loaded = self.path is None
        self.saved_at = None

    def _expire(self, idle_s):
        if not self.loaded:
            self._load(idle_s)
        now = self.clock()
        self.voices = [voice for voice in self.voices if now - voice["renewed"] <= idle_s]
        self.anchors = [anchor for anchor in self.anchors if now - anchor[0] <= idle_s][-ANCHORS:]
        return now

    def units(self, idle_s=OTHER_IDLE_H * 3600.0):
        """The active voices' unit vectors as rows, or None when there are none."""
        with self.lock:
            self._expire(idle_s)
            active = [_unit(voice["sum"]) for voice in self.voices if voice["weight"] >= OTHER_ACTIVE_WEIGHT]
        return np.vstack(active) if active else None

    def summary(self, idle_s=OTHER_IDLE_H * 3600.0):
        """[[weight in windows, seconds since renewed]] per voice, for the logs."""
        with self.lock:
            now = self._expire(idle_s)
            return [[round(voice["weight"], 1), round(now - voice["renewed"])] for voice in self.voices]

    def feed(self, feeds, anchors, margin=OTHER_MARGIN, idle_s=OTHER_IDLE_H * 3600.0):
        """Add anchors [(mean vector, score)] then feeds [(summed vector, windows)], both from
        print_feed. (fed, refused) in windows."""
        with self.lock:
            now = self._expire(idle_s)
            guard = max(margin, ANCHOR_MARGIN)
            dropped = 0
            for mean, score in anchors:
                anchor = (now, np.asarray(mean, dtype=np.float64), float(score))
                self.anchors.append(anchor)
                kept = [voice for voice in self.voices if not self._too_close([voice], guard, [anchor])]
                dropped += len(self.voices) - len(kept)
                self.voices = kept
            self.anchors = self.anchors[-ANCHORS:]
            if dropped:
                self.log("other print: dropped %d voice%s too close to the user's voice"
                         % (dropped, "" if dropped == 1 else "s"))
            fed = refused = 0
            for total, count in feeds:
                if count <= 0:
                    continue
                trial = self._joined([dict(voice) for voice in self.voices],
                                     np.asarray(total, dtype=np.float64), float(count), now)
                if self._too_close(trial, guard):
                    refused += count
                    continue
                self.voices = trial
                fed += count
            if fed or anchors or dropped:
                self._save(now, force=bool(dropped))
            return fed, refused

    @staticmethod
    def _joined(voices, total, count, now):
        unit = _unit(total)
        best, alike = None, OTHER_JOIN
        for voice in voices:
            similarity = float(_unit(voice["sum"]) @ unit)
            if similarity >= alike:
                best, alike = voice, similarity
        if best is None:
            if len(voices) >= OTHER_PROTOTYPES:
                voices.remove(min(voices, key=lambda voice: voice["renewed"]))
            best = {"sum": np.zeros_like(total), "weight": 0.0, "created": now, "renewed": now}
            voices.append(best)
        elif alike >= OTHER_RENEW:
            best["renewed"] = now       # a confident match: the voice is still around
        best["sum"] = best["sum"] + total       # a new array: the trial never touches the kept voices
        best["weight"] += count
        best["fed"] = now
        if best["weight"] > OTHER_MAX_WEIGHT:
            scale = OTHER_MAX_WEIGHT / best["weight"]
            best["sum"], best["weight"] = best["sum"] * scale, OTHER_MAX_WEIGHT
        return voices

    def _too_close(self, voices, margin, anchors=None):
        """Whether any anchor would come within margin of these voices (all of them, active or not)."""
        anchors = self.anchors if anchors is None else anchors
        if not anchors or not voices:
            return False
        units = np.vstack([_unit(voice["sum"]) for voice in voices])
        return any(score - float(np.max(units @ mean)) < margin for _, mean, score in anchors)

    def _save(self, now, force=False):
        """Write voices and anchors, at most every OTHER_SAVE_S unless forced. Atomic: a mode 600 temp
        file in the same folder, then a rename. Nothing left: the file is removed."""
        if self.path is None or (not force and self.saved_at is not None and now - self.saved_at < OTHER_SAVE_S):
            return
        self.saved_at = now
        try:
            if not self.voices and not self.anchors:
                self._remove()
                return

            def numbers(vector):
                return [round(float(value), 6) for value in vector]

            body = {"model": MODEL_NAME, "saved": now,
                    "voices": [{"sum": numbers(voice["sum"]), "weight": round(voice["weight"], 4),
                                "created": voice["created"], "renewed": voice["renewed"], "fed": voice["fed"]}
                               for voice in self.voices],
                    "anchors": [{"at": at, "mean": numbers(mean), "score": round(score, 4)}
                                for at, mean, score in self.anchors]}
            self.path.parent.mkdir(exist_ok=True)
            temp = self.path.with_name(".%s.%d.tmp" % (self.path.name, os.getpid()))
            descriptor = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                with os.fdopen(descriptor, "w") as handle:
                    handle.write(json.dumps(body))
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(temp, 0o600)
                os.replace(temp, self.path)
            finally:
                if temp.exists():
                    temp.unlink()
        except Exception as e:  # noqa: BLE001  (never take the ear down: the print stays in memory)
            self.log("other print: couldn't save %s: %s" % (self.path.name, e))

    def _remove(self):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass

    def _load(self, idle_s):
        """Read the saved voices and anchors once. What has gone idle is dropped, and a voice that is
        too close to a saved anchor too. Nothing left: start empty and remove the file. Unreadable:
        start empty with one log line (the file is replaced at the next save)."""
        self.loaded = True
        try:
            if not self.path.exists():
                return
            body = json.loads(self.path.read_text())
            if not isinstance(body, dict) or body.get("model") != MODEL_NAME:
                raise ValueError("not a %s print" % MODEL_NAME)

            def vector(values):
                out = np.asarray(values, dtype=np.float64)
                if out.shape != (256,) or not np.all(np.isfinite(out)):
                    raise ValueError("a bad vector")
                return out

            voices = []
            for item in body["voices"][:OTHER_PROTOTYPES]:
                weight = float(item["weight"])
                if not math.isfinite(weight) or weight <= 0:
                    raise ValueError("a bad weight")
                voices.append({"sum": vector(item["sum"]), "weight": weight, "created": float(item["created"]),
                               "renewed": float(item["renewed"]), "fed": float(item["fed"])})
            anchors = [(float(item["at"]), vector(item["mean"]), float(item["score"]))
                       for item in body.get("anchors", [])[-ANCHORS:]]
        except Exception as e:  # noqa: BLE001  (never take the ear down)
            self.log("other print: ignored an unreadable %s, starting empty (%s)"
                     % (self.path.name, str(e) or type(e).__name__))
            return
        now = self.clock()
        self.anchors = [anchor for anchor in anchors if now - anchor[0] <= idle_s]
        fresh = [voice for voice in voices if now - voice["renewed"] <= idle_s]
        self.voices = [voice for voice in fresh if not self._too_close([voice], ANCHOR_MARGIN)]
        if len(self.voices) < len(fresh):
            self.log("other print: dropped %d saved voice%s too close to the user's voice"
                     % (len(fresh) - len(self.voices), "" if len(fresh) - len(self.voices) == 1 else "s"))
        if not self.voices and not self.anchors:
            self._remove()
            if voices:
                self.log("other print: the saved voices had gone idle, starting empty")
            return
        if len(self.voices) < len(voices):
            self._save(now, force=True)
        if self.voices:
            self.log("other print: loaded %d voice%s (%s windows), saved %.0f min ago"
                     % (len(self.voices), "" if len(self.voices) == 1 else "s",
                        " + ".join("%.0f" % voice["weight"] for voice in self.voices),
                        max(0.0, now - float(body.get("saved", now))) / 60))


def print_feed(scores, vectors, found, feed_max=OTHER_FEED_MAX):
    """What one turn gives the other print, from cluster_turn's result over the same scores and vectors:
    feeds [(summed vector, windows)] of each cluster the voiceprint alone cut (CLUSTER_MIN or more
    windows, mean score at most feed_max), from only its windows at most feed_max themselves, and
    anchors [(mean vector, score)] of its user clusters scoring ANCHOR_MIN or more."""
    feeds, anchors = [], []
    if not found:
        return feeds, anchors
    vectors = np.asarray(vectors, dtype=np.float64)
    cut = set(found.get("print_cut", ()))
    for entry in found["clusters"]:
        cluster, size, mean, kind = entry[:4]
        if cluster in cut:
            continue                    # cut by the print itself: never feeds it, nor anchors
        members = [index for index, owner in enumerate(found["ids"]) if owner == cluster]
        if kind == "other" and size >= CLUSTER_MIN and mean <= feed_max:
            low = [index for index in members if scores[index] <= feed_max]
            if low:
                feeds.append((vectors[low].sum(axis=0), len(low)))
        elif kind == "user" and mean >= ANCHOR_MIN:
            anchors.append((vectors[members].mean(axis=0), mean))
    return feeds, anchors


def _rounded(values):
    return [round(float(value), 3) for value in values]


def _label(score, threshold):
    if score == UNKNOWN or score == QUIET:
        return score
    return "user" if score >= threshold else "other"


def _relabel_strays(labels, best_user, slot_scores, stray_s, ceiling, clear, slot_s):
    """plan_turn's stray pass, in place on `labels`: a run of consecutive "user" slots at most `stray_s`
    long whose best user-window score is under `ceiling`, with "other" (quiet slots skipped) on at
    least one side and "other" or the turn's edge on the other, becomes "other". At least one of the
    "other" neighbours must also be clearly so: its slot score at most `clear`. Two ambiguous
    neighbours (the user's own scores dipping under the threshold) don't make a stray."""
    seen = list(labels)                 # every run is judged against the labels before any is relabelled

    def beyond(index, step):
        index += step
        while 0 <= index < len(seen) and seen[index] == QUIET:
            index += step
        return index

    def label_at(index):
        return seen[index] if 0 <= index < len(seen) else None      # None: the turn's edge

    runs, index = [], 0
    while index < len(seen):
        if seen[index] != "user":
            index += 1
            continue
        end = index
        while end < len(seen) and seen[end] == "user":
            end += 1
        runs.append((index, end))
        index = end
    for index, end in runs:
        at_before, at_after = beyond(index, -1), beyond(end - 1, 1)
        before, after = label_at(at_before), label_at(at_after)
        if (end - index) * slot_s > stray_s + 1e-9 or "other" not in (before, after):
            continue
        if before not in (None, "other") or after not in (None, "other"):
            continue
        if not any(label == "other" and slot_scores[at] is not None and slot_scores[at] <= clear
                   for label, at in ((before, at_before), (after, at_after))):
            continue
        scores = [score for score in best_user[index:end] if score is not None]
        if not scores or max(scores) >= ceiling:
            continue
        for k in range(index, end):
            labels[k] = "other"


def plan_turn(n_frames, hop, windows, probs, threshold, drop_min_s=DROP_MIN_S, frame=512, cut_end=False,
              stray_s=0.0, stray_margin=STRAY_MARGIN):
    """Split one turn of `n_frames` frames by its windows. `windows` is [(start, size, score)] in
    frames, score a float, QUIET or UNKNOWN, optionally with a fourth field: the window's label
    ("user" or "other") when clusters decided it, used in place of the threshold. None means
    windows can't judge it (no full window, or nothing voiced was scored) and the whole-turn gate
    should. Otherwise {outcome, slots, keep, cuts, kept_s, cut_s}, with keep and cuts as [(lo, hi)]
    frame ranges.

    The turn is cut into `hop`-long slots. A slot takes the best of the windows covering at least
    half of it, so a word across a window edge is credited by the window holding more of it. It is
    "user" when one of them is the user's (at or above the threshold, or labelled so), "other"
    otherwise, "quiet" with only quiet windows and "unknown" with an unknown or no window (treated
    as the user's). A run of other and quiet slots
    is cut only when it holds `drop_min_s` of other slots; shorter dips stay. Each cut that borders
    kept audio starts CUT_PAD_S inside the run and moves to the quietest frame within CUT_SNAP_S.
    With cut_end (the turn ended on other voices), the run at the very end is cut whatever its
    length. Outcome: "drop" when no slot is the user's (or unknown), "pass" when nothing is cut,
    else "split".

    `stray_s` above 0 (seconds) relabels a stray "user" run as "other" before the cut loop. A run is
    consecutive "user" slots only: other, quiet and unknown slots end it, and unknown slots (the
    user's) are never relabelled. It is relabelled when it is at most `stray_s` long, the best score
    among the windows labelled "user" in it (cluster labels count, on their score) is under
    `threshold + stray_margin`, and, skipping quiet slots, the slot on at least one side is "other"
    and the other side is "other" or the turn's edge (a run next to the user's or an unknown slot is
    kept). One of the "other" neighbours must be clearly so, its slot score at most
    `threshold - stray_margin`: the user's own scores dipping just under the threshold are not a TV. The relabelled slots show as "other" in `slots`. A soft word of the user's in that score
    band at a turn's start or end, next to other voices, is cut with it. 0 is today's behaviour."""
    fs = frame / SAMPLE_RATE
    if n_frames <= 0 or not any(w[0] + w[1] <= n_frames for w in windows):
        return None
    slots, best_user = [], []
    for k in range(int(math.ceil(n_frames / hop))):
        lo, hi = k * hop, min(n_frames, (k + 1) * hop)
        covering = [w for w in windows if min(hi, w[0] + w[1]) - max(lo, w[0]) >= (hi - lo) / 2.0]
        cover = [w[2] for w in covering]
        numbers = [score for score in cover if isinstance(score, float)]
        user_scores = []
        if not cover or UNKNOWN in cover:
            slots.append((lo, hi, UNKNOWN, max(numbers) if numbers else None))
        elif numbers:
            scored = [w for w in covering if isinstance(w[2], float)]
            window_labels = [w[3] if len(w) > 3 and w[3] else _label(w[2], threshold) for w in scored]
            user_scores = [w[2] for w, label in zip(scored, window_labels) if label == "user"]
            slots.append((lo, hi, "user" if "user" in window_labels else "other", max(numbers)))
        else:
            slots.append((lo, hi, QUIET, None))
        best_user.append(max(user_scores) if user_scores else None)
    labels = [slot[2] for slot in slots]
    if stray_s > 0 and "other" in labels:
        _relabel_strays(labels, best_user, [slot[3] for slot in slots], stray_s, threshold + stray_margin,
                        threshold - stray_margin, hop * fs)
        slots = [(slot[0], slot[1], labels[index], slot[3]) for index, slot in enumerate(slots)]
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


def cluster_windows(vectors, link=CLUSTER_LINK):
    """Group window embeddings into speakers: average-linkage agglomerative clustering on cosine
    similarity, merging the two most alike clusters while their mean pairwise similarity is at least
    `link`. Ties go to the lowest index, so the result is deterministic. Returns (ids, link_max): a
    cluster id per window, numbered in order of each cluster's first window, and the highest mean
    similarity left between two final clusters (None for one cluster)."""
    vectors = np.asarray(vectors, dtype=np.float64)
    count = len(vectors)
    if count == 0:
        return [], None
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    sums = vectors @ vectors.T          # sums[a, b]: the summed similarity of clusters a and b
    sizes = np.ones(count)
    owner = list(range(count))
    active = list(range(count))
    link_max = None
    while len(active) > 1:
        index = np.asarray(active)
        mean = sums[np.ix_(index, index)] / np.outer(sizes[index], sizes[index])
        np.fill_diagonal(mean, -np.inf)
        flat = int(np.argmax(mean))
        i, j = divmod(flat, len(index))
        if mean[i, j] < link:
            link_max = float(mean[i, j])
            break
        a, b = int(index[min(i, j)]), int(index[max(i, j)])
        sums[a, :] += sums[b, :]
        sums[:, a] += sums[:, b]
        sizes[a] += sizes[b]
        active.remove(b)
        owner = [a if o == b else o for o in owner]
    order = {}
    for o in owner:
        order.setdefault(o, len(order))
    return [order[o] for o in owner], link_max


def cluster_turn(scores, vectors, window_threshold, cluster_threshold=CLUSTER_THRESHOLD, link=CLUSTER_LINK,
                 other=None):
    """Labels for a turn's scored windows from their speaker clusters, or None with fewer than
    CLUSTER_MIN of them. A cluster of CLUSTER_MIN or more windows is a speaker: "user" when its mean
    window score (its mean embedding against the voiceprint) is at least cluster_threshold, "other"
    below. A smaller one is "small" and its windows keep the per-window rule. A window is "other"
    when its cluster is, or when its own score is under window_threshold, so clusters only ever add
    other voices. Returns {ids, labels, clusters: [[id, windows, mean score, kind]], link_max}.

    `other` is SpeakerLog.other_rule's {mode, units, margin, window_margin, ceiling}. With an active
    other print (units not None), turns of any length are clustered, each cluster gets a fifth field,
    its print score (its mean embedding against the closest voice in the print), and each window its
    own in `s_other`. A user cluster under `ceiling` that doesn't beat its print score by `margin` is
    one the print cuts (`print_cut`), and so is a window of a small cluster under `ceiling` whose
    print score beats its own by `window_margin` (`print_windows`). `print_labels` are the labels with
    those cuts. In mode "on" they are the labels and the cut clusters' kind is "other". In "shadow"
    the labels are unchanged. The print only ever cuts more."""
    active = other is not None and other.get("units") is not None
    if len(scores) < (1 if active else CLUSTER_MIN):
        return None
    ids, link_max = cluster_windows(vectors, link)
    units = other["units"] if active else None
    matrix = np.asarray(vectors, dtype=np.float64) if active else None
    clusters, print_cut = [], []
    for cluster in range(max(ids) + 1):
        members = [index for index, owner in enumerate(ids) if owner == cluster]
        mean = float(np.mean([scores[index] for index in members]))
        kind = "small" if len(members) < CLUSTER_MIN else ("user" if mean >= cluster_threshold else "other")
        entry = [cluster, len(members), round(mean, 4), kind]
        if active:
            s_other = float(np.max(units @ matrix[members].mean(axis=0)))
            entry.append(round(s_other, 4))
            if kind == "user" and mean < other["ceiling"] and mean - s_other < other["margin"]:
                print_cut.append(cluster)
        clusters.append(entry)
    labels = ["other" if clusters[owner][3] == "other" else _label(score, window_threshold)
              for score, owner in zip(scores, ids)]
    found = {"ids": ids, "labels": labels, "clusters": clusters,
             "link_max": None if link_max is None else round(link_max, 4)}
    if not active:
        return found
    window_other = np.max(units @ matrix.T, axis=0)
    print_labels, print_windows = list(labels), []
    for index, (score, owner) in enumerate(zip(scores, ids)):
        if labels[index] != "user":
            continue
        if owner in print_cut:
            print_labels[index] = "other"
        elif (clusters[owner][3] == "small" and score < other["ceiling"]
              and float(window_other[index]) - score >= other["window_margin"]):
            print_labels[index] = "other"
            print_windows.append(index)
    found.update(s_other=[round(float(value), 4) for value in window_other], print_cut=print_cut,
                 print_windows=print_windows, print_labels=print_labels, print_mode=other["mode"])
    if other["mode"] == "on":
        found["labels"] = print_labels
        for cluster in print_cut:
            clusters[cluster][3] = "other"
    return found


def describe_clusters(clusters) -> str:
    """"A 6x0.53 user, B 9x0.31 other" for the ear log, or "" without clusters. With the other print,
    each also shows its print score: "B 18x0.41 other (print 0.62, cut)", or "would cut" in shadow."""
    if not clusters:
        return ""
    cut = set(clusters.get("print_cut", ()))
    verb = "cut" if clusters.get("print_mode") == "on" else "would cut"
    parts = []
    for entry in clusters["clusters"]:
        cid, size, mean, kind = entry[:4]
        part = "%s %dx%.2f %s" % (chr(65 + cid) if cid < 26 else str(cid), size, mean, kind)
        if len(entry) > 4:
            part += " (print %.2f%s)" % (entry[4], ", " + verb if cid in cut else "")
        parts.append(part)
    return ", ".join(parts)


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
        self.stray_s = self.config.get("stray_s", 0.0)
        self.stray_margin = self.config.get("stray_margin", STRAY_MARGIN)
        self.cluster = bool(self.config.get("cluster"))
        self.cluster_threshold = self.config.get("cluster_threshold", CLUSTER_THRESHOLD)
        self.cluster_link = self.config.get("cluster_link", CLUSTER_LINK)
        self.other_mode = self.config.get("other_print", "off") if self.cluster else "off"
        self.vectors = {}               # absolute start -> embedding, while clustering
        self.live = {}                  # absolute start -> "user" or "other" from the latest clusters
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

    def _result(self, start, score, embed_ms, vector=None) -> None:
        """A window's score, on the speaker thread. With clusters on, the windows so far are
        reclustered here too, so the loop only ever reads labels."""
        items = None
        with self.lock:
            if self._kept(start):
                self.scores[start] = score
                if self.cluster and vector is not None and isinstance(score, float):
                    self.vectors[start] = vector
                    items = sorted((s, self.scores[s], v) for s, v in self.vectors.items())
            if embed_ms is not None:
                self.embed_ms.append(embed_ms)
        if items is not None:
            live = {}
            try:
                found = cluster_turn([item[1] for item in items], [item[2] for item in items],
                                     self.threshold, self.cluster_threshold, self.cluster_link, self._other())
                if found is not None:
                    live = {item[0]: label for item, label in zip(items, found["labels"])}
            except Exception as e:  # noqa: BLE001  (the per-window labels stand)
                self.speaker.log("speaker windows: clustering failed:", e)
            with self.lock:
                self.live = {s: label for s, label in live.items() if self._kept(s)}
        with self.lock:
            self.pending -= 1
            self.lock.notify_all()

    def _other(self):
        """The other print's rule for this segment's clusters, None when it's off."""
        return self.speaker.other_rule(self.config) if self.other_mode != "off" else None

    def wait(self, timeout: float) -> bool:
        with self.lock:
            return self.lock.wait_for(lambda: self.pending <= 0, timeout)

    def _label(self, score, start=None):
        """A window's live label: its latest cluster label when it has one, else the threshold's."""
        if isinstance(score, float) and start in self.live:
            return self.live[start]
        return _label(score, self.threshold)

    def has_user(self) -> bool:
        with self.lock:
            return any(self._label(score, start) in ("user", UNKNOWN) for start, score in self.scores.items())

    def other_run_s(self) -> float:
        """How long the segment has heard only other voices: from the start of the earliest window
        in the newest run of scored windows that are other (or quiet, with at least one other) to
        now. 0 when the newest scored window is the user's or unknown."""
        with self.lock:
            starts = sorted(self.scores, reverse=True)
            run_start, other = None, False
            for start in starts:
                label = self._label(self.scores[start], start)
                if label in ("user", UNKNOWN):
                    break
                run_start = start
                other = other or label == "other"
            if run_start is None or not other:
                return 0.0
            return (self.end - run_start) * self.frame / SAMPLE_RATE

    def listed(self, n_frames: int, tail_audio=None, vectors=None, live=False, quiet_tail=False):
        """[(start, size, score)] relative to the current front, for the windows that end within
        the first n_frames. With tail_audio (the turn's audio), the part after the last full window
        is scored too, here on the caller's thread. A `vectors` dict is filled with each scored
        window's embedding by relative start. With live, each window carries its live label. With quiet_tail
        and no tail_audio, a tail with too little voice to score is still listed, as QUIET (no embedding, so
        cheap), as the audio would give it; a voiced tail stays unlisted."""
        with self.lock:
            listed = [(start - self.offset, self.size, score) + ((self._label(score, start),) if live else ())
                      for start, score in sorted(self.scores.items())
                      if start + self.size - self.offset <= n_frames]
            if vectors is not None:
                vectors.update((start - self.offset, vector) for start, vector in self.vectors.items()
                               if start + self.size - self.offset <= n_frames)
        covered = max((w[0] + w[1] for w in listed), default=0)
        if (tail_audio is not None or quiet_tail) and n_frames - covered > 0 and n_frames >= self.size:
            lo = n_frames - self.size
            voiced = sum(1 for q in self.probs[lo:n_frames] if q >= VOICED_P) * self.frame / SAMPLE_RATE
            if voiced < WINDOW_MIN_VOICE_S:
                score = QUIET
            elif tail_audio is None:
                return listed
            else:
                score, embed_ms, vector = self.speaker.window_embed(tail_audio[lo * self.frame: n_frames * self.frame])
                if embed_ms is not None:
                    self.embed_ms.append(embed_ms)
                if vectors is not None and vector is not None and isinstance(score, float):
                    vectors[lo] = vector
            listed.append((lo, self.size, score) + ((_label(score, self.threshold),) if live else ()))
        return listed

    def clustered(self, listed, vectors):
        """The final labels of a turn's windows: listed with a fourth field, the label, on each
        scored window, plus cluster_turn's result with `ids` (and `s_other`) lined up with listed.
        (listed, None) unchanged with fewer than CLUSTER_MIN scored windows and no active other
        print. With the print on or in shadow, the result also carries `feed`, what the turn gives
        the print (print_feed, vectors in memory only), and in shadow `print_listed`, listed with
        the labels the print would give."""
        scored = [index for index, w in enumerate(listed) if isinstance(w[2], float) and w[0] in vectors]
        scores = [listed[index][2] for index in scored]
        matrix = [vectors[listed[index][0]] for index in scored]
        found = cluster_turn(scores, matrix, self.threshold, self.cluster_threshold, self.cluster_link,
                             self._other())
        if found is None:
            return listed, None
        if self.other_mode != "off":
            found["feed"] = print_feed(scores, matrix, found, self.config.get("other_feed_max", OTHER_FEED_MAX))

        def aligned(values):
            out = [None] * len(listed)
            for position, index in enumerate(scored):
                out[index] = values[position]
            return out

        labels = aligned(found["labels"])
        found["ids"] = aligned(found["ids"])
        if "s_other" in found:
            found["s_other"] = aligned(found["s_other"])
            found["print_windows"] = [scored[position] for position in found["print_windows"]]
            if found["print_mode"] == "shadow":
                would = aligned(found["print_labels"])
                found["print_listed"] = [w[:3] + (would[index],) if would[index] else w[:3]
                                         for index, w in enumerate(listed)]
        return [w[:3] + (labels[index],) if labels[index] else w[:3] for index, w in enumerate(listed)], found

    def kept_audio(self, audio: np.ndarray) -> np.ndarray:
        """The audio without the non-user runs found so far, the one at the end however short (no
        waiting, no tail): while other voices go on, Smart Turn judges the user's own words."""
        n = len(audio) // self.frame
        listed = self.listed(n, live=self.cluster, quiet_tail=self.stray_s > 0)     # off: no tail, as before
        plan = plan_turn(n, self.hop, listed, self.probs[:n], self.threshold,
                         self.drop_min_s, self.frame, cut_end=True, stray_s=self.stray_s,
                         stray_margin=self.stray_margin)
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
            labels = [self._label(score, start) for start, score in self.scores.items()]
        if "user" in labels or UNKNOWN in labels or labels.count("other") < need:
            return 0
        return chunk

    def _kept(self, start) -> bool:
        """Whether a window starting at `start` still counts once the front is trimmed. With
        clusters on, a window that reaches into the frames left keeps covering them, so the first
        slot after a trim isn't left without a window (which plan_turn counts as the user's). With
        them off, as in a0fdc8b, only windows that start in the frames left."""
        return start + (self.size if self.cluster else 1) > self.offset

    def forgotten(self, n: int):
        """[(score, vector)] of the scored windows drop_before(n) will forget, for the other print."""
        with self.lock:
            limit = self.offset + max(0, min(n, len(self.frames)))
            return [(score, self.vectors[start]) for start, score in sorted(self.scores.items())
                    if isinstance(score, float) and start in self.vectors
                    and not start + (self.size if self.cluster else 1) > limit]

    def drop_before(self, n: int) -> None:
        """Forget the first n frames (and every window that no longer counts, see _kept)."""
        n = max(0, min(n, len(self.frames)))
        with self.lock:
            del self.frames[:n]
            del self.probs[:n]
            self.offset += n
            for start in [start for start in self.scores if not self._kept(start)]:
                del self.scores[start]
                self.vectors.pop(start, None)
                self.live.pop(start, None)
            self.next_start = max(self.next_start, self.offset)

    def voiced_s(self, threshold: float) -> float:
        return sum(1 for q in self.probs if q >= threshold) * self.frame / SAMPLE_RATE


def gate_mode(base=None) -> str:
    """The gate mode as gate_config reads it (LARMOR_SPEAKER_GATE, else speaker-gate.json), "off" when unset."""
    mode = os.getenv("LARMOR_SPEAKER_GATE")
    if mode is None:
        try:
            body = json.loads((phone_contracts.home(base) / GATE_FILE).read_text())
            mode = body.get("mode") if isinstance(body, dict) else None
        except (OSError, ValueError):
            mode = None
    mode = (mode if isinstance(mode, str) else "off").strip().lower()
    return mode if mode in GATE_MODES else "off"


def start(base=None, log=print):
    """The ear's SpeakerLog, or None when it's turned off or can't load. It is off unless the
    gate is on (mode other than "off", see gate_mode) or LARMOR_SPEAKER_LOG=1 forces it on;
    LARMOR_SPEAKER_LOG=0 forces it off. The mode is read once, at ear start, so switching the
    gate back on needs a voice restart (the model isn't loaded and turns aren't embedded until then)."""
    forced = os.getenv("LARMOR_SPEAKER_LOG")
    if forced == "0":
        return None
    if forced != "1" and gate_mode(base) == "off":
        return None
    if not MODEL.exists():
        log(f"speaker log off: no model at {MODEL}")
        return None
    try:
        return SpeakerLog(base, log=log)
    except Exception as e:  # noqa: BLE001
        log("speaker log off:", e)
        return None
