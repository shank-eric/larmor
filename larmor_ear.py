"""Larmor's audio engine: one process that owns BOTH the mic and the agent's voice.

    mic ─▶ larmor_audio (Apple VoiceProcessingIO: echo-cancelled) ─▶ Silero VAD
        ─▶ Smart Turn (are they done?) ─▶ local Parakeet ─▶ ~/.larmor/turns.jsonl
    speak ─▶ POST /say ─▶ TTS streams each sentence ─▶ larmor_audio stdin ─▶ speaker

Why the ear plays the voice too: Apple's echo canceller can only subtract audio it
is handed as the far-end reference. When the agent's voice goes out through the
same unit, the mic signal comes back with it removed, so we can keep listening
while talking and treat ANY speech we hear as the user. That makes barge-in a plain VAD
decision: the user starts talking while we're playing -> pause playback at once
(SIGUSR1 flushes it in one render block), then stop or resume. No word matching,
no transcript of our own voice.

Pause (~/.larmor/paused exists, toggled from the menu bar): playback stops at once and
larmor_audio is stopped, so the mic and speaker are released for other apps (an open
VoiceProcessingIO unit turns their mic down ~40 dB). No barge-in, no transcription, no
turns, nothing kept for later. On resume a fresh larmor_audio starts (about a second).

Each message's status is appended to ~/.larmor/spoken.jsonl.

Control (HTTP on 127.0.0.1, port written to ~/.larmor/ear.json):
    POST /say  {"text": "...", "msg_id": "...", "meta": {wall, session_id, project}}
                                 queue a line (refused while paused or while the mic reopens)
    POST /stop                   stop talking now, drop anything queued
    GET  /state                  {"speaking": bool, "queued": n, "paused": bool,
                                  "audio": "starting"|"up"|"paused",
                                  "user_speaking": bool, "user_speaking_since": t}
"""
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
# ORT's telemetry flush at exit aborts (libc++ mutex lock failed); the env var must be set before the first import.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
import onnxruntime as ort
import requests
import soxr

import larmor_common as lc
from smart_turn import SmartTurn

SR = 16000
FRAME = 512                       # Silero v5 frame at 16 kHz (32 ms)
CTX = 64                          # v5 wants the previous 64 samples prepended
HERE = Path(__file__).resolve().parent
VAD_MODEL = os.getenv("LARMOR_VAD_MODEL", str(HERE / "models" / "silero_vad.onnx"))
AUDIO_BIN = os.getenv("LARMOR_AUDIO_BIN", str(HERE / "native" / "larmor_audio"))
ENGINE = lc.ENGINE_URL            # engine/larmor_engine.py
OUT = Path(os.getenv("LARMOR_TURNS", os.path.expanduser("~/.larmor/turns.jsonl")))
INFO = Path(os.path.expanduser("~/.larmor/ear.json"))
PAUSED = Path(os.path.expanduser("~/.larmor/paused"))   # the user's pause toggle (menu bar)

START_P, END_P = 0.6, 0.35        # VAD hysteresis: enter speech above START, leave below END
MIN_SPEECH_S = 0.30               # shorter than this is a click or a cough
PRE_ROLL_S = 0.30                 # keep audio from just before the VAD fired
MAX_TURN_S = 60.0
# Turn end = Smart Turn, not a fixed silence timer. After a short pause ask the
# model "is the user done?": yes -> end now; no -> keep listening, give up after a long pause.
CHECK_AFTER_S = 0.30
DONE_P = 0.5
# Smart Turn alone scores thinking pauses as finished whenever the phrase *sounds*
# done, cutting people off mid-thought. Two guards, both standard practice:
#   1. the earlier the pause, the surer the model must be;
#   2. a "done" is only a CANDIDATE until its transcript is back - if the text ends
#      mid-thought ("uh", "and", "the", "because"...) or they speak again first, keep going.
def done_threshold(silent_s: float) -> float:
    if silent_s < 0.6:
        return 0.85
    if silent_s < 1.2:
        return 0.70
    return DONE_P


TRAILING = set("""uh um umm hmm er ah and or but so the a an of to with for like because
that which who is are was were if then in on at as my our your their this these we i
you it its from about into than also just very really actually basically""".split())


def ends_mid_thought(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and (words[-1] in TRAILING or text.rstrip().endswith((",", "-", "…")))
RECHECK_EVERY_S = 0.40
MAX_PAUSE_S = 2.5
# Barge-in is two-stage. Stopping for good on any 0.25 s of voice meant a "mm-hmm",
# a "sorry" or someone else in the room cut the agent off. So 0.25 s of voice only
# PAUSES playback, which still feels instant; the stop is committed when the user
# keeps talking (COMMIT_S) or their words turn out to be a real interruption. A
# backchannel or no words at all resumes the sentence from just before the pause.
# No matching against our own words: echo is the echo canceller's job.
# Both stages count only voice heard while a reply is audible (Mouth.sounding), so speech
# already going when a reply starts (a TV, say) can't stop it before its first word.
BARGE_IN_S = float(os.getenv("LARMOR_BARGE_IN_S", "0.25"))  # user speech while we talk -> pause
COMMIT_S = float(os.getenv("LARMOR_BARGE_COMMIT_S", "0.9"))  # this much voice -> stop for good
PROBE_AFTER_S = 0.30              # a paused blip that's gone quiet this long gets transcribed
REWIND_S = 0.30                   # resume a little before the pause point
# A queued line waits to start while the user's Mac-mic segment is open (UserVoice), at most
# this long, so a TV that never pauses can't hold a line forever. Once per segment.
HOLD_MAX_S = 20.0
BACKCHANNEL = {"mm", "mmm", "hmm", "mhm", "mm-hmm", "mmhmm", "uh-huh", "uh", "um", "yeah", "yes",
               "yep", "ok", "okay", "right", "sure", "cool", "nice", "got it", "i see", "sorry",
               "ah", "oh", "huh", "hm", "aha", "great", "alright", "all right"}
LEAD_S = float(os.getenv("LARMOR_LEAD_S", "0.50"))  # how far ahead of the speaker we feed playback
STREAM = os.getenv("LARMOR_TTS_STREAM", "1") != "0"   # 0: wait for whole sentences, as before

PARENT = int(os.getenv("LARMOR_PARENT_PID", "0"))
SENT = re.compile(r"(?<=[.!?…])\s+")

BASE = None                       # the Larmor home for spoken.jsonl (None means ~/.larmor)


def log(*a):
    print(time.strftime("%H:%M:%S"), "[ear]", *a, file=sys.stderr, flush=True)


class Vad:
    def __init__(self, path):
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        self.s = ort.InferenceSession(path, sess_options=o, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.ctx = np.zeros(CTX, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.ctx, frame])[None, :].astype(np.float32)
        out, self.state = self.s.run(None, {"input": x, "state": self.state,
                                            "sr": np.array(SR, dtype=np.int64)})
        self.ctx = frame[-CTX:]
        return float(out[0][0])


def transcribe(audio: np.ndarray) -> str:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
    try:
        r = requests.post(f"{ENGINE}/transcribe", data=pcm, timeout=30)
        return (r.json().get("text") or "").strip()
    except Exception as e:
        log("parakeet failed:", e)
        return ""


def emit(ev: dict):
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(ev) + "\n")


def paused() -> bool:
    return PAUSED.exists()


def parent_alive() -> bool:
    if not PARENT:
        return True
    try:
        os.kill(PARENT, 0)
        return True
    except OSError:
        return False


class Audio:
    """The larmor_audio helper: echo-cancelled mic out of stdout, playback into stdin.

    Stopped while the user has voice paused, so Larmor holds no mic and no speaker:
    an open VoiceProcessingIO unit turns every other app's mic down by about 40 dB
    (a Teams call hears nothing). Resume starts a fresh one (about a second)."""

    def __init__(self):
        self.p = None
        self.mic_rate = None
        self.ref_rate = None
        self.state = "starting"         # starting | up | paused, reported by GET /state

    @property
    def up(self) -> bool:
        return self.state == "up" and self.p is not None and self.p.poll() is None

    def start(self):
        p = subprocess.Popen([AUDIO_BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, bufsize=0)
        rates, ready = {}, threading.Event()
        threading.Thread(target=self._stderr, args=(p, rates, ready), daemon=True).start()
        ready.wait(10)
        if "mic" not in rates or "ref" not in rates:
            self._end(p)
            raise RuntimeError("larmor_audio never announced its formats")
        # set only once known: the mouth may read ref_rate at any time
        self.mic_rate, self.ref_rate = rates["mic"], rates["ref"]
        self.p = p
        self.state = "up"

    @staticmethod
    def _stderr(p, rates, ready):
        for raw in p.stderr:
            line = raw.decode(errors="replace").strip()
            if m := re.match(r"REF_FORMAT sr=(\d+)", line):
                rates["ref"] = int(m.group(1))
            elif m := re.match(r"FORMAT sr=(\d+)", line):
                rates["mic"] = int(m.group(1))
            elif line.startswith("FLUSHED"):
                pass
            else:
                log("audio:", line)
            if "mic" in rates and "ref" in rates:
                ready.set()
        ready.set()                     # it exited before announcing: don't wait out the timeout

    def frames(self):
        """Yield 16 kHz float32 mono chunks of the echo-cancelled mic."""
        p = self.p
        rs = soxr.ResampleStream(self.mic_rate, SR, 1, dtype="float32")
        while True:
            try:
                b = p.stdout.read(4096)
                if len(b) % 2:
                    b += p.stdout.read(1)
            except (OSError, ValueError):   # stopped under us
                return
            if not b:
                return
            x = np.frombuffer(b, dtype=np.int16).astype(np.float32) / 32768.0
            y = rs.resample_chunk(x)
            if len(y):
                yield y

    def play(self, pcm_i16: bytes):
        p = self.p
        if p is None:
            return                      # paused or reopening: nothing to play into
        try:
            p.stdin.write(pcm_i16)
        except (OSError, ValueError):   # it was stopped mid-write
            pass

    def flush(self):
        p = self.p
        if p is None:
            return
        try:
            p.send_signal(signal.SIGUSR1)
        except OSError:
            pass

    def stop(self, state: str = "paused"):
        """Close the VPIO unit by ending the helper: the OS releases the mic and the
        speaker as the process exits."""
        self.state = state
        p, self.p = self.p, None
        if p is not None:
            self._end(p)

    @staticmethod
    def _end(p):
        try:
            p.terminate()
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        except OSError:
            pass
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except (OSError, ValueError):
                pass

    def close(self):
        self.stop("stopped")


def is_backchannel(text: str) -> bool:
    t = re.sub(r"[^a-z' -]", "", text.lower()).strip()
    return not t or t in BACKCHANNEL or all(w in BACKCHANNEL for w in t.split())


class Line:
    """One sentence's audio at its sink's rate. The render loop appends to it as the
    engine streams pieces; the play loop reads it while it grows."""

    def __init__(self, gen: int, text: str, sink=None, msg=None):
        self.gen, self.text, self.sink, self.msg = gen, text, sink, msg
        self.pcm = np.zeros(0, dtype=np.int16)
        self.done = False

    def add(self, y: np.ndarray):
        if len(y):
            self.pcm = np.concatenate([self.pcm, (np.clip(y, -1, 1) * 32767).astype(np.int16)])


class Msg:
    """One /say call: its sentences and its spoken.jsonl status.
    Only a message the MCP server named (msg_id) is recorded."""

    def __init__(self, msg_id: str, text: str, n: int, meta=None, record: bool = True):
        self.id, self.text, self.n = msg_id, text, n
        self.meta = meta if isinstance(meta, dict) else {}
        self.record = record
        self.played = 0
        self.failed = 0                 # sentences the engine failed to render
        self.closed = False             # final status written


class UserVoice:
    """Is a Mac-mic VAD segment open? The main loop sets it once per frame, the play loop and
    GET /state read it. `seg` counts segments. `released`: the segment whose hold is over (the cap
    passed, or its turn went out), so nothing more waits on it."""

    def __init__(self):
        self.open = False
        self.seg = 0
        self.since = 0.0
        self.released = -1

    def set(self, open_: bool, now=None):
        if open_ and not self.open:
            self.seg += 1
            self.since = time.time() if now is None else now
        self.open = bool(open_)

    def release(self):
        """The user's turn went out: whatever waited on this segment can start."""
        self.released = self.seg

    def holds(self) -> bool:
        return self.open and self.released != self.seg


class Mouth:
    """Renders sentences with the engine and feeds them to a sink (the Mac's Audio) as the
    audio streams in, one sentence ahead, paced to real time so a flush loses almost nothing."""

    clock = staticmethod(time.time)     # the hold cap's time source (a test swaps it)

    def __init__(self, sink, base=None, voice=None):
        self.sink = sink                # the default output: the Mac's Audio
        self.voice = voice              # UserVoice: hold a message's start while the user talks
        self.holding = False            # a line is waiting for the user to stop talking
        self.cur_sink = sink            # where the line playing now (or last) went
        self.base = base                # Larmor home for spoken.jsonl
        self.lines: queue.Queue = queue.Queue()
        self.rendered: queue.Queue = queue.Queue(maxsize=2)
        self.gen = 0                    # bumped on stop: anything older is dropped
        self.play_until = 0.0           # wall time our queued audio finishes playing
        self.cur_text = ""
        self.paused = False
        self.playing = False            # inside a line, even while waiting on its next piece
        self.stream = STREAM
        self.rewind_s = 0.0             # audio to replay on resume (flushed + a little more)
        # The last HIST_S of audio handed to the speaker, across sentences, so a resume can
        # replay what the flush dropped even when that was the end of the previous sentence.
        self.hist = np.zeros(0, dtype=np.int16)
        self.hist_gen = 0
        self.hist_sink = None
        self.msg_lock = threading.Lock()
        self.open_msgs = {}             # id -> Msg not yet spoken or cut off
        self.stream_msg = None          # the message whose first line has started playing
        threading.Thread(target=self._render_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    @property
    def speaking(self) -> bool:
        return (self.paused or self.playing or self.holding or time.time() < self.play_until
                or self.rewind_s > 0 or not self.lines.empty() or not self.rendered.empty())

    @property
    def sounding(self) -> bool:
        """A reply's audio is reaching the speaker now, or is paused mid-reply. False while a
        queued reply is still waiting for its first audio, and in a gap between sentences.
        Barge-in counts their voice only while this is true."""
        return self.paused or time.time() < self.play_until

    def pause(self):
        """Silence now, keep our place. The ring held up to LEAD_S of unplayed audio;
        the play loop replays that much plus REWIND_S when it resumes."""
        if self.paused:
            return
        self.paused = True
        self.rewind_s = max(0.0, self.play_until - time.time()) + REWIND_S
        self.cur_sink.flush()
        self.play_until = time.time()

    def resume(self):
        self.paused = False
        if self.rewind_s and not self.playing:
            self._nudge()

    def _nudge(self):
        """The last sentence was all handed over before the pause: wake the idle play loop
        with an empty line so it replays the tail (a no-op if a real line beats it)."""
        nudge = Line(self.gen, self.cur_text, self.cur_sink)
        nudge.done = True
        try:
            self.rendered.put_nowait(nudge)
        except queue.Full:
            pass                        # a line is waiting; it replays the tail first

    def say(self, text: str, msg_id=None, meta=None):
        sents = [s.strip() for s in SENT.split(text.strip()) if s.strip()]
        msg = Msg(msg_id or "e%x" % time.time_ns(), text.strip(), len(sents), meta, msg_id is not None)
        if not sents:
            self._close(msg, lc.ST_SPOKEN)          # nothing to say, nothing to wait for
            return
        with self.msg_lock:
            self.open_msgs[msg.id] = msg
        for s in sents:
            self.lines.put((self.gen, s, self.sink, msg))

    def stop(self) -> bool:
        was = self.speaking
        self.gen += 1
        self.paused = False
        self.rewind_s = 0.0
        self.hist = np.zeros(0, dtype=np.int16)
        for q in (self.lines, self.rendered):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        self.cur_sink.flush()
        self.stream_msg = None
        self.play_until = time.time()
        with self.msg_lock:
            cut, self.open_msgs = list(self.open_msgs.values()), {}
        for m in cut:
            self._close(m, lc.ST_CUT_OFF)
        return was

    # ── messages: status ─────────────────────────────────────

    def _close(self, msg: Msg, status: str):
        """Write a message's final status once: spoken, cut_off by a stop, or not_spoken_failed."""
        with self.msg_lock:
            if msg.closed:
                return
            msg.closed = True
            self.open_msgs.pop(msg.id, None)
        if not msg.record:
            return
        try:
            lc.append_jsonl(lc.spoken_log_path(self.base), lc.spoken_record(
                msg.id, msg.text, status, wall=msg.meta.get("wall"),
                session_id=msg.meta.get("session_id"), project=msg.meta.get("project")))
        except Exception as e:  # noqa: BLE001  never let bookkeeping stop the voice
            log("spoken.jsonl write failed:", e)

    def _line_done(self, line: Line):
        """A sentence finished playing (or was skipped after an engine error)."""
        msg = line.msg
        if msg is None:
            return
        with self.msg_lock:
            msg.played += 1
            last = msg.played >= msg.n
            status = lc.ST_NOT_SPOKEN_FAILED if msg.failed >= msg.n else lc.ST_SPOKEN
        if last:
            if self.stream_msg is msg:
                self.stream_msg = None
            self._close(msg, status)

    # ── rendering ────────────────────────────────────────────────────────────

    def _render(self, line: Line) -> np.ndarray | None:
        """Whole-sentence fallback (engines without /speak_stream)."""
        try:
            t = time.monotonic()
            r = requests.post(f"{ENGINE}/speak", json={"text": line.text}, timeout=60)
            r.raise_for_status()
            log(f"tts first audio {time.monotonic() - t:.3f}s: {line.text[:40]!r} (whole)")
            import io
            import wave
            with wave.open(io.BytesIO(r.content), "rb") as w:
                sr, ch = w.getframerate(), w.getnchannels()
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1).astype(np.int16)
            x = x.astype(np.float32) / 32768.0
            rate = line.sink.ref_rate
            return (np.clip(x if sr == rate else soxr.resample(x, sr, rate), -1, 1) * 32767).astype(np.int16)
        except Exception as e:
            log("tts failed:", e)
            return None

    def _render_stream(self, line: Line) -> bool:
        """Stream one line from the engine into `line`, handing it to the play loop at
        the first piece. False if nothing was handed over (the caller may fall back)."""
        queued = False
        try:
            with requests.post(f"{ENGINE}/speak_stream", json={"text": line.text},
                               stream=True, timeout=(2, 60)) as r:
                if r.status_code == 404:
                    log("engine has no /speak_stream; rendering whole sentences")
                    self.stream = False
                    return False
                r.raise_for_status()
                sr = int(r.headers.get("X-Sample-Rate") or 24000)
                rate = line.sink.ref_rate
                rs = None if sr == rate else soxr.ResampleStream(sr, rate, 1, dtype="float32")
                odd = b""
                for b in r.iter_content(chunk_size=None):
                    if line.gen != self.gen:
                        return queued         # stopped: hang up, the engine cancels
                    b = odd + b
                    b, odd = b[:len(b) - len(b) % 2], b[len(b) - len(b) % 2:]
                    if not b:
                        continue
                    x = np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0
                    line.add(x if rs is None else rs.resample_chunk(x))
                    if not queued and len(line.pcm):
                        self.rendered.put(line)
                        queued = True
                end = np.zeros(0, dtype=np.float32)
                if rs is not None:
                    line.add(rs.resample_chunk(end, last=True))
                log(f"tts first audio {r.headers.get('X-First-Audio', '?')}s: {line.text[:40]!r}")
        except Exception as e:
            log("tts stream failed:", e)
        finally:
            line.done = True
        return queued

    def _render_loop(self):
        while True:
            gen, text, sink, msg = self.lines.get()
            if gen != self.gen:
                continue
            line = Line(gen, text, sink, msg)
            if self.stream and (self._render_stream(line) or line.gen != self.gen):
                continue
            line.done = False
            pcm = self._render(line)
            if gen != self.gen:
                continue
            if pcm is not None:
                line.pcm, line.done = pcm, True
                self.rendered.put(line)
            else:
                if msg is not None:
                    with self.msg_lock:
                        msg.failed += 1
                self._line_done(line)         # the engine failed this sentence: skip it

    def _take_rewind(self, rate: int) -> np.ndarray:
        """The audio to replay after a pause: the tail of what we handed the speaker."""
        k = min(int(self.rewind_s * rate), len(self.hist))
        self.rewind_s = 0.0
        back, self.hist = self.hist[len(self.hist) - k:], self.hist[:len(self.hist) - k]
        return back

    def _hold_for_user(self, line: Line):
        """Wait before a message's first sentence while the user is talking into the Mac mic, up
        to HOLD_MAX_S (then that segment holds no more lines). Not for later
        sentences of a message already playing, or for the resume nudge. A stop ends the wait."""
        voice = self.voice
        if (voice is None or line.msg is None or self.stream_msg is line.msg
                or not voice.holds()):
            return
        t0 = self.clock()
        seg, why = voice.seg, "segment closed"
        self.holding = True
        try:
            while line.gen == self.gen and voice.holds():
                if self.clock() - t0 >= HOLD_MAX_S:
                    voice.released, why = voice.seg, "cap"
                    break
                time.sleep(0.02)
            else:
                if voice.open and voice.seg == seg and voice.released == seg:
                    why = "turn emitted"
        finally:
            self.holding = False
        log(f"held a line {self.clock() - t0:.1f} s while the user was talking ({why}): {line.text[:40]!r}")

    def _play_loop(self):
        while True:
            line = self.rendered.get()
            gen = line.gen
            if gen != self.gen:
                continue
            sink = line.sink or self.sink
            rate = sink.ref_rate
            self._hold_for_user(line)
            if line.gen != self.gen:
                continue
            self.cur_text, self.cur_sink = line.text, sink
            if line.msg is not None and self.stream_msg is not line.msg:
                self.stream_msg = line.msg
            step = int(rate * 0.02)                       # 20 ms writes
            hist_n = int(rate * (LEAD_S + REWIND_S + 0.25))
            if self.hist_gen != gen or self.hist_sink is not sink:   # nothing from before a stop
                self.hist, self.hist_gen, self.hist_sink = np.zeros(0, dtype=np.int16), gen, sink
            i = 0
            replay = np.zeros(0, dtype=np.int16)          # rewound audio, played before line.pcm[i:]
            if self.play_until < time.time():
                self.play_until = time.time()
            self.playing = True
            while gen == self.gen and (len(replay) or self.rewind_s or i < len(line.pcm) or not line.done):
                if self.paused:
                    time.sleep(0.01)
                    if self.play_until < time.time():
                        self.play_until = time.time()
                    continue
                if self.rewind_s:
                    replay = np.concatenate([self._take_rewind(rate), replay])
                if not len(replay) and i >= len(line.pcm):  # streaming: next piece not here yet
                    time.sleep(0.005)
                    if self.play_until < time.time():     # speaker ran dry; pace from now
                        self.play_until = time.time()
                    continue
                ahead = self.play_until - time.time()
                if ahead > LEAD_S:
                    time.sleep(ahead - LEAD_S)
                    continue
                if len(replay):
                    chunk, replay = replay[:step], replay[step:]
                else:
                    chunk = line.pcm[i:i + step]
                    i += len(chunk)
                sink.play(chunk.tobytes())
                self.play_until += len(chunk) / rate
                self.hist = np.concatenate([self.hist, chunk])[-hist_n:]
            self.playing = False
            if gen == self.gen:
                self._line_done(line)
            if self.rewind_s and not self.paused and gen == self.gen:
                self._nudge()                             # a resume raced our exit


class Barge:
    """Stage 1 of barge-in for one VAD segment: when their voice should pause the reply.

    count() adds a frame's voice only while a reply is audible (Mouth.sounding) and starts over
    when the agent goes quiet, so voice from before a reply began never counts. step() says
    "voice" once BARGE_IN_S of it has been heard and the reply can still be paused."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.voice_s = 0.0              # their voice while a reply was audible: what commits

    def count(self, voiced, sounding, speaking, held):
        if not speaking and not held:   # the agent is quiet: nothing carries into the next reply
            self.reset()
            return
        if sounding and voiced:
            self.voice_s += FRAME / SR

    def step(self, can_barge):
        """The reason to pause now, or None. `can_barge`: a reply plays on the Mac, nothing is
        committed or paused yet."""
        if can_barge and self.voice_s >= BARGE_IN_S:
            return "voice"
        return None


class Control(BaseHTTPRequestHandler):
    mouth: Mouth = None
    audio: Audio = None
    voice: UserVoice = None

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _local(self) -> bool:
        """Only Larmor's MCP server calls this. Refuse anything a browser sends."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if self.headers.get("Origin") or self.headers.get("Sec-Fetch-Site") or host not in ("127.0.0.1", "localhost"):
            self._send({"error": "local programs only"}, 403)
            return False
        return True

    def do_GET(self):
        if not self._local():
            return
        if self.path == "/state":
            v = self.voice
            voice = None if v is None else (v.open, v.since if v.open else None)
            self._send(lc.state_response(self.mouth.speaking, self.mouth.lines.qsize(), paused(),
                                         self.audio.state, voice))
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if not self._local():
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/say":
            if paused():
                self._send(lc.say_refused(lc.SAY_PAUSED))
                return
            if not self.audio.up:
                self._send(lc.say_refused(lc.SAY_LOADING))
                return
            msg_id = body.get("msg_id")
            try:
                msg_id = lc.check_id(msg_id) if msg_id is not None else None
            except lc.ContractError:
                msg_id = None
            self.mouth.say(body.get("text", ""), msg_id=msg_id, meta=body.get("meta"))
            self._send(lc.say_queued(self.mouth.lines.qsize()))
        elif self.path == "/stop":
            self._send(lc.stop_response(self.mouth.stop()))
        else:
            self._send({"error": "not found"}, 404)


def hold_released(audio, mouth, alive=parent_alive) -> bool:
    """While voice is paused: stop talking, close larmor_audio so no mic or speaker unit is
    held, then wait. Reopens the audio once the pause is over. False if our parent went away."""
    if not paused():
        return True
    mouth.stop()
    audio.stop("paused")
    log("paused by the user: microphone released, playback stopped")
    last = time.time()
    while paused():
        time.sleep(0.04)
        if time.time() - last > 2:
            last = time.time()
            if not alive():
                log("parent gone, exiting")
                return False
    audio.state = "starting"            # /say answers "loading" until the mic is back
    for attempt in range(3):
        try:
            audio.start()
            break
        except RuntimeError as e:
            log(f"resume: reopening the mic failed ({e})")
            if attempt == 2:
                raise
            time.sleep(1)
    log(f"resumed: mic reopened ({audio.mic_rate} Hz, speaker {audio.ref_rate} Hz)")
    return True


def main():
    try:
        requests.post(f"{ENGINE}/warm", timeout=2)
    except Exception:
        pass
    audio = Audio()
    if not paused():
        audio.start()
    voice = UserVoice()
    mouth = Mouth(audio, BASE, voice)
    Control.mouth, Control.audio, Control.voice = mouth, audio, voice
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Control)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    INFO.parent.mkdir(exist_ok=True)
    INFO.write_text(json.dumps({"port": srv.server_address[1], "pid": os.getpid()}))
    log(f"up: mic {audio.mic_rate} Hz, speaker {audio.ref_rate} Hz, control :{srv.server_address[1]}"
        + ("" if audio.up else " (paused: mic not opened)"))

    vad, turn = Vad(VAD_MODEL), SmartTurn()
    pre, pre_n = [], int(PRE_ROLL_S * SR / FRAME)
    speech, in_speech, silent_s, Larmor_s, next_check = [], False, 0.0, 0.0, CHECK_AFTER_S
    barged = False
    held = False                       # playback paused on their voice, stop not yet committed
    probe = None                       # transcript of a paused blip: backchannel or interruption?
    fs = FRAME / SR
    buf = np.zeros(0, dtype=np.float32)
    last_check = time.time()
    barge = Barge()

    def emit_turn(text, audio_, wall_end, interrupted):
        """True when the turn went out."""
        if text and not paused():
            voice.release()                          # a reply to this turn must not wait on the segment
            emit({"type": "turn", "channel": "mic", "text": text, "is_final": True,
                  "is_turn_end": True, "wall_clock": wall_end, "aec": True,
                  "interrupted_agent": interrupted, "dur_s": round(len(audio_) / SR, 2)})
            log(f"turn ({len(audio_)/SR:.1f}s{', barge-in' if interrupted else ''}): {text}")
            return True
        return False

    cand = None   # {"res": {...}, "th", "audio"} while its STT runs

    def start_candidate(audio_):
        """Transcribe a candidate turn on its own thread, so nothing slow runs on the audio loop."""
        res = {"text": None}
        def run():
            res["text"] = transcribe(audio_)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return {"res": res, "th": th, "audio": audio_}

    def finish_candidate(c, interrupted):
        emit_turn(c["res"]["text"] or "", c["audio"], time.time(), interrupted)

    def commit(why):
        nonlocal barged, held
        barged, held = True, False
        mouth.stop()
        log(f"barge-in: stopped speaking ({why})")
        emit({"type": "bargein", "channel": "mic", "wall_clock": time.time()})

    def let_go(why):
        nonlocal held
        held = False
        mouth.resume()
        log(f"barge-in: resumed ({why})")

    try:
        while True:
            if paused():
                if not hold_released(audio, mouth):
                    return
                in_speech, speech, pre, buf = False, [], [], np.zeros(0, dtype=np.float32)
                held = barged = False
                cand = probe = None
                voice.set(False)
                barge.reset()
                vad.reset()
            for chunk in audio.frames():
                if time.time() - last_check > 2:
                    last_check = time.time()
                    if not parent_alive():
                        log("parent gone, exiting")
                        return
                if paused():                          # release the mic; hold above
                    break
                buf = np.concatenate([buf, chunk])
                while len(buf) >= FRAME:
                    fr, buf = buf[:FRAME], buf[FRAME:]
                    voice.set(in_speech)         # queued lines wait while a segment is open
                    p = vad(fr)
                    if not in_speech:
                        pre.append(fr)
                        if len(pre) > pre_n:
                            pre.pop(0)
                        if held:                      # safety: never stay paused with no speech
                            let_go("no speech")
                        if p >= START_P:
                            in_speech, speech, pre = True, list(pre), []
                            silent_s, Larmor_s, next_check, barged = 0.0, 0.0, CHECK_AFTER_S, False
                            probe = None
                            barge.reset()
                        continue
                    speech.append(fr)
                    if p >= END_P:
                        Larmor_s += fs
                        silent_s, next_check = 0.0, CHECK_AFTER_S
                    else:
                        silent_s += fs
                    # barge-in, stage 1: their voice while a reply is audible -> pause (Barge).
                    barge.count(p >= END_P, mouth.sounding, mouth.speaking, held)
                    can_barge = not barged and not held and mouth.speaking and not mouth.holding
                    why = barge.step(can_barge)
                    if why:
                        held = True
                        mouth.pause()
                        log(f"barge-in: paused ({why})")
                    # stage 2: still going -> it's a real interruption.
                    if held and barge.voice_s >= COMMIT_S:
                        commit(f"{barge.voice_s:.1f}s of speech")
                        probe = None
                    # or they stopped short: was that a word that matters?
                    if held and probe is None and silent_s >= PROBE_AFTER_S:
                        probe = start_candidate(np.concatenate(speech))
                    if probe is not None and silent_s == 0.0:
                        probe = None                  # talking again; COMMIT_S will decide
                    if probe is not None and not probe["th"].is_alive():
                        text = probe["res"]["text"] or ""
                        probe = None
                        if is_backchannel(text):
                            let_go(f"{text!r} is a backchannel")
                            in_speech, speech = False, []
                            vad.reset()
                            continue
                        commit(f"{text!r}")
                        emit_turn(text, np.concatenate(speech), time.time(), True)
                        in_speech, speech = False, []
                        vad.reset()
                        continue
                    if held:
                        continue                      # undecided: no turn logic until it is
                    if cand is not None and silent_s == 0.0:
                        log("kept talking -> candidate dropped")
                        cand = None
                    if cand is not None and not cand["th"].is_alive():
                        text = cand["res"]["text"] or ""
                        if text and ends_mid_thought(text) and silent_s < MAX_PAUSE_S:
                            log(f"pause {silent_s:.1f}s, text ends mid-thought ({text[-30:]!r}) -> waiting")
                            cand = None
                        else:
                            finish_candidate(cand, barged)
                            cand = None
                            in_speech, speech = False, []
                            vad.reset()
                            continue
                    if cand is not None:
                        continue                      # its transcript is still coming back
                    dur = len(speech) * fs
                    hard = dur >= MAX_TURN_S or silent_s >= MAX_PAUSE_S
                    done = hard
                    checking = silent_s >= next_check
                    if not done and checking and Larmor_s >= MIN_SPEECH_S:
                        p_done = turn.p_complete(np.concatenate(speech))
                        need = done_threshold(silent_s)
                        done = p_done >= need
                        next_check = silent_s + RECHECK_EVERY_S
                        log(f"pause {silent_s:.1f}s, "
                            f"P(done)={p_done:.2f} (need {need:.2f}) -> {'checking text' if done else 'waiting'}")
                    if done:
                        if Larmor_s < MIN_SPEECH_S:
                            if held:
                                let_go("too short to be speech")
                            in_speech, speech = False, []
                            vad.reset()
                            continue
                        cand = start_candidate(np.concatenate(speech))
                        if hard:                      # no second-guessing at the hard caps
                            cand["th"].join()
                            finish_candidate(cand, barged)
                            cand = None
                            in_speech, speech = False, []
                            vad.reset()
            else:
                log("larmor_audio exited, stopping")   # not a pause: same as before, the ear ends
                return
    finally:
        audio.close()
        remove_info_if_ours()


def remove_info_if_ours():
    """Unlink ear.json only when it names this process (a stale second ear must not delete the live one's)."""
    try:
        if json.loads(INFO.read_text()).get("pid") == os.getpid():
            INFO.unlink()
    except (OSError, ValueError, AttributeError):
        pass


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    try:
        main()
    except KeyboardInterrupt:
        pass
