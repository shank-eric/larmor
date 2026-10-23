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

Control (HTTP on 127.0.0.1, port written to ~/.larmor/ear.json):
    POST /say  {"text": "..."}   queue a line (refused while paused or while the mic reopens)
    POST /stop                   stop talking now, drop anything queued
    GET  /state                  {"speaking": bool, "queued": n, "paused": bool,
                                  "audio": "starting"|"up"|"paused"}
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
from typing import Optional, Protocol
from urllib.parse import parse_qs, urlsplit

import numpy as np
import onnxruntime as ort
import requests
import soxr

from smart_turn import SmartTurn

SR = 16000
FRAME = 512                       # Silero v5 frame at 16 kHz (32 ms)
CTX = 64                          # v5 wants the previous 64 samples prepended
HERE = Path(__file__).resolve().parent
VAD_MODEL = os.getenv("LARMOR_VAD_MODEL", str(HERE / "models" / "silero_vad.onnx"))
AUDIO_BIN = os.getenv("LARMOR_AUDIO_BIN", str(HERE / "native" / "larmor_audio"))
ENGINE = os.getenv("LARMOR_ENGINE_URL", "http://127.0.0.1:8160")   # engine/larmor_engine.py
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
BARGE_IN_S = float(os.getenv("LARMOR_BARGE_IN_S", "0.25"))  # user speech while we talk -> pause
COMMIT_S = float(os.getenv("LARMOR_BARGE_COMMIT_S", "0.9"))  # this much voice -> stop for good
PROBE_AFTER_S = 0.30              # a paused blip that's gone quiet this long gets transcribed
REWIND_S = 0.30                   # resume a little before the pause point
BACKCHANNEL = {"mm", "mmm", "hmm", "mhm", "mm-hmm", "mmhmm", "uh-huh", "uh", "um", "yeah", "yes",
               "yep", "ok", "okay", "right", "sure", "cool", "nice", "got it", "i see", "sorry",
               "ah", "oh", "huh", "hm", "aha", "great", "alright", "all right"}
LEAD_S = float(os.getenv("LARMOR_LEAD_S", "0.50"))  # how far ahead of the speaker we feed playback
STREAM = os.getenv("LARMOR_TTS_STREAM", "1") != "0"   # 0: wait for whole sentences, as before

PARENT = int(os.getenv("LARMOR_PARENT_PID", "0"))
SENT = re.compile(r"(?<=[.!?…])\s+")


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


class Sink(Protocol):
    """Where Mouth sends 16-bit PCM. Audio (the VPIO helper) is one; the phone's
    sink (Agent B) is the other. Mouth only needs these three members."""

    ref_rate: Optional[int]             # sample rate the sink plays at; None until known

    def play(self, pcm_i16: bytes) -> None: ...

    def flush(self) -> None: ...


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
    """One sentence's audio at the speaker rate. The render loop appends to it as the
    engine streams pieces; the play loop reads it while it grows."""

    def __init__(self, gen: int, text: str):
        self.gen, self.text = gen, text
        self.pcm = np.zeros(0, dtype=np.int16)
        self.done = False

    def add(self, y: np.ndarray):
        if len(y):
            self.pcm = np.concatenate([self.pcm, (np.clip(y, -1, 1) * 32767).astype(np.int16)])


class Mouth:
    """Renders sentences with the engine and feeds them to the speaker as the audio
    streams in, one sentence ahead, paced to real time so a flush loses almost nothing."""

    def __init__(self, audio: Audio):
        self.audio = audio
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
        threading.Thread(target=self._render_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    @property
    def speaking(self) -> bool:
        return (self.paused or self.playing or time.time() < self.play_until or self.rewind_s > 0
                or not self.lines.empty() or not self.rendered.empty())

    def pause(self):
        """Silence now, keep our place. The ring held up to LEAD_S of unplayed audio;
        the play loop replays that much plus REWIND_S when it resumes."""
        if self.paused:
            return
        self.paused = True
        self.rewind_s = max(0.0, self.play_until - time.time()) + REWIND_S
        self.audio.flush()
        self.play_until = time.time()

    def resume(self):
        self.paused = False
        if self.rewind_s and not self.playing:
            self._nudge()

    def _nudge(self):
        """The last sentence was all handed over before the pause: wake the idle play loop
        with an empty line so it replays the tail (a no-op if a real line beats it)."""
        nudge = Line(self.gen, self.cur_text)
        nudge.done = True
        try:
            self.rendered.put_nowait(nudge)
        except queue.Full:
            pass                        # a line is waiting; it replays the tail first

    def say(self, text: str):
        for s in SENT.split(text.strip()):
            if s.strip():
                self.lines.put((self.gen, s.strip()))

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
        self.audio.flush()
        self.play_until = time.time()
        return was

    def _render(self, text: str) -> np.ndarray | None:
        try:
            r = requests.post(f"{ENGINE}/speak", json={"text": text}, timeout=60)
            r.raise_for_status()
            import io
            import wave
            with wave.open(io.BytesIO(r.content), "rb") as w:
                sr, ch = w.getframerate(), w.getnchannels()
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1).astype(np.int16)
            y = soxr.resample(x.astype(np.float32) / 32768.0, sr, self.audio.ref_rate)
            return (np.clip(y, -1, 1) * 32767).astype(np.int16)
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
                rs = soxr.ResampleStream(sr, self.audio.ref_rate, 1, dtype="float32")
                odd = b""
                for b in r.iter_content(chunk_size=None):
                    if line.gen != self.gen:
                        return queued         # stopped: hang up, the engine cancels
                    b = odd + b
                    b, odd = b[:len(b) - len(b) % 2], b[len(b) - len(b) % 2:]
                    if not b:
                        continue
                    line.add(rs.resample_chunk(np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0))
                    if not queued and len(line.pcm):
                        self.rendered.put(line)
                        queued = True
                line.add(rs.resample_chunk(np.zeros(0, dtype=np.float32), last=True))
                log(f"tts first audio {r.headers.get('X-First-Audio', '?')}s: {line.text[:40]!r}")
        except Exception as e:
            log("tts stream failed:", e)
        finally:
            line.done = True
        return queued

    def _render_loop(self):
        while True:
            gen, text = self.lines.get()
            if gen != self.gen:
                continue
            line = Line(gen, text)
            if self.stream and (self._render_stream(line) or line.gen != self.gen):
                continue
            pcm = self._render(text)
            if pcm is not None and gen == self.gen:
                line.pcm, line.done = pcm, True
                self.rendered.put(line)

    def _take_rewind(self, rate: int) -> np.ndarray:
        """The audio to replay after a pause: the tail of what we handed the speaker."""
        k = min(int(self.rewind_s * rate), len(self.hist))
        self.rewind_s = 0.0
        back, self.hist = self.hist[len(self.hist) - k:], self.hist[:len(self.hist) - k]
        return back

    def _play_loop(self):
        while True:
            line = self.rendered.get()
            gen = line.gen
            if gen != self.gen:
                continue
            rate = self.audio.ref_rate
            self.cur_text = line.text
            step = int(rate * 0.02)                       # 20 ms writes
            hist_n = int(rate * (LEAD_S + REWIND_S + 0.25))
            if self.hist_gen != gen:                      # nothing from before a stop gets replayed
                self.hist, self.hist_gen = np.zeros(0, dtype=np.int16), gen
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
                self.audio.play(chunk.tobytes())
                self.play_until += len(chunk) / rate
                self.hist = np.concatenate([self.hist, chunk])[-hist_n:]
            self.playing = False
            if self.rewind_s and not self.paused and gen == self.gen:
                self._nudge()                             # a resume raced our exit


def phone_speech(pcm: bytes, vad) -> tuple:
    """Gate one phone press with the VAD. Returns (audio, speech_s): the float32 audio
    trimmed to the speech (with the usual pre-roll and a short tail) and the seconds of
    speech in it. Same hysteresis as the mic path. The caller owns the VAD (reset here)."""
    x = np.frombuffer(pcm[:len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768.0
    if len(x) % FRAME:
        x = np.concatenate([x, np.zeros(FRAME - len(x) % FRAME, dtype=np.float32)])
    vad.reset()
    first = last = None
    in_speech, speech_frames = False, 0
    for i in range(len(x) // FRAME):
        p = vad(x[i * FRAME:(i + 1) * FRAME])
        if not in_speech:
            if p >= START_P:
                in_speech, first, last = True, i, i
        elif p >= END_P:
            speech_frames += 1
            last = i
    if first is None:
        return np.zeros(0, dtype=np.float32), 0.0
    lo = max(0, first - int(PRE_ROLL_S * SR / FRAME)) * FRAME
    hi = min(len(x) // FRAME, last + 1 + int(CHECK_AFTER_S * SR / FRAME)) * FRAME
    return x[lo:hi], speech_frames * FRAME / SR


class Control(BaseHTTPRequestHandler):
    mouth: Mouth = None
    audio: Audio = None
    vad = None                          # the phone path's own Silero (made on first press)
    vad_lock = threading.Lock()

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
            self._send({"speaking": self.mouth.speaking, "queued": self.mouth.lines.qsize(),
                        "paused": paused(), "audio": self.audio.state})
        else:
            self._send({"error": "not found"}, 404)

    def _handle_inject(self):
        """POST /inject?interrupt=0|1: a phone press. Body is raw 16 kHz int16 PCM with an
        X-Phone-Turn-Id header; reply is {ok, text, dropped} (shape in phone_contracts.py).
        The VAD gates it like a mic turn, then it becomes a channel "phone" turn."""
        url = urlsplit(self.path)
        interrupt = parse_qs(url.query).get("interrupt", ["0"])[0] == "1"
        n = int(self.headers.get("Content-Length") or 0)
        if n > int(MAX_TURN_S * SR) * 2 + 65536:
            self._send({"error": "too long"}, 413)
            return
        pcm = self.rfile.read(n)
        turn_id = self.headers.get("X-Phone-Turn-Id") or ""

        def reply(ok=False, text="", dropped=None):
            self._send({"ok": ok, "text": text, "dropped": dropped})

        if paused():
            reply(dropped="paused")
            return
        try:
            engine = requests.get(f"{ENGINE}/health", timeout=1).json().get("state", "ready")
        except Exception:
            engine = "ready"            # it won't say: let transcribe report what's wrong
        if self.audio.state == "starting" or engine in ("loading", "downloading"):
            reply(dropped="loading")
            return
        with self.vad_lock:
            if self.vad is None:
                Control.vad = Vad(VAD_MODEL)
            audio_, speech_s = phone_speech(pcm, self.vad)
        if speech_s < MIN_SPEECH_S:
            log(f"phone press dropped: {speech_s:.2f}s of speech")
            reply(dropped="too_short")
            return
        # Pressing while Claude talks: stop it (the same call the mic's barge-in commits with).
        interrupted = bool(self.mouth.speaking or interrupt)
        if interrupted:
            self.mouth.stop()
        text = transcribe(audio_)
        if paused():
            reply(dropped="paused")
            return
        if not text:
            reply(dropped="too_short")
            return
        emit({"type": "turn", "channel": "phone", "text": text, "is_final": True,
              "is_turn_end": True, "wall_clock": time.time(), "aec": False,
              "interrupted_agent": interrupted, "dur_s": round(len(audio_) / SR, 2),
              "turn_id": turn_id})
        log(f"phone turn ({len(audio_)/SR:.1f}s{', barge-in' if interrupted else ''}): {text}")
        reply(ok=True, text=text)

    def do_POST(self):
        if not self._local():
            return
        if self.path.split("?", 1)[0] == "/inject":     # raw PCM body, so before the JSON parse
            self._handle_inject()
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/say":
            if paused():
                self._send({"ok": False, "paused": True, "queued": 0})
                return
            if not self.audio.up:
                self._send({"ok": False, "loading": True, "queued": 0})
                return
            self.mouth.say(body.get("text", ""))
            self._send({"ok": True, "queued": self.mouth.lines.qsize()})
        elif self.path == "/stop":
            self._send({"ok": True, "was_speaking": self.mouth.stop()})
        else:
            self._send({"error": "not found"}, 404)


def main():
    try:
        requests.post(f"{ENGINE}/warm", timeout=2)   
    except Exception:
        pass
    audio = Audio()
    if not paused():
        audio.start()
    mouth = Mouth(audio)
    Control.mouth, Control.audio = mouth, audio
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Control)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    INFO.parent.mkdir(exist_ok=True)
    INFO.write_text(json.dumps({"port": srv.server_address[1], "pid": os.getpid()}))
    log(f"up: mic {audio.mic_rate} Hz, speaker {audio.ref_rate} Hz, control :{srv.server_address[1]}"
        + ("" if audio.up else " (paused: mic not opened)"))

    def hold_while_paused() -> bool:
        """The user paused voice: stop talking and stop larmor_audio, so no mic or speaker
        unit is held, then wait. Reopens it on resume. False if our parent went away."""
        mouth.stop()
        audio.stop("paused")
        log("paused by the user: microphone released, playback stopped")
        last = time.time()
        while paused():
            time.sleep(0.04)
            if time.time() - last > 2:
                last = time.time()
                if not parent_alive():
                    log("parent gone, exiting")
                    return False
        audio.state = "starting"        # /say answers "loading" until the mic is back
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

    vad, turn = Vad(VAD_MODEL), SmartTurn()
    pre, pre_n = [], int(PRE_ROLL_S * SR / FRAME)
    speech, in_speech, silent_s, Larmor_s, next_check = [], False, 0.0, 0.0, CHECK_AFTER_S
    barged = False
    held = False                       # playback paused on their voice, stop not yet committed
    probe = None                       # transcript of a paused blip: backchannel or interruption?
    fs = FRAME / SR
    buf = np.zeros(0, dtype=np.float32)
    last_check = time.time()

    def emit_turn(text, audio_, wall_end, interrupted):
        if text and not paused():
            emit({"type": "turn", "channel": "mic", "text": text, "is_final": True,
                  "is_turn_end": True, "wall_clock": wall_end, "aec": True,
                  "interrupted_agent": interrupted, "dur_s": round(len(audio_) / SR, 2)})
            log(f"turn ({len(audio_)/SR:.1f}s{', barge-in' if interrupted else ''}): {text}")

    cand = None   # {"res": {...}, "n": frames at decision, "barged": bool} while its STT runs

    def start_candidate(audio_):
        res = {"text": None}
        def run():
            res["text"] = transcribe(audio_)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return {"res": res, "th": th, "audio": audio_}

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
                if not hold_while_paused():
                    return
                in_speech, speech, pre, buf = False, [], [], np.zeros(0, dtype=np.float32)
                held = barged = False
                cand = probe = None
                vad.reset()
            for chunk in audio.frames():
                if time.time() - last_check > 2:
                    last_check = time.time()
                    if not parent_alive():
                        log("parent gone, exiting")
                        return
                if paused():                          # release the mic; hold below
                    break
                buf = np.concatenate([buf, chunk])
                while len(buf) >= FRAME:
                    fr, buf = buf[:FRAME], buf[FRAME:]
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
                        continue
                    speech.append(fr)
                    if p >= END_P:
                        Larmor_s += fs
                        silent_s, next_check = 0.0, CHECK_AFTER_S
                    else:
                        silent_s += fs
                    # barge-in, stage 1: their voice while we talk -> pause at once.
                    if not barged and not held and Larmor_s >= BARGE_IN_S and mouth.speaking:
                        held = True
                        mouth.pause()
                        log("barge-in: paused")
                    # stage 2: still going -> it's a real interruption.
                    if held and Larmor_s >= COMMIT_S:
                        commit(f"{Larmor_s:.1f}s of speech")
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
                            emit_turn(text, cand["audio"], time.time(), barged)
                            cand = None
                            in_speech, speech = False, []
                            vad.reset()
                            continue
                    if cand is not None:
                        continue                      # its transcript is still coming back
                    dur = len(speech) * fs
                    hard = dur >= MAX_TURN_S or silent_s >= MAX_PAUSE_S
                    done = hard
                    if not done and silent_s >= next_check and Larmor_s >= MIN_SPEECH_S:
                        pc = turn.p_complete(np.concatenate(speech))
                        need = done_threshold(silent_s)
                        done = pc >= need
                        next_check = silent_s + RECHECK_EVERY_S
                        log(f"pause {silent_s:.1f}s, P(done)={pc:.2f} (need {need:.2f}) -> "
                            f"{'checking text' if done else 'waiting'}")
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
                            emit_turn(cand["res"]["text"] or "", cand["audio"], time.time(), barged)
                            cand = None
                            in_speech, speech = False, []
                            vad.reset()
            else:
                log("larmor_audio exited, stopping")   # not a pause: same as before, the ear ends
                return
    finally:
        audio.close()
        try:
            INFO.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    try:
        main()
    except KeyboardInterrupt:
        pass
