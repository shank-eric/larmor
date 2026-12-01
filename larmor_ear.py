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

Phone (larmor_phone.py, when paired): replies go where the question came from. After a
phone turn they stream to the phone bridge's local sink instead of the speaker; after a
Mac-mic turn, back to the Mac. Away mode (~/.larmor/away) sends all of them to the phone
and releases the Mac audio the way pause does, without pausing. Each message's 24 kHz
audio is cached in ~/.larmor/spoken/ and its status appended to spoken.jsonl. See Router.

Speaker log (speaker_log.py): it starts only when the gate mode is on or away (LARMOR_SPEAKER_GATE
or ~/.larmor/speaker-gate.json) or LARMOR_SPEAKER_LOG=1 forces it; otherwise no model is loaded and
nothing is embedded. Turning the gate on from off needs a voice restart. When it runs, each Mac-mic
turn is embedded in the background and logged to ~/.larmor/speaker.jsonl, for building a voiceprint
later; with the gate off (forced by LARMOR_SPEAKER_LOG=1) that is log only: no turn is
dropped or delayed. LARMOR_SPEAKER_LOG=0 turns it off. LARMOR_SPEAKER_GATE=on|away (or
~/.larmor/speaker-gate.json) makes the speaker gate drop Mac-mic turns that aren't the user's voice,
and makes barge-in check the voice against the voiceprint before pausing a reply (see Barge).
With the gate on, a segment is also scored in windows (speaker_log.TurnWindows): a long turn that mixes
the user with a TV is split and only the user's stretches are transcribed, and a run of other voices
counts as a pause for turn end, so a TV that never goes quiet can't hold a turn open. The windows are
also clustered into speakers, so a TV voice whose single windows score like the user is still cut.
The voices cut that way also build a running "other voices" print (speaker_log.OtherPrint, kept for
days in ~/.larmor/other-print.json, mode 600), and a cluster that isn't clearly closer to the voiceprint than to it is cut too, as is a
barge-in that sounds like it (`other_print`: "shadow" by default only logs what it would cut).

Control (HTTP on 127.0.0.1, port written to ~/.larmor/ear.json):
    POST /say  {"text": "...", "msg_id": "...", "meta": {wall, session_id, project}}
                                 queue a line (refused while paused or while the mic reopens,
                                 and in Away mode while no phone is connected)
    POST /stop                   stop talking now, drop anything queued
    GET  /state                  {"speaking": bool, "queued": n, "paused": bool,
                                  "audio": "starting"|"up"|"paused"|"away",
                                  "route": "mac"|"phone", "away": bool, "phone": bool}
"""
import asyncio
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

import phone_contracts
import phone_contracts as pc
import speaker_log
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


def other_run_counts(other_s: float, pc, floor_s: float, judged: bool = False) -> bool:
    """Does a run of other voices (other_s long, floor_s the shortest that counts) count as a pause,
    to end the turn on or to release a held reply? `pc`: Smart Turn's last P(done) on the user's own
    words in this run, None before it has judged. Not while it says they stop mid-sentence, short of
    MAX_OTHER_S. `judged`: the user has spoken in this segment and Smart Turn will judge the run, so
    a run it hasn't judged yet (pc None) waits for it, also short of MAX_OTHER_S. Without user words
    (TV alone, or nothing judging) it counts at the floor as before."""
    if other_s < floor_s:
        return False
    if other_s >= MAX_OTHER_S:
        return True
    return pc >= OTHER_MID_P if pc is not None else not judged


TRAILING = set("""uh um umm hmm er ah and or but so the a an of to with for like because
that which who is are was were if then in on at as my our your their this these we i
you it its from about into than also just very really actually basically""".split())


def ends_mid_thought(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and (words[-1] in TRAILING or text.rstrip().endswith((",", "-", "…")))
RECHECK_EVERY_S = 0.40
MAX_PAUSE_S = 2.5
# A run of other voices (speaker windows) counts as a pause, so a TV that never goes quiet can't hold
# a turn open. But the same windows score the user's own voice as "other" whenever it dips under the
# threshold or lands in a cluster closer to the other print, and that run then ended his turn (and
# let a queued reply start) in the middle of a sentence. Smart Turn already judges the user's own
# words during the run (kept_audio): while it says they stop mid-sentence (under OTHER_MID_P), the
# run neither ends the turn at MAX_PAUSE_S nor releases a held reply, until MAX_OTHER_S.
OTHER_MID_P = 0.20
MAX_OTHER_S = 8.0
# Barge-in is two-stage. Stopping for good on any 0.25 s of voice meant a "mm-hmm",
# a "sorry" or someone else in the room cut the agent off. So 0.25 s of voice only
# PAUSES playback, which still feels instant; the stop is committed when the user
# keeps talking (COMMIT_S) or their words turn out to be a real interruption. A
# backchannel or no words at all resumes the sentence from just before the pause.
# No matching against our own words: echo is the echo canceller's job.
# Both stages count only voice heard while a reply is audible (Mouth.sounding), so speech
# already going when a reply starts (a TV, say) can't stop it before its first word. With
# the speaker gate on, stage 1 also waits for a speaker check (see Barge).
BARGE_IN_S = float(os.getenv("LARMOR_BARGE_IN_S", "0.25"))  # user speech while we talk -> pause
COMMIT_S = float(os.getenv("LARMOR_BARGE_COMMIT_S", "0.9"))  # this much voice -> stop for good
PROBE_AFTER_S = 0.30              # a paused blip that's gone quiet this long gets transcribed
REWIND_S = 0.30                   # resume a little before the pause point
# A queued line waits to start while the user's Mac-mic segment is open (UserVoice), at most
# this long, so a TV that never pauses can't hold a line forever. Once per segment. With no
# speaker windows (the gate off) nothing releases a TV early, so the cap is shorter.
HOLD_MAX_S = 20.0
HOLD_NO_WINDOWS_S = 8.0
BACKCHANNEL = {"mm", "mmm", "hmm", "mhm", "mm-hmm", "mmhmm", "uh-huh", "uh", "um", "yeah", "yes",
               "yep", "ok", "okay", "right", "sure", "cool", "nice", "got it", "i see", "sorry",
               "ah", "oh", "huh", "hm", "aha", "great", "alright", "all right"}
LEAD_S = float(os.getenv("LARMOR_LEAD_S", "0.50"))  # how far ahead of the speaker we feed playback
STREAM = os.getenv("LARMOR_TTS_STREAM", "1") != "0"   # 0: wait for whole sentences, as before

PARENT = int(os.getenv("LARMOR_PARENT_PID", "0"))
SENT = re.compile(r"(?<=[.!?…])\s+")

# Phone. BASE is the Larmor home for route, away, spoken.jsonl and the audio cache
# (None means ~/.larmor). The Mac mic hears the user talking into the phone and the
# phone's speaker, with no echo-cancellation reference for either, so Mac-mic speech
# that starts within QUIET_S of phone activity is not a turn (see Router).
BASE = None
QUIET_S = float(os.getenv("LARMOR_PHONE_QUIET_S", "2.0"))
PRESS_OPEN_S = 20.0               # a press with no /inject after this long was abandoned
ROUTER = None                     # the Router, set in main(); None means Mac only, as before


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


# The engine transcribes one request at a time. Turns (and barge-in probes and phone presses) go
# through stt(); the speaker log's cut text goes through stt_background(), which waits until no
# turn is being transcribed, so it can delay a turn by at most the one piece already in flight.
STT_IDLE = threading.Condition()
_stt_turns = 0


def stt(audio: np.ndarray) -> str:
    global _stt_turns
    with STT_IDLE:
        _stt_turns += 1
    try:
        return transcribe(audio)
    finally:
        with STT_IDLE:
            _stt_turns -= 1
            STT_IDLE.notify_all()


def stt_background(audio: np.ndarray) -> str:
    with STT_IDLE:
        STT_IDLE.wait_for(lambda: _stt_turns == 0)
    return transcribe(audio)


def emit(ev: dict):
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("a") as f:
        f.write(json.dumps(ev) + "\n")
    if ROUTER is not None and ev.get("type") == "turn":
        ROUTER.note_turn(ev.get("channel"))     # reply where asked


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
    """Where Mouth sends 16-bit PCM. Audio (the VPIO helper) is one; PhoneSink is the
    other. Mouth needs these three members, and calls begin(msg_id) and end(msg_id)
    around each message when a sink has them (the phone's audio_start and audio_end)."""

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


class PhoneSink:
    """Mouth's other output: 24 kHz frames to the phone bridge's local sink
    (ws://127.0.0.1:<sink_port>/sink), which relays them to the paired phone. The bridge
    tells us whether a phone page is connected. While the bridge isn't running this
    retries quietly every couple of seconds and drops whatever it's handed."""

    ref_rate = pc.TTS_RATE

    def __init__(self, url: str, on_activity=None, retry_s: float = 2.0):
        self.url, self.on_activity, self.retry_s = url, on_activity, retry_s
        self.up = False                 # our socket to the bridge is open
        self.connected = False          # ...and the bridge says a phone page is connected
        self._open = None               # msg id of the audio stream the phone is playing
        self._q = None
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_until_complete, args=(self._main(),),
                         daemon=True).start()

    def begin(self, msg_id: str):
        self._open = msg_id
        self._put(pc.encode_msg(pc.S_AUDIO_START, msg_id=msg_id, rate=self.ref_rate))

    def end(self, msg_id: str):
        if self._open == msg_id:
            self._open = None
            self._put(pc.encode_msg(pc.S_AUDIO_END, msg_id=msg_id))

    def play(self, pcm_i16: bytes):
        if self._open is None:
            self.begin("e%x" % time.time_ns())
        self._put(bytes(pcm_i16))
        if self.on_activity is not None:
            self.on_activity()

    def flush(self):
        self._open = None
        self._put(pc.encode_msg(pc.S_FLUSH))

    def _put(self, item):
        q = self._q
        if q is not None and self.up:
            try:
                self._loop.call_soon_threadsafe(q.put_nowait, item)
            except RuntimeError:        # loop closed
                pass

    async def _main(self):
        import aiohttp
        while True:
            try:
                async with aiohttp.ClientSession() as s:
                    async with s.ws_connect(self.url, heartbeat=20) as ws:
                        q = asyncio.Queue()
                        sender = asyncio.ensure_future(self._send(ws, q))
                        self._q, self.up = q, True
                        try:
                            async for m in ws:
                                if m.type != aiohttp.WSMsgType.TEXT:
                                    continue
                                try:
                                    d = json.loads(m.data)
                                except ValueError:
                                    continue
                                if isinstance(d, dict) and d.get("type") == pc.SINK_PHONE:
                                    self.connected = bool(d.get("connected"))
                        finally:
                            sender.cancel()
            except Exception:  # noqa: BLE001  (no bridge, or it went away)
                pass
            finally:
                self.up = self.connected = False
                self._q, self._open = None, None
            await asyncio.sleep(self.retry_s)

    @staticmethod
    async def _send(ws, q):
        while True:
            item = await q.get()
            if isinstance(item, bytes):
                await ws.send_bytes(item)
            else:
                await ws.send_str(item)


class Router:
    """Where replies play, and which Mac-mic turns are really the user talking to the Mac.

    Reply where asked: a phone turn sends the next replies to the phone (when its page is
    connected), a Mac-mic turn sends them to the Mac. Away mode (~/.larmor/away) sends
    every reply to the phone, or nowhere while it isn't connected. The effective route is
    written to ~/.larmor/route for the bridge.

    The phone floor: the Mac mic hears the user speaking into the phone, and the phone's
    speaker, and VPIO has no reference for either. So a Mac-mic turn counts only when its
    speech started at least QUIET_S after the last phone activity (a press starting or
    ending, a phone turn, a frame sent to the phone) and no press is open. Mac-mic
    barge-in is off on the same terms. With no phone in use none of this ever fires."""

    def __init__(self, audio, phone=None, base=None, quiet_s: float = QUIET_S):
        self.audio, self.phone, self.base, self.quiet_s = audio, phone, base, quiet_s
        self.reply_to = pc.ROUTE_MAC
        self.last_phone = 0.0           # wall time of the last phone activity
        self.press_at = self.press_end = 0.0
        self._away = pc.away_record(False)
        self._away_read = -1.0
        self._written = None
        self._write_lock = threading.Lock()   # the HTTP threads and the main loop all ask
        self.away()
        self._write_route()

    def away(self) -> dict:
        """The away record, re-read at most every 0.1 s (the main loop asks per mic chunk).
        When Away ends, replies go to the Mac: the user is back, so the agent's "welcome
        back" line plays where they are, not on the phone of the last phone turn."""
        now = time.monotonic()
        if now - self._away_read >= 0.1:
            self._away_read = now
            was_away = self._away["on"]
            self._away = pc.read_away(self.base)
            if was_away and not self._away["on"]:
                self.reply_to = pc.ROUTE_MAC
                log("away mode ended, replies go to the Mac")
            self._write_route()
        return self._away

    def away_on(self) -> bool:
        return bool(self.away()["on"])

    def mac_released(self) -> bool:
        a = self.away()
        return bool(a["on"] and not a["keep_mac_mic"])

    def phone_connected(self) -> bool:
        return bool(self.phone is not None and self.phone.connected)

    def effective(self) -> str:
        return pc.ROUTE_PHONE if self._away["on"] else self.reply_to

    def pick_sink(self):
        """(sink, route) for the next /say. sink None: Away, and no phone to send it to."""
        if self.away_on():
            return (self.phone if self.phone_connected() else None), pc.ROUTE_PHONE
        if self.reply_to == pc.ROUTE_PHONE and self.phone_connected():
            return self.phone, pc.ROUTE_PHONE
        return self.audio, pc.ROUTE_MAC

    def phone_activity(self, press=None, now=None):
        """press: "start" (the bridge's /stop as a press begins), "end" (/inject), or None."""
        now = time.time() if now is None else now
        self.last_phone = now
        if press == "start":
            self.press_at = now
        elif press == "end":
            self.press_end = now

    def press_open(self, now: float) -> bool:
        return self.press_at > self.press_end and now - self.press_at < PRESS_OPEN_S

    def phone_busy(self, now=None) -> bool:
        now = time.time() if now is None else now
        return self.press_open(now) or now - self.last_phone < self.quiet_s

    def mic_turn_ok(self, t_speech: float, now=None) -> bool:
        """A Mac-mic turn whose speech began at t_speech: is it the user talking to the Mac?"""
        now = time.time() if now is None else now
        return not self.press_open(now) and self.last_phone < t_speech - self.quiet_s

    def mic_barge_in_ok(self, now=None) -> bool:
        return self.effective() == pc.ROUTE_MAC and not self.phone_busy(now)

    def note_turn(self, channel):
        if channel == pc.TURN_CHANNEL:
            self.reply_to = pc.ROUTE_PHONE
            self.phone_activity()
        elif channel == "mic":
            # Not the end of Away mode, even with keep_mac_mic: the TV or someone else in
            # the room also makes Mac-mic turns. The agent ends it with set_away(False)
            # when it hears the user say they're back.
            self.reply_to = pc.ROUTE_MAC
        self._write_route()

    def _write_route(self):
        with self._write_lock:
            route = self.effective()
            if route == self._written:
                return
            try:
                pc.write_json(pc.route_path(self.base), pc.route_record(route))
                self._written = route
                log(f"replies go to the {route}")
            except OSError as e:
                log("route write failed:", e)


def turn_start(wall_end: float, n_samples: int, t_speech: float) -> float:
    """When a Mac-mic turn's speech began, for the burst guard's reply grace. `wall_end` is stamped after
    the speech check and transcript, and the audio may have had trailing TV cut, so wall_end minus its
    length reads late. `t_speech`, the segment's start, can only read early, so the earlier of the two
    is used: a wrong start errs toward keeping the reply."""
    start = wall_end - n_samples / SR
    return min(start, t_speech) if t_speech > 0 else start


def is_backchannel(text: str) -> bool:
    t = re.sub(r"[^a-z' -]", "", text.lower()).strip()
    return not t or t in BACKCHANNEL or all(w in BACKCHANNEL for w in t.split())


def _i16(y: np.ndarray) -> bytes:
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


class Line:
    """One sentence's audio at its sink's rate. The render loop appends to it as the
    engine streams pieces; the play loop reads it while it grows. raw keeps the same
    sentence at 24 kHz for the message's audio cache."""

    def __init__(self, gen: int, text: str, sink=None, msg=None):
        self.gen, self.text, self.sink, self.msg = gen, text, sink, msg
        self.pcm = np.zeros(0, dtype=np.int16)
        self.raw = bytearray()
        self.done = False
        self.whole = False              # rendered to its end: not stopped, no engine error

    def add(self, y: np.ndarray):
        if len(y):
            self.pcm = np.concatenate([self.pcm, (np.clip(y, -1, 1) * 32767).astype(np.int16)])


class Msg:
    """One /say call: its sentences, its audio cache file and its spoken.jsonl status.
    Only a message the MCP server named (msg_id) is cached and recorded."""

    def __init__(self, msg_id: str, text: str, n: int, meta=None, record: bool = True):
        self.id, self.text, self.n = msg_id, text, n
        self.meta = meta if isinstance(meta, dict) else {}
        self.record = record
        self.rendered = self.played = 0
        self.failed = 0                 # sentences the engine failed to render
        self.part = None                # the open <id>.pcm.part while rendering
        self.whole = True               # every sentence so far rendered whole
        self.cached = False             # <id>.pcm is complete
        self.closed = False             # final status written


def prune_cache(base=None, keep: int = pc.CACHE_KEEP):
    """Keep only the newest `keep` messages' audio (by mtime), .pcm and .pcm.part alike."""
    d = pc.spoken_dir(base)
    found = []
    try:
        for p in d.iterdir():
            try:
                found.append((p.stat().st_mtime, p.name))
            except OSError:
                pass
    except OSError:
        return
    for name in pc.cache_names_to_prune([n for _, n in sorted(found)], keep):
        try:
            (d / name).unlink()
        except OSError:
            pass


class UserVoice:
    """Is a Mac-mic VAD segment open? The main loop sets it once per frame, the play loop and
    GET /state read it. `seg` counts segments. `other`: the segment's speaker windows already say
    other voices (a run of drop_min_s), so it is the TV and holds nothing. `released`: the
    segment whose hold is over (the cap passed, or its turn went out), so nothing more waits on it.
    `windowed`: speaker windows are running (the gate is on), which pick the TV out early, so the
    long cap applies; without them only the short one."""

    def __init__(self):
        self.open = False
        self.other = False
        self.windowed = True
        self.seg = 0
        self.since = 0.0
        self.released = -1

    def set(self, open_: bool, other: bool = False, now=None, windowed: bool = True):
        self.windowed = bool(windowed)
        if open_ and not self.open:
            self.seg += 1
            self.since = time.time() if now is None else now
        self.open, self.other = bool(open_), bool(open_ and other)

    def release(self):
        """The user's turn went out: whatever waited on this segment can start."""
        self.released = self.seg

    def holds(self) -> bool:
        return self.open and not self.other and self.released != self.seg

    def cap_s(self) -> float:
        return HOLD_MAX_S if self.windowed else min(HOLD_MAX_S, HOLD_NO_WINDOWS_S)


class Mouth:
    """Renders sentences with the engine and feeds them to a sink as the audio streams
    in, one sentence ahead, paced to real time so a flush loses almost nothing. Each
    message plays on the sink it was queued with: the Mac's Audio or the PhoneSink."""

    clock = staticmethod(time.time)     # the hold cap's time source (a test swaps it)

    def __init__(self, sink, base=None, voice=None):
        self.sink = sink                # the default output: the Mac's Audio
        self.voice = voice              # UserVoice: hold a message's start while the user talks
        self.holding = False            # a line is waiting for the user to stop talking
        self.cur_sink = sink            # where the line playing now (or last) went
        self.base = base                # Larmor home for spoken.jsonl and the cache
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
        self.stream_msg = None          # the message the sink has had begin() for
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

    def say(self, text: str, msg_id=None, sink=None, meta=None):
        sents = [s.strip() for s in SENT.split(text.strip()) if s.strip()]
        msg = Msg(msg_id or "e%x" % time.time_ns(), text.strip(), len(sents), meta, msg_id is not None)
        if not sents:
            self._close(msg, pc.ST_SPOKEN)          # nothing to say, nothing to wait for
            return
        with self.msg_lock:
            self.open_msgs[msg.id] = msg
        for s in sents:
            self.lines.put((self.gen, s, sink or self.sink, msg))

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
            self._close(m, pc.ST_CUT_OFF)
        return was

    # ── messages: status and audio cache ─────────────────────────────────────

    def _close(self, msg: Msg, status: str):
        """Write a message's final status once: spoken, cut_off by a stop, or not_spoken_failed."""
        with self.msg_lock:
            if msg.closed:
                return
            msg.closed = True
            self.open_msgs.pop(msg.id, None)
            if msg.part is not None:                # stopped mid-render: the .part stays
                msg.part.close()
                msg.part = None
                msg.whole = False
        if not msg.record:
            return
        try:
            pc.append_jsonl(pc.spoken_log_path(self.base), pc.spoken_record(
                msg.id, msg.text, status, wall=msg.meta.get("wall"),
                session_id=msg.meta.get("session_id"), project=msg.meta.get("project"),
                audio=msg.id + pc.PCM_EXT if msg.cached else None, complete=msg.cached))
        except Exception as e:  # noqa: BLE001  never let bookkeeping stop the voice
            log("spoken.jsonl write failed:", e)

    def _cache_line(self, line: Line):
        """Append a rendered sentence's 24 kHz audio to its message's <id>.pcm.part, and
        rename that to <id>.pcm once every sentence is in. Anything cut short leaves the
        .part incomplete, so Play re-synthesizes instead."""
        msg = line.msg
        if msg is None or not msg.record:
            return
        done = False
        with self.msg_lock:
            if not msg.whole or msg.closed:
                return
            try:
                if not line.whole or line.gen != self.gen:
                    raise OSError("sentence cut short")
                part = pc.part_path(msg.id, self.base)
                if msg.part is None:
                    part.parent.mkdir(parents=True, exist_ok=True)
                    msg.part = open(part, "wb")
                msg.part.write(bytes(line.raw))
                msg.rendered += 1
                if msg.rendered == msg.n:
                    msg.part.close()
                    msg.part = None
                    os.replace(part, pc.pcm_path(msg.id, self.base))
                    msg.cached = done = True
            except OSError as e:
                if line.whole:
                    log("audio cache write failed:", e)
                msg.whole = False
                if msg.part is not None:
                    msg.part.close()
                    msg.part = None
        if done:
            prune_cache(self.base)

    def _line_done(self, line: Line):
        """A sentence finished playing (or was skipped after an engine error)."""
        msg = line.msg
        if msg is None:
            return
        with self.msg_lock:
            msg.played += 1
            last = msg.played >= msg.n
            status = pc.ST_NOT_SPOKEN_FAILED if msg.failed >= msg.n else pc.ST_SPOKEN
        if last:
            end = getattr(line.sink, "end", None)
            if end is not None:
                end(msg.id)
            if self.stream_msg is msg:
                self.stream_msg = None
            self._close(msg, status)

    # ── rendering ────────────────────────────────────────────────────────────

    def _render(self, line: Line) -> np.ndarray | None:
        """Whole-sentence fallback (engines without /speak_stream)."""
        try:
            r = requests.post(f"{ENGINE}/speak", json={"text": line.text}, timeout=60)
            r.raise_for_status()
            import io
            import wave
            with wave.open(io.BytesIO(r.content), "rb") as w:
                sr, ch = w.getframerate(), w.getnchannels()
                x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1).astype(np.int16)
            x = x.astype(np.float32) / 32768.0
            rate = line.sink.ref_rate
            line.raw = bytearray(_i16(x if sr == pc.TTS_RATE else soxr.resample(x, sr, pc.TTS_RATE)))
            line.whole = True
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
                tee = None if sr == pc.TTS_RATE else soxr.ResampleStream(sr, pc.TTS_RATE, 1, dtype="float32")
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
                    line.raw += b if tee is None else _i16(tee.resample_chunk(x))
                    if not queued and len(line.pcm):
                        self.rendered.put(line)
                        queued = True
                end = np.zeros(0, dtype=np.float32)
                if rs is not None:
                    line.add(rs.resample_chunk(end, last=True))
                if tee is not None:
                    line.raw += _i16(tee.resample_chunk(end, last=True))
                line.whole = True
                log(f"tts first audio {r.headers.get('X-First-Audio', '?')}s: {line.text[:40]!r}")
        except Exception as e:
            log("tts stream failed:", e)
        finally:
            if queued or line.whole or line.gen != self.gen:
                self._cache_line(line)        # before done: the play loop may finish right after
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
            self._cache_line(line)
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

    def _hold_for_user(self, line: Line, sink):
        """Wait before a message's first sentence while the user is talking into the Mac mic, up
        to voice.cap_s() (then that segment holds no more lines). Not for the phone, for later
        sentences of a message already playing, or for the resume nudge. A stop ends the wait."""
        voice = self.voice
        if (voice is None or sink is not self.sink or line.msg is None or self.stream_msg is line.msg
                or not voice.holds()):
            return
        t0 = self.clock()
        seg, why = voice.seg, "segment closed"
        self.holding = True
        try:
            while line.gen == self.gen and voice.holds():
                if self.clock() - t0 >= voice.cap_s():
                    voice.released, why = voice.seg, "cap"
                    break
                time.sleep(0.02)
            else:
                if voice.open and voice.seg == seg:
                    why = "turn emitted" if voice.released == seg else "other voices"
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
            self._hold_for_user(line, sink)
            if line.gen != self.gen:
                continue
            self.cur_text, self.cur_sink = line.text, sink
            if line.msg is not None and self.stream_msg is not line.msg:
                begin = getattr(sink, "begin", None)
                if begin is not None:
                    begin(line.msg.id)                # the phone's audio_start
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
    when the agent goes quiet, so voice from before a reply began never counts. Without the
    speaker gate, BARGE_IN_S of it pauses, as before. With the gate, BARGE_SCORE_S of it is
    scored against the voiceprint on another thread (start_check) while the reply plays on:
    "pass" pauses and counts toward the commit from that window's start, "ignore" keeps
    talking and starts a fresh window, "fail_open" pauses as if there were no gate."""

    def __init__(self, start_check=None):
        self.start_check = start_check  # (audio, voice_s) -> a check with poll(), or None for no gate
        self.reset()

    def reset(self):
        self.voice_s = 0.0              # their voice while a reply was audible: what commits
        self.win_from = None            # index into the segment's frames where the window starts
        self.win_s = 0.0                # voice in the window being scored
        self.check = None
        self.gated = None               # is the speaker gate on? read once per segment

    def shift(self, n):
        """The segment's first n frames were dropped (speaker windows trimmed them)."""
        if self.win_from is not None:
            self.win_from = max(0, self.win_from - n)

    def count(self, frame_index, voiced, sounding, speaking, held):
        if not speaking and not held:   # the agent is quiet: nothing carries into the next reply
            if self.voice_s or self.check is not None or self.win_from is not None:
                gated = self.gated
                self.reset()
                self.gated = gated
            return
        if sounding and voiced:
            self.voice_s += FRAME / SR
            if self.win_from is None:
                self.win_from = frame_index
            self.win_s += FRAME / SR

    def step(self, speech, can_barge, gate_on):
        """The reason to pause now, or None. `can_barge`: a reply plays on the Mac, nothing is
        committed or paused yet. `gate_on()` is asked once per segment."""
        if self.check is not None:
            verdict = self.check.poll()
            if verdict is None:
                return None
            self.check = None
            if not can_barge:
                return None             # the reply ended or was stopped meanwhile
            if verdict == "ignore":
                self.win_from, self.win_s = None, 0.0
                log("barge-in: kept talking (not the user's voice)")
                return None
            if verdict == "pass":
                self.voice_s = self.win_s
                return "their voice"
            return "speaker check failed open"
        if not can_barge or self.voice_s < BARGE_IN_S:
            return None
        if self.gated is None:
            self.gated = self.start_check is not None and gate_on()
        if not self.gated:
            return "voice"
        if self.win_from is not None and self.win_s >= speaker_log.BARGE_SCORE_S:
            self.check = self.start_check(np.concatenate(speech[self.win_from:]), self.win_s)
        return None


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
    voice: UserVoice = None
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
            st = {"speaking": self.mouth.speaking, "queued": self.mouth.lines.qsize(),
                  "paused": paused(), "audio": self.audio.state}
            v = self.voice
            if v is not None:
                st.update(user_speaking=v.open and not v.other, other_voices=v.other,
                          user_speaking_since=v.since if v.open else None)
            if ROUTER is not None:
                st.update(route=ROUTER.effective(), away=ROUTER.away_on(),
                          phone=ROUTER.phone_connected())
            self._send(st)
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
        text = stt(audio_)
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
            if ROUTER is not None:
                ROUTER.phone_activity("end")            # the press is over; its turn may follow
            self._handle_inject()
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/say":
            if paused():
                self._send({"ok": False, "paused": True, "queued": 0})
                return
            sink, route = ROUTER.pick_sink() if ROUTER is not None else (self.audio, pc.ROUTE_MAC)
            if sink is None:                            # Away mode with no phone connected
                self._send({"ok": False, "away": True, "phone": False, "queued": 0})
                return
            if sink is self.audio and not self.audio.up:
                self._send({"ok": False, "loading": True, "queued": 0})
                return
            msg_id = body.get("msg_id")
            try:
                msg_id = pc.check_id(msg_id) if msg_id is not None else None
            except pc.ContractError:
                msg_id = None
            self.mouth.say(body.get("text", ""), msg_id=msg_id, sink=sink, meta=body.get("meta"))
            self._send({"ok": True, "queued": self.mouth.lines.qsize(), "route": route})
        elif self.path == "/stop":
            # Only the phone bridge calls /stop: at the start of every press, or from the
            # page's Stop button. Either way the user is at the phone right now.
            if ROUTER is not None:
                ROUTER.phone_activity(None if body.get("why") == pc.EAR_STOP_BUTTON else "start")
            self._send({"ok": True, "was_speaking": self.mouth.stop()})
        else:
            self._send({"error": "not found"}, 404)


def mac_audio_released(router=None):
    """Why the Mac's audio should be closed right now: "paused", "away" or None."""
    if paused():
        return "paused"
    if router is not None and router.mac_released():
        return "away"
    return None


def hold_released(audio, mouth, router=None, alive=parent_alive) -> bool:
    """Close larmor_audio while voice is paused, or while Away mode sends replies to the
    phone (unless keep_mac_mic), so no mic or speaker unit is held, then wait. Pause also
    stops talking; Away only stops a line playing on the Mac, since replies keep going to
    the phone. Reopens the audio once both are over. False if our parent went away."""
    why = mac_audio_released(router)
    if why is None:
        return True
    if why == "paused" or (mouth.cur_sink is audio and mouth.playing):
        mouth.stop()
    audio.stop(why)
    log("paused by the user: microphone released, playback stopped" if why == "paused"
        else "away: Mac microphone and speaker released, replies go to the phone")
    last = time.time()
    while why:
        time.sleep(0.04)
        now = mac_audio_released(router)
        if now == "paused" and why != "paused":
            mouth.stop()                # pause on top of Away: nothing is spoken anywhere
            log("paused by the user while away")
        if now and now != why:
            audio.state = now
        why = now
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
    global ROUTER
    try:
        requests.post(f"{ENGINE}/warm", timeout=2)   
    except Exception:
        pass
    audio = Audio()
    cfg = phone_contracts.load_config(BASE)
    phone = PhoneSink(f"ws://{phone_contracts.SINK_HOST}:{int(cfg['sink_port'])}{phone_contracts.SINK_PATH}")
    router = Router(audio, phone, BASE)
    phone.on_activity = router.phone_activity
    if not mac_audio_released(router):
        audio.start()
    voice = UserVoice()
    mouth = Mouth(audio, BASE, voice)
    Control.mouth, Control.audio, Control.voice = mouth, audio, voice
    ROUTER = router
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Control)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    INFO.parent.mkdir(exist_ok=True)
    INFO.write_text(json.dumps({"port": srv.server_address[1], "pid": os.getpid()}))
    log(f"up: mic {audio.mic_rate} Hz, speaker {audio.ref_rate} Hz, control :{srv.server_address[1]}"
        + ("" if audio.up else f" ({mac_audio_released(router)}: mic not opened)"))

    vad, turn = Vad(VAD_MODEL), SmartTurn()
    speaker = speaker_log.start(BASE, log=log)
    if speaker is not None:
        speaker.transcribe = stt_background     # cut text, after the turn and never during one
    pre, pre_n = [], int(PRE_ROLL_S * SR / FRAME)
    speech, in_speech, silent_s, Larmor_s, next_check = [], False, 0.0, 0.0, CHECK_AFTER_S
    barged = False
    held = False                       # playback paused on their voice, stop not yet committed
    probe = None                       # transcript of a paused blip: backchannel or interruption?
    fs = FRAME / SR
    buf = np.zeros(0, dtype=np.float32)
    last_check = time.time()
    t_speech = 0.0                     # wall time the current speech began
    windows = None                     # speaker windows of this segment while the gate is on
    other_next = CHECK_AFTER_S         # the next Smart Turn check during a run of other voices
    other_pc = None                    # Smart Turn's last P(done) on the user's words in that run
    ignored_s = 0.0                    # other voices trimmed from this segment

    def gate_active():
        return speaker is not None and speaker.gate_applies(router.away()["on"])

    barge = Barge(None if speaker is None else
                  (lambda audio_, voice_s: speaker.barge_check(audio_, voice_s, time.time())))

    def gate_passes(text, audio_, wall_end, interrupted=False):
        """The speaker gate (LARMOR_SPEAKER_GATE): False when this turn is not the user's voice."""
        if not text or not gate_active():
            return True
        if speaker.gate(audio_, wall_end, text, interrupted):
            return True
        log(f"Mac-mic turn dropped, not the user's voice: {text[:60]!r}")
        return False

    def emit_turn(text, audio_, wall_end, interrupted, checked=False):
        """True when the turn went out."""
        if text and not paused():
            if not router.mic_turn_ok(t_speech):     # the user talking into the phone, or its speaker
                log(f"Mac-mic turn dropped, the phone was active: {text[:60]!r}")
                return False
            gated = gate_active()
            if gated and not interrupted and speaker.burst_drop(
                    audio_, wall_end, text, turn_start(wall_end, len(audio_), t_speech) - mouth.play_until):
                log(f"Mac-mic turn dropped, burst guard: {text[:60]!r}")
                return False
            if gated and not checked and not gate_passes(text, audio_, wall_end, interrupted):
                return False
            voice.release()                          # a reply to this turn must not wait on the segment
            emit({"type": "turn", "channel": "mic", "text": text, "is_final": True,
                  "is_turn_end": True, "wall_clock": wall_end, "aec": True,
                  "interrupted_agent": interrupted, "dur_s": round(len(audio_) / SR, 2)})
            log(f"turn ({len(audio_)/SR:.1f}s{', barge-in' if interrupted else ''}): {text}")
            if speaker is not None and not gated:    # log only: for building a voiceprint later
                speaker.submit(audio_, wall_end)
            return True
        return False

    cand = None   # {"res": {...}, "th", "audio", "n": frames, "on_other", "final"} while its STT runs

    def start_candidate(audio_, windows_=None, on_other=False, final=False):
        """Transcribe a candidate turn on its own thread. With speaker windows, that thread also
        makes the speaker decision (SpeakerLog.decide), so nothing slow runs on the audio loop."""
        res = {"text": None}
        probs = list(windows_.probs) if windows_ is not None else None
        def run():
            if windows_ is None:
                res["text"] = stt(audio_)
                return
            try:
                res.update(speaker.decide(windows_, audio_, probs, stt, on_other=on_other))
            except Exception as e:      # noqa: BLE001  (fail open: today's path)
                log("speaker windows: failed, gating the turn whole:", e)
                res.update(text=stt(audio_), emit=True, audio=audio_, wall=time.time(), job=None)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        return {"res": res, "th": th, "audio": audio_, "n": len(audio_) // FRAME,
                "windowed": windows_ is not None, "on_other": on_other, "final": final}

    def finish_candidate(c, interrupted):
        """Emit a finished candidate. A windowed one was already decided on its thread."""
        res = c["res"]
        if not c["windowed"] or res.get("fallback") or res.get("job") is None:
            emit_turn(res["text"] or "", res.get("audio", c["audio"]), time.time(), interrupted)
            return
        log(res["summary"])
        emitted = False
        if res.get("emit"):
            emitted = emit_turn(res["text"], res["audio"], res["wall"], interrupted, checked=True)
        else:
            if (res["job"].get("plan") or {}).get("outcome") != "pass":
                speaker.note_other("windows drop", res.get("wall"))
            log("Mac-mic turn dropped, not the user's voice (speaker windows%s)"
                % (", clusters " + res["clusters"] if res.get("clusters") else ""))
        speaker.after_turn(res["job"], emitted)

    def new_segment_windows(first_frames):
        """Speaker windows for a segment that starts now, fed its pre-roll, or None."""
        if speaker is None or not gate_active():
            return None
        try:
            tw = speaker.turn_windows(FRAME)
        except Exception as e:          # noqa: BLE001
            log("speaker windows off for this turn:", e)
            return None
        if tw is not None:
            for f in first_frames:
                tw.feed(f, 0.0)
        return tw

    def forget_front(n):
        """Drop the segment's first n frames: speaker windows trimmed other voices, or a turn
        ended on them and the rest carries on as a new turn."""
        nonlocal speech, Larmor_s, t_speech
        speech = speech[n:]
        windows.drop_before(n)
        barge.shift(n)
        Larmor_s = windows.voiced_s(END_P)
        t_speech = time.time() - len(speech) * fs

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

    def judges_run(windows) -> bool:
        """Will Smart Turn judge a run of other voices here (so it can wait for that)? Only with
        end_on_other on and his words heard long enough to be judged."""
        return (windows is not None and windows.config["end_on_other"] and Larmor_s >= MIN_SPEECH_S
                and windows.has_user())

    try:
        while True:
            if mac_audio_released(router):
                if not hold_released(audio, mouth, router):
                    return
                in_speech, speech, pre, buf = False, [], [], np.zeros(0, dtype=np.float32)
                held = barged = False
                cand = probe = None
                windows = None
                voice.set(False)
                barge.reset()
                vad.reset()
            for chunk in audio.frames():
                if time.time() - last_check > 2:
                    last_check = time.time()
                    if not parent_alive():
                        log("parent gone, exiting")
                        return
                if mac_audio_released(router):        # release the mic; hold above
                    break
                buf = np.concatenate([buf, chunk])
                while len(buf) >= FRAME:
                    fr, buf = buf[:FRAME], buf[FRAME:]
                    # Queued lines wait while a segment is open, unless its windows already say
                    # other voices (a run of drop_min_s): the TV doesn't hold a reply.
                    # With his words in the segment, a run Smart Turn hasn't judged yet (it does, later
                    # in this frame) doesn't release it: that is his voice dipping, not the TV.
                    voice.set(in_speech, in_speech and windows is not None
                              and other_run_counts(windows.other_run_s(), other_pc, windows.drop_min_s,
                                                   judges_run(windows)),
                              windowed=windows is not None)
                    p = vad(fr)
                    if not in_speech:
                        pre.append(fr)
                        if len(pre) > pre_n:
                            pre.pop(0)
                        if held:                      # safety: never stay paused with no speech
                            let_go("no speech")
                        if p >= START_P:
                            t_speech = time.time()
                            in_speech, speech, pre = True, list(pre), []
                            silent_s, Larmor_s, next_check, barged = 0.0, 0.0, CHECK_AFTER_S, False
                            probe = None
                            barge.reset()
                            windows = new_segment_windows(speech)
                            other_next, ignored_s, other_pc = CHECK_AFTER_S, 0.0, None
                        continue
                    speech.append(fr)
                    if windows is not None:
                        windows.feed(fr, p)
                    if p >= END_P:
                        Larmor_s += fs
                        silent_s, next_check = 0.0, CHECK_AFTER_S
                    else:
                        silent_s += fs
                    # A run of other voices (speaker windows) counts as a pause for turn end.
                    # Only once the user has been heard in it: a segment of only other voices is
                    # trimmed instead (below), never sent as a turn.
                    other_s = (windows.other_run_s() if windows is not None and windows.config["end_on_other"]
                               and windows.has_user() else 0.0)
                    if other_s == 0.0:
                        other_next, other_pc = CHECK_AFTER_S, None
                    pause_s = max(silent_s, other_s)
                    # barge-in, stage 1: their voice while a reply is audible -> pause (Barge).
                    # Not while the reply plays on the phone: VPIO can't cancel that echo.
                    barge.count(len(speech) - 1, p >= END_P, mouth.sounding, mouth.speaking, held)
                    can_barge = ((barge.voice_s >= BARGE_IN_S or barge.check is not None)
                                 and not barged and not held and mouth.speaking and not mouth.holding
                                 and mouth.cur_sink is audio and router.mic_barge_in_ok())
                    why = barge.step(speech, can_barge, gate_active)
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
                        probe = start_candidate(np.concatenate(speech))   # no windows: a short blip
                    if probe is not None and silent_s == 0.0:
                        probe = None                  # talking again; COMMIT_S will decide
                    if probe is not None and not probe["th"].is_alive():
                        text = probe["res"]["text"] or ""
                        probe = None
                        if is_backchannel(text):
                            let_go(f"{text!r} is a backchannel")
                            in_speech, speech, windows = False, [], None
                            vad.reset()
                            continue
                        if not gate_passes(text, np.concatenate(speech), time.time()):
                            let_go(f"{text!r} is not the user's voice")   # pick the sentence back up
                            in_speech, speech, windows = False, [], None
                            vad.reset()
                            continue
                        commit(f"{text!r}")
                        emit_turn(text, np.concatenate(speech), time.time(), True, checked=True)
                        in_speech, speech, windows = False, [], None
                        vad.reset()
                        continue
                    if held:
                        continue                      # undecided: no turn logic until it is
                    if cand is not None and not cand["final"] and (
                            other_s == 0.0 if cand["on_other"] else silent_s == 0.0):
                        log("kept talking -> candidate dropped")
                        cand = None
                    if cand is not None and not cand["th"].is_alive():
                        text = cand["res"]["text"] or ""
                        if (text and not cand["final"] and ends_mid_thought(text) and pause_s < MAX_PAUSE_S
                                and cand["res"].get("emit", True)):
                            log(f"pause {pause_s:.1f}s, text ends mid-thought ({text[-30:]!r}) -> waiting")
                            cand = None
                        else:
                            finish_candidate(cand, barged)
                            if cand["on_other"] and windows is not None and len(speech) > cand["n"]:
                                # ended on other voices that are still going: what came after the
                                # turn's audio starts the next one
                                forget_front(cand["n"])
                                silent_s, next_check, barged, other_next = 0.0, CHECK_AFTER_S, False, CHECK_AFTER_S
                                other_pc = None
                                cand = None
                                continue
                            cand = None
                            in_speech, speech, windows = False, [], None
                            vad.reset()
                            continue
                    if cand is not None:
                        continue                      # its transcript is still coming back
                    if windows is not None:           # only other voices so far: don't keep them
                        n_drop = windows.ignorable(windows.size + 2 * windows.hop + pre_n)
                        if n_drop:
                            if windows.config["log_cut_text"] or windows.other_mode != "off":
                                # the cut text, and the other print learns these voices
                                speaker.ignored(np.concatenate(speech[:n_drop]), FRAME, windows.config,
                                                windows.forgotten(n_drop), windows.threshold)
                            speaker.note_other("ignored")
                            if ignored_s == 0.0:
                                log("speaker windows: ignoring other voices")
                            ignored_s += n_drop * fs
                            forget_front(n_drop)
                            if ignored_s % 30.0 < n_drop * fs:
                                log(f"speaker windows: ignored {ignored_s:.0f} s of other voices so far")
                    dur = len(speech) * fs
                    hard = dur >= MAX_TURN_S or silent_s >= MAX_PAUSE_S
                    other_hard = not hard and other_run_counts(other_s, other_pc, MAX_PAUSE_S,
                                                               judges_run(windows))
                    done = hard or other_hard
                    checking = silent_s >= next_check or (other_s > silent_s and other_s >= other_next)
                    if not done and checking and Larmor_s >= MIN_SPEECH_S:
                        heard = np.concatenate(speech)
                        if windows is not None and other_s > 0.0:
                            heard = windows.kept_audio(heard)     # judge the user's words, not the TV
                        pc = turn.p_complete(heard)
                        need = done_threshold(pause_s)
                        done = pc >= need
                        if silent_s >= next_check:
                            next_check = silent_s + RECHECK_EVERY_S
                        if other_s >= other_next:
                            other_next = other_s + RECHECK_EVERY_S
                        if other_s > 0.0:
                            other_pc = pc
                        log(f"pause {pause_s:.1f}s{' (other voices)' if other_s > silent_s else ''}, "
                            f"P(done)={pc:.2f} (need {need:.2f}) -> {'checking text' if done else 'waiting'}")
                    if done:
                        if Larmor_s < MIN_SPEECH_S:
                            if held:
                                let_go("too short to be speech")
                            in_speech, speech, windows = False, [], None
                            vad.reset()
                            continue
                        if other_hard:
                            log(f"speaker windows: ending the turn on {other_s:.1f} s of other voices")
                        cand = start_candidate(np.concatenate(speech), windows,
                                               on_other=other_s > silent_s, final=other_hard)
                        if hard:                      # no second-guessing at the hard caps
                            cand["th"].join()
                            finish_candidate(cand, barged)
                            cand = None
                            in_speech, speech, windows = False, [], None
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
