"""Larmor listen-only mode (meeting mode): two audio channels in, a transcript stream file out.

    helper (native/larmor_listen, card B)  ─frames─▶  per-channel Silero VAD ─▶ utterances
        ─▶ engine POST /transcribe (local Parakeet) ─▶ ~/.larmor/listen-stream.jsonl

Channel 0 is Eric's mic ("eric"), channel 1 is the meeting app's audio ("others"). Nothing here
speaks (it never calls the ear), nothing is an "end of turn" decision (VAD silence only, no Smart Turn), and
nothing watches idle time or other apps: it runs until `app/listen_ctl.py stop` (SIGTERM) or the
helper's permission failure. It is a separate process from the ear and the MCP server, so regular
voice mode is untouched. Format and rules: LISTEN_ONLY.md.

Audio comes from a frame source (`frames()` yields Frame(ch, pts_ms, pcm)):
  HelperSource  runs the capture helper and reads its stdout framing (below). Card B's Swift binary.
  FileSource    a recorded two-channel 16 kHz WAV (`--sample`), for tests and dry runs.
  MicSource     (`--mic-only`) the Mac mic alone, channel "eric" only: the ear's own capture helper
                (native/larmor_audio, same default input device), resampled to 16 kHz. No second channel, no
                capture helper of card B, so roomboard can be exercised with just a microphone.

Helper framing on stdout, little-endian, repeated:  u8 channel | u32 pts_ms | u32 nbytes | int16 mono
16 kHz pcm. pts_ms is milliseconds since the helper's first buffer of either channel (there may be no frames while the app is
silent, so time cannot be recovered from sample counts). Stderr: a "FORMAT sr=16000 ch=2" line, then
log lines. Exit codes: 0 clean stop, 2 Screen Recording permission missing, 3 the app isn't running,
4 Microphone permission missing (the user ending the share from the macOS screen-sharing indicator is also a
clean 0, never restarted), anything else = stream error (restarted with backoff).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Callable, Iterator, List, NamedTuple, Optional

import numpy as np

import larmor_common as lc

SR = 16000
FRAME = 512                       # Silero v5 frame at 16 kHz (32 ms)
CTX = 64                          # v5 wants the previous 64 samples prepended
HERE = Path(__file__).resolve().parent
VAD_MODEL = os.getenv("LARMOR_VAD_MODEL", str(HERE / "models" / "silero_vad.onnx"))
HELPER_BIN = os.getenv("LARMOR_LISTEN_BIN", str(HERE / "native" / "larmor_listen"))

START_P, END_P = 0.6, 0.35        # VAD hysteresis (the ear's): enter speech above START, leave below END
PRE_ROLL_S = 0.30                 # audio kept from before the VAD fired
MIN_SPEECH_S = 0.30               # shorter than this is a click or a cough
MAX_UTTERANCE_S = 25.0            # a longer monologue is cut here and goes on in a new utterance
TRAIL_FRAMES = 4                  # silence kept after the last speech frame
GAP_MS = 250                      # a jump in pts this long (an app that sent nothing) ends the open utterance
QUEUE_CAP = 20                    # per channel, finished utterances waiting for STT; overflow drops the oldest
STT_TIMEOUT_S = 30
MAX_FRAME_BYTES = 1 << 20


def end_silence_s() -> float:
    """Silence that ends an utterance. LARMOR_LISTEN_END_S, default 0.8 (meetings: whole thoughts)."""
    try:
        return max(0.1, float(os.environ.get("LARMOR_LISTEN_END_S", "0.8")))
    except ValueError:
        return 0.8


CH_ERIC, CH_OTHERS = 0, 1
CHANNELS = {CH_ERIC: "eric", CH_OTHERS: "others"}

NOTICES = {                       # helper exit codes that restarting cannot fix
    2: "Screen & System Audio Recording permission is missing. Allow it in System Settings > "
       "Privacy & Security, then start listen-only again.",
    3: "The meeting app isn't running. Open it, then start listen-only again.",
    4: "Microphone permission is missing. Allow it in System Settings > Privacy & Security, "
       "then start listen-only again.",
}


MIC_FAILED = ("The microphone didn't start. Allow Microphone for Larmor in System Settings > Privacy & "
              "Security, then start listen-only again (details in listen.log).")


def log(*a):
    print(time.strftime("%H:%M:%S"), "[listen]", *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ VAD ----
class Vad:
    """Silero VAD v5 (a copy of the ear's, so this process never imports larmor_ear and Smart Turn)."""

    def __init__(self, path=VAD_MODEL):
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        import onnxruntime as ort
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


# ------------------------------------------------------------ segmenting ----
class Frame(NamedTuple):
    ch: int
    pts_ms: int
    pcm: bytes                    # int16 little-endian mono 16 kHz


class Utterance(NamedTuple):
    ch: int
    start_ms: int                 # first speech frame (pts timeline of the source)
    end_ms: int                   # end of the last speech frame
    pcm: bytes                    # pre-roll + speech + a little trailing silence


class ChannelSegmenter:
    """Cuts one channel's audio into utterances: VAD hysteresis, 0.3 s pre-roll, end after `end_s` of
    silence, drops speech under 0.3 s, cuts at 25 s. Owns its own scorer (Silero keeps state), so
    two channels never share one. Time is counted in samples from the last pts it was rebased on."""

    def __init__(self, ch: int, score: Callable[[np.ndarray], float], end_s: Optional[float] = None):
        self.ch, self.score = ch, score
        end_s = end_silence_s() if end_s is None else end_s
        self.pre_n = int(PRE_ROLL_S * SR / FRAME)
        self.end_n = math.ceil(round(end_s * SR / FRAME, 6))
        self.max_n = int(MAX_UTTERANCE_S * SR / FRAME)
        self.min_ms = int(MIN_SPEECH_S * 1000)
        self.started = False
        self._reset(0)

    def _reset(self, pts_ms: int):
        self.base_ms, self.k, self.fed = pts_ms, 0, 0     # k: samples scored, fed: bytes received
        self.carry = b""
        self.pre = collections.deque(maxlen=self.pre_n)
        self.frames: Optional[List[bytes]] = None         # None: no open utterance
        self.t0 = self.last_speech_end = self.silent = 0
        if hasattr(self.score, "reset"):
            self.score.reset()

    def _ms(self, k: int) -> int:
        return self.base_ms + k * 1000 // SR

    def end_ms(self) -> int:
        """Where the audio fed so far ends on the source's timeline."""
        return self._ms(self.fed // 2)

    def feed(self, pts_ms: int, pcm: bytes) -> List[Utterance]:
        out: List[Utterance] = []
        if not self.started:
            self.started = True
            self._reset(pts_ms)
        elif pts_ms > self._ms(self.fed // 2) + GAP_MS:
            out += self.flush()
            self._reset(pts_ms)
        data = self.carry + pcm
        self.fed += len(pcm)
        step = FRAME * 2
        n = len(data) // step
        for i in range(n):
            out += self._frame(data[i * step:(i + 1) * step])
        self.carry = data[n * step:]
        return out

    def flush(self) -> List[Utterance]:
        """The open utterance, if it has enough speech (end of stream, or a gap in the audio)."""
        done = self._finish(self.last_speech_end) if self.frames is not None else None
        self.frames = None
        return [done] if done else []

    def _frame(self, raw: bytes) -> List[Utterance]:
        start, end = self._ms(self.k), self._ms(self.k + FRAME)
        self.k += FRAME
        p = self.score(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)
        if self.frames is None:
            if p >= START_P:
                self.frames = list(self.pre) + [raw]
                self.pre.clear()
                self.t0, self.last_speech_end, self.silent = start, end, 0
            else:
                self.pre.append(raw)
            return []
        self.frames.append(raw)
        if p >= END_P:
            self.last_speech_end, self.silent = end, 0
        else:
            self.silent += 1
        if self.silent >= self.end_n:
            return self._close(self._finish(self.last_speech_end))
        if len(self.frames) >= self.max_n:                # long monologue: cut here, go on in a new one
            done = self._finish(self.last_speech_end)
            self.frames, self.t0, self.last_speech_end, self.silent = [], end, end, 0
            return [done] if done else []
        return []

    def _close(self, done: Optional[Utterance]) -> List[Utterance]:
        self.frames = None
        return [done] if done else []

    def _finish(self, end_ms: int) -> Optional[Utterance]:
        if end_ms - self.t0 < self.min_ms:
            return None
        tail = min(self.silent, TRAIL_FRAMES)
        keep = self.frames[:len(self.frames) - self.silent + tail]
        return Utterance(self.ch, self.t0, end_ms, b"".join(keep))


# --------------------------------------------------------- the stream file ----
def iso_utc(epoch: float) -> str:
    ms = int(round(epoch * 1000))
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ms // 1000)) + ".%03dZ" % (ms % 1000)


class StreamWriter:
    """Append-only JSON Lines (LISTEN_ONLY.md): a start line on the first audio, one utterance line each
    (ids 1, 2, ... in append order), an end line on a clean stop (nothing on a crash, and nothing at all
    if no audio ever came: the previous stream stays). One write() per line, so a reader can tail by
    byte offset. Text that is empty or has no letter or digit is dropped and takes no id."""

    def __init__(self, path, clock: Callable[[], float] = time.time):
        self.path, self.clock = Path(path), clock
        self.fd: Optional[int] = None
        self.started = False
        self.closed = False
        self.next_id = 1
        self.lock = threading.Lock()

    def _open(self) -> None:
        """Clean start: the previous stream (one generation) becomes <name>.prev, then a new empty file.
        Only on the first audio, so a start that fails never rotates the previous transcript away."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            os.replace(str(self.path), str(self.path) + ".prev")
        self.fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)

    def _write(self, obj: dict) -> None:
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"
        os.write(self.fd, line.encode("utf-8"))

    def start(self) -> None:
        with self.lock:
            self._start()

    def _start(self) -> None:
        if not self.started and not self.closed:
            self._open()
            self.started = True
            self._write({"type": "start", "v": 1, "started_at": iso_utc(self.clock()), "source": "larmor"})

    def utterance(self, ch: str, t: int, end: int, text: str) -> Optional[int]:
        text = (text or "").strip()
        if not re.search(r"\w", text):
            return None
        with self.lock:
            if self.closed:
                return None
            self._start()
            uid, self.next_id = self.next_id, self.next_id + 1
            self._write({"type": "utterance", "id": uid, "t": t, "end": end, "ch": ch, "text": text})
            return uid

    def close(self, t: int) -> None:
        """Clean stop: the end line, if a start line was written."""
        with self.lock:
            if self.started and self.fd is not None:
                self._write({"type": "end", "t": t})
            self._shut()

    def abort(self) -> None:
        """A crash: no end line, so a reader can tell it from a clean stop. Later utterances are dropped."""
        with self.lock:
            self._shut()

    def _shut(self) -> None:
        self.closed = True
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


# ------------------------------------------------------------------- STT ----
def engine_transcribe(pcm: bytes, url: Optional[str] = None) -> str:
    """Parakeet through the engine. Raises on failure (the caller retries once, then drops)."""
    import requests
    r = requests.post(f"{url or lc.ENGINE_URL}/transcribe", data=pcm, timeout=STT_TIMEOUT_S)
    r.raise_for_status()
    return (r.json().get("text") or "").strip()


# -------------------------------------------------------------- pipeline ----
class Pipeline:
    """Frames in, stream lines out. One segmenter and one STT worker thread per channel."""

    def __init__(self, source, writer: StreamWriter, make_scorer: Callable[[], Callable],
                 transcribe: Callable[[bytes], str] = engine_transcribe, end_s: Optional[float] = None,
                 on_start: Optional[Callable[[], None]] = None):
        self.source, self.writer, self.make_scorer = source, writer, make_scorer
        self.transcribe, self.end_s, self.on_start = transcribe, end_s, on_start
        self.segs: dict = {}
        self.queues: dict = {}
        self.workers: List[threading.Thread] = []
        self.origin: Optional[int] = None

    @property
    def last_end(self) -> int:
        return max((seg.end_ms() for seg in self.segs.values()), default=0)

    def run(self) -> None:
        try:
            for frame in self.source.frames():
                self._frame(frame)
        except BaseException:
            for q in self.queues.values():          # let the STT workers go; nothing more is written
                q.put(None)
            raise
        for seg in self.segs.values():
            self._enqueue(seg.flush())
        for q in self.queues.values():
            q.put(None)
        for w in self.workers:
            w.join()
        self.writer.close(max(0, self.last_end - (self.origin or 0)))

    def _frame(self, frame: Frame) -> None:
        if frame.ch not in CHANNELS:
            return
        if self.origin is None:
            self.origin = frame.pts_ms
            self.writer.start()
            if self.on_start:
                self.on_start()
        if frame.ch not in self.segs:
            self.segs[frame.ch] = ChannelSegmenter(frame.ch, self.make_scorer(), self.end_s)
            q = self.queues[frame.ch] = queue.Queue(maxsize=QUEUE_CAP)
            w = threading.Thread(target=self._work, args=(q,), daemon=True)
            w.start()
            self.workers.append(w)
        self._enqueue(self.segs[frame.ch].feed(frame.pts_ms, frame.pcm))

    def _enqueue(self, utterances: List[Utterance]) -> None:
        for u in utterances:
            q = self.queues[u.ch]
            while True:
                try:
                    q.put_nowait(u)
                    break
                except queue.Full:
                    try:
                        q.get_nowait()
                        log("STT backlog: dropped the oldest utterance on", CHANNELS[u.ch])
                    except queue.Empty:
                        pass

    def _work(self, q: "queue.Queue") -> None:
        while True:
            u = q.get()
            if u is None:
                return
            text = self._stt(u.pcm)
            if text:
                origin = self.origin or 0
                self.writer.utterance(CHANNELS[u.ch], u.start_ms - origin, u.end_ms - origin, text)

    def _stt(self, pcm: bytes) -> str:
        for attempt in (1, 2):
            try:
                return self.transcribe(pcm)
            except Exception as e:  # noqa: BLE001
                log("transcribe failed (try %d): %s" % (attempt, e))
        return ""


# --------------------------------------------------------------- sources ----
_HEAD = struct.Struct("<BII")


def _read_exact(stream, n: int) -> Optional[bytes]:
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def read_frames(stream) -> Iterator[Frame]:
    """Frames from the helper's framing; stops at end of stream (a cut last frame is dropped)."""
    while True:
        head = _read_exact(stream, _HEAD.size)
        if head is None:
            return
        ch, pts, n = _HEAD.unpack(head)
        if n > MAX_FRAME_BYTES:
            raise ValueError("helper frame of %d bytes" % n)
        pcm = _read_exact(stream, n) if n else b""
        if pcm is None:
            return
        yield Frame(ch, pts, pcm)


class HelperSource:
    """Runs the capture helper and yields its frames. A stream error (exit code other than 0, 2, 3, 4)
    restarts it after a backoff, and pts continues where it left off. A permission or missing-app
    exit sets `fatal` to a one-line notice and ends the stream. `cmd` is an argv list, or a function
    of the attempt number (tests)."""

    def __init__(self, cmd, backoff=(2, 4, 8, 16, 30), popen=subprocess.Popen,
                 clock: Callable[[], float] = time.monotonic):
        self.cmd, self.backoff, self.popen, self.clock = cmd, backoff, popen, clock
        self.fatal: Optional[str] = None
        self.format: Optional[str] = None
        self.proc = None
        self.stopping = threading.Event()

    def close(self) -> None:
        self.stopping.set()
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()

    def _drain(self, stream) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line.startswith("FORMAT"):
                self.format = line
            log("helper:", line)

    def frames(self) -> Iterator[Frame]:
        base, run = 0, 0
        first: Optional[float] = None               # clock() at the first frame: t tracks wall time
        while not self.stopping.is_set():
            cmd = self.cmd(run) if callable(self.cmd) else self.cmd
            self.proc = self.popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
            drain = threading.Thread(target=self._drain, args=(self.proc.stderr,), daemon=True)
            drain.start()
            last_end = base
            for f in read_frames(self.proc.stdout):
                if first is None:
                    first = self.clock() - (base + f.pts_ms) / 1000
                last_end = max(last_end, base + f.pts_ms + len(f.pcm) // 2 * 1000 // SR)
                yield Frame(f.ch, base + f.pts_ms, f.pcm)
            try:
                code = self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                code = self.proc.wait()
            drain.join(2)
            self.proc.stdout.close()
            self.proc.stderr.close()
            if self.stopping.is_set() or code == 0:
                return
            if code in NOTICES:
                self.fatal = NOTICES[code]
                return
            log("helper exited with %s; restarting" % code)
            run += 1
            self.stopping.wait(self.backoff[min(run - 1, len(self.backoff) - 1)])
            # The outage is real time: t keeps pace with the clock, and the jump closes an open utterance.
            base = last_end if first is None else max(last_end, int((self.clock() - first) * 1000))


class FileSource:
    """A recorded 16 kHz int16 WAV as the audio: channel 0 = left (eric), 1 = right (others); a mono
    file is eric only. Chunks of `chunk_ms`. With hold=True it then idles until close(), like a live
    capture that has gone quiet."""

    def __init__(self, path, chunk_ms: int = 100, hold: bool = False):
        self.path, self.chunk_ms, self.hold = path, chunk_ms, hold
        self.fatal: Optional[str] = None
        self.stopping = threading.Event()

    def close(self) -> None:
        self.stopping.set()

    def frames(self) -> Iterator[Frame]:
        with wave.open(str(self.path), "rb") as w:
            if w.getframerate() != SR or w.getsampwidth() != 2 or w.getnchannels() not in (1, 2):
                raise ValueError("sample must be 16 kHz int16, mono or stereo")
            nch = w.getnchannels()
            data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, nch)
        step = SR * self.chunk_ms // 1000
        for i in range(0, len(data), step):
            if self.stopping.is_set():
                return
            pts = i * 1000 // SR
            for ch in range(nch):
                yield Frame(ch, pts, data[i:i + step, ch].astype("<i2").tobytes())
        if self.hold:
            self.stopping.wait()


AUDIO_BIN = os.getenv("LARMOR_AUDIO_BIN", str(HERE / "native" / "larmor_audio"))   # the ear's mic helper
MIC_START_S = 10.0                # how long the mic helper gets to announce its format
MIC_READ_BYTES = 4096


class MicSource:
    """The Mac mic alone as the audio: channel "eric" only, 16 kHz int16 mono. It runs the ear's capture
    helper (`larmor_audio`, the same default input device and format line as the ear: stdout is int16 mono
    PCM at the rate its "FORMAT sr=N" stderr line names) and resamples to 16 kHz. pts_ms counts the samples
    delivered, so it runs from 0 at the first audio. No restart: a helper that never starts, or exits with
    an error by itself, sets `fatal` and ends the stream (an exit 0 is a clean end). `cmd` is an argv list (tests pass a fake mic)."""

    def __init__(self, cmd=None, popen=subprocess.Popen, start_s: float = MIC_START_S):
        self.cmd, self.popen, self.start_s = cmd or [AUDIO_BIN], popen, start_s
        self.fatal: Optional[str] = None
        self.format: Optional[str] = None
        self.rate: Optional[int] = None
        self.proc = None
        self.stopping = threading.Event()
        self._announced = threading.Event()

    def close(self) -> None:
        self.stopping.set()
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()

    def _drain(self, stream) -> None:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            m = re.match(r"FORMAT sr=(\d+)", line)
            if m:
                self.format, self.rate = line, int(m.group(1))
                self._announced.set()
            log("mic:", line)
        self._announced.set()                       # it exited before announcing: don't wait out the timeout

    def frames(self) -> Iterator[Frame]:
        self.proc = self.popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, bufsize=0)
        drain = threading.Thread(target=self._drain, args=(self.proc.stderr,), daemon=True)
        drain.start()
        try:
            if self.stopping.is_set():              # close() landed before self.proc was set: it had no helper to end
                return
            self._announced.wait(self.start_s)
            if not self.rate:
                if not self.stopping.is_set():
                    self.fatal = MIC_FAILED
                return
            rs = None
            if self.rate != SR:
                import soxr
                rs = soxr.ResampleStream(self.rate, SR, 1, dtype="int16")
            done, spare = 0, b""
            while True:
                try:
                    b = spare + self.proc.stdout.read(MIC_READ_BYTES)
                except (OSError, ValueError):       # closed under us
                    break
                if len(b) == len(spare) or self.stopping.is_set():
                    break
                spare = b[len(b) // 2 * 2:]
                x = np.frombuffer(b[:len(b) // 2 * 2], dtype="<i2")
                if rs is not None:
                    x = rs.resample_chunk(x)
                if len(x):
                    yield Frame(CH_ERIC, done * 1000 // SR, x.astype("<i2").tobytes())
                    done += len(x)
            if not self.stopping.is_set():
                try:
                    code = self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    code = None
                if code != 0:                       # 0 = the helper ended by itself: a clean end, like HelperSource
                    self.fatal = "The microphone stopped (exit %s). See listen.log." % code
        finally:
            self.close()
            drain.join(2)
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    stream.close()
                except (OSError, ValueError, AttributeError):
                    pass


# ------------------------------------------------------------------ main ----
def update_info(base, **fields) -> None:
    """Merge fields into listen.json (the marker regular voice refuses on while this pid lives)."""
    path = lc.listen_info_path(base)
    data = lc.read_json(path)
    data = data if isinstance(data, dict) else {}
    data.setdefault("started_at", time.time())
    data.update(fields)
    data["pid"] = os.getpid()
    lc.write_json(path, data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Larmor listen-only capture")
    ap.add_argument("--out", help="stream file (default: $LARMOR_LISTEN_STREAM or ~/.larmor/listen-stream.jsonl)")
    ap.add_argument("--app", action="append", default=[], help="bundle id of an app to capture (repeatable)")
    ap.add_argument("--sample", help="a recorded two-channel 16 kHz WAV instead of the capture helper")
    ap.add_argument("--hold", action="store_true", help="with --sample: stay up after the file ends")
    ap.add_argument("--mic-only", action="store_true",
                    help="capture the Mac mic alone (channel eric only) with the ear's mic helper, no capture helper")
    args = ap.parse_args(argv)
    base = lc.home()
    out = Path(args.out).expanduser().resolve() if args.out else lc.listen_stream_path(base)
    writer = StreamWriter(out)
    update_info(base, stream=str(out), **({"mode": "mic-only"} if args.mic_only else {}))
    if args.sample:
        source = FileSource(args.sample, hold=args.hold)
    elif args.mic_only:
        source = MicSource()
    else:
        cmd = [HELPER_BIN, "--rate", str(SR)]
        for app in args.app:
            cmd += ["--app", app]
        source = HelperSource(cmd)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: source.close())
    pipe = Pipeline(source, writer, lambda: Vad(VAD_MODEL), on_start=lambda: update_info(base, ready=True))
    code = 0
    try:
        pipe.run()
    except Exception as e:  # noqa: BLE001
        log("failed:", type(e).__name__, e)
        update_info(base, why="%s: %s" % (type(e).__name__, e))
        writer.abort()                              # a crash is not a clean stop: no end line
        return 1
    finally:
        source.close()                              # never leave the capture helper running
    if source.fatal:
        log(source.fatal)
        update_info(base, why=source.fatal)
        code = 1
    else:
        info = lc.read_json(lc.listen_info_path(base))
        if isinstance(info, dict) and info.get("pid") == os.getpid():
            try:
                lc.listen_info_path(base).unlink()
            except OSError:
                pass
    return code


if __name__ == "__main__":
    sys.exit(main())
