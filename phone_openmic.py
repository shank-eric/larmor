"""Open mic (hands-free) for the phone: cuts a stream of 20 ms frames into turns.

The page streams 16 kHz int16 frames all the time while open mic is on. The Segmenter
here is a plain energy gate (no numpy, no models: the bridge stays stdlib-only):
speech starts when enough recent frames are over a threshold (a multiple of the room's
slowly tracked noise floor, never below an absolute minimum) and ends after a stretch
of quiet. It counts frames, not seconds, so it is deterministic. The ear's own Silero
gate and transcript check still judge each turn after it is cut (/inject).

Echo: while the phone is playing a reply (Conn.play_until), or just after, the caller
passes hold=True. Frames in a hold are dropped, an open segment is closed, and nothing
in a hold teaches the noise floor.

Python 3.9 compatible. No imports of larmor_ear or larmor_server.
"""
from __future__ import annotations

import math
import sys
import time
from array import array
from collections import deque
from typing import Any, Deque, Dict, Optional

import phone_contracts as pc

FRAME_S = pc.FRAME_MS / 1000.0
PAGE_JITTER_S = 0.12              # phone/player.js JITTER_S: its lead when it starts or runs dry


def clock() -> float:
    return time.monotonic()      # tests replace this


def advance_playhead(play_until: float, nbytes: int) -> float:
    """Where the page's playhead ends after `nbytes` more of 24 kHz int16 audio, the same
    arithmetic as player.js schedule(): back to back, with a short lead after running dry."""
    start = max(play_until, clock() + PAGE_JITTER_S)
    return start + nbytes / float(pc.TTS_RATE * 2)


def rms(frame: bytes) -> float:
    n = len(frame) // 2
    if n == 0:
        return 0.0
    a = array("h")
    a.frombytes(frame[:n * 2])
    if sys.byteorder == "big":
        a.byteswap()
    return math.sqrt(sum(x * x for x in a) / n)


class Segmenter:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        c = dict(pc.OPEN_MIC_DEFAULTS)
        c.update(cfg or {})
        self.cfg = c
        self.onset_window = max(1, int(c["onset_window"]))
        self.onset_frames = max(1, int(c["onset_frames"]))
        self.end_frames = max(1, int(round(c["end_s"] / FRAME_S)))
        self.tail_frames = max(0, int(round(c["tail_s"] / FRAME_S)))
        self.max_frames = max(1, int(round(c["max_s"] / FRAME_S)))
        pre = int(round(c["pre_roll_s"] / FRAME_S))
        self.floor = 0.0
        self.last_floor_log = 0.0
        self._ring = deque(maxlen=self.onset_window + pre)    # type: Deque[bytes]
        self._voiced = deque(maxlen=self.onset_window)         # type: Deque[bool]
        self._seg = []                                          # type: list
        self.active = False
        self._quiet = 0               # frames of quiet at the end of the open segment
        self.peak = 0.0
        self.reset()

    def reset(self) -> None:
        self._ring.clear()
        self._voiced.clear()
        self._seg = []
        self.active = False
        self._quiet = 0
        self.peak = 0.0

    def threshold(self) -> float:
        return max(float(self.cfg["abs_min_rms"]), self.floor * float(self.cfg["ratio"]))

    def _learn(self, level: float, thr: float) -> None:
        if self.floor <= 0.0:
            self.floor = level
        elif level > thr:
            self.floor += 0.002 * (level - self.floor)     # loud: creep, so speech cannot move it
        elif level < self.floor:
            self.floor += 0.1 * (level - self.floor)       # quieter room: follow quickly
        else:
            self.floor += 0.02 * (level - self.floor)      # a fan or traffic coming up: follow

    def feed(self, frame: bytes, hold: bool = False) -> Optional[str]:
        """One frame in. Returns "start" (a turn began: take() holds its audio so far),
        "end" (the turn is over: take() it), or None."""
        if hold:
            was = self.active
            self._ring.clear()
            self._voiced.clear()
            self._quiet = 0
            if was:
                self.active = False
                return "end"
            return None
        level = rms(frame)
        thr = self.threshold()
        if not self.active:
            self._ring.append(frame)
            self._voiced.append(level > thr)
            self._learn(level, thr)
            if sum(self._voiced) >= self.onset_frames:
                self.active = True
                self._seg = list(self._ring)
                self._ring.clear()
                self._voiced.clear()
                self._quiet = 0
                self.peak = level
                return "start"
            return None
        self._seg.append(frame)
        self.peak = max(self.peak, level)
        self._quiet = 0 if level > thr * 0.7 else self._quiet + 1
        if self._quiet >= self.end_frames or len(self._seg) >= self.max_frames:
            self.active = False
            return "end"
        return None

    def take(self) -> bytes:
        """The audio of the turn just cut, trailing quiet trimmed to tail_s. Clears it."""
        seg = self._seg
        extra = self._quiet - self.tail_frames
        if extra > 0:
            seg = seg[:len(seg) - extra]
        self._seg = []
        self._quiet = 0
        return b"".join(seg)
