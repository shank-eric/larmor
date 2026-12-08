"""A stand-in for the capture helper (native/larmor_listen) and the synthetic two-channel sample the
listen-only tests feed through it. No microphone, no screen capture, no engine: pure arithmetic.

As a script it writes the helper's framing on stdout (u8 channel | u32 pts_ms | u32 nbytes | int16 pcm,
little-endian) in chunks that are not frame aligned, a "FORMAT" line on stderr, and exits with --exit.
    fake_listen_helper.py [--from-ms A] [--to-ms B] [--exit CODE] [--no-frames]
The sample is SAMPLE below; --from-ms/--to-ms send only that slice of it with pts restarting at 0, like a
restarted helper. Larmor's Python (numpy).
"""
import argparse
import struct
import sys

import numpy as np

SR = 16000
FRAME = 512
FRAME_MS = 32

# (channel, first frame, last frame, tone Hz): every edge is on a 32 ms frame boundary. One 32 ms frame = 512 samples.
#   eric   A  frames   5-44   300 Hz  "one"
#   eric   B  frames  75-94   500 Hz  "two"    (starts after A, lands before C: t regresses across channels)
#   others C  frames  40-79   700 Hz  "three"  + D frames 90-109, the same tone (a 320 ms gap: one utterance)
#   eric   click, frames 150-152, 1500 Hz: under the 0.3 s minimum, never transcribed
#   others E  frames 200-219  900 Hz  "four"
#   others F  frames 260-279 1100 Hz  STT returns "." : dropped, takes no id
#   eric   G  frames 300-319 1300 Hz  "five"    (still open when the audio ends: flushed)
BURSTS = [
    (0, 5, 44, 300), (0, 75, 94, 500), (1, 40, 79, 700), (1, 90, 109, 700), (0, 150, 152, 1500),
    (1, 200, 219, 900), (1, 260, 279, 1100), (0, 300, 319, 1300),
]
TOTAL_FRAMES = 320
TEXT = {300: "one", 500: "two", 700: "three", 900: "four", 1100: ".", 1300: "five", 1500: "click"}
CHUNKS = (1000, 1730, 702, 2048, 466)       # bytes per frame sent, even but never aligned to a VAD frame


def sample(total_frames=TOTAL_FRAMES, bursts=BURSTS, amp=0.3):
    """Two int16 arrays (eric, others), `total_frames` VAD frames long, silence plus the tone bursts."""
    chans = [np.zeros(total_frames * FRAME, dtype=np.int16) for _ in range(2)]
    for ch, first, last, hz in bursts:
        n = np.arange((last - first + 1) * FRAME)
        chans[ch][first * FRAME:(last + 1) * FRAME] = (amp * 32767 * np.sin(2 * np.pi * hz * n / SR)).astype(np.int16)
    return chans


def tone_text(pcm: bytes) -> str:
    """What the fake STT says: the loudest tone's text ('' for silence)."""
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if not len(x) or np.abs(x).max() < 100:
        return ""
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    hz = np.argmax(spec) * SR / len(x)
    return TEXT[min(TEXT, key=lambda f: abs(f - hz))]


class LoudnessScorer:
    """A stand-in for Silero: 0.9 for a loud frame, 0 for a quiet one. Counts its resets."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, frame):
        return 0.9 if float(np.abs(frame).mean()) > 0.01 else 0.0


def frames(from_ms=0, to_ms=None):
    """(channel, pts_ms, pcm) in time order: both channels advance together, chunk sizes cycling."""
    chans = sample()
    start = from_ms * SR // 1000 * 2
    end = (to_ms * SR // 1000 * 2) if to_ms is not None else len(chans[0]) * 2
    raw = [c.astype("<i2").tobytes() for c in chans]
    pos = [start, start]
    i = 0
    while pos[0] < end or pos[1] < end:
        for ch in (0, 1):
            n = CHUNKS[(i + ch) % len(CHUNKS)]
            chunk = raw[ch][pos[ch]:min(pos[ch] + n, end)]
            if chunk:
                pts = (pos[ch] - start) // 2 * 1000 // SR
                yield ch, pts, chunk
                pos[ch] += len(chunk)
        i += 1


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-ms", type=int, default=0)
    ap.add_argument("--to-ms", type=int)
    ap.add_argument("--exit", type=int, default=0)
    ap.add_argument("--no-frames", action="store_true")
    args, _ = ap.parse_known_args(argv[1:])
    print("FORMAT sr=16000 ch=2", file=sys.stderr, flush=True)
    out = sys.stdout.buffer
    if not args.no_frames:
        for ch, pts, pcm in frames(args.from_ms, args.to_ms):
            out.write(struct.pack("<BII", ch, pts, len(pcm)) + pcm)
        out.flush()
    return args.exit


if __name__ == "__main__":
    sys.exit(main(sys.argv))
