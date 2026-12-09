"""A stand-in for the ear's mic helper (native/larmor_audio), for the listen-only mic-only tests. No
microphone, no audio unit: it writes the eric channel of the synthetic sample (fake_listen_helper.py) as
int16 mono PCM on stdout in chunks of odd size, after the helper's stderr lines (REF_FORMAT, then
"FORMAT sr=N ch=1"). Anything written to its stdin is ignored. Larmor's Python (numpy).
    fake_mic_helper.py [--rate N] [--exit CODE] [--no-format] [--hang]
--rate N repeats each sample to N Hz (a multiple of 16000), like a mic that runs at 48 kHz.
"""
import argparse
import sys
import time

import numpy as np

import fake_listen_helper as fake

CHUNKS = (4001, 1999, 4096, 777)             # odd byte counts: a sample can be cut between two writes


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=int, default=16000)
    ap.add_argument("--exit", type=int, default=0)
    ap.add_argument("--no-format", action="store_true")
    ap.add_argument("--hang", action="store_true", help="stay up after the audio ends (a live mic gone quiet)")
    args = ap.parse_args(argv[1:])
    if not args.no_format:
        print("REF_FORMAT sr=48000 ch=1", file=sys.stderr, flush=True)
        print("FORMAT sr=%d ch=1" % args.rate, file=sys.stderr, flush=True)
        eric = fake.sample()[0]
        data = np.repeat(eric, args.rate // 16000).astype("<i2").tobytes()
        out = sys.stdout.buffer
        pos, i = 0, 0
        while pos < len(data):
            n = CHUNKS[i % len(CHUNKS)]
            out.write(data[pos:pos + n])
            out.flush()
            pos, i = pos + n, i + 1
    if args.hang:
        time.sleep(60)
    return args.exit


if __name__ == "__main__":
    sys.exit(main(sys.argv))
