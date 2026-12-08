"""Listen-only: a two-channel synthetic sample through the capture path gives exact stream lines.

The sample (fake_listen_helper.py) has tone bursts on both channels. It reaches the pipeline as the
capture helper's framing from a fake helper process (chunks that never line up with VAD frames), a
loudness stub stands in for Silero, and the STT is a fake that names the burst's tone and finishes
the utterances in a fixed order, so the stream file can be compared byte for byte. No microphone, no
screen capture, no engine, no ~/.larmor. Larmor's Python (numpy).
"""
import calendar
import json
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

try:
    import numpy as np
    import larmor_listen as ll
    import fake_listen_helper as fake
except Exception as exc:  # noqa: BLE001
    ll = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""

EPOCH = calendar.timegm((2026, 12, 8, 14, 0, 0))
HELPER = str(HERE / "fake_listen_helper.py")
FINISH_ORDER = ["one", "two", "three", "four", ".", "five"]       # the order the segmenter cuts them in

EXPECTED = (
    '{"type":"start","v":1,"started_at":"2026-12-08T14:00:00.000Z","source":"larmor"}\n'
    '{"type":"utterance","id":1,"t":160,"end":1440,"ch":"eric","text":"one"}\n'
    '{"type":"utterance","id":2,"t":2400,"end":3040,"ch":"eric","text":"two"}\n'
    '{"type":"utterance","id":3,"t":1280,"end":3520,"ch":"others","text":"three"}\n'
    '{"type":"utterance","id":4,"t":6400,"end":7040,"ch":"others","text":"four"}\n'
    '{"type":"utterance","id":5,"t":9600,"end":10240,"ch":"eric","text":"five"}\n'
    '{"type":"end","t":10240}\n'
)


class ChainedStt:
    """A fake Parakeet that answers from the tone and lets utterances finish only in FINISH_ORDER:
    each waits for the one before it to be written (the writer calls done()). Records every call."""

    def __init__(self):
        self.events = [threading.Event() for _ in FINISH_ORDER]
        self.calls = []

    def __call__(self, pcm):
        text = fake.tone_text(pcm)
        self.calls.append(text)
        i = FINISH_ORDER.index(text)
        if i and not self.events[i - 1].wait(10):
            raise AssertionError("%r never got its turn" % text)
        return text

    def done(self, text):
        self.events[FINISH_ORDER.index(text)].set()


class ChainedWriter(ll.StreamWriter if ll else object):
    stt = None

    def utterance(self, ch, t, end, text):
        try:
            return super().utterance(ch, t, end, text)
        finally:
            self.stt.done(text.strip())


def run_pipeline(path, source):
    stt = ChainedStt()
    writer = ChainedWriter(path, clock=lambda: EPOCH)
    writer.stt = stt
    ll.Pipeline(source, writer, fake.LoudnessScorer, transcribe=stt, end_s=0.8).run()
    return stt, (Path(path).read_text() if Path(path).exists() else "")


def helper_source(**extra):
    return ll.HelperSource(lambda run: [sys.executable, HELPER], backoff=(0,), **extra)


@unittest.skipIf(ll is None, SKIP)
class StreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "listen-stream.jsonl"

    def test_two_channel_sample_through_the_helper_framing_gives_exact_lines(self):
        stt, text = run_pipeline(self.path, helper_source())
        self.assertEqual(text, EXPECTED)
        self.assertEqual(sorted(stt.calls), sorted(FINISH_ORDER))     # the click was never sent to STT

    def test_every_line_is_json_and_ends_in_a_newline(self):
        _, text = run_pipeline(self.path, helper_source())
        self.assertTrue(text.endswith("\n"))
        lines = text.split("\n")[:-1]
        self.assertEqual([json.loads(line)["type"] for line in lines],
                         ["start"] + ["utterance"] * 5 + ["end"])
        self.assertEqual([json.loads(line)["id"] for line in lines[1:-1]], [1, 2, 3, 4, 5])

    def test_ids_follow_append_order_and_t_can_go_backwards_across_channels(self):
        recs = [json.loads(line) for line in run_pipeline(self.path, helper_source())[1].splitlines()]
        utt = [r for r in recs if r["type"] == "utterance"]
        self.assertGreater(utt[1]["t"], utt[2]["t"])                  # "two" (eric) landed before "three" (others)

    def test_a_recorded_wav_through_the_file_source_gives_the_same_lines(self):
        wav = Path(self.tmp.name) / "sample.wav"
        eric, others = fake.sample()
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.stack([eric, others], axis=1).astype("<i2").tobytes())
        _, text = run_pipeline(self.path, ll.FileSource(wav, chunk_ms=96))
        self.assertEqual(text, EXPECTED)

    def test_a_helper_restart_continues_t_and_writes_one_header(self):
        def cmd(run):
            args = [("--from-ms", "0", "--to-ms", "3200", "--exit", "1"), ("--from-ms", "3200")][run]
            return [sys.executable, HELPER, *args]

        _, text = run_pipeline(self.path, ll.HelperSource(cmd, backoff=(0,)))
        self.assertEqual(text, EXPECTED)                              # as if it had never stopped
        self.assertEqual(text.count('"type":"start"'), 1)

    def test_a_permission_exit_ends_with_a_notice_and_no_restart(self):
        for code in (2, 3, 4):
            src = ll.HelperSource(lambda run: [sys.executable, HELPER, "--no-frames", "--exit", str(code)],
                                  backoff=(0,))
            if self.path.exists():
                self.path.unlink()
            run_pipeline(self.path, src)
            self.assertEqual(src.fatal, ll.NOTICES[code])
            self.assertFalse(self.path.exists())                      # no audio, so no start and no end

    def test_helper_stderr_format_line_is_read(self):
        src = helper_source()
        run_pipeline(self.path, src)
        self.assertEqual(src.format, "FORMAT sr=16000 ch=2")

    def test_a_cut_frame_at_the_end_of_the_helper_output_is_dropped(self):
        import io
        import struct
        good = struct.pack("<BII", 1, 40, 4) + b"\x01\x00\x02\x00"
        cut = struct.pack("<BII", 0, 80, 100) + b"\x00" * 10
        frames = list(ll.read_frames(io.BytesIO(good + cut)))
        self.assertEqual(frames, [ll.Frame(1, 40, b"\x01\x00\x02\x00")])


@unittest.skipIf(ll is None, SKIP)
class WriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "s.jsonl"

    def test_empty_and_punctuation_only_text_is_dropped_and_takes_no_id(self):
        w = ll.StreamWriter(self.path, clock=lambda: EPOCH)
        self.assertIsNone(w.utterance("eric", 0, 10, " "))
        self.assertIsNone(w.utterance("eric", 0, 10, "..."))
        self.assertEqual(w.utterance("eric", 0, 10, " Hi. "), 1)
        self.assertEqual(w.utterance("others", 5, 20, "Ça va"), 2)
        w.close(30)
        lines = self.path.read_text().splitlines()
        self.assertEqual(lines[1], '{"type":"utterance","id":1,"t":0,"end":10,"ch":"eric","text":"Hi."}')
        self.assertEqual(lines[2], '{"type":"utterance","id":2,"t":5,"end":20,"ch":"others","text":"Ça va"}')

    def test_start_moves_the_old_stream_to_prev_and_nothing_is_rotated_by_size(self):
        self.path.write_text("old meeting\n")
        w = ll.StreamWriter(self.path, clock=lambda: EPOCH)
        w.start()
        self.assertEqual(Path(str(self.path) + ".prev").read_text(), "old meeting\n")
        w.close(0)
        self.assertEqual(self.path.read_text().splitlines()[-1], '{"type":"end","t":0}')

    def test_close_twice_writes_one_end_line(self):
        w = ll.StreamWriter(self.path, clock=lambda: EPOCH)
        w.start()
        w.close(1)
        w.close(2)
        self.assertEqual(self.path.read_text().count('"type":"end"'), 1)

    def test_the_path_comes_from_the_env_override(self):
        from unittest import mock
        import larmor_common as lc
        with mock.patch.dict("os.environ", {"LARMOR_LISTEN_STREAM": "/x/y.jsonl"}):
            self.assertEqual(lc.listen_stream_path(self.tmp.name), Path("/x/y.jsonl"))
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("LARMOR_LISTEN_STREAM", None)
            self.assertEqual(lc.listen_stream_path(self.tmp.name), Path(self.tmp.name) / "listen-stream.jsonl")


if __name__ == "__main__":
    unittest.main()
