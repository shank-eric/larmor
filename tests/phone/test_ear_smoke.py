"""Smoke tests for larmor_ear.main().

On 10/22 main() crashed at start because a local `pc` shadowed `import phone_contracts as pc`,
and no unit test ran main(). MainRunTests runs the real main() against fakes: a mic that
plays a short burst of "speech" and then ends, a VAD that scores loudness, a Smart Turn that
always says done, and a canned transcript. No models load, no audio device opens, and every
Larmor file lives in a temp dir. MainShadowingTests checks the symbol table as well.
Larmor's Python 3.12.
"""
import ast
import json
import os
import symtable
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
    import larmor_ear as ear
except Exception as exc:  # noqa: BLE001
    ear = None
    SKIP = "needs Larmor's Python 3.12: %s" % exc
else:
    SKIP = ""

import phone_contracts as pc  # noqa: E402

TRANSCRIPT = "hello from the smoke test"
CHUNK_FRAMES = 4                        # mic chunks of 4 VAD frames (128 ms)


def module_uses(node, alias):
    """True when the function reads `alias.something`, which is how a module alias is used."""
    for sub in ast.walk(node):
        if (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                and sub.value.id == alias):
            return True
    return False


SOURCE = Path(__file__).resolve().parents[2] / "larmor_ear.py"


def function_table(top, name):
    for child in top.get_children():
        if child.get_type() == "function" and child.get_name() == name:
            return child
    raise AssertionError("no function %s" % name)


@unittest.skipIf(ear is None, SKIP)
class MainShadowingTests(unittest.TestCase):
    def test_main_exists(self):
        self.assertTrue(callable(ear.main))

    def test_main_has_no_local_that_shadows_a_module_alias_it_uses(self):
        """A local that has the name of an imported module alias makes the name local for the
        whole function, so `alias.attr` in main() raises UnboundLocalError at start. main() still
        has a local `pc` (the Smart Turn probability), which is fine only while main() reads the
        module through its full name, `phone_contracts`, as it does since 17e95d0."""
        text = SOURCE.read_text()
        top = symtable.symtable(text, str(SOURCE), "exec")
        aliases = {s.get_name() for s in top.get_symbols() if s.is_imported()}
        self.assertIn("pc", aliases)           # the alias that bit us
        main_table = function_table(top, "main")
        local_aliases = {s.get_name() for s in main_table.get_symbols()
                         if s.get_name() in aliases and s.is_local()}
        main_ast = next(n for n in ast.parse(text).body
                        if isinstance(n, ast.FunctionDef) and n.name == "main")
        broken = sorted(a for a in local_aliases if module_uses(main_ast, a))
        self.assertEqual(broken, [], "main() uses a module alias that it also assigns: %s" % broken)


class FakeMicAudio:
    """Audio's surface for main(): one second of quiet, one of loud "speech", three of quiet,
    then the helper "exits" (frames() ends), which makes main() return."""

    def __init__(self):
        self.state = "starting"
        self.mic_rate = ear.SR
        self.ref_rate = 48000
        self.starts = 0
        self.closed = False

    @property
    def up(self):
        return self.state == "up"

    def start(self):
        self.starts += 1
        self.state = "up"

    def stop(self, state="paused"):
        self.state = state

    def close(self):
        self.closed = True
        self.stop("stopped")

    def play(self, pcm):
        pass

    def flush(self):
        pass

    def frames(self):
        chunk = ear.FRAME * CHUNK_FRAMES
        seconds_per_chunk = chunk / ear.SR
        quiet = np.zeros(chunk, dtype=np.float32)
        loud = (0.3 * np.sin(np.arange(chunk) * 2 * np.pi * 220 / ear.SR)).astype(np.float32)
        for seconds, samples in ((1.0, quiet), (1.0, loud), (3.0, quiet)):
            for _ in range(int(seconds / seconds_per_chunk)):
                time.sleep(0.002)               # leave the transcript thread room to finish
                yield samples


class LoudnessVad:
    def __init__(self, path=None):
        pass

    def reset(self):
        pass

    def __call__(self, frame):
        return 0.9 if float(np.abs(frame).mean()) > 0.01 else 0.0


class AlwaysDoneTurn:
    def __init__(self, *args):
        self.calls = 0

    def p_complete(self, audio):
        self.calls += 1
        return 0.99


class FakePhoneSink:
    def __init__(self, url, on_activity=None, retry_s=2.0):
        self.url = url
        self.on_activity = on_activity
        self.connected = False
        self.ref_rate = pc.TTS_RATE

    def play(self, pcm):
        pass

    def flush(self):
        pass


class FakeMouth:
    """Mouth's surface for main()'s barge-in. The mic fake sets speaking and sounding; pause,
    resume and stop are recorded with the mic chunk being heard at the time."""

    def __init__(self, sink, base=None, voice=None):
        self.cur_sink = sink
        self.holding = False
        self.speaking = self.sounding = self.paused = False
        self.play_until = 0.0                   # when the reply last ended (the burst guard's reply gap)
        self.chunk = 0
        self.events = []

    def pause(self):
        self.paused = True
        self.events.append(("pause", self.chunk))

    def resume(self):
        self.paused = False
        self.events.append(("resume", self.chunk))

    def stop(self):
        self.speaking = self.sounding = self.paused = False
        self.events.append(("stop", self.chunk))
        return True


@unittest.skipIf(ear is None, SKIP)
class MainRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        names = ("Audio", "Vad", "SmartTurn", "PhoneSink", "transcribe", "ThreadingHTTPServer",
                 "ENGINE", "OUT", "INFO", "PAUSED", "BASE", "ROUTER", "Mouth")
        saved = {name: getattr(ear, name) for name in names}
        saved_control = (ear.Control.mouth, ear.Control.audio)
        self.addCleanup(self._restore, saved, saved_control)
        self.audio = FakeMicAudio()
        self.servers = []
        real_server = ear.ThreadingHTTPServer

        def tracked_server(*args, **kwargs):
            server = real_server(*args, **kwargs)
            self.servers.append(server)
            return server

        ear.Audio = lambda: self.audio
        ear.Vad = LoudnessVad
        ear.SmartTurn = AlwaysDoneTurn
        ear.PhoneSink = FakePhoneSink
        ear.transcribe = lambda audio: TRANSCRIPT
        ear.ThreadingHTTPServer = tracked_server
        ear.ENGINE = "http://127.0.0.1:9"       # /warm fails quietly, as with no engine
        ear.OUT = self.base / "turns.jsonl"
        ear.INFO = self.base / "ear.json"
        ear.PAUSED = self.base / "paused"
        ear.BASE = self.base
        self._wait_for_barge_checks()

    @staticmethod
    def _restore(saved, saved_control):
        for name, value in saved.items():
            setattr(ear, name, value)
        ear.Control.mouth, ear.Control.audio = saved_control

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def _wait_for_barge_checks(self):
        """The fake mic plays a few times faster than real time, so a barge-in speaker check on its own
        thread (whose answer is due in half a real second) could land after the loud stretch was over,
        and a loaded machine would flip the verdict to fail_open. The ear loop waits for each check's
        answer instead, as it effectively does at real time."""
        from unittest import mock
        import speaker_log
        real = speaker_log.SpeakerLog.barge_check

        def barge_check(this, *args, **kwargs):
            check = real(this, *args, **kwargs)
            deadline = time.time() + 20.0
            while check.verdict is None and time.time() < deadline:
                time.sleep(0.002)
            return check
        patch = mock.patch.object(speaker_log.SpeakerLog, "barge_check", barge_check)
        patch.start()
        self.addCleanup(patch.stop)

    def start_main(self):
        errors = []

        def run():
            try:
                ear.main()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, errors

    def finish(self, thread, errors, timeout=20.0):
        thread.join(timeout)
        self.assertFalse(thread.is_alive(), "main() didn't return after the mic ended")
        self.assertEqual(errors, [])

    def turns(self):
        return pc.read_jsonl(ear.OUT)

    def test_main_hears_a_turn_and_exits_when_the_mic_ends(self):
        patcher = mock.patch.dict(os.environ, {"LARMOR_SPEAKER_LOG": "1"})    # the log is off with the gate off
        patcher.start()
        self.addCleanup(patcher.stop)
        thread, errors = self.start_main()
        self.finish(thread, errors)
        turns = self.turns()
        self.assertEqual([(t["channel"], t["text"]) for t in turns], [("mic", TRANSCRIPT)])
        self.assertEqual(self.audio.starts, 1)
        self.assertTrue(self.audio.closed)
        self.assertFalse(ear.INFO.exists(), "main() removes ear.json on the way out")
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_MAC)
        speaker_lines = self.speaker_lines()
        self.assertEqual([line["wall_clock"] for line in speaker_lines], [turns[0]["wall_clock"]])
        self.assertEqual(len(speaker_lines[0]["emb"]), 256)

    def speaker_lines(self, timeout=10.0, kind=None):
        """The speaker log is written on a background thread, after the turn. With `kind`, wait
        for a line of that kind too."""
        path = self.base / "speaker.jsonl"
        deadline = time.time() + timeout
        while time.time() < deadline and not (
                path.exists() and (kind is None or any(line.get("kind") == kind for line in pc.read_jsonl(path)))):
            time.sleep(0.05)
        return pc.read_jsonl(path)

    def gate_run(self, mode, threshold, away=False, **gate):
        """main() with two seconds of loud "speech" (long enough to be gated) and the gate switched
        through speaker-gate.json, against a voiceprint no turn can reach when threshold > 1."""
        import speaker_log
        (self.base / speaker_log.VOICEPRINT_NAME).write_text(json.dumps(
            {"model": speaker_log.MODEL_NAME, "threshold": threshold, "vector": [1.0] * 256}))
        (self.base / speaker_log.GATE_FILE).write_text(json.dumps(dict(gate, mode=mode)))
        if away:
            pc.write_json(pc.away_path(self.base), pc.away_record(True, by="phone", keep_mac_mic=True))

        class LongAudio(FakeMicAudio):
            def frames(inner):
                chunk = ear.FRAME * CHUNK_FRAMES
                quiet = np.zeros(chunk, dtype=np.float32)
                loud = (0.3 * np.sin(np.arange(chunk) * 2 * np.pi * 220 / ear.SR)).astype(np.float32)
                for seconds, samples in ((1.0, quiet), (2.0, loud), (3.0, quiet)):
                    for _ in range(int(seconds / (chunk / ear.SR))):
                        # the quiet after the turn at near real time: the speaker windows of a gated
                        # turn are scored by the real model while it lasts
                        time.sleep(0.04 if samples is quiet else 0.002)
                        yield samples

        self.audio = LongAudio()
        thread, errors = self.start_main()
        if away:
            time.sleep(0.5)
            pc.away_path(self.base).unlink()
        self.finish(thread, errors)
        return self.turns(), self.speaker_lines()

    def test_gate_on_drops_a_turn_that_does_not_match_and_logs_the_decision(self):
        turns, _ = self.gate_run("on", 2.0)
        self.assertEqual(turns, [])
        lines = self.speaker_lines(kind="windows")
        self.assertEqual([(line["gate"], line["gate_mode"], line["text"], line["windows"])
                          for line in lines if "kind" not in line], [("drop", "on", TRANSCRIPT, True)])
        windows = [line for line in lines if line.get("kind") == "windows"]
        self.assertEqual([(line["outcome"], line["emitted"], line["cut_text"]) for line in windows],
                         [("drop", False, TRANSCRIPT)])

    def test_gate_on_lets_a_matching_turn_through_with_one_speaker_line(self):
        turns, _ = self.gate_run("on", -2.0, cluster_threshold=-2.0)
        self.assertEqual([t["text"] for t in turns], [TRANSCRIPT])
        lines = self.speaker_lines(kind="windows")
        self.assertEqual([line["gate"] for line in lines if "kind" not in line], ["pass"])
        windows = [line for line in lines if line.get("kind") == "windows"]
        self.assertEqual([(line["outcome"], line["emitted"], line["text"], line["cuts"]) for line in windows],
                         [("pass", True, TRANSCRIPT, [])])
        self.assertEqual(windows[0]["wall_clock"], turns[0]["wall_clock"])

    def test_windows_off_is_the_whole_turn_gate_as_before(self):
        turns, lines = self.gate_run("on", 2.0, windows=False)
        self.assertEqual(turns, [])
        self.assertEqual([(line["gate"], line["gate_mode"], line["text"]) for line in lines],
                         [("drop", "on", TRANSCRIPT)])

    def test_gate_off_without_the_env_writes_no_speaker_log(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("LARMOR_SPEAKER_LOG", None)
            turns, lines = self.gate_run("off", 2.0)
        self.assertEqual([t["text"] for t in turns], [TRANSCRIPT])
        self.assertEqual(lines, [])

    def test_gate_off_and_away_mode_while_not_away_only_log(self):
        patcher = mock.patch.dict(os.environ, {"LARMOR_SPEAKER_LOG": "1"})    # the log is off with the gate off
        patcher.start()
        self.addCleanup(patcher.stop)
        for mode in ("off", "away"):
            with self.subTest(mode=mode):
                (self.base / "turns.jsonl").unlink(missing_ok=True)
                (self.base / "speaker.jsonl").unlink(missing_ok=True)
                turns, lines = self.gate_run(mode, 2.0)
                self.assertEqual([t["text"] for t in turns], [TRANSCRIPT])
                self.assertEqual(len(lines), 1)
                self.assertNotIn("gate", lines[0])

    def tv_run(self, gate=None):
        """main() hearing 1 s of quiet, then 3 s of "TV" voice: a reply is queued as it starts and
        becomes audible 1.5 s in. Chunks are paced at 20 ms so a speaker check can answer in time.
        Returns the mouth's events and the chunk at which the reply became audible."""
        import speaker_log
        (self.base / speaker_log.VOICEPRINT_NAME).write_text(json.dumps(
            {"model": speaker_log.MODEL_NAME, "threshold": -2.0, "vector": [1.0] * 256}))
        if gate is not None:
            (self.base / speaker_log.GATE_FILE).write_text(json.dumps(gate))
        ear.Mouth = FakeMouth
        chunk_s = ear.FRAME * CHUNK_FRAMES / ear.SR
        audible_at = int(2.5 / chunk_s)

        class TvAudio(FakeMicAudio):
            def frames(inner):
                chunk = ear.FRAME * CHUNK_FRAMES
                quiet = np.zeros(chunk, dtype=np.float32)
                loud = (0.3 * np.sin(np.arange(chunk) * 2 * np.pi * 220 / ear.SR)).astype(np.float32)
                schedule = [quiet] * int(1.0 / chunk_s) + [loud] * int(3.0 / chunk_s) + [quiet] * int(3.0 / chunk_s)
                for index, samples in enumerate(schedule):
                    mouth = ear.Control.mouth
                    if mouth is not None and not any(kind == "stop" for kind, _ in mouth.events):
                        mouth.chunk = index
                        mouth.speaking = int(1.0 / chunk_s) <= index < int(4.0 / chunk_s) or mouth.paused
                        mouth.sounding = mouth.paused or (mouth.speaking and index >= audible_at)
                    time.sleep(0.02)
                    yield samples

        self.audio = TvAudio()
        thread, errors = self.start_main()
        self.finish(thread, errors, timeout=30.0)
        return ear.Control.mouth.events, audible_at

    def test_voice_before_the_reply_is_audible_does_not_stop_it(self):
        events, audible_at = self.tv_run()
        self.assertEqual([kind for kind, _ in events], ["pause", "stop"])
        (_, paused_at), (_, stopped_at) = events
        self.assertGreaterEqual(paused_at, audible_at, "paused before the reply made a sound")
        self.assertGreaterEqual(stopped_at, audible_at + 7, "0.9 s of voice heard over the reply")

    def test_gate_on_keeps_talking_over_a_voice_under_the_barge_threshold(self):
        events, _ = self.tv_run({"mode": "on", "barge_threshold": 2.0})
        self.assertEqual(events, [])
        barges = [line for line in self.speaker_lines() if line.get("kind") == "barge"]
        self.assertGreaterEqual(len(barges), 1)
        self.assertEqual({line["barge"] for line in barges}, {"ignore"})

    def test_gate_on_stops_for_a_voice_at_or_above_the_barge_threshold(self):
        events, audible_at = self.tv_run({"mode": "on", "barge_threshold": -2.0})
        self.assertEqual([kind for kind, _ in events], ["pause", "stop"])
        self.assertGreaterEqual(events[0][1], audible_at + 4, "paused only after 0.5 s was scored")
        barges = [line for line in self.speaker_lines() if line.get("kind") == "barge"]
        self.assertEqual([line["barge"] for line in barges], ["pass"])

    def test_main_starts_in_away_mode_without_the_mic_then_opens_it(self):
        pc.write_json(pc.away_path(self.base), pc.away_record(True, by="phone"))
        thread, errors = self.start_main()
        deadline = time.time() + 5
        while not ear.INFO.exists() and time.time() < deadline:
            time.sleep(0.02)
        info = json.loads(ear.INFO.read_text())
        self.assertGreater(info["port"], 0)
        time.sleep(0.2)
        self.assertEqual(self.audio.starts, 0, "Away mode keeps the Mac mic closed")
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_PHONE)
        pc.away_path(self.base).unlink()        # "I'm back"
        self.finish(thread, errors)
        self.assertEqual(self.audio.starts, 1)
        self.assertEqual(pc.read_route(self.base), pc.ROUTE_MAC)
        self.assertEqual([t["text"] for t in self.turns()], [TRANSCRIPT])


if __name__ == "__main__":
    unittest.main()
