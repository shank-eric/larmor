"""The menu bar's phone-bridge control (app/phone_bridge.py): start, stop, a bridge started
by hand, and which Python runs it. A stand-in larmor_phone.py listens on the sink port from
a temp Larmor home, so no real bridge, cert or LAN port is involved. Runs on both Pythons.
"""
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "app"))
sys.path.insert(0, str(HERE.parents[1]))

import phone_bridge  # noqa: E402
import phone_contracts as pc  # noqa: E402

STAND_IN = textwrap.dedent("""
    import argparse, json, socket, time
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("--home")
    args = parser.parse_args()
    port = json.loads((Path(args.home) / "phone.json").read_text())["sink_port"]
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen()
    print("bridge up", flush=True)
    try:
        while True:
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("bridge stopped", flush=True)
""")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class PhoneBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / "larmor-home"
        self.base.mkdir()
        self.port = free_port()
        pc.write_json(pc.config_path(self.base), {"sink_port": self.port})
        self.script = Path(self.tmp.name) / "larmor_phone.py"
        self.script.write_text(STAND_IN)
        self.saved_env = os.environ.pop(phone_bridge.PYTHON_ENV, None)
        self.addCleanup(self._restore_env)
        self.bridge = phone_bridge.PhoneBridge(self.base, script=self.script)
        self.addCleanup(self._stop_all)
        self.extra = []

    def _restore_env(self):
        if self.saved_env is not None:
            os.environ[phone_bridge.PYTHON_ENV] = self.saved_env

    def _stop_all(self):
        if self.bridge.ours:
            self.bridge.proc.kill()
            self.bridge.proc.wait()
        for proc in self.extra:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def wait_for(self, condition, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if condition():
                return
            time.sleep(0.05)
        self.fail("timed out")

    def start_by_hand(self, script):
        proc = subprocess.Popen([sys.executable, str(script), "--home", str(self.base)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.extra.append(proc)
        self.wait_for(lambda: phone_bridge.port_answers(self.port))
        return proc

    def test_start_then_stop(self):
        self.assertFalse(self.bridge.running)
        self.bridge.start()
        self.wait_for(lambda: phone_bridge.port_answers(self.port))
        self.assertTrue(self.bridge.ours)
        self.assertTrue(self.bridge.running)
        proc = self.bridge.proc
        self.bridge.stop()
        self.assertIsNotNone(proc.poll())
        self.assertFalse(self.bridge.running)
        log = (self.base / "phone.log").read_text()
        self.assertIn("bridge up", log)
        self.assertIn("bridge stopped", log)       # SIGINT, so the bridge cleans up

    def test_start_twice_runs_one_bridge(self):
        self.bridge.start()
        self.wait_for(lambda: phone_bridge.port_answers(self.port))
        first = self.bridge.proc
        self.bridge.start()
        self.assertIs(self.bridge.proc, first)

    def test_a_bridge_started_by_hand_shows_as_running_and_stops(self):
        proc = self.start_by_hand(self.script)
        self.assertTrue(self.bridge.running)
        self.assertFalse(self.bridge.ours)
        self.bridge.start()                         # already running: starts nothing
        self.assertIsNone(self.bridge.proc)
        self.bridge.stop()
        proc.wait(5)
        self.assertFalse(self.bridge.running)

    def test_stop_leaves_another_program_on_the_port_alone(self):
        other = Path(self.tmp.name) / "something_else.py"
        other.write_text(STAND_IN)
        proc = self.start_by_hand(other)
        self.bridge.stop()
        time.sleep(0.3)
        self.assertIsNone(proc.poll())

    def test_which_python_runs_the_bridge(self):
        self.assertEqual(phone_bridge.bridge_python(self.base, env={}), sys.executable)
        pc.write_json(pc.config_path(self.base),
                      {"sink_port": self.port, "bridge_python": "/opt/apple/python3"})
        self.assertEqual(phone_bridge.bridge_python(self.base, env={}), "/opt/apple/python3")
        env = {phone_bridge.PYTHON_ENV: "/usr/bin/python3"}
        self.assertEqual(phone_bridge.bridge_python(self.base, env=env), "/usr/bin/python3")


class StartingTests(unittest.TestCase):
    def test_a_process_that_does_not_exist_is_not_starting(self):
        self.assertFalse(phone_bridge.process_exists("no-such-larmor-script-xyz.py"))

    def test_a_running_process_naming_the_script_is_starting_until_it_listens(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "larmor_phone_probe_xyz.py"
            script.write_text("import time\ntime.sleep(30)\n")
            pc.write_json(pc.config_path(tmp), {"sink_port": 1})
            proc = subprocess.Popen([sys.executable, str(script)])
            self.addCleanup(proc.kill)
            bridge = phone_bridge.PhoneBridge(tmp, script=script)
            end = time.time() + 5
            while not bridge.starting and time.time() < end:
                time.sleep(0.05)
            self.assertEqual((bridge.starting, bridge.listening), (True, False))


if __name__ == "__main__":
    unittest.main()
