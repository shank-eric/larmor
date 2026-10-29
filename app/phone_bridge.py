"""The phone bridge as a menu-bar child: start it, stop it, and tell whether it's running.

The bridge (larmor_phone.py) runs on Larmor's own Python, the menu bar's (.venv-app).
LARMOR_PHONE_BRIDGE_PYTHON or "bridge_python" in ~/.larmor/phone.json override it, for
testing another Python. Its output goes to ~/.larmor/phone.log. Before starting it,
firewall() says whether the macOS firewall will let that Python take the phone's
connections (see firewall.py).

A bridge started by hand counts as running too: the local sink port answers. Stop
ends it as well, after checking that the process listening there is larmor_phone.py.
Nothing here restarts a bridge that exits, and nothing starts it at login.

Stdlib only, so it runs and is tested on both of Larmor's Pythons.
"""
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import firewall  # noqa: E402
import phone_contracts  # noqa: E402

BRIDGE_SCRIPT = HERE / "larmor_phone.py"
PYTHON_ENV = "LARMOR_PHONE_BRIDGE_PYTHON"
STOP_WAIT_S = 5


def bridge_python(base=None, env=None) -> str:
    env = os.environ if env is None else env
    configured = env.get(PYTHON_ENV) or phone_contracts.load_config(base).get("bridge_python")
    return configured or sys.executable


def port_answers(port: int, host: str = phone_contracts.SINK_HOST) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def listener_pid(port: int):
    """The pid listening on the local TCP port, or None."""
    try:
        output = subprocess.run(["lsof", "-nP", "-t", "-iTCP:%d" % port, "-sTCP:LISTEN"],
                                capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    pids = [int(line) for line in output.split() if line.isdigit()]
    return pids[0] if pids else None


def process_command(pid: int) -> str:
    try:
        return subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                              capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def process_exists(name: str) -> bool:
    """Is any running process's command line naming this script (a bridge that is starting)?"""
    try:
        return subprocess.run(["pgrep", "-f", name], capture_output=True, timeout=3).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class PhoneBridge:
    def __init__(self, base=None, script: Path = BRIDGE_SCRIPT):
        self.base = base
        self.script = script
        self.proc = None

    @property
    def home(self) -> Path:
        return phone_contracts.home(self.base)

    @property
    def sink_port(self) -> int:
        return int(phone_contracts.load_config(self.base)["sink_port"])

    @property
    def ours(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def firewall(self) -> "firewall.Verdict":
        return firewall.check(bridge_python(self.base))

    @property
    def running(self) -> bool:
        return self.ours or port_answers(self.sink_port)

    @property
    def listening(self) -> bool:
        """The sink port answers: a bridge process that has bound, not merely one that exists."""
        return port_answers(self.sink_port)

    @property
    def starting(self) -> bool:
        """A bridge process exists (ours, or one the menu bar just spawned) but isn't listening yet."""
        return (self.ours or process_exists(self.script.name)) and not self.listening

    def start(self, detach: bool = False) -> None:
        """detach: its own session, so a short-lived caller (the board's voice_ctl) ending, or
        being killed by its timeout, doesn't take the bridge with it."""
        if self.running:
            return
        self.home.mkdir(exist_ok=True)
        command = [bridge_python(self.base), str(self.script)]
        if self.base is not None:
            command += ["--home", str(self.base)]
        with open(self.home / "phone.log", "ab") as log:
            self.proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         cwd=str(self.script.parent),
                                         env=dict(os.environ, PYTHONUNBUFFERED="1"),
                                         start_new_session=detach)

    def stop(self) -> None:
        if self.ours:
            self.proc.send_signal(signal.SIGINT)        # the bridge exits cleanly on Ctrl-C
            try:
                self.proc.wait(STOP_WAIT_S)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
            return
        self.proc = None
        pid = listener_pid(self.sink_port)
        if pid is not None and self.script.name in process_command(pid):
            os.kill(pid, signal.SIGINT)
