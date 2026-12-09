"""Start, stop and status for listen-only capture (meeting mode). Run from the Larmor checkout with
Larmor's own Python (the menu bar's .venv-app):

    .venv-app/bin/python app/listen_ctl.py start [--out PATH] [--app BUNDLE_ID]... [--mic-only]
    .venv-app/bin/python app/listen_ctl.py stop
    .venv-app/bin/python app/listen_ctl.py status

Prints one JSON line and exits 0, or exits 1 when the command was refused (the reason is in "why"):
    {"ok": bool, "why": str, "listening": bool, "pid": int|null, "started_at": float|null,
     "stream": str|null, "last_utterance_t": int|null}
plus "mode": "mic-only" while a `start --mic-only` capture runs (the Mac mic alone, channel "eric" only,
through the ear's mic helper: no capture helper needed, same stream format); meeting mode has no "mode" key.
"last_utterance_t" is the "t" (ms) of the stream's last utterance line. Exit 2 is bad usage.

Off by default: nothing starts listen-only but `start`. Regular voice and listen-only never run
together: start is refused while voice is on (or any listen-only process is live), and regular voice
refuses while ~/.larmor/listen.json holds a live pid (larmor_server.start_voice, voice_ctl.start).
`start` also clears a pause file left by a dead voice session (the engine would unload Parakeet
10 minutes into the meeting) and waits for the engine to be ready. `stop` ends the process (it writes
the stream's end line and releases the helper) and regular voice works again with no restart.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import voice_start  # noqa: E402  (first: it puts the repo root on sys.path)
import larmor_common as lc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LISTEN_SCRIPT = str(ROOT / "larmor_listen.py")
LOG_NAME = "listen.log"
LOG_CAP = 5 * 1024 * 1024
READY_WAIT_S = 8.0          # after clearing a leftover pause, how long the engine gets to reload
START_WAIT_S = 15.0         # how long the capture gets to deliver its first audio
STOP_WAIT_S = 10.0          # SIGTERM to exit (flushes the open utterances through STT), then SIGKILL


def _wait(check, seconds, sleep=time.sleep) -> bool:
    end = time.time() + seconds
    while True:
        if check():
            return True
        if time.time() >= end:
            return False
        sleep(0.2)


def _helper_bin() -> str:
    return os.environ.get("LARMOR_LISTEN_BIN", str(ROOT / "native" / "larmor_listen"))


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except (OSError, TypeError, ValueError):
        return True


def spawn_listen(base: Path, out: Path, apps, mic_only: bool = False) -> subprocess.Popen:
    """The capture process, detached (it outlives this command), logging to listen.log."""
    log = base / LOG_NAME
    lc.rotate_log(log, LOG_CAP)
    cmd = [sys.executable, LISTEN_SCRIPT, "--out", str(out)]
    for app in apps:
        cmd += ["--app", app]
    if mic_only:
        cmd.append("--mic-only")
    env = dict(os.environ, LARMOR_HOME=str(base))
    with open(str(log), "ab") as f:
        return subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                                start_new_session=True)


def _unlink(path) -> None:
    try:
        Path(path).unlink()
    except OSError:
        pass


def start(base=None, out=None, apps=(), ready=None, spawn=None, kill=None, sleep=time.sleep,
          binary=None, wait_s: float = START_WAIT_S, mic_only: bool = False) -> str:
    """"" once the capture is delivering audio, else why not. The helpers are parameters so tests never
    start a capture, the engine or touch ~/.larmor. `mic_only` listens to the Mac mic alone and skips the
    capture-helper check (every other guard stays)."""
    home_dir = lc.home(base)
    ready = ready or voice_start.engine_ready
    spawn = spawn or spawn_listen
    kill = kill or os.kill
    if lc.listen_only_live(home_dir):
        return "Listen-only is already running"
    if voice_start.voice_state(home_dir)["on"]:
        return "Voice is on. Stop voice first (menu: Stop voice), then start listen-only."
    if not mic_only and not os.path.exists(binary or _helper_bin()):
        return "The capture helper isn't built yet (native/larmor_listen)"
    # A pause left by a dead voice session would make the engine unload Parakeet mid-meeting.
    cleared = (home_dir / "paused").exists() and lc.clear_pause(home_dir, "listen_ctl_start")
    if not _wait(ready, READY_WAIT_S if cleared else 0.0, sleep):
        return voice_start.NOT_READY
    stream = Path(out).expanduser().resolve() if out else lc.listen_stream_path(home_dir)
    proc = spawn(home_dir, stream, list(apps), **({"mic_only": True} if mic_only else {}))
    lc.write_json(lc.listen_info_path(home_dir), dict(
        {"pid": proc.pid, "started_at": time.time(), "stream": str(stream)}, **({"mode": "mic-only"} if mic_only else {})))
    if voice_start.voice_state(home_dir)["on"]:            # voice came on in the same moment: voice wins
        _end(proc.pid, kill)
        _unlink(lc.listen_info_path(home_dir))
        return "Voice came on while listen-only was starting. Stop voice first, then start listen-only."
    info = {}

    def up() -> bool:
        info.clear()
        data = lc.read_json(lc.listen_info_path(home_dir))
        info.update(data if isinstance(data, dict) else {})
        return bool(info.get("ready")) or proc.poll() is not None

    _wait(up, wait_s, sleep)
    if proc.poll() is None and voice_start.voice_state(home_dir)["on"]:
        # start_voice passed its own check before listen.json existed and wrote its session after the
        # check above: whoever sees both last backs out, and it is this side.
        _end(proc.pid, kill)
        _unlink(lc.listen_info_path(home_dir))
        return "Voice came on while listen-only was starting. Stop voice first, then start listen-only."
    if info.get("ready") and proc.poll() is None:
        return ""
    if proc.poll() is None:
        _end(proc.pid, kill)
        why = "Listen-only didn't start in %d s (see %s)" % (int(wait_s), home_dir / LOG_NAME)
    else:
        why = info.get("why") or "Listen-only stopped right after starting (see %s)" % (home_dir / LOG_NAME)
    _unlink(lc.listen_info_path(home_dir))
    return why


def _end(pid, kill) -> None:
    try:
        kill(pid, signal.SIGTERM)
    except OSError:
        pass


def stop(base=None, kill=None, alive=None, command_of=None, sleep=time.sleep,
         wait_s: float = STOP_WAIT_S) -> str:
    """"" once the capture has ended (its stream has the end line), else why not."""
    home_dir = lc.home(base)
    kill = kill or os.kill
    alive = alive or _pid_alive
    command_of = command_of or voice_start._command_of
    info = lc.read_json(lc.listen_info_path(home_dir))
    pid = info.get("pid") if isinstance(info, dict) else None
    if not (isinstance(pid, int) and pid > 0 and alive(pid)) or "larmor_listen" not in command_of(pid):
        _unlink(lc.listen_info_path(home_dir))              # a stale file (dead pid, or the pid was reused)
        return "Listen-only isn't running"
    kill(pid, signal.SIGTERM)
    if not _wait(lambda: not alive(pid), wait_s, sleep):
        kill(pid, signal.SIGKILL)
        _wait(lambda: not alive(pid), 2.0, sleep)
    _unlink(lc.listen_info_path(home_dir))
    return ""


def _last_utterance_t(stream):
    for rec in reversed(lc.read_jsonl_tail(stream, 64 * 1024)):
        if rec.get("type") == "utterance" and isinstance(rec.get("t"), int):
            return rec["t"]
    return None


def state(base=None, why: str = "") -> dict:
    home_dir = lc.home(base)
    live = lc.listen_only_live(home_dir)
    info = lc.read_json(lc.listen_info_path(home_dir)) if live else None
    info = info if isinstance(info, dict) else {}
    stream = info.get("stream")
    result = {"ok": not why, "why": why, "listening": live, "pid": info.get("pid"),
              "started_at": info.get("started_at"), "stream": stream,
              "last_utterance_t": _last_utterance_t(stream) if stream else None}
    if info.get("mode"):
        result["mode"] = info["mode"]
    return result


def main(argv) -> int:
    command, rest = (argv[1] if len(argv) > 1 else None), argv[2:]
    out, apps, mic_only, ok = None, [], False, command in ("start", "stop", "status")
    i = 0
    while ok and i < len(rest):
        if command == "start" and rest[i] == "--mic-only":
            mic_only = True
            i += 1
        elif command == "start" and rest[i] in ("--out", "--app") and i + 1 < len(rest):
            if rest[i] == "--out":
                out = rest[i + 1]
            else:
                apps.append(rest[i + 1])
            i += 2
        else:
            ok = False
    if not ok:
        print("usage: listen_ctl.py {start [--out PATH] [--app BUNDLE_ID]... [--mic-only]|stop|status}", file=sys.stderr)
        return 2
    try:
        why = start(out=out, apps=apps, mic_only=mic_only) if command == "start" else stop() if command == "stop" else ""
        result = state(None, why)
    except Exception as e:  # noqa: BLE001  (the board wants a line, not a traceback)
        result = state(None, "%s: %s" % (type(e).__name__, e))
    print(json.dumps(result), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
