"""The menu bar's "Start voice": get /larmor typed into a live Claude Code session.

Voice mode can only start from inside a session (its MCP server runs start_voice), so the
menu types `/larmor` into the session's iTerm tab with `it2 session run`, the way Once Upon a
Diff types into a tab. The tab is found from the session's tty (never from a name), the text
is fixed here, and a session that is busy mid-turn is refused, because the line would queue
or land in a permission prompt.

Sessions come from ~/.claude/sessions/<pid>.json (pid, sessionId, cwd, name, status). Claude Code
reports "shell" for an idle session with a background shell running, and can stay "busy" for one that has
finished its turn while background agents run. Neither is mid-turn: "shell" counts as
idle, and a busy status is checked against the session's transcript (a turn that has written its
turn_duration record is over: turn_ended). The
menu's first item is "Start voice in <last session>" (~/.larmor/last-voice.json, written by
the claim hook); a click on a busy last session waits for it to go idle (Pending). Stdlib only, so it runs on either Python.
"""
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

LINE = "/larmor"
TITLE = "Start voice"
NO_IT2 = "Needs iTerm's it2 command (install it, then turn on iTerm > Settings > General > Magic > Python API)"
NOT_READY = "Larmor's engine isn't ready yet"
NONE_IDLE = "No idle Claude Code session"
NONE_OTHER = "No other idle Claude Code session"
LAST_ENDED = "Last voice session ended"
WAIT_S = 300.0                      # how long a click on a busy session waits for it to go idle
# iTerm ships it2 inside the app (not on PATH), the same folders Once Upon a Diff's board looks in
IT2_DIRS = (
    "~/Applications/iTerm.app/Contents/Resources/utilities",
    "/Applications/iTerm.app/Contents/Resources/utilities",
    "~/.local/bin",
    "/opt/homebrew/bin",
    "/usr/local/bin",
)


def home() -> Path:
    return Path(os.environ.get("HOME", str(Path.home()))) / ".larmor"


def claude_dir() -> Path:
    return Path(os.environ.get("HOME", str(Path.home()))) / ".claude" / "sessions"


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except (OSError, TypeError, ValueError):
        return False


def _run(args: List[str]) -> Optional[str]:
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def tty_name(tty: Any) -> str:
    return str(tty or "").replace("\\/", "/").replace("/dev/", "").strip()


def live_sessions(directory: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Interactive sessions whose pid is running, newest activity first. A session Claude Code
    calls "shell" (idle, a background shell running), or busy only because background agents run
    with its turn finished, is listed as idle."""
    found = []
    for path in (directory or claude_dir()).glob("*.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if data.get("kind") != "interactive" or not _alive(data.get("pid")):
            continue
        status = data.get("status")
        if status == "shell":
            status = "idle"        # at its prompt, with a background shell still running
        elif status == "busy" and turn_ended(data.get("sessionId"), (directory or claude_dir()).parent / "projects"):
            status = "idle"        # between turns, with background agents still running
        found.append({"pid": data["pid"], "id": data.get("sessionId"), "cwd": data.get("cwd") or "",
                      "name": data.get("name") or Path(data.get("cwd") or "?").name,
                      "status": status, "updated": data.get("updatedAt") or 0})
    return sorted(found, key=lambda s: -s["updated"])


# System records that can follow a finished turn without starting another.
_AFTER_TURN = {"away_summary", "informational", "local_command", "compact_boundary"}
_TAIL_START = 64 * 1024
_TAIL_MAX = 4 * 1024 * 1024


def transcript_path(session_id: Any, projects: Optional[Path] = None) -> Optional[Path]:
    """~/.claude/projects/<folder>/<session id>.jsonl, or None."""
    sid = str(session_id or "")
    if not sid or "/" in sid or sid.startswith("."):
        return None
    for found in (projects or claude_dir().parent / "projects").glob("*/%s.jsonl" % sid):
        return found
    return None


def turn_ended(session_id: Any, projects: Optional[Path] = None) -> bool:
    """True when the session's transcript ends in a finished turn: the last turn record is the
    system turn_duration one Claude Code writes when a turn ends. Anything after it (a prompt, a
    background agent's report, tool use) means a turn is running. False when it can't tell
    (no transcript, unreadable, no real record yet), so the caller keeps trusting the status."""
    path = transcript_path(session_id, projects)
    if not path:
        return False
    try:
        with open(str(path), "rb") as f:
            size = f.seek(0, os.SEEK_END)
            want = _TAIL_START
            while True:
                start = max(0, size - want)
                f.seek(start)
                lines = f.read(size - start).split(b"\n")
                if start:
                    lines = lines[1:]                  # the first line may be cut in half
                for raw in reversed(lines):
                    try:
                        rec = json.loads(raw)
                    except ValueError:
                        continue
                    kind = rec.get("type") if isinstance(rec, dict) else None
                    if kind not in ("user", "assistant", "system"):
                        continue                       # book-keeping records of every other kind
                    if kind == "system":
                        if rec.get("subtype") == "turn_duration":
                            return True
                        if rec.get("subtype") in _AFTER_TURN:
                            continue
                    return False                       # a user or assistant record, or a hook summary
                if start == 0 or want >= _TAIL_MAX:
                    return False
                want *= 4
    except OSError:
        return False


def find_it2(env=None) -> Optional[str]:
    env = os.environ if env is None else env
    explicit = env.get("LARMOR_IT2")
    if explicit:
        return explicit if os.access(explicit, os.X_OK) else None
    on_path = shutil.which("it2", path=env.get("PATH"))
    if on_path:
        return on_path
    for folder in IT2_DIRS:
        candidate = os.path.expanduser(folder) + "/it2"
        if os.access(candidate, os.X_OK):
            return candidate
    return None


def tab_for_tty(it2: str, tty: str) -> Optional[str]:
    """The iTerm session id whose tty this is, or None."""
    listing = _run([it2, "session", "list", "--json"])
    try:
        tabs = json.loads(listing or "[]")
    except ValueError:
        return None
    for tab in tabs:
        if isinstance(tab, dict) and tab.get("id") and tty and tty_name(tab.get("tty")) == tty:
            return tab["id"]
    return None


def engine_ready(port: Optional[int] = None) -> bool:
    """True when the engine's /health says ready (the menu bar's check, for callers without the menu bar)."""
    port = port or int(os.environ.get("LARMOR_ENGINE_PORT", "8160"))
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=1) as r:
            return json.load(r).get("state") == "ready"
    except Exception:  # noqa: BLE001
        return False


def voice_state(base: Optional[Path] = None, now: Optional[float] = None) -> Dict[str, Any]:
    """{on, session_id, paused}: on while ~/.larmor/session says on and its owner (the session's
    MCP server) is alive. Not the 90 s listen lease: listen() blocks for minutes, so the lease
    lapses while voice is on. The server ends voice itself after 10 quiet minutes, and when the
    owner dies the file is stale."""
    home_dir = base or home()
    try:
        data = json.loads((home_dir / "session").read_text())
    except (OSError, ValueError):
        return {"on": False, "session_id": None, "paused": False}
    held = bool(data.get("on")) and _alive(data.get("owner"))
    return {"on": held, "session_id": data.get("session_id"), "paused": (home_dir / "paused").exists()}


def voice_items(voice: Dict[str, Any]) -> Dict[str, Any]:
    """Which voice rows the menu shows. Voice off: the Start rows. Voice on: Pause (Resume
    while paused) and Stop voice, and no Start rows, since there is nothing to start."""
    on = bool(voice.get("on"))
    paused = bool(voice.get("paused"))
    # A pause that outlived voice (an old server's end_voice leaves the file) keeps its Resume row,
    # so the icon and status line that read "paused" can be cleared.
    return {"start": not on, "pause": on or paused, "stop": on,
            "pause_title": "Resume voice" if voice.get("paused") else "Pause voice"}


def clear_pause(home_dir: Path, by: str) -> bool:
    """Remove the pause flag and, when this call removed it, log pause_cleared with `by` to
    metrics.jsonl (the server's _clear_pause and the phone's do the same, each with its own `by`)."""
    try:
        (home_dir / "paused").unlink()
    except OSError:
        return False
    try:
        with open(str(home_dir / "metrics.jsonl"), "a") as f:
            f.write(json.dumps({"kind": "pause_cleared", "by": by, "wall": time.time()}) + "\n")
    except OSError:
        pass
    return True


def set_paused(paused: bool, base: Optional[Path] = None, by: str = "menu_resume") -> str:
    """Pause or resume voice: the file the ear, server and Stop hook watch. "" when done, else
    why not (nothing to pause while voice is off). `by` names the caller in the pause_cleared log."""
    home_dir = base or home()
    flag = home_dir / "paused"
    if not paused:
        clear_pause(home_dir, by)
        return ""
    if not voice_state(home_dir)["on"]:
        return "Voice isn't on"
    home_dir.mkdir(exist_ok=True)
    flag.touch()
    return ""


def _command_of(pid) -> str:
    return (_run(["ps", "-p", str(int(pid)), "-o", "command="]) or "").strip()


def _ppid_of(pid) -> Optional[int]:
    out = (_run(["ps", "-p", str(int(pid)), "-o", "ppid="]) or "").strip()
    return int(out) if out.isdigit() else None


def stop_voice(base: Optional[Path] = None, now: Optional[float] = None, command_of=None,
               ppid_of=None, kill=None, grace_s: float = 3.0, sleep=time.sleep) -> str:
    """The menu's Stop voice. The menu can't call end_voice (it is a tool in the owning session's
    server), so it writes what end_voice writes, with the owner and session kept and
    stopped_by "menu": the Stop hook lets the turn end, and that server (which owns the ear)
    sees the marker and shuts the ear down and tells the agent. It clears paused last, once the
    ear is gone (the ear reopens the mic the moment the file goes).

    For a session whose server predates the marker, the ear is still up after grace_s seconds.
    Then it ends the ear itself, but only the one in ear.json that is larmor_ear.py AND is a
    child of the stopped session's server (the owner pid). Never the engine, never another
    session's ear. Blocks up to grace_s, so the menu calls it off its UI thread. Returns ""
    when voice was stopped, or why not."""
    home_dir = base or home()
    try:
        data = json.loads((home_dir / "session").read_text())
    except (OSError, ValueError):
        return "Voice isn't on"
    if not data.get("on") or not _alive(data.get("owner")):
        return "Voice isn't on"
    stopped = {"on": False, "since": time.time() if now is None else now, "stopped_by": "menu"}
    for key in ("owner", "session_id"):
        if data.get(key) is not None:
            stopped[key] = data[key]
    _write_session(home_dir, stopped)
    end = time.time() + grace_s
    while time.time() < end and _ear_pid(home_dir) is not None:
        sleep(0.25)
    # The server's _touch (every listen and speak) rewrites the whole file, so a Stop that landed
    # between its read and its write can be undone. Put the marker back before going further.
    again = _read_session(home_dir)
    if again.get("on") and again.get("owner") == data.get("owner"):
        stopped["since"] = time.time() if now is None else now
        _write_session(home_dir, stopped)
    sent = _end_ear_of(data.get("owner"), home_dir, command_of or _command_of,
                       ppid_of or _ppid_of, kill or os.kill)
    for _ in range(10 if sent else 0):             # up to 1 s for the ear to go before the mic may reopen
        if _ear_pid(home_dir) is None:
            break
        sleep(0.1)
    clear_pause(home_dir, "menu_stop")
    return ""


def _read_session(home_dir: Path) -> Dict[str, Any]:
    try:
        data = json.loads((home_dir / "session").read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_session(home_dir: Path, data: Dict[str, Any]) -> None:
    """Atomic, under a temp name of our own: the claim hook and the server write this file too."""
    tmp = home_dir / ("session.%d.%d.tmp" % (os.getpid(), time.monotonic_ns()))
    tmp.write_text(json.dumps(data))
    os.replace(tmp, home_dir / "session")


def _ear_pid(home_dir: Path) -> Optional[int]:
    """The pid in ear.json while that process is running, else None."""
    try:
        pid = int(json.loads((home_dir / "ear.json").read_text())["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return pid if _alive(pid) else None


def _end_ear_of(owner, home_dir: Path, command_of, ppid_of, kill) -> bool:
    """SIGTERM the ear in ear.json when it is larmor_ear.py and a child of owner. True if sent."""
    try:
        pid = int(json.loads((home_dir / "ear.json").read_text())["pid"])
        owner = int(owner)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if "larmor_ear.py" not in command_of(pid) or ppid_of(pid) != owner:
        return False
    try:
        kill(pid, signal.SIGTERM)
    except OSError:
        return False
    return True


def last_voice(base: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(((base or home()) / "last-voice.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("session_id") else None


def resume_row(sessions: List[Dict[str, Any]], last: Optional[Dict[str, Any]], voice: Dict[str, Any],
               engine_ready: bool, it2: Optional[str]) -> Optional[Dict[str, Any]]:
    """The one-click row for the last voice session: {title, session, busy}, or None when it
    doesn't apply (no it2, engine not ready, voice already on, no last session, or it ended)."""
    if not it2 or not engine_ready or voice["on"] or not last:
        return None
    s = next((x for x in sessions if x["id"] == last["session_id"]), None)
    if not s:
        return None
    busy = s["status"] != "idle"
    return {"title": "Start voice in %s%s" % (s["name"], " when idle" if busy else ""),
            "session": s, "busy": busy}


def idle_notice(name: str) -> str:
    return "%s is idle \u2014 click to start voice" % name


def armed_title(name: str) -> str:
    return "Starting voice in %s when idle\u2026 (click to cancel)" % name


def rows(sessions: List[Dict[str, Any]], last: Optional[Dict[str, Any]], voice: Dict[str, Any],
         engine_ready: bool, it2: Optional[str], resume: bool = False) -> List[Dict[str, Any]]:
    """The submenu: [{title, session (or None), enabled}]. The last voice owner comes first,
    unless resume is set: then the one-click row has it and this list is the other sessions."""
    if not it2:
        return [{"title": NO_IT2, "session": None, "enabled": False}]
    if not engine_ready:
        return [{"title": NOT_READY, "session": None, "enabled": False}]
    names = {s["id"]: s["name"] for s in sessions}
    if voice["on"]:
        who = names.get(voice["session_id"], "another session")
        return [{"title": "Voice is already on in %s%s" % (who, " (paused)" if voice.get("paused") else ""),
                 "session": None, "enabled": False}]
    idle = [s for s in sessions if s["status"] == "idle"]
    out = []
    first = next((s for s in sessions if last and s["id"] == last["session_id"]), None)
    if last and not first:
        out.append({"title": LAST_ENDED, "session": None, "enabled": False})
    if first and not resume:
        ok = first["status"] == "idle"
        out.append({"title": "Last: %s%s" % (first["name"], "" if ok else " (busy)"),
                    "session": first if ok else None, "enabled": ok})
    out += [{"title": s["name"], "session": s, "enabled": True} for s in idle if s is not first]
    if not any(r["session"] for r in out):
        out.append({"title": NONE_OTHER if resume else NONE_IDLE, "session": None, "enabled": False})
    return out


class Pending:
    """A click on a busy session: wait for it to go idle, then start voice in it. Pure
    bookkeeping (the caller owns the clock and the session list), so it tests without iTerm."""

    def __init__(self, session: Dict[str, Any], now: float, wait_s: float = WAIT_S):
        self.session = session
        self.deadline = now + wait_s

    def tick(self, now: float, sessions: List[Dict[str, Any]]) -> str:
        """'go' (idle now, start it), 'waiting', 'gone' (session ended) or 'timeout'."""
        fresh = next((s for s in sessions if s["id"] == self.session["id"]), None)
        if not fresh:
            return "gone"
        self.session = fresh
        if fresh["status"] == "idle":
            return "go"
        return "timeout" if now >= self.deadline else "waiting"


def start_in(session: Dict[str, Any], it2: Optional[str] = None, directory: Optional[Path] = None,
             tty_of=None) -> Optional[str]:
    """Types /larmor into the session's tab. None when typed, else why not. The status is read
    again here, because the menu's list can be a few seconds old."""
    it2 = it2 or find_it2()
    if not it2:
        return NO_IT2
    fresh = next((s for s in live_sessions(directory) if s["id"] == session["id"]), None)
    if not fresh:
        return "That session has ended"
    if fresh["status"] != "idle":
        return "%s is busy. Try again when it is waiting at its prompt." % fresh["name"]
    tty = tty_name((tty_of or _tty_of)(fresh["pid"]))
    if not tty:
        return "Couldn't find that session's terminal"
    tab = tab_for_tty(it2, tty)
    if not tab:
        return "No iTerm tab for that session (it may run in another terminal)"
    if _run([it2, "session", "run", LINE, "--session", tab]) is None:
        return "iTerm could not type into the tab"
    return None


def _tty_of(pid) -> str:
    return (_run(["ps", "-o", "tty=", "-p", str(int(pid))]) or "").strip()


def confirmed(session_id: str, wait_s: float = 15.0, base: Optional[Path] = None, sleep=time.sleep) -> bool:
    """True once voice is on and claimed by this session, within wait_s."""
    end = time.time() + wait_s
    while True:
        state = voice_state(base)
        if state["on"] and state["session_id"] == session_id:
            return True
        if time.time() >= end:
            return False
        sleep(0.5)
