"""The menu bar's "Start voice": get /larmor typed into a live Claude Code session.

Voice mode can only start from inside a session (its MCP server runs start_voice), so the
menu types `/larmor` into the session's iTerm tab with `it2 session run`, the way Once Upon a
Diff types into a tab. The tab is found from the session's tty (never from a name), the text
is fixed here, and a session that is busy mid-turn is refused, because the line would queue
or land in a permission prompt.

Sessions come from ~/.claude/sessions/<pid>.json (pid, sessionId, cwd, name, status). The
first menu row is the last session that held voice mode (~/.larmor/last-voice.json, written
by the claim hook). Stdlib only, so it runs on either Python.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

LINE = "/larmor"
TITLE = "Start voice"
NO_IT2 = "Needs iTerm's it2 command (install it, then turn on iTerm > Settings > General > Magic > Python API)"
NOT_READY = "Larmor's engine isn't ready yet"
NONE_IDLE = "No idle Claude Code session"
LEASE_S = 90.0                      # the same lease larmor_server uses for the voice owner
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
    """Interactive sessions whose pid is running, newest activity first."""
    found = []
    for path in (directory or claude_dir()).glob("*.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if data.get("kind") != "interactive" or not _alive(data.get("pid")):
            continue
        found.append({"pid": data["pid"], "id": data.get("sessionId"), "cwd": data.get("cwd") or "",
                      "name": data.get("name") or Path(data.get("cwd") or "?").name,
                      "status": data.get("status"), "updated": data.get("updatedAt") or 0})
    return sorted(found, key=lambda s: -s["updated"])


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


def voice_state(base: Optional[Path] = None, now: Optional[float] = None) -> Dict[str, Any]:
    """{on, session_id}: on only while the holder is alive and listened within the lease."""
    now = time.time() if now is None else now
    try:
        data = json.loads(((base or home()) / "session").read_text())
    except (OSError, ValueError):
        return {"on": False, "session_id": None}
    held = bool(data.get("on")) and _alive(data.get("owner")) \
        and now - float(data.get("last_listen") or 0) <= LEASE_S
    return {"on": held, "session_id": data.get("session_id")}


def last_voice(base: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(((base or home()) / "last-voice.json").read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("session_id") else None


def rows(sessions: List[Dict[str, Any]], last: Optional[Dict[str, Any]], voice: Dict[str, Any],
         engine_ready: bool, it2: Optional[str]) -> List[Dict[str, Any]]:
    """The submenu: [{title, session (or None), enabled}]. The last voice owner comes first."""
    if not it2:
        return [{"title": NO_IT2, "session": None, "enabled": False}]
    if not engine_ready:
        return [{"title": NOT_READY, "session": None, "enabled": False}]
    names = {s["id"]: s["name"] for s in sessions}
    if voice["on"]:
        who = names.get(voice["session_id"], "another session")
        return [{"title": "Voice is already on in %s" % who, "session": None, "enabled": False}]
    idle = [s for s in sessions if s["status"] == "idle"]
    out = []
    first = next((s for s in sessions if last and s["id"] == last["session_id"]), None)
    if first:
        ok = first["status"] == "idle"
        out.append({"title": "Last: %s%s" % (first["name"], "" if ok else " (busy)"),
                    "session": first if ok else None, "enabled": ok})
    out += [{"title": s["name"], "session": s, "enabled": True} for s in idle if s is not first]
    return out or [{"title": NONE_IDLE, "session": None, "enabled": False}]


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
