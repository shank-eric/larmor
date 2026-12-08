"""Shared contracts for Larmor's processes: paths, log rotation and tail reads, the spoken
records, and the ear's /say, /state and /stop shapes.

No business logic. Standard library only, and it must
not import larmor_ear, larmor_server or anything that loads speech models.
Every path helper takes a base directory (default ~/.larmor) so tests can use
a temp dir.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


class ContractError(ValueError):
    """A message or record does not match the contract."""


# ----------------------------------------------- ear /say, /state, /stop ----
# Wire format is fixed: old and new processes (server, ear) talk to each other
# across restarts, so paths, methods, JSON keys and key order do not change.
EAR_HOST = "127.0.0.1"
SAY_PATH = "/say"
STATE_PATH = "/state"
STOP_PATH = "/stop"
SAY_TIMEOUT_S = 5                   # the MCP server's POST /say
STATE_TIMEOUT_S = 1                 # the MCP server's GET /state
SAY_PAUSED = "paused"
SAY_LOADING = "loading"


def ear_url(ear_port: int, path: str) -> str:
    """Request URL on the ear's control port (SAY_PATH, STATE_PATH or STOP_PATH)."""
    return "http://%s:%d%s" % (EAR_HOST, ear_port, path)


def say_request(text: str, msg_id: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """POST /say body: {text, msg_id, meta: {wall, session_id, project} | null}."""
    return {"text": text, "msg_id": msg_id, "meta": meta}


def say_refused(reason: str) -> Dict[str, Any]:
    """/say answer when nothing was queued: paused or loading."""
    if reason == SAY_PAUSED:
        return {"ok": False, "paused": True, "queued": 0}
    if reason == SAY_LOADING:
        return {"ok": False, "loading": True, "queued": 0}
    raise ContractError("bad say refusal: %r" % (reason,))


def say_queued(queued: int) -> Dict[str, Any]:
    """/say answer when the line was queued: {ok, queued (lines ahead)}."""
    return {"ok": True, "queued": queued}


def stop_response(was_speaking: bool) -> Dict[str, Any]:
    """/stop answer: {ok, was_speaking}."""
    return {"ok": True, "was_speaking": bool(was_speaking)}


def state_response(speaking: bool, queued: int, paused: bool, audio: str,
                   voice: Optional[tuple] = None) -> Dict[str, Any]:
    """GET /state answer. audio: starting | up | paused. voice (when the mic is
    listening): (user_speaking, user_speaking_since). Clients read it with .get() and a default."""
    st: Dict[str, Any] = {"speaking": speaking, "queued": queued, "paused": paused, "audio": audio}
    if voice is not None:
        st.update(user_speaking=voice[0], user_speaking_since=voice[1])
    return st


# --------------------------------------------------------- spoken.jsonl ----
ST_QUEUED = "queued"
ST_SPOKEN = "spoken"
ST_CUT_OFF = "cut_off"
ST_NOT_SPOKEN_PAUSED = "not_spoken_paused"
ST_NOT_SPOKEN_LOADING = "not_spoken_loading"
ST_NOT_SPOKEN_FAILED = "not_spoken_failed"        # the engine rendered none of its sentences
SPOKEN_STATUSES = (ST_QUEUED, ST_SPOKEN, ST_CUT_OFF, ST_NOT_SPOKEN_PAUSED,
                   ST_NOT_SPOKEN_LOADING, ST_NOT_SPOKEN_FAILED)


def spoken_record(id: str, text: str, status: str = ST_QUEUED, wall: Optional[float] = None,
                  session_id: Optional[str] = None, project: Optional[str] = None) -> Dict[str, Any]:
    """One spoken.jsonl record. spoken.jsonl is append-only; the last line for an id wins."""
    if status not in SPOKEN_STATUSES:
        raise ContractError("bad status: %r" % (status,))
    return {"id": id, "wall": time.time() if wall is None else wall, "text": text,
            "session_id": session_id, "project": project, "status": status}


def last_by_id(records: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Collapse an append-only record stream: the last line for an id wins.

    Dicts keep first-seen order of ids."""
    out: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        if isinstance(rec, dict) and "id" in rec:
            out[rec["id"]] = rec
    return out


ENGINE_URL = os.getenv("LARMOR_ENGINE_URL", "http://127.0.0.1:8160")   # engine/larmor_engine.py

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def check_id(id: str) -> str:
    """Ids become file names, so only [A-Za-z0-9_-] up to 64 chars."""
    if not isinstance(id, str) or not _ID_RE.match(id):
        raise ContractError("bad id: %r" % (id,))
    return id


# ---------------------------------------------------------------- paths ----
def home(base: Optional[Any] = None) -> Path:
    """Base directory: the argument, else $LARMOR_HOME, else ~/.larmor."""
    if base is not None:
        return Path(base)
    return Path(os.environ.get("LARMOR_HOME") or os.path.expanduser("~/.larmor"))


def paused_path(base: Optional[Any] = None) -> Path:
    return home(base) / "paused"


def clear_pause(base: Optional[Any] = None, by: str = "app") -> bool:
    """Remove the pause flag; when this call removed it, log pause_cleared with `by` to metrics.jsonl."""
    try:
        paused_path(base).unlink()
    except OSError:
        return False
    try:
        with open(str(home(base) / "metrics.jsonl"), "a") as f:
            f.write(json.dumps({"kind": "pause_cleared", "by": by, "wall": time.time()}) + "\n")
    except OSError:
        pass
    return True

def spoken_log_path(base: Optional[Any] = None) -> Path:
    return home(base) / "spoken.jsonl"


def ear_info_path(base: Optional[Any] = None) -> Path:
    return home(base) / "ear.json"


def listen_info_path(base: Optional[Any] = None) -> Path:
    """listen.json: {pid, started_at, stream, ...} of the listen-only process (larmor_listen.py)."""
    return home(base) / "listen.json"


def listen_stream_path(base: Optional[Any] = None) -> Path:
    """The listen-only transcript stream: $LARMOR_LISTEN_STREAM, else <home>/listen-stream.jsonl."""
    env = os.environ.get("LARMOR_LISTEN_STREAM")
    return Path(env) if env else home(base) / "listen-stream.jsonl"


# Shown to whoever asks for regular voice while listen-only capture (meeting mode) runs.
LISTEN_RUNNING_NOTE = ("Listen-only capture is running (meeting mode). "
                       "Stop it first, then ask for voice again.")


def read_ear_port(base: Optional[Any] = None) -> Optional[int]:
    """The ear's random control port from ear.json. None when no ear is running."""
    data = read_json(ear_info_path(base))
    try:
        return int(data["port"])
    except (TypeError, KeyError, ValueError):
        return None


# ----------------------------------------------------------- file I/O ----
def read_json(path: Any) -> Any:
    """Parsed JSON, or None when the file is missing or broken."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def write_json(path: Any, obj: Any, mode: Optional[int] = None) -> None:
    """Write JSON through a temp file and rename, creating the folder. Optional chmod.
    No production caller: the tests write their fixture files with it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    if mode is not None:
        os.chmod(str(tmp), mode)
    os.replace(str(tmp), str(p))


def append_jsonl(path: Any, obj: Dict[str, Any]) -> None:
    """Append one JSON line (single write, so concurrent appenders do not interleave)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, separators=(",", ":")) + "\n"
    with open(str(p), "a") as f:
        f.write(line)

# Size caps for the logs under ~/.larmor (bytes). Past its cap a file is renamed to <name>.1
# (one older generation, the previous .1 is overwritten) and recreated empty.
LOG_CAPS: Dict[str, int] = {
    "turns.jsonl": 4 * 1024 * 1024,
    "spoken.jsonl": 4 * 1024 * 1024,
    "metrics.jsonl": 1 * 1024 * 1024,
}
EAR_LOG_CAP = 5 * 1024 * 1024
ENGINE_LOG_CAP = 5 * 1024 * 1024


def rotate_log(path: Any, cap: int) -> bool:
    """Rename `path` to `path`.1 when it is over `cap` bytes and recreate it empty (same mode,
    never truncated: a writer that creates it in between is simply followed). Only for files
    that are opened per write, or whose owner is not running: a process holding the file open
    would go on appending to the .1. Serialised across processes by <dir>/.rotate.lock.
    True when it rotated; never raises."""
    p = Path(path)
    try:
        if p.stat().st_size <= cap:
            return False
        fd = os.open(str(p.parent / ".rotate.lock"), os.O_CREAT | os.O_WRONLY, 0o600)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        st = p.stat()                               # re-check: another rotator may have won
        if st.st_size <= cap:
            return False
        os.replace(str(p), str(p) + ".1")
        os.close(os.open(str(p), os.O_CREAT | os.O_WRONLY, st.st_mode & 0o777))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)                                # also drops the lock


def rotate_logs(base: Optional[Any] = None, caps: Optional[Dict[str, int]] = None) -> List[str]:
    """Rotate each capped per-write jsonl log under `base`; the names that rotated."""
    return [name for name, cap in (LOG_CAPS if caps is None else caps).items()
            if rotate_log(home(base) / name, cap)]


def _pid_of(path: Any) -> Optional[int]:
    data = read_json(path)
    pid = data.get("pid") if isinstance(data, dict) else None
    return pid if isinstance(pid, int) and pid > 0 else None


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:                                 # EPERM: it exists
        return True
    return True


def ear_alive(base: Optional[Any] = None) -> bool:
    """True when the pid in ear.json is a live process (any server's ear, not only our child).
    A stale file from a crashed ear reads as alive: the safe direction for callers that skip."""
    pid = _pid_of(ear_info_path(base))
    return pid is not None and _pid_exists(pid)


def _command_of(pid: int) -> str:
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True,
                             timeout=5)
        return (out.stdout or "").strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def listen_only_live(base: Optional[Any] = None) -> bool:
    """True when listen.json's pid is a live larmor_listen process. A dead pid (a crashed listen-only
    process) or one reused by an unrelated process reads as not live, so a stale file never locks
    regular voice out."""
    pid = _pid_of(listen_info_path(base))
    return pid is not None and _pid_exists(pid) and "larmor_listen" in _command_of(pid)


def read_jsonl(path: Any) -> List[Dict[str, Any]]:
    """All parseable lines; broken lines are skipped."""
    out: List[Dict[str, Any]] = []
    try:
        text = Path(path).read_text()
    except OSError:
        return out
    for line in text.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


SPOKEN_TAIL_BYTES = 256 * 1024   # spoken.jsonl only grows; readers need its recent end


def _tail_lines(path: Any, max_bytes: int) -> List[Dict[str, Any]]:
    try:
        with open(str(path), "rb") as f:
            size = f.seek(0, os.SEEK_END)
            start = max(0, size - max_bytes)
            f.seek(max(0, start - 1))
            data = f.read()
    except OSError:
        return []
    if start:
        # data begins with the byte before `start`: if that is a newline the first line is
        # whole; otherwise it is cut, so drop it.
        data = data[1:] if data[:1] == b"\n" else data.partition(b"\n")[2]
    out: List[Dict[str, Any]] = []
    for line in data.splitlines():
        try:
            rec = json.loads(line.decode("utf-8"))
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def read_jsonl_tail(path: Any, max_bytes: int = SPOKEN_TAIL_BYTES) -> List[Dict[str, Any]]:
    """Parseable lines from the last `max_bytes` of the file (a cut first line is dropped);
    broken lines are skipped. Reads the whole file only when it is no longer than that.
    When the file is shorter than `max_bytes` (a log just rotated) the tail of `path`.1 fills
    the rest, so a rotation is invisible here. The .1 is read first: a rotation between the two
    reads can then only miss lines, never repeat them (a repeat would skew voice_status's p50)."""
    try:
        size = os.path.getsize(str(path))
    except OSError:
        size = 0
    prev: List[Dict[str, Any]] = []
    if size < max_bytes:
        prev = _tail_lines(str(path) + ".1", max_bytes - size)
    return prev + _tail_lines(path, max_bytes)
