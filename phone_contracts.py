"""Contracts for Larmor's phone bridge: the single source of truth.

Everything the phone bridge, the ear and the page must agree on lives here: WebSocket
message names, the ear's /inject shape, file formats under ~/.larmor, config and path
helpers.
phone/contracts.js mirrors the WebSocket part for the page. Keep them in step.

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
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_VERSION = 1

# ---------------------------------------------------------------- audio ----
PTT_RATE = 16000        # phone to Mac: int16 LE mono
TTS_RATE = 24000        # Mac to phone: int16 LE mono
FRAME_MS = 20
PTT_FRAME_SAMPLES = PTT_RATE * FRAME_MS // 1000      # 320 samples
PTT_FRAME_BYTES = PTT_FRAME_SAMPLES * 2              # 640 bytes
TTS_FRAME_SAMPLES = TTS_RATE * FRAME_MS // 1000      # 480 samples
TTS_FRAME_BYTES = TTS_FRAME_SAMPLES * 2              # 960 bytes

# ------------------------------------------------------- WebSocket (v1) ----
# JSON text frames carry {"type": <name>, ...fields}. Binary frames are raw
# int16 audio: 16 kHz mono 20 ms frames client to server (between ptt_start and
# ptt_end), 24 kHz mono frames server to client (between audio_start and
# audio_end). Only one audio stream at a time: a new audio_start implies flush.

# client to server
C_HELLO = "hello"                # {token}   must be the first message
C_PTT_START = "ptt_start"        # {id}
C_PTT_END = "ptt_end"            # {id}
C_PTT_CANCEL = "ptt_cancel"      # {}
C_PLAY = "play"                  # {msg_id}
C_STOP = "stop"                  # {}
C_PAUSE = "pause"                # {on}
C_AWAY = "away"                  # {on}
C_PUSH_SUB = "push_sub"          # {subscription}
C_VISIBLE = "visible"            # {on}  the page is visible (true) or hidden (false)
C_OPEN_MIC = "open_mic"          # {on}  hands-free: the bridge cuts the streamed frames into turns
CLIENT_TYPES = (C_HELLO, C_PTT_START, C_PTT_END, C_PTT_CANCEL, C_PLAY,
                C_STOP, C_PAUSE, C_AWAY, C_PUSH_SUB, C_VISIBLE, C_OPEN_MIC)

# server to client
S_SNAPSHOT = "snapshot"          # {last, state, lines?, last_turn?}
S_STATE = "state"                # {owner, project, paused, away, engine, route}
S_MESSAGE = "message"            # {...spoken record}
S_HEARD = "heard"                # {id, text}
S_AUDIO_START = "audio_start"    # {msg_id, rate: 24000}
S_AUDIO_END = "audio_end"        # {msg_id}
S_FLUSH = "flush"                # {}
S_ERROR = "error"                # {code}
S_TURN = "turn"                  # {wall}  the user took a turn (Mac mic or phone)
SERVER_TYPES = (S_SNAPSHOT, S_STATE, S_MESSAGE, S_HEARD, S_AUDIO_START,
                S_AUDIO_END, S_FLUSH, S_ERROR, S_TURN)

# Required fields per message type (beyond "type" and "v").
CLIENT_FIELDS: Dict[str, tuple] = {
    C_HELLO: ("token",), C_PTT_START: ("id",), C_PTT_END: ("id",),
    C_PTT_CANCEL: (), C_PLAY: ("msg_id",), C_STOP: (), C_PAUSE: ("on",),
    C_AWAY: ("on",), C_PUSH_SUB: ("subscription",), C_VISIBLE: ("on",),
    C_OPEN_MIC: ("on",),
}
SERVER_FIELDS: Dict[str, tuple] = {
    S_SNAPSHOT: ("last", "state"),
    S_STATE: ("owner", "project", "paused", "away", "engine", "route"),
    S_MESSAGE: ("id", "text", "status"),
    S_HEARD: ("id", "text"),
    S_AUDIO_START: ("msg_id", "rate"), S_AUDIO_END: ("msg_id",),
    S_FLUSH: (), S_ERROR: ("code",), S_TURN: ("wall",),
}

# error codes the server may send
ERR_BAD_TOKEN = "bad_token"
ERR_BAD_ORIGIN = "bad_origin"
ERR_PAUSED = "paused"
ERR_LOADING = "loading"
ERR_NO_SESSION = "no_session"
ERR_TOO_SHORT = "too_short"
ERR_BAD_MESSAGE = "bad_message"
ERR_INTERNAL = "internal"
ERROR_CODES = (ERR_BAD_TOKEN, ERR_BAD_ORIGIN, ERR_PAUSED, ERR_LOADING,
               ERR_NO_SESSION, ERR_TOO_SHORT, ERR_BAD_MESSAGE, ERR_INTERNAL)

# engine states relayed in state.engine
ENGINE_STATES = ("ready", "loading", "unloaded", "down")


class ContractError(ValueError):
    """A message or record does not match the contract."""


def make_msg(type_: str, **fields: Any) -> Dict[str, Any]:
    """Build a WS message dict with the schema version. Does not send anything."""
    msg = {"type": type_, "v": SCHEMA_VERSION}
    msg.update(fields)
    return msg


def encode_msg(type_: str, **fields: Any) -> str:
    return json.dumps(make_msg(type_, **fields), separators=(",", ":"))


def parse_client_msg(text: str) -> Dict[str, Any]:
    """Parse and validate one client JSON frame. Raises ContractError."""
    return _parse(text, CLIENT_FIELDS)


def parse_server_msg(text: str) -> Dict[str, Any]:
    return _parse(text, SERVER_FIELDS)


def _parse(text: str, table: Dict[str, tuple]) -> Dict[str, Any]:
    try:
        msg = json.loads(text)
    except ValueError as e:
        raise ContractError("not JSON") from e
    if not isinstance(msg, dict):
        raise ContractError("not an object")
    type_ = msg.get("type")
    if type_ not in table:
        raise ContractError("unknown type: %r" % (type_,))
    if msg.get("v", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ContractError("unsupported schema version")
    for field in table[type_]:
        if field not in msg:
            raise ContractError("%s is missing %s" % (type_, field))
    return msg


# --------------------------------------------------------- ear /inject ----
INJECT_PATH = "/inject"
INJECT_TURN_HEADER = "X-Phone-Turn-Id"
INJECT_CONTENT_TYPE = "application/octet-stream"
DROP_TOO_SHORT = "too_short"
DROP_PAUSED = "paused"
DROP_LOADING = "loading"
INJECT_DROPS = (None, DROP_TOO_SHORT, DROP_PAUSED, DROP_LOADING)
MIN_SPEECH_S = 0.3                  # presses with less speech than this are dropped
TURN_CHANNEL = "phone"              # value of channel in the turns.jsonl line


def inject_url(ear_port: int, interrupt: bool = False) -> str:
    """Request: POST this URL with a raw 16 kHz int16 body and INJECT_TURN_HEADER."""
    return "http://127.0.0.1:%d%s?interrupt=%d" % (ear_port, INJECT_PATH, 1 if interrupt else 0)


def inject_response(ok: bool, text: str = "", dropped: Optional[str] = None) -> Dict[str, Any]:
    """Response body: {ok, text, dropped: null | too_short | paused | loading}."""
    if dropped not in INJECT_DROPS:
        raise ContractError("bad dropped value: %r" % (dropped,))
    return {"ok": bool(ok), "text": text, "dropped": dropped}


# ----------------------------------------------- ear /say, /state, /stop ----
# Wire format is fixed: old and new processes (server, bridge, ear) talk to each other
# across restarts, so paths, methods, JSON keys and key order do not change.
EAR_HOST = "127.0.0.1"
SAY_PATH = "/say"
STATE_PATH = "/state"
STOP_PATH = "/stop"
SAY_TIMEOUT_S = 5                   # the MCP server's POST /say
STATE_TIMEOUT_S = 1                 # the MCP server's GET /state
BRIDGE_TIMEOUT_S = 3                # the phone bridge's /stop and /state calls
SAY_PAUSED = "paused"
SAY_AWAY = "away"
SAY_LOADING = "loading"
SAY_REFUSALS = (SAY_PAUSED, SAY_AWAY, SAY_LOADING)


def ear_url(ear_port: int, path: str) -> str:
    """Request URL on the ear's control port (SAY_PATH, STATE_PATH or STOP_PATH)."""
    return "http://%s:%d%s" % (EAR_HOST, ear_port, path)


def say_request(text: str, msg_id: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """POST /say body: {text, msg_id, meta: {wall, session_id, project} | null}."""
    return {"text": text, "msg_id": msg_id, "meta": meta}


def say_refused(reason: str) -> Dict[str, Any]:
    """/say answer when nothing was queued: paused, away (no phone connected) or loading."""
    if reason == SAY_PAUSED:
        return {"ok": False, "paused": True, "queued": 0}
    if reason == SAY_AWAY:
        return {"ok": False, "away": True, "phone": False, "queued": 0}
    if reason == SAY_LOADING:
        return {"ok": False, "loading": True, "queued": 0}
    raise ContractError("bad say refusal: %r" % (reason,))


def say_queued(queued: int, route: str) -> Dict[str, Any]:
    """/say answer when the line was queued: {ok, queued (lines ahead), route}."""
    return {"ok": True, "queued": queued, "route": route}


def stop_request(button: bool = False) -> Dict[str, Any]:
    """POST /stop body: {} for a push-to-talk press starting, {why: "stop_button"} from the page's Stop."""
    return {"why": EAR_STOP_BUTTON} if button else {}


def stop_is_button(body: Dict[str, Any]) -> bool:
    """Ear side of stop_request: True when the Stop button sent it."""
    return body.get("why") == EAR_STOP_BUTTON


def stop_response(was_speaking: bool) -> Dict[str, Any]:
    """/stop answer: {ok, was_speaking}."""
    return {"ok": True, "was_speaking": bool(was_speaking)}


def state_response(speaking: bool, queued: int, paused: bool, audio: str,
                   voice: Optional[tuple] = None, routing: Optional[tuple] = None) -> Dict[str, Any]:
    """GET /state answer. audio: starting | up | paused | away. voice (when the mic is
    listening): (user_speaking, other_voices, user_speaking_since). routing (when the
    router is up): (route, away, phone). Clients read it with .get() and a default."""
    st: Dict[str, Any] = {"speaking": speaking, "queued": queued, "paused": paused, "audio": audio}
    if voice is not None:
        st.update(user_speaking=voice[0], other_voices=voice[1], user_speaking_since=voice[2])
    if routing is not None:
        st.update(route=routing[0], away=routing[1], phone=routing[2])
    return st


# ------------------------------------------------------------ route/away ----
ROUTE_PHONE = "phone"
ROUTE_MAC = "mac"
ROUTE_VALUES = (ROUTE_PHONE, ROUTE_MAC)
AWAY_BY = ("voice", "menu", "phone", "typing")


def route_record(reply_to: str) -> Dict[str, Any]:
    """~/.larmor/route: {reply_to: "phone" | "mac"}. Written by the ear only."""
    if reply_to not in ROUTE_VALUES:
        raise ContractError("bad reply_to: %r" % (reply_to,))
    return {"reply_to": reply_to}


def away_record(on: bool, by: str = "voice", keep_mac_mic: bool = False,
                since: Optional[float] = None) -> Dict[str, Any]:
    """~/.larmor/away: {on, since, by, keep_mac_mic}. Same flag-file style as paused."""
    if by not in AWAY_BY:
        raise ContractError("bad by: %r" % (by,))
    return {"on": bool(on), "since": time.time() if since is None else since,
            "by": by, "keep_mac_mic": bool(keep_mac_mic)}


def read_route(base: Optional[Any] = None) -> str:
    """Return "phone" or "mac". Missing or unreadable file means "mac"."""
    data = read_json(route_path(base))
    value = data.get("reply_to") if isinstance(data, dict) else None
    return value if value in ROUTE_VALUES else ROUTE_MAC


def read_away(base: Optional[Any] = None) -> Dict[str, Any]:
    """Return the away record, or an off record when the file is missing."""
    data = read_json(away_path(base))
    if isinstance(data, dict) and data.get("on"):
        return away_record(True, by=data.get("by", "voice") if data.get("by") in AWAY_BY else "voice",
                           keep_mac_mic=bool(data.get("keep_mac_mic")),
                           since=data.get("since"))
    return away_record(False)


# --------------------------------------------------------- spoken.jsonl ----
ST_QUEUED = "queued"
ST_SPOKEN = "spoken"
ST_CUT_OFF = "cut_off"
ST_NOT_SPOKEN_PAUSED = "not_spoken_paused"
ST_NOT_SPOKEN_LOADING = "not_spoken_loading"
ST_NOT_SPOKEN_AWAY = "not_spoken_away"
ST_NOT_SPOKEN_FAILED = "not_spoken_failed"        # the engine rendered none of its sentences
SPOKEN_STATUSES = (ST_QUEUED, ST_SPOKEN, ST_CUT_OFF, ST_NOT_SPOKEN_PAUSED,
                   ST_NOT_SPOKEN_LOADING, ST_NOT_SPOKEN_AWAY, ST_NOT_SPOKEN_FAILED)
# Statuses with no cached audio: the Play button re-synthesizes through /speak_stream.
NO_AUDIO_STATUSES = (ST_NOT_SPOKEN_PAUSED, ST_NOT_SPOKEN_LOADING, ST_NOT_SPOKEN_AWAY,
                     ST_NOT_SPOKEN_FAILED)

SPOKEN_KEYS = ("id", "wall", "text", "session_id", "project", "status",
               "audio", "rate", "complete")


def spoken_record(id: str, text: str, status: str = ST_QUEUED, wall: Optional[float] = None,
                  session_id: Optional[str] = None, project: Optional[str] = None,
                  audio: Optional[str] = None, complete: bool = False) -> Dict[str, Any]:
    """One spoken.jsonl record. spoken.jsonl is append-only; the last line for an id wins.

    audio is the cache file name ("<id>.pcm") or None when nothing is cached."""
    if status not in SPOKEN_STATUSES:
        raise ContractError("bad status: %r" % (status,))
    return {"id": id, "wall": time.time() if wall is None else wall, "text": text,
            "session_id": session_id, "project": project, "status": status,
            "audio": audio, "rate": TTS_RATE, "complete": bool(complete)}


def validate_spoken_record(rec: Any) -> Dict[str, Any]:
    if not isinstance(rec, dict):
        raise ContractError("record is not an object")
    for key in SPOKEN_KEYS:
        if key not in rec:
            raise ContractError("record is missing %s" % key)
    if rec["status"] not in SPOKEN_STATUSES:
        raise ContractError("bad status: %r" % (rec["status"],))
    return rec


def last_by_id(records: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Collapse an append-only record stream: the last line for an id wins.

    Dicts keep first-seen order of ids."""
    out: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        if isinstance(rec, dict) and "id" in rec:
            out[rec["id"]] = rec
    return out


LINES_KEEP = 20                  # the page shows at most this many lines since the last turn


def lines_since(records: Iterable[Dict[str, Any]], since: Optional[float],
                keep: int = LINES_KEEP) -> List[Dict[str, Any]]:
    """The messages after the user's last turn (wall time `since`), oldest first, after
    last-line-wins, at most `keep` of them. When there are none, the latest message alone,
    so the page always holds the last thing Claude said."""
    merged = sorted(last_by_id(records).values(), key=lambda r: r.get("wall") or 0)
    newer = [r for r in merged if since is None or (r.get("wall") or 0) > since]
    return (newer or merged[-1:])[-keep:]


def latest_spoken(records: Iterable[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The most recent message (by wall time) after last-line-wins."""
    merged = list(last_by_id(records).values())
    if not merged:
        return None
    return max(merged, key=lambda r: r.get("wall") or 0)


ENGINE_URL = os.getenv("LARMOR_ENGINE_URL", "http://127.0.0.1:8160")   # engine/larmor_engine.py

# ---------------------------------------------------------- audio cache ----
CACHE_KEEP = 20
PCM_EXT = ".pcm"
PART_EXT = ".pcm.part"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def check_id(id: str) -> str:
    """Ids become file names, so only [A-Za-z0-9_-] up to 64 chars."""
    if not isinstance(id, str) or not _ID_RE.match(id):
        raise ContractError("bad id: %r" % (id,))
    return id


def pcm_path(id: str, base: Optional[Any] = None) -> Path:
    return spoken_dir(base) / (check_id(id) + PCM_EXT)


def part_path(id: str, base: Optional[Any] = None) -> Path:
    return spoken_dir(base) / (check_id(id) + PART_EXT)


def _cache_id(name: str) -> Optional[str]:
    if name.endswith(PART_EXT):
        return name[:-len(PART_EXT)]
    if name.endswith(PCM_EXT):
        return name[:-len(PCM_EXT)]
    return None


def cache_names_to_prune(names: Iterable[str], keep: int = CACHE_KEEP) -> List[str]:
    """Given cache file names (<id>.pcm or <id>.pcm.part) oldest first, return the
    names to delete so only the newest `keep` ids remain. Other names are ignored.
    The caller picks the ordering (for example by mtime) and does the deleting."""
    names = [n for n in names if _cache_id(n) is not None]
    ids: List[str] = []
    for n in names:
        i = _cache_id(n)
        if i not in ids:
            ids.append(i)
    doomed = set(ids[:max(len(ids) - keep, 0)])
    return [n for n in names if _cache_id(n) in doomed]


# --------------------------------------------------------- notify.jsonl ----
N_WAITING = "waiting"            # a listen() wait in the voice-owner session
N_SPEAK = "speak"                # a speak() line in the voice-owner session
NOTIFY_KINDS = (N_WAITING, N_SPEAK)


def notify_event(kind: str, session_id: Optional[str] = None, project: Optional[str] = None,
                 wall: Optional[float] = None, msg_id: Optional[str] = None) -> Dict[str, Any]:
    """One notify.jsonl line. The server only appends; the bridge decides."""
    if kind not in NOTIFY_KINDS:
        raise ContractError("bad kind: %r" % (kind,))
    ev = {"kind": kind, "session_id": session_id, "project": project,
          "wall": time.time() if wall is None else wall}
    if msg_id is not None:
        ev["msg_id"] = msg_id
    return ev


# ---------------------------------------------------------------- paths ----
def home(base: Optional[Any] = None) -> Path:
    """Base directory: the argument, else $LARMOR_HOME, else ~/.larmor."""
    if base is not None:
        return Path(base)
    return Path(os.environ.get("LARMOR_HOME") or os.path.expanduser("~/.larmor"))


def route_path(base: Optional[Any] = None) -> Path:
    return home(base) / "route"


def away_path(base: Optional[Any] = None) -> Path:
    return home(base) / "away"


def paused_path(base: Optional[Any] = None) -> Path:
    return home(base) / "paused"


def clear_pause(base: Optional[Any] = None, by: str = "phone") -> bool:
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


def turns_log_path(base: Optional[Any] = None) -> Path:
    return home(base) / "turns.jsonl"


def spoken_dir(base: Optional[Any] = None) -> Path:
    return home(base) / "spoken"


def notify_log_path(base: Optional[Any] = None) -> Path:
    return home(base) / "notify.jsonl"


def config_path(base: Optional[Any] = None) -> Path:
    return home(base) / "phone.json"


def secrets_path(base: Optional[Any] = None) -> Path:
    return home(base) / "phone-secrets.json"


def ear_info_path(base: Optional[Any] = None) -> Path:
    return home(base) / "ear.json"


def session_path(base: Optional[Any] = None) -> Path:
    return home(base) / "session"


def read_ear_port(base: Optional[Any] = None) -> Optional[int]:
    """The ear's random control port from ear.json. None when no ear is running."""
    data = read_json(ear_info_path(base))
    try:
        return int(data["port"])
    except (TypeError, KeyError, ValueError):
        return None


def prune_cache(base: Optional[Any] = None, keep: int = CACHE_KEEP) -> None:
    """Keep only the newest `keep` messages' audio (by mtime), .pcm and .pcm.part alike.
    The ear prunes as it writes; the bridge prunes at start to catch anything left over."""
    d = spoken_dir(base)
    found = []
    try:
        for p in d.iterdir():
            try:
                found.append((p.stat().st_mtime, p.name))
            except OSError:
                pass
    except OSError:
        return
    for name in cache_names_to_prune([n for _, n in sorted(found)], keep):
        try:
            (d / name).unlink()
        except OSError:
            pass


# ----------------------------------------------------------- file I/O ----
def read_json(path: Any) -> Any:
    """Parsed JSON, or None when the file is missing or broken."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def write_json(path: Any, obj: Any, mode: Optional[int] = None) -> None:
    """Write JSON through a temp file and rename, creating the folder. Optional chmod."""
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
# speaker.jsonl is capped well above the others: its turn lines carry 256-d embeddings, and
# readiness and the voiceprint fit read both generations (at most twice the cap in memory).
LOG_CAPS: Dict[str, int] = {
    "turns.jsonl": 4 * 1024 * 1024,
    "spoken.jsonl": 4 * 1024 * 1024,
    "notify.jsonl": 2 * 1024 * 1024,
    "metrics.jsonl": 1 * 1024 * 1024,
    "speaker.jsonl": 12 * 1024 * 1024,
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


def ear_alive(base: Optional[Any] = None) -> bool:
    """True when the pid in ear.json is a live process (any server's ear, not only our child).
    A stale file from a crashed ear reads as alive: the safe direction for callers that skip."""
    data = read_json(ear_info_path(base))
    pid = data.get("pid") if isinstance(data, dict) else None
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:                                 # EPERM: it exists
        return True
    return True


def jsonl_generations(path: Any) -> List[Path]:
    """The existing files of a rotated log, oldest first: [path.1, path]."""
    p = Path(path)
    return [q for q in (p.with_name(p.name + ".1"), p) if q.exists()]


def iter_jsonl(path: Any) -> Iterable[Dict[str, Any]]:
    """Parseable lines one at a time (never the whole file in memory); broken lines are skipped."""
    try:
        f = open(str(path), "rb")
    except OSError:
        return
    with f:
        for line in f:
            try:
                rec = json.loads(line.decode("utf-8"))
            except ValueError:
                continue
            if isinstance(rec, dict):
                yield rec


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


SPOKEN_TAIL_BYTES = 256 * 1024   # spoken.jsonl only grows; the page and Play need its recent end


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


def find_spoken(path: Any, msg_id: str) -> Optional[Dict[str, Any]]:
    """The last spoken.jsonl record for msg_id: searches the tail, doubling it until the id is
    found or the whole file (and its .1) has been read."""
    window = SPOKEN_TAIL_BYTES
    try:
        size = os.path.getsize(str(path))
    except OSError:
        return None
    try:
        size += os.path.getsize(str(path) + ".1")     # read_jsonl_tail tops up from the .1
    except OSError:
        pass
    while True:
        last = window >= size
        # the last pass reads from offset 0, so a file that grew since getsize is still covered
        rec = last_by_id(read_jsonl_tail(path, sys.maxsize if last else window)).get(msg_id)
        if rec is not None or last:
            return rec
        window *= 2


TURN_TAIL_BYTES = 256 * 1024     # turns.jsonl is long; the last turn is near its end


def is_user_turn(rec: Any) -> bool:
    """A finished turn by the user, from the Mac mic or the phone (not a barge-in)."""
    return isinstance(rec, dict) and rec.get("type") == "turn" and rec.get("is_turn_end", True) \
        and isinstance(rec.get("wall_clock"), (int, float))


def last_turn_wall(base: Optional[Any] = None) -> Optional[float]:
    """Wall time of the user's last turn in turns.jsonl, or None. Reads only its tail (and the
    tail of turns.jsonl.1 when the live file, just rotated, holds no user turn yet)."""
    path = turns_log_path(base)
    for p in (str(path), str(path) + ".1"):
        try:
            with open(p, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - TURN_TAIL_BYTES))
                data = f.read()
        except OSError:
            continue
        for line in reversed(data.splitlines()):
            try:
                rec = json.loads(line.decode("utf-8"))
            except ValueError:
                continue
            if is_user_turn(rec):
                return float(rec["wall_clock"])
    return None


# --------------------------------------------------------------- config ----
DEFAULT_PORT = 8443
DEFAULT_SINK_PORT = 8171
SINK_HOST = "127.0.0.1"             # never on the LAN
SINK_PATH = "/sink"
# On /sink the ear sends audio_start, binary frames, audio_end and flush (the
# server-to-client shapes above). The bridge sends the ear one message of its own,
# {type: "phone", connected}, on connect and whenever a phone comes or goes.
SINK_PHONE = "phone"
# Body of the ear's POST /stop when the phone's Stop button sent it. Any other
# /stop from the bridge is a push-to-talk press starting.
EAR_STOP_BUTTON = "stop_button"


# Open mic (hands-free). Tuned on the real phone through phone.json "open_mic" (no env overrides).
# rms values are int16 units. See phone_openmic.Segmenter.
OPEN_MIC_DEFAULTS: Dict[str, Any] = {
    "abs_min_rms": 300.0,     # never trigger below this level, whatever the room floor says
    "ratio": 3.0,             # speech must be this many times the room's noise floor
    "onset_frames": 8,        # of the last onset_window frames (20 ms each) must be over the threshold
    "onset_window": 15,
    "end_s": 1.2,             # this much quiet ends the turn
    "pre_roll_s": 0.4,
    "tail_s": 0.3,            # trailing quiet kept on a sent turn
    "max_s": 18.0,            # under the ear's PRESS_OPEN_S (20 s)
    "echo_tail_s": 0.8,       # the mic stays shut this long after a reply stops playing
}


def default_config(base: Optional[Any] = None) -> Dict[str, Any]:
    h = home(base)
    return {
        "port": DEFAULT_PORT,
        "bind": "0.0.0.0",
        "cert": str(h / "phone.pem"),
        "key": str(h / "phone-key.pem"),
        "sink_port": DEFAULT_SINK_PORT,
        "keep_mac_mic": False,
        "open_mic": dict(OPEN_MIC_DEFAULTS),
        "notify": {"include_text": False, "throttle_s": 60},
    }


# Env overrides: LARMOR_PHONE_<KEY> for top-level keys, and
# LARMOR_PHONE_NOTIFY_<KEY> for the notify block. Values are parsed to the
# default's type (int, bool as 1/true/yes, otherwise str).
ENV_PREFIX = "LARMOR_PHONE_"


def _coerce(raw: str, like: Any) -> Any:
    if isinstance(like, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(like, int):
        return int(raw)
    return raw


def load_config(base: Optional[Any] = None, env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Defaults, then phone.json, then LARMOR_PHONE_* env. Missing file is fine."""
    env = os.environ if env is None else env
    cfg = default_config(base)
    saved = read_json(config_path(base))
    if isinstance(saved, dict):
        for key, value in saved.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)            # a saved block adds to the defaults, not replaces them
            else:
                cfg[key] = value
    for key in list(cfg):
        if key == "notify":
            for sub in cfg["notify"]:
                raw = env.get(ENV_PREFIX + "NOTIFY_" + sub.upper())
                if raw is not None:
                    cfg["notify"][sub] = _coerce(raw, cfg["notify"][sub])
        elif isinstance(cfg[key], dict):
            continue                                # open_mic: phone.json only, never a string from env
        else:
            raw = env.get(ENV_PREFIX + key.upper())
            if raw is not None:
                cfg[key] = _coerce(raw, cfg[key])
    return cfg


def default_secrets() -> Dict[str, Any]:
    """phone-secrets.json (mode 600): token hash, VAPID private key, subscriptions."""
    return {"token_hash": None, "vapid_private_key": None, "vapid_public_key": None,
            "subscriptions": []}


def load_secrets(base: Optional[Any] = None) -> Dict[str, Any]:
    out = default_secrets()
    saved = read_json(secrets_path(base))
    if isinstance(saved, dict):
        out.update(saved)
    return out


def save_secrets(secrets: Dict[str, Any], base: Optional[Any] = None) -> None:
    """Write phone-secrets.json with mode 600."""
    write_json(secrets_path(base), secrets, mode=0o600)
