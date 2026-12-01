"""One-shot controls for the menu bar's voice and phone items, for the Once Upon board to shell
out to. Run from the Larmor checkout with Larmor's own Python (the menu bar's .venv-app):

    .venv-app/bin/python app/voice_ctl.py <command>        (or: python -m app.voice_ctl <command>)

Commands: status, pause, resume, stop, start [session id], phone-on, phone-off, bridge-stop,
room-quiet, room-noisy, log [--since TS] [--limit N] [--session ID].

Prints exactly one JSON line and exits 0 once it has printed it:
    {"ok": bool, "why": str, "away": bool, "bridge": bool, "room": "quiet"|"noisy",
     "voice": {"on": bool, "paused": bool, "session_id": str|null,
               "since": float|null, "last_listen": float|null, "last_speak": float|null,
               "name": str|null,
               "last_voice": {"session_id": str, "cwd": str|null, "at": float|null}|null}}
"ok" false carries the reason in "why" (not paired, firewall, voice isn't on, ...). The state
fields are read after the command ran. "session_id" is the voice session's id once its claim hook
has recorded it, and null while voice is off or before then, so readers must handle null while on.
"since", "last_listen" and "last_speak" are epoch seconds from the session file, each null when it
isn't a finite number there ("since" is when voice started while on, and when it ended once off, or
when it started if the session died without end_voice). "last_listen" and "last_speak" are null
whenever "on" is false, whatever the file still holds. "name" is the voice session's name (voice-session-name), and
"last_voice" is last-voice.json (the last session that took voice mode, which outlives voice mode),
each null when missing or unusable, and "at" in it null when it isn't a finite number.
An unknown command or bad arguments exit 2 with usage and no JSON.

  pause / resume   the file the ear watches; pause needs voice on
  stop             the menu's Stop voice (writes what end_voice writes, ends the ear if the
                   session's server is too old to; never the engine). Takes up to about 3 s.
  start [id]       the menu's Start voice: types /larmor into that idle session's iTerm tab (the id from
                   ~/.claude/sessions; without one, the last voice session) and waits up to 15 s for voice
                   to come on in it. A pause left over from a dead session is cleared first (logged as
                   pause_cleared by voice_ctl_start). ok false with a reason when voice is already on,
                   the engine isn't ready, the session is gone or busy, or iTerm can't type. Takes up to
                   about 40 s in the worst case, normally a few seconds.
  phone-on         phone mode on, then waits up to 10 s until the bridge is listening (ok false
                   with a reason if it never binds). If the menu bar hasn't started one (no
                   bridge process) after 2 s, it starts one itself, detached, left running like
                   one started by hand. A bridge process still starting is never doubled.
  phone-off        phone's "I'm back": replies move to the Mac
  bridge-stop      phone mode off first if it is on, then the bridge stops; waits up to 3 s for
                   it to be gone, so "bridge" is the real state afterwards
  room-quiet       the speaker gate's room back to quiet (the `room` key in speaker-gate.json)
  room-noisy       the stricter noisy-room gate for TV or radio: short clips are dropped and the
                   threshold is raised (see speaker_log). Both take effect on the next turn, no restart.
                   ok false with a reason if speaker-gate.json isn't a JSON object (left alone).
  log              what was said lately, as one line:
                       {"ok": bool, "why": str, "lines": [line, ...]}
                   a line is {"kind": "spoken", "at", "text", "id", "session_id": str|null, "status",
                   "complete"} (spoken.jsonl: the last record per id, every status) or
                   {"kind": "turn", "at", "text", "channel", "id"} (turns.jsonl: final turns). "at" is
                   epoch seconds. A spoken line's "at" is when it was queued; its "status" can change later (queued,
                   then spoken or cut_off), so don't use --since as a cursor to pick up status changes.
                   Oldest first, the two files merged by "at" (spoken before turn on a tie).
                     --since TS     only lines with "at" later than TS (default: all of the window)
                     --limit N      the newest N lines, 1 to 200 (default 20), applied last
                     --session ID   spoken lines of that voice session only. turns.jsonl names no session,
                                    so turns are kept from the time that session's first spoken line in the
                                    window until the first spoken line of another session after it (none
                                    when it has no spoken line there). Applied before --limit.
                   Reads only the last 256 KiB of each file, so it never sees further back than that and
                   costs the same however large the files grow. A missing or unreadable file adds nothing
                   and a bad line is skipped ("ok" stays true). It builds no bridge and probes nothing.
                   An unexpected failure answers {"ok": false, "why": ..., "lines": []}.
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import away_menu  # noqa: E402
import phone_contracts  # noqa: E402
import room_ctl  # noqa: E402
import voice_start  # noqa: E402
from phone_bridge import PhoneBridge  # noqa: E402

COMMANDS = ("status", "pause", "resume", "stop", "start", "phone-on", "phone-off", "bridge-stop", "room-quiet", "room-noisy", "log")
MENU_BAR_WAIT_S = 2.0       # phone-on: how long the menu bar gets to start the bridge itself
BRIDGE_WAIT_S = 10.0
BRIDGE_STOP_WAIT_S = 3.0
READY_WAIT_S = 8.0          # start: after clearing a leftover pause, how long the engine gets to reload
LOG_TAIL_BYTES = 256 * 1024     # log: how much of the end of each jsonl file is read
LOG_LIMIT_DEFAULT, LOG_LIMIT_MAX = 20, 200


def _wait(check, seconds, sleep=time.sleep) -> bool:
    end = time.time() + seconds
    while True:
        if check():
            return True
        if time.time() >= end:
            return False
        sleep(0.2)


def phone_on(bridge, base=None, sleep=time.sleep) -> str:
    """Phone mode on, then wait until the bridge is listening. The menu bar normally starts it
    within about a second. A bridge process that exists but hasn't bound yet counts as started,
    so a slow menu-bar start never gets a second bridge beside it."""
    why = away_menu.start_away(base)
    if why:
        return why
    began = time.time()
    if not _wait(lambda: bridge.listening or bridge.starting, MENU_BAR_WAIT_S, sleep):
        bridge.start(detach=True)               # nothing is ticking AwayAutostart
    if not _wait(lambda: bridge.listening, max(0.0, BRIDGE_WAIT_S - (time.time() - began)), sleep):
        return "Phone mode is on, but the phone bridge isn't listening (see ~/.larmor/phone.log)"
    return ""


def start(session_id=None, base=None, ready=None, sessions=None, start_in=None, confirm=None,
          sleep=time.sleep) -> str:
    """The menu's Start voice for one session. "" once voice is on in it, else why not. The helpers are
    parameters so tests never touch iTerm or the engine."""
    ready = ready or voice_start.engine_ready
    sessions = sessions or voice_start.live_sessions
    start_in = start_in or voice_start.start_in
    confirm = confirm or voice_start.confirmed
    voice = voice_start.voice_state(base)
    if voice["on"]:
        who = next((s["name"] for s in sessions() if s["id"] == voice["session_id"]), "another session")
        return "Voice is already on in %s" % who
    # A pause left behind by a session that died keeps the engine unloaded, and start_voice clears it itself, so
    # start does too (a pause while voice is on is the user's and is never touched here).
    home_dir = base or voice_start.home()
    cleared = (home_dir / "paused").exists() and phone_contracts.clear_pause(home_dir, "voice_ctl_start")
    if not _wait(ready, READY_WAIT_S if cleared else 0.0, sleep):
        return voice_start.NOT_READY
    if not session_id:
        last = voice_start.last_voice(base)
        session_id = last and last["session_id"]
    if not session_id:
        return "No session to start voice in"
    session = next((s for s in sessions() if s["id"] == session_id), None)
    if not session:
        return "That session has ended"
    if session["status"] != "idle":
        return "%s is busy. Try again when it is waiting at its prompt." % session["name"]
    why = start_in(session)
    if why:
        return why
    if not confirm(session["id"], base=base):
        return "Typed /larmor into %s, but voice didn't start. Check that tab." % session["name"]
    return ""


def run(command: str, base=None, bridge=None, sleep=time.sleep, arg=None) -> dict:
    if command == "log":                        # reads two files: no bridge to build or probe
        return log(base, **(arg or {}))
    bridge = bridge or PhoneBridge(base)
    why = ""
    if command == "pause":
        why = voice_start.set_paused(True, base)
    elif command == "resume":
        why = voice_start.set_paused(False, base, by="voice_ctl")
    elif command == "stop":
        why = voice_start.stop_voice(base)
    elif command == "start":
        why = start(arg, base)
    elif command == "phone-on":
        why = phone_on(bridge, base, sleep)
    elif command == "phone-off":
        away_menu.end_away(base)
    elif command in ("room-quiet", "room-noisy"):
        why = room_ctl.set_room(command.split("-")[1], base)
    elif command == "bridge-stop":
        away_menu.stop_bridge(bridge, base)
        if not _wait(lambda: not bridge.running, BRIDGE_STOP_WAIT_S, sleep):   # SIGINT returns first
            why = "The phone bridge is still running"
    return state(bridge, base, why)


def state(bridge, base=None, why: str = "") -> dict:
    """The one JSON object, read after the command ran. Each field falls back on its own."""
    def get(read, default):
        try:
            return read()
        except Exception:  # noqa: BLE001
            return default
    voice = get(lambda: voice_start.voice_state(base), {"on": False, "paused": False, "session_id": None})
    return {"ok": not why, "why": why,
            "away": bool(get(lambda: phone_contracts.read_away(base)["on"], False)),
            "bridge": bool(get(lambda: bridge.running, False)),
            "room": get(lambda: room_ctl.read_room(base), "quiet"),
            "voice": {"on": bool(voice["on"]), "paused": bool(voice["paused"]),
                      "session_id": voice.get("session_id") if voice["on"] else None,
                      "since": get(lambda: _session_time(base, "since"), None),
                      "last_listen": get(lambda: _session_time(base, "last_listen"), None) if voice["on"] else None,
                      "last_speak": get(lambda: _session_time(base, "last_speak"), None) if voice["on"] else None,
                      "name": get(lambda: _voice_name(base), None),
                      "last_voice": get(lambda: _last_voice(base), None)}}


def _finite(value):
    """The value as a float when it is a finite number, else None (NaN and inf would print as invalid JSON)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _session_time(base, key):
    return _finite(voice_start._read_session(base or voice_start.home()).get(key))


def _voice_name(base):
    try:
        text = ((base or voice_start.home()) / "voice-session-name").read_text(errors="replace")
    except OSError:
        return None
    return (text.strip().splitlines() or [""])[0].strip() or None


def _last_voice(base):
    last = voice_start.last_voice(base)
    if not last or not isinstance(last.get("session_id"), str):
        return None
    cwd = last.get("cwd")
    return {"session_id": last["session_id"], "cwd": cwd if isinstance(cwd, str) else None,
            "at": _finite(last.get("at"))}


def _tail_records(path):
    """The JSON objects in the last LOG_TAIL_BYTES of a jsonl file, oldest first. The first line of a
    read that started mid-line is cut, so it is dropped (not when the read started at a line start);
    a line that doesn't parse is skipped."""
    try:
        with open(str(path), "rb") as f:
            f.seek(0, 2)
            start = max(0, f.tell() - LOG_TAIL_BYTES)
            f.seek(max(0, start - 1))
            data = f.read()
    except OSError:
        return []
    if start > 0:                               # one byte before the window: a newline there means no cut line
        data = data[1:] if data[:1] == b"\n" else data[1:].partition(b"\n")[2]
    lines = data.split(b"\n")
    out = []
    for raw in lines:
        try:
            rec = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _text(value):
    return value.strip() if isinstance(value, str) and value.strip() else None


def log(base=None, since=0.0, limit=LOG_LIMIT_DEFAULT, session=None) -> dict:
    """What was said lately (see the module docstring): spoken and final turns merged, oldest first."""
    home_dir = base or voice_start.home()
    spoken = []
    records = [r for r in _tail_records(home_dir / "spoken.jsonl") if isinstance(r.get("id"), str)]
    for rec in phone_contracts.last_by_id(records).values():
        text, at = _text(rec.get("text")), _finite(rec.get("wall"))
        if text is None or at is None:
            continue
        sid = rec.get("session_id")
        status = rec.get("status")
        spoken.append({"kind": "spoken", "at": at, "text": text, "id": rec["id"],
                       "session_id": sid if isinstance(sid, str) else None,
                       "status": status if isinstance(status, str) else None,
                       "complete": rec.get("complete") is True})
    turns = []
    for rec in _tail_records(home_dir / "turns.jsonl"):
        text, at = _text(rec.get("text")), _finite(rec.get("wall_clock"))
        if rec.get("type") != "turn" or rec.get("is_final") is not True or text is None or at is None:
            continue
        channel, turn_id = rec.get("channel"), rec.get("turn_id")
        turns.append({"kind": "turn", "at": at, "text": text,
                      "channel": channel if isinstance(channel, str) else None,
                      "id": turn_id if isinstance(turn_id, str) else None})
    if session is not None:
        # turns name no session: keep those from its first spoken line up to the first spoken line of
        # another session after that (the next voice session's turns aren't this one's)
        mine = [x["at"] for x in spoken if x["session_id"] == session]
        first = min(mine, default=None)
        end = min((x["at"] for x in spoken if x["session_id"] != session and first is not None and x["at"] > first),
                  default=math.inf)
        turns = [x for x in turns if first is not None and first <= x["at"] < end]
        spoken = [x for x in spoken if x["session_id"] == session]
    lines = [x for x in spoken + turns if x["at"] > since]
    lines.sort(key=lambda x: (x["at"], x["kind"] != "spoken"))
    return {"ok": True, "why": "", "lines": lines[-limit:]}


def log_args(args):
    """{since, limit, session} from `log`'s flags, or None when they are bad."""
    out = {}
    names = {"--since": "since", "--limit": "limit", "--session": "session"}
    flags = args[0::2]
    if len(args) % 2 or any(f not in names for f in flags) or len(set(flags)) != len(flags):
        return None
    for i in range(0, len(args), 2):
        key, value = names[args[i]], args[i + 1]
        try:
            if key == "since":
                value = float(value)
                if not math.isfinite(value):
                    return None
            elif key == "limit":
                value = int(value)
                if not 1 <= value <= LOG_LIMIT_MAX:
                    return None
            elif not value or value.startswith("-"):
                return None
        except ValueError:
            return None
        out[key] = value
    return out


def main(argv) -> int:
    command = argv[1] if len(argv) > 1 else None
    if command == "log":
        arg = log_args(argv[2:])
        ok = arg is not None
    else:
        arg = argv[2] if len(argv) == 3 else None
        ok = len(argv) in (2, 3) and command in COMMANDS and (len(argv) == 2 or command == "start")
    if not ok:
        print("usage: voice_ctl.py {%s} (start takes an optional session id; log takes --since TS, --limit N, "
              "--session ID)" % "|".join(COMMANDS), file=sys.stderr)
        return 2
    try:
        out = run(command, arg=arg)
    except Exception as e:  # noqa: BLE001  (the board wants a line, not a traceback)
        why = "%s: %s" % (type(e).__name__, e)
        out = {"ok": False, "why": why, "lines": []} if command == "log" else state(PhoneBridge(), None, why)
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
