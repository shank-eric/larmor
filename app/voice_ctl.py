"""One-shot controls for the menu bar's voice and phone items, for the Once Upon board to shell
out to. Run from the Larmor checkout with Larmor's own Python (the menu bar's .venv-app):

    .venv-app/bin/python app/voice_ctl.py <command>        (or: python -m app.voice_ctl <command>)

Commands: status, pause, resume, stop, start [session id], phone-on, phone-off, bridge-stop.

Prints exactly one JSON line and exits 0 once it has printed it:
    {"ok": bool, "why": str, "away": bool, "bridge": bool,
     "voice": {"on": bool, "paused": bool, "session_id": str|null}}
"ok" false carries the reason in "why" (not paired, firewall, voice isn't on, ...). The state
fields are read after the command ran. "session_id" is the voice session's id once its claim hook
has recorded it, and null while voice is off or before then, so readers must handle null while on.
An unknown command exits 2 with usage and no JSON.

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
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import away_menu  # noqa: E402
import phone_contracts  # noqa: E402
import voice_start  # noqa: E402
from phone_bridge import PhoneBridge  # noqa: E402

COMMANDS = ("status", "pause", "resume", "stop", "start", "phone-on", "phone-off", "bridge-stop")
MENU_BAR_WAIT_S = 2.0       # phone-on: how long the menu bar gets to start the bridge itself
BRIDGE_WAIT_S = 10.0
BRIDGE_STOP_WAIT_S = 3.0
READY_WAIT_S = 8.0          # start: after clearing a leftover pause, how long the engine gets to reload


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
    cleared = (home_dir / "paused").exists() and voice_start.clear_pause(home_dir, "voice_ctl_start")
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
            "voice": {"on": bool(voice["on"]), "paused": bool(voice["paused"]),
                      "session_id": voice.get("session_id") if voice["on"] else None}}


def main(argv) -> int:
    if len(argv) not in (2, 3) or argv[1] not in COMMANDS or (len(argv) == 3 and argv[1] != "start"):
        print("usage: voice_ctl.py {%s} (start takes an optional session id)" % "|".join(COMMANDS), file=sys.stderr)
        return 2
    try:
        out = run(argv[1], arg=argv[2] if len(argv) == 3 else None)
    except Exception as e:  # noqa: BLE001  (the board wants a line, not a traceback)
        out = state(PhoneBridge(), None, "%s: %s" % (type(e).__name__, e))
    print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
