#!/usr/bin/env python3
"""Larmor — an MCP server that gives a coding agent ears and a voice.

This process is plumbing: no LLM, it never answers for the agent.
  - speak(text)  hands a line to the ear, which plays it through Apple's echo
                 canceller; returns in ~10 ms while the audio plays.
  - listen()     blocks until the user finishes a spoken turn and returns the
                 transcript. Turns spoken while the agent was busy are buffered,
                 so listen() returns at once with them: speech is never lost.

The ear (larmor_ear.py) owns the microphone while voice mode is on. It writes
finished turns to ~/.larmor/turns.jsonl, which this server tails.
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests
from mcp.server import MCPServer

import larmor_common as lc

HOME = Path(os.path.expanduser("~/.larmor"))
HOME.mkdir(exist_ok=True)
TURNS = HOME / "turns.jsonl"
lc.rotate_logs(HOME)                # per-write logs over their cap; the ear is never holding these open
TURNS.touch()
SESSION = HOME / "session"          # voice mode on/off + who owns the mic; read by the hooks
METRICS = HOME / "metrics.jsonl"
# Newest turn already handed to the agent, by listen() or by the heard hook (which
# delivers speech mid-work at tool boundaries). Shared so nothing arrives twice.
DELIVERED = HOME / "delivered_until"
EAR_LOG = HOME / "ear.log"
# The user's pause toggle (menu bar): while it exists the ear releases the mic and says
# nothing, speak() and listen() say so at once, and the Stop hook lets a turn end.
PAUSED = HOME / "paused"
PAUSED_NOTE = "voice paused by user: not spoken. Reply in text until they resume."
LISTEN_PAUSED_NOTE = "(voice paused by user: reply in text, nothing they say is heard until they resume)"
# After a long pause the engine unloads its models; right after resume they reload.
LOADING_NOTE = ("voice loading: the speech models are reloading after a long pause (a few seconds). "
                "{what} Reply in text, or try again in a moment.")
# Pause stops the ear's audio helper so the mic is free for other apps; resume reopens it.
MIC_LOADING_NOTE = ("voice loading: the microphone is reopening after a pause (a second or two). "
                    "{what} Try again in a moment.")
# speak() refuses while the ear's mic has his speech segment open; the agent listens and joins.
TALKING_NOTE = ("(not spoken: he is talking right now. Do not reply yet: call listen(timeout_s=5) "
                "and join what he says. It waits for him to finish; don't retry the same line.)")
USER_HOLD_MAX_S = 20.0              # the ear's HOLD_MAX_S: it holds no line longer than this
EAR_SCRIPT = str(Path(__file__).resolve().parent / "larmor_ear.py")
ENGINE = lc.ENGINE_URL

LISTEN_JOIN_MAX_S = 65.0            # above the ear's 60 s segment cap (MAX_TURN_S)
POLL_S = 0.02                       # 20 ms: the transport should never be the bottleneck
# A mic claim is a lease, not a lock: sessions get abandoned (escape, closed terminal)
# without end_voice(), and a lock would then block every other agent forever. The
# owner renews it on every listen(); a stale lease is free for the taking.
LEASE_S = float(os.getenv("LARMOR_LEASE_S", "90"))
# Voice mode also has to let go of the mic on its own. While it's on, the ear keeps the
# mic open through Apple's echo canceller, which turns down every other app's audio
# whenever it hears speech. Two ways a session gets abandoned with voice still on:
#   - the agent stops calling the tools at all (a Claude Desktop chat that was left;
#     no Stop hook there to keep it listening): no speak()/listen() for IDLE_OFF_S;
#   - the agent keeps calling listen() but nobody has spoken for SILENCE_OFF_S.
IDLE_OFF_S = float(os.getenv("LARMOR_IDLE_OFF_S", "600"))
SILENCE_OFF_S = float(os.getenv("LARMOR_SILENCE_OFF_S", "1200"))
AUTO_OFF_NOTE = ("voice mode switched itself off: {why}, so Larmor let go of the microphone. "
                 "Don't call listen() again. If the user wants to talk, call start_voice().")

# Sent to every MCP client at connect, so any agent gets the speaking rules even where
# the larmor skill isn't installed. The skill (skills/larmor/SKILL.md) is the long form.
INSTRUCTIONS = """\
Larmor lets the user talk with you by voice. None of this applies until they ask for voice
mode (or type /larmor or $larmor). Then:

- Call start_voice() once. Loop: speak(reply) -> listen() -> work -> speak(reply) -> listen().
  Never end your turn without calling listen(). Call end_voice() only when they say they're done.
  On "(silence)", just listen() again.
- Speak 1-3 short sentences per speak() call. Lead with the answer. Never speak markdown, code,
  file paths or URLs; put detail on the terminal and say one line about it. Round numbers.
- Before your first tool call on any real work, speak a short receipt ("one sec, checking the
  config"). During long work, speak a short progress beat at each milestone.
- What the user says while you work comes back in the result of your next speak() call (and,
  in agents with Larmor's hooks, after your next tool call). Treat it as their turn: acknowledge
  it and change course if it redirects you. It will not come through listen() again.
- If listen() says you were cut off, open with a couple of words owning it, then answer.
- If speak() or listen() says voice is paused by the user, reply in text and keep working;
  pick voice up when they resume or type "voice on" (call start_voice()).
- Don't write on-screen summaries of what you just said aloud. Your reply is the speak() call.
"""

mcp = MCPServer("larmor", instructions=INSTRUCTIONS)
OWNER = os.getpid()                 # each agent spawns its own server, so the pid identifies it
_state = {"cursor": None, "buffered": [], "was_away": False}
_ear = {"proc": None}
_calls = {"in_flight": 0, "last": 0.0, "heard": 0.0, "off_why": None, "watch": None}
_calls_lock = threading.Lock()


class _call:
    """Counts a voice tool call as activity for the idle watch, for its whole duration."""
    def __enter__(self):
        with _calls_lock:
            _calls["in_flight"] += 1
            _calls["last"] = time.time()

    def __exit__(self, *exc):
        with _calls_lock:
            _calls["in_flight"] -= 1
            _calls["last"] = time.time()


def _metric(kind: str, **fields) -> None:
    fields.update({"kind": kind, "wall": time.time()})
    with open(METRICS, "a") as f:
        f.write(json.dumps(fields) + "\n")


def _read_session() -> dict:
    try:
        return json.loads(SESSION.read_text())
    except (OSError, ValueError):
        return {}


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _owns_mic() -> bool:
    """True if nobody holds the mic, we do, or the holder is gone or idle past the lease."""
    s = _read_session()
    owner = s.get("owner")
    if owner is None or owner == OWNER or not _pid_alive(owner):
        return True
    return (time.time() - float(s.get("last_listen", 0) or 0)) > LEASE_S


def _paused() -> bool:
    return PAUSED.exists()


def _engine_state() -> str | None:
    try:
        return requests.get(f"{ENGINE}/health", timeout=1).json().get("state")
    except Exception:  # noqa: BLE001
        return None


def _loading() -> bool:
    return _engine_state() in ("unloaded", "loading")


def _write_session(data: dict) -> None:
    """Replace the session file whole (temp + rename): the hooks json.loads it and exit 0
    on a bad read, so a truncate-then-write could end a voice turn silently."""
    tmp = SESSION.with_name("session.%d.%d.tmp" % (os.getpid(), threading.get_ident()))
    try:
        tmp.write_text(json.dumps(data))
        os.replace(tmp, SESSION)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _touch(field: str) -> None:
    s = _read_session()
    if not s.get("on"):
        return
    s[field] = time.time()
    tmp = SESSION.with_name("session.%d.%d.tmp" % (os.getpid(), threading.get_ident()))
    try:
        tmp.write_text(json.dumps(s))
        if _read_session().get("on"):            # the menu's Stop voice may have landed since the read
            os.replace(tmp, SESSION)
        else:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass


# ── turns ─────────────────────────────────────────────────────────────────────

def _delivered() -> float:
    try:
        return float(DELIVERED.read_text().strip() or 0)
    except (OSError, ValueError):
        return 0.0


def _mark_delivered(t: float) -> None:
    if t > _delivered():
        tmp = HOME / "delivered_until.tmp"
        tmp.write_text(repr(t))
        tmp.replace(DELIVERED)


def _turns_rotated() -> bool:
    """True when turns.jsonl is no longer the file the cursor holds (it was rotated to .1).
    A path that is briefly missing between the rename and the recreate is not a rotation yet."""
    try:
        return os.fstat(_state["cursor"].fileno()).st_ino != os.stat(TURNS).st_ino
    except OSError:
        return False


def _skip_turns() -> None:
    """Fast-forward past anything unread: those words were said to another agent."""
    if _state["cursor"] is not None and _turns_rotated():
        _state["cursor"].close()                 # it holds the .1: the new file is all newer
        _state["cursor"] = None
    if _state["cursor"] is None:
        _state["cursor"] = open(TURNS)
    _state["cursor"].seek(0, os.SEEK_END)


def _read_lines(f) -> list[str]:
    out = []
    while line := f.readline():
        out.append(line)
    return out


def _new_turn_lines() -> list[str]:
    """Lines written since the last call. After a rotation the old handle is drained twice (a
    writer that opened the old file just before the rename may append after the first pass),
    then the new file is read from its start; _delivered() filters anything seen before."""
    lines = _read_lines(_state["cursor"])
    if _turns_rotated():
        lines += _read_lines(_state["cursor"])
        _state["cursor"].close()
        _state["cursor"] = open(TURNS)
        lines += _read_lines(_state["cursor"])
    return lines


def _drain() -> list[dict]:
    if _state["cursor"] is None:
        _skip_turns()
    out = []
    done = _delivered()
    for line in _new_turn_lines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = (ev.get("text") or "").strip()
        if ev.get("type") != "turn" or not text or float(ev.get("wall_clock") or 0) <= done:
            continue
        if ev.get("interrupted_agent"):
            text = "(you were cut off mid-sentence) " + text
        out.append({"text": text, "t_user_end": ev.get("wall_clock", time.time()),
                    "t_seen": time.time()})
    return out


@mcp.tool()
def listen(timeout_s: float = 300.0) -> str:
    """Block until the user finishes a spoken turn; return the transcript.

    Returns instantly if the user spoke while you were working (turns are
    buffered — speech is never lost). Multiple buffered turns are joined in
    order. Returns "(silence)" on timeout. Call speak() first if you owe the
    user a reply; call listen() again right after to keep the conversation.
    """
    _check_menu_stop()
    if _calls["off_why"] and not _ear_alive():
        return AUTO_OFF_NOTE.format(why=_calls["off_why"])
    with _call():
        return _listen(timeout_s)


def _listen(timeout_s: float) -> str:
    t_call = time.time()
    if not _owns_mic():
        _state["buffered"].clear()
        _skip_turns()
        _state["was_away"] = True
        return ("(another agent holds voice mode — this session is not listening. "
                "Call start_voice() to take over, or stay quiet.)")
    if _state["was_away"]:                       # regained the mic: don't replay their talk
        _state["was_away"] = False
        _state["buffered"].clear()
        _skip_turns()
    _touch("last_listen")
    if not _paused() and _loading():
        return LOADING_NOTE.format(what="Nothing they say is heard yet.")
    if not _paused() and _ear_alive() and not _ear_audio_up(5):
        return MIC_LOADING_NOTE.format(what="Nothing they say is heard yet.")
    deadline = t_call + timeout_s
    turns: list[dict] = []
    while True:
        turns = _new_turns()                     # skips what the heard hook delivered mid-work
        if turns:
            break
        if _paused():                            # checked each poll: a pause mid-listen returns too
            return LISTEN_PAUSED_NOTE
        if _stopped_from_menu_or_off():          # the menu's Stop voice, or the idle watch, ended it
            return AUTO_OFF_NOTE.format(why=_calls["off_why"])
        if time.time() >= deadline and not (
                time.time() < deadline + LISTEN_JOIN_MAX_S and _user_speaking()):
            break                                # an open segment is not silence: keep waiting
        time.sleep(POLL_S)
    if not turns:
        # the heard hook delivers mid-work speech too; delivered_until covers both paths
        if _ear_alive() and time.time() - max(_calls["heard"], _delivered()) > SILENCE_OFF_S:
            _auto_off(f"nobody has spoken for {int(SILENCE_OFF_S // 60)} minutes")
            return AUTO_OFF_NOTE.format(why=_calls["off_why"])
        return "(silence)"
    t_join = time.time()
    while _user_speaking() and time.time() - t_join < LISTEN_JOIN_MAX_S:
        time.sleep(POLL_S)                       # he is mid-sentence: join the late fragments
        turns += _new_turns(turns)
    turns += _new_turns(turns)                   # the turn's last fragment lands before the flag clears
    if time.time() > t_join + POLL_S:
        _metric("listen_join_ms", ms=round((time.time() - t_join) * 1000, 1))
    _calls["heard"] = time.time()
    _mark_delivered(max(t["t_user_end"] for t in turns))
    t_ret = time.time()
    for t in turns:
        _metric("listen_turn", total_ms=round((t_ret - t["t_user_end"]) * 1000, 1),
                buffered=t["t_seen"] < t_call)
    return "\n".join(t["text"] for t in turns)


# ── voice ─────────────────────────────────────────────────────────────────────

def _new_turns(have=()) -> list[dict]:
    """Turns the ear wrote that this agent hasn't heard (by any path) and isn't holding in `have`."""
    _state["buffered"].extend(_drain())
    done = _delivered()
    new = [t for t in _state["buffered"] if t["t_user_end"] > done and t not in have]
    _state["buffered"] = []
    return new


def _user_speaking(max_age_s: float | None = None) -> bool:
    """True while the ear's mic has his speech segment open (and, with max_age_s, younger than
    that). Fails open: any error is False."""
    try:
        r = requests.get(lc.ear_url(_ear_port(), lc.STATE_PATH), timeout=lc.STATE_TIMEOUT_S)
        st = r.json()
        if not st.get("user_speaking", False):
            return False
        since = st.get("user_speaking_since")
        return max_age_s is None or since is None or time.time() - since < max_age_s
    except Exception:  # noqa: BLE001
        return False


def _ear_alive() -> bool:
    p = _ear["proc"]
    return p is not None and p.poll() is None


def _ear_port() -> int:
    for _ in range(100):                         # the ear writes its port once audio is up
        port = lc.read_ear_port(HOME)
        if port is not None:
            return port
        time.sleep(0.1)
    raise RuntimeError("ear control port not available")


def _ear_audio_up(max_s: float) -> bool:
    """True once the ear has the mic open, waiting up to max_s for it: right after a
    pause ends it reopens the mic (about a second). An ear too old to say counts as up."""
    end = time.time() + max_s
    while True:
        try:
            st = requests.get(lc.ear_url(_ear_port(), lc.STATE_PATH), timeout=lc.STATE_TIMEOUT_S).json()
        except Exception:  # noqa: BLE001
            return True                          # let the real call report what's wrong
        if st.get("audio", "up") == "up":
            return True
        if _paused() or time.time() >= end:
            return False
        time.sleep(0.1)


def _start_ear() -> None:
    if _ear_alive():
        return
    if not lc.ear_alive(HOME):          # another server's ear may still hold ear.log open
        lc.rotate_log(EAR_LOG, lc.EAR_LOG_CAP)
    lc.rotate_logs(HOME)
    env = dict(os.environ, LARMOR_PARENT_PID=str(OWNER), LARMOR_ENGINE_URL=ENGINE)
    _ear["proc"] = subprocess.Popen([sys.executable, EAR_SCRIPT], env=env,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=open(EAR_LOG, "a"))


def _stop_ear() -> None:
    p = _ear["proc"]
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            p.kill()
    _ear["proc"] = None


def _auto_off(why: str, pause_by: str = "auto_off") -> None:
    """end_voice() on the agent's behalf; only flips the session if it's still ours."""
    ours = _read_session().get("owner") == OWNER
    if ours:
        _write_session({"on": False, "since": time.time()})
        lc.clear_pause(HOME, pause_by)  # a pause belongs to the voice that ended
    _stop_ear()
    _calls["off_why"] = why
    _metric("voice_auto_off", why=why)


def _menu_stopped() -> bool:
    """True when the menu bar's Stop voice marked this server's session off (see
    app/voice_start.stop_voice). end_voice and _auto_off write no owner, so they never match."""
    s = _read_session()
    return s.get("on") is False and s.get("stopped_by") == "menu" and s.get("owner") == OWNER


def _check_menu_stop() -> bool:
    """Honour the menu's Stop voice: let go of the mic and tell the agent (once)."""
    if _calls["off_why"] or not _menu_stopped():
        return False
    _auto_off("the user stopped voice from the menu", "menu_stop")
    return True


_menu_check = {"at": 0.0}


def _stopped_from_menu_or_off() -> bool:
    """For the listen poll: the menu's stop (the session file is read at most every 0.5 s), or
    a watch-thread auto-off that already shut the ear."""
    now = time.monotonic()
    if now - _menu_check["at"] >= 0.5:
        _menu_check["at"] = now
        _check_menu_stop()
    return bool(_calls["off_why"]) and not _ear_alive()


def _idle_due() -> bool:
    """True when the idle watch should end voice now. A pause is not idleness: the ear has let go
    of the mic, and the agent is expected to be quiet (text replies, then an ended turn, which the
    Stop hook allows while paused). So a pause restarts both clocks, and voice gets a fresh
    IDLE_OFF_S and SILENCE_OFF_S after the resume. Ending voice here would also remove the pause."""
    with _calls_lock:
        now = time.time()
        if _paused():
            _calls["last"] = _calls["heard"] = now
            return False
        return _calls["in_flight"] == 0 and now - _calls["last"] > IDLE_OFF_S


def _idle_watch() -> None:
    while _ear_alive():
        time.sleep(min(1.0, IDLE_OFF_S / 4))
        if _check_menu_stop():
            return
        if _idle_due() and _ear_alive():
            _auto_off(f"there was no speak() or listen() call for {int(IDLE_OFF_S // 60)} minutes")
            return


@mcp.tool()
def speak(text: str) -> str:
    """Say a line to the user. Returns immediately (~10ms) while audio plays.

    Keep it to 1-3 spoken sentences — detail belongs on the terminal, not in
    the voice. Never speak markdown, code, or file paths.
    """
    _check_menu_stop()
    if not _ear_alive():
        if _calls["off_why"]:
            return AUTO_OFF_NOTE.format(why=_calls["off_why"])
        return "voice mode is off: call start_voice() first"
    with _call():
        msg_id = _new_msg_id()
        if _paused():
            _record_spoken(text, lc.ST_NOT_SPOKEN_PAUSED, msg_id)
            return PAUSED_NOTE + _heard_while_working()
        if _loading():
            _record_spoken(text, lc.ST_NOT_SPOKEN_LOADING, msg_id)
            return LOADING_NOTE.format(what="Not spoken.") + _heard_while_working()
        if not _ear_audio_up(3):
            if _paused():
                _record_spoken(text, lc.ST_NOT_SPOKEN_PAUSED, msg_id)
                return PAUSED_NOTE + _heard_while_working()
            _record_spoken(text, lc.ST_NOT_SPOKEN_LOADING, msg_id)
            return MIC_LOADING_NOTE.format(what="Not spoken.") + _heard_while_working()
        if _user_speaking(USER_HOLD_MAX_S):
            _metric("speak_refused_talking")
            return TALKING_NOTE + _heard_while_working()
        return _speak(text, msg_id)


_spoken_meta: dict[str, dict] = {}      # msg id -> {wall, session_id, project}, kept per message


def _new_msg_id() -> str:
    return "m%x%s" % (int(time.time() * 1000), secrets.token_hex(3))


def _record_spoken(text: str, status: str, msg_id: str | None = None) -> str | None:
    """Append {id, wall, text, session_id, project, status} to
    ~/.larmor/spoken.jsonl (shape in larmor_common.py) and return the message id. Every
    line for one id keeps the first line's wall time, so a later status doesn't make an
    older message look newest. The ear appends spoken or cut_off once it has played.
    Never raises into speak()."""
    try:
        msg_id = msg_id or _new_msg_id()
        meta = _spoken_meta.get(msg_id)
        if meta is None:
            s = _read_session()
            meta = _spoken_meta[msg_id] = {"wall": time.time(), "session_id": s.get("session_id"),
                                           "project": s.get("project") or Path.cwd().name}
            for old in list(_spoken_meta)[:-50]:
                del _spoken_meta[old]
        lc.append_jsonl(lc.spoken_log_path(HOME), lc.spoken_record(msg_id, text, status, **meta))
    except Exception:  # noqa: BLE001
        pass
    return msg_id


def _speak(text: str, msg_id: str | None = None) -> str:
    msg_id = _record_spoken(text, lc.ST_QUEUED, msg_id)
    try:
        r = requests.post(lc.ear_url(_ear_port(), lc.SAY_PATH),
                          json=lc.say_request(text, msg_id, _spoken_meta.get(msg_id)),
                          timeout=lc.SAY_TIMEOUT_S)
    except Exception as e:  # noqa: BLE001
        return f"speak failed: {e}"
    try:
        body = r.json()
    except ValueError as e:
        return f"speak failed: {e}"
    if body.get("paused"):
        _record_spoken(text, lc.ST_NOT_SPOKEN_PAUSED, msg_id)
        return PAUSED_NOTE + _heard_while_working()
    if body.get("loading"):
        _record_spoken(text, lc.ST_NOT_SPOKEN_LOADING, msg_id)
        return MIC_LOADING_NOTE.format(what="Not spoken.") + _heard_while_working()
    _touch("last_speak")
    return f"queued ({body.get('queued', '?')} ahead)" + _heard_while_working()


def _heard_while_working() -> str:
    """Anything the user finished saying since the agent last heard them.

    This is how speech reaches the agent mid-work in every MCP client: agents narrate
    long work with speak(), so a turn arrives within one progress beat. Claude Code and
    Codex also get it sooner through the heard hook; both mark delivered_until, so a
    turn only ever arrives once.
    """
    if _state["was_away"] or not _owns_mic():
        return ""                                # listen() resyncs when we regain the mic
    turns = _new_turns()
    if not turns:
        return ""
    _calls["heard"] = time.time()
    _mark_delivered(max(t["t_user_end"] for t in turns))
    _metric("heard_on_speak", n=len(turns))
    quoted = "\n".join(f'  "{t["text"]}"' for t in turns)
    return ("\n\n[Larmor] While you were working, the user said (by voice):\n" + quoted + "\n"
            "This will NOT come through listen(). Act on it now: acknowledge it with speak(), "
            "and change course if it redirects your work.")


@mcp.prompt()
def larmor() -> str:
    """Start voice mode: talk with your coding agent through Larmor."""
    return ("Start Larmor voice mode now: call the larmor start_voice tool, greet me in one short "
            "spoken line with speak(), then listen(). Follow the Larmor speaking rules until I end it.")


@mcp.tool()
def start_voice() -> str:
    """Enter voice mode. Call this ONCE when the user asks to talk.

    While voice mode is active a Stop hook will refuse to let you end a turn
    without calling listen(), so the conversation cannot silently die.
    """
    now = time.time()
    if not _owns_mic():
        s = _read_session()
        idle = int(now - float(s.get("last_listen", now) or now))
        return (f"another agent is actively in voice mode (last heard {idle}s ago). "
                f"End voice mode there first, or if that session is gone, wait "
                f"{int(LEASE_S)}s and try again.")
    if lc.listen_only_live(HOME):        # meeting mode owns the engine and mic: never both at once
        return lc.LISTEN_RUNNING_NOTE
    lc.clear_pause(HOME, "start_voice")  # asking to talk ends a pause
    try:
        st = requests.get(f"{ENGINE}/health", timeout=2).json().get("state")
        if st in ("unloaded", "loading"):
            return ("voice loading: the speech models are reloading after a long pause. "
                    "Call start_voice() again in a few seconds.")
        if st != "ready":
            return "the Larmor engine isn't ready yet (models may still be downloading; see the menu-bar icon)"
    except Exception:  # noqa: BLE001
        return "the Larmor engine isn't running: start the Larmor menu-bar app"
    # seed both stamps: a fresh session hasn't failed to listen yet
    _write_session({"on": True, "since": now, "owner": OWNER,
                    "last_listen": now, "last_speak": now})
    _state["buffered"].clear()
    _skip_turns()
    _state["was_away"] = False
    _start_ear()
    with _calls_lock:
        _calls.update(last=now, heard=now, off_why=None)
    if _calls["watch"] is None or not _calls["watch"].is_alive():
        _calls["watch"] = threading.Thread(target=_idle_watch, daemon=True)
        _calls["watch"].start()
    _metric("voice_start")
    return "voice mode ON — end every turn with listen(); call end_voice() to exit"


# A goodbye line can be held up to the ear's HOLD_MAX_S (20 s) before it plays, and a held
# line reports speaking; the drain covers that hold plus the line.
END_DRAIN_S = 30


def _wait_quiet(max_s: float) -> None:
    """Let the ear finish what it's saying (speak() returns before the audio plays),
    so stopping it doesn't cut off the last line. Gives up after max_s."""
    end = time.time() + max_s
    while _ear_alive() and time.time() < end:
        try:
            r = requests.get(lc.ear_url(_ear_port(), lc.STATE_PATH), timeout=lc.STATE_TIMEOUT_S)
            if not r.json().get("speaking"):
                return
        except Exception:  # noqa: BLE001
            return
        time.sleep(0.1)


@mcp.tool()
def end_voice() -> str:
    """Leave voice mode. Call when the user says stop / that's all / exit voice."""
    _wait_quiet(END_DRAIN_S)
    owner = _read_session().get("owner")         # no lease takeover here (that is start_voice's):
    ours = owner in (None, OWNER) or not _pid_alive(owner)   # else a live agent holds it: leave it on
    if ours:
        _write_session({"on": False, "since": time.time()})
        lc.clear_pause(HOME, "end_voice")  # so the menu doesn't keep saying "paused"
    _stop_ear()
    _calls["off_why"] = None
    _metric("voice_end")
    return "voice mode OFF" if ours else "voice mode left ON: another agent holds it"


@mcp.tool()
def voice_status() -> str:
    """Health check: engine state, whether voice mode is on, recent listen latency."""
    out = {"voice_mode_on": bool(_read_session().get("on")), "paused": _paused(),
           "ear_running": _ear_alive()}
    try:
        h = requests.get(f"{ENGINE}/health", timeout=2).json()
        out["engine"] = {k: h.get(k) for k in ("state", "progress", "detail")}
    except Exception as e:  # noqa: BLE001
        out["engine"] = f"DOWN: {e}"
    try:
        tot = [r["total_ms"] for r in lc.read_jsonl_tail(METRICS, 64 * 1024)
               if r.get("kind") == "listen_turn"][-20:]
        if tot:
            out["listen_latency_ms"] = {"n": len(tot), "p50": sorted(tot)[len(tot) // 2]}
    except (OSError, ValueError, KeyError):
        pass
    return json.dumps(out, indent=2)


if __name__ == "__main__":
    mcp.run()
