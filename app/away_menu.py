"""What the menu bar shows for Away mode, and its "I'm back" item.

The state comes from ~/.larmor/away, the flag set_away(), the phone's "I'm away" button and
this menu all write (phone_contracts.read_away): on or off, since when, and who set it.
Turning it on here makes the checks set_away(True) makes (bridge_auto.away_blocker) and
writes the flag. Turning it off does what the phone's "I'm back" button does: it removes the flag. The ear
then moves replies back to the Mac, and the agent isn't told (it just finds its next line
plays on the Mac).

The icon: while Away is on, the menu-bar waveform becomes an iPhone with radio waves, an
SF Symbol drawn as a template image, so it follows light and dark menu bars like the
others. Pause still wins over it (nothing is spoken anywhere), and so does an engine that's
downloading, loading or broken (that needs fixing first).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bridge_auto  # noqa: E402
import phone_contracts  # noqa: E402

AWAY_SYMBOL = "iphone.radiowaves.left.and.right"
SHOWS_AWAY = ("ready", "unloaded")            # engine states where the Away icon replaces the waveform
TURN_ON_TITLE = "Turn on phone mode"
TURN_OFF_TITLE = "Phone mode on, turn off"
STOP_BRIDGE_TITLE = "Stop phone bridge"
SET_BY = {"voice": "by voice", "phone": "from the phone", "menu": "from the menu",
          "typing": "by typing"}


def symbol(engine_symbol: str, engine_state: str, paused: bool, away_on: bool, paused_symbol: str) -> str:
    if paused:
        return paused_symbol
    if away_on and engine_state in SHOWS_AWAY:
        return AWAY_SYMBOL
    return engine_symbol


def status_line(away: dict, bridge_running: bool) -> str:
    """One menu line: "Away: off", or since when, who set it and where replies go."""
    if not away["on"]:
        return "Away: off"
    since = time.strftime("%-I:%M %p", time.localtime(away["since"]))
    where = ("replies go to your phone" if bridge_running
             else "phone bridge not running, replies are saved")
    return "Away: on since %s %s, %s" % (since, SET_BY.get(away["by"], ""), where)


def toggle_title(away_on: bool) -> str:
    return TURN_OFF_TITLE if away_on else TURN_ON_TITLE


def start_away(base=None) -> str:
    """Turn Away on from the menu, with the checks set_away(True) makes. Returns "" when it
    is on (the menu bar's AwayAutostart then starts the bridge within a second), otherwise
    why it wasn't: the phone isn't paired, the firewall would block the bridge, or the Mac
    isn't on the network the phone was set up on."""
    blocked = bridge_auto.away_blocker(base)
    if blocked:
        why = blocked[1]
        return why + " Pair it first." if blocked[0] == bridge_auto.UNPAIRED else why
    bridge_auto.write_away(base, by="menu")
    return ""


def end_away(base=None) -> None:
    """The phone's "I'm back", from the menu bar."""
    try:
        phone_contracts.away_path(base).unlink()
    except OSError:
        pass


def stop_bridge(bridge, base=None) -> None:
    """Stop phone bridge. If phone mode is on it ends first, the phone's "I'm back": the ear then
    sends replies to the Mac before the phone's socket drops, so nothing is saved for a phone
    that is going away. The voice session isn't told; its next line plays on the Mac."""
    if phone_contracts.read_away(base)["on"]:
        end_away(base)
    bridge.stop()


def start_phone_mode(bridge, autostart=None, base=None) -> str:
    """Turn phone mode on and get the bridge listening. "" when on, else why not (the same
    refusals start_away gives). With the menu bar's AwayAutostart given, it ticks once now
    rather than at its next second, which starts the bridge (and keeps its stop-after-30-minutes
    rule). Nothing starts a bridge that is already running."""
    why = start_away(base)
    if why:
        return why
    if autostart is not None:
        autostart.tick()
    elif not bridge.running:
        bridge.start()
    return ""
