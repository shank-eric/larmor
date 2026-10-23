"""What the menu bar shows for Away mode, and its "I'm back" item.

The state comes from ~/.larmor/away, the flag set_away(), the phone's "I'm away" button and
this menu all write (phone_contracts.read_away): on or off, since when, and who set it.
Ending Away here does what the phone's "I'm back" button does: it removes the flag. The ear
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

import phone_contracts  # noqa: E402

AWAY_SYMBOL = "iphone.radiowaves.left.and.right"
SHOWS_AWAY = ("ready", "unloaded")            # engine states where the Away icon replaces the waveform
END_TITLE = "I'm back (end Away)"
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


def end_away(base=None) -> None:
    """The phone's "I'm back", from the menu bar."""
    try:
        phone_contracts.away_path(base).unlink()
    except OSError:
        pass
