"""Menu rows for listen-only capture (meeting mode): "Start listen-only" and "Stop listen-only", over
listen_ctl. Fork-owned; larmor_menubar.py only builds the rows, adds them to its menu and calls draw().

Exactly one row shows: Start while nothing listens, Stop while the capture runs. While regular voice
is on, Start says so in its title but stays clickable: a click posts listen_ctl's refusal as a notice
(the guard is listen_ctl, the title is only a hint). The slow calls (start waits for the capture's first
audio, stop for it to flush) run off the menu thread; their failures go to `notices`, which the
menu's refresh posts on the main thread, as for the Start voice failures.
"""
import os
import threading

import rumps

import listen_ctl
import larmor_common as lc

START = "Start listen-only"
START_VOICE_ON = "Start listen-only (stop voice first)"
STARTING = "Starting listen-only…"
STOP = "Stop listen-only"
STOPPING = "Stopping listen-only…"
TITLE = "Listen-only"           # the notice title


def titles(listening: bool, voice_on: bool, busy: str = "") -> dict:
    """What the two rows show: {"start": (title, shown), "stop": (title, shown)}. `busy` is "start" or
    "stop" while that call is in flight."""
    if busy == "start":
        return {"start": (STARTING, True), "stop": (STOP, False)}
    if busy == "stop":
        return {"start": (START, False), "stop": (STOPPING, True)}
    return {"start": (START_VOICE_ON if voice_on else START, not listening), "stop": (STOP, listening)}


class ListenRows:
    def __init__(self, notices: list, log=lambda *a: None, base=None):
        self.notices = notices                     # the menu's (title, why) list, posted by its refresh
        self.log = log
        self.base = base
        self.busy = ""                             # "start" / "stop" while a call is in flight
        self.verified = None                       # the pid already confirmed to be larmor_listen
        self.start_row = rumps.MenuItem(START, callback=self.on_start)
        self.stop_row = rumps.MenuItem(STOP, callback=self.on_stop)
        self.rows = [self.start_row, self.stop_row]

    def live(self) -> bool:
        """listen_only_live, with its `ps` identity check run once per pid: a live pid keeps its identity,
        so later ticks only os.kill it (no fork on the menu thread each second)."""
        pid = lc._pid_of(lc.listen_info_path(self.base))
        if pid is not None and pid == self.verified:
            if lc._pid_exists(pid):
                return True
        self.verified = None
        if not lc.listen_only_live(self.base):
            return False
        self.verified = pid
        return True

    def draw(self, voice_on: bool) -> bool:
        """Called by the menu's refresh each second: reads listen.json and checks its pid (the `ps` identity
        check runs once per pid). Returns whether listen-only runs, so the menu can hide its Start voice rows."""
        try:
            listening = self.live()
        except Exception as e:  # noqa: BLE001  (never take the menu bar down)
            self.log("listen-only state failed:", e)
            return False
        shown = titles(listening, voice_on, self.busy)
        for row, key in ((self.start_row, "start"), (self.stop_row, "stop")):
            title, visible = shown[key]
            row.title = title
            try:
                row._menuitem.setHidden_(not visible)
            except Exception as e:  # noqa: BLE001
                self.log("menu item hide failed:", e)
        return listening

    def on_start(self, _=None):
        self._run("start", listen_ctl.start)

    def on_stop(self, _=None):
        self._run("stop", listen_ctl.stop)

    def _run(self, kind: str, call) -> None:
        if self.busy:
            return                                 # a call is in flight: latch a second click
        self.busy = kind

        def work():
            try:
                why = call(self.base)
                if why:
                    self.notices.append((TITLE, why))
            except Exception as e:  # noqa: BLE001
                self.log("listen-only %s failed:" % kind, e)
                self.notices.append((TITLE, "%s failed: %s" % (kind.capitalize(), e)))
            finally:
                self.busy = ""

        threading.Thread(target=work, daemon=True).start()
