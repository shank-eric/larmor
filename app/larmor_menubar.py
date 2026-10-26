"""Larmor menu-bar app: keeps the local engine running and shows its state.

One icon in the menu bar. It starts the engine (speech-to-text + voice) at login,
restarts it if it dies, and shows the first-run model download as a percentage.
No settings yet, on purpose: the first test is whether people use voice mode at all.

    python app/larmor_menubar.py
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import rumps

import away_menu
import phone_contracts
from bridge_auto import AwayAutostart
from phone_bridge import PhoneBridge

HERE = Path(__file__).resolve().parent.parent
PORT = int(os.getenv("LARMOR_ENGINE_PORT", "8160"))
HEALTH = f"http://127.0.0.1:{PORT}/health"
HOME = Path.home() / ".larmor"
ENGINE_LOG = HOME / "engine.log"
# "Pause voice": while this file exists the ear releases the mic (stops its audio helper)
# and says nothing, and the agent is told to reply in text. The ear, MCP server, engine
# and Stop hook all read it.
PAUSED = HOME / "paused"
# Only ever used when the user presses Send in "Send feedback…"
SIGNUP_URL = os.getenv("LARMOR_SIGNUP_URL", "https://2htivf76db7g5cbqk2zaq4r25a0vcnxj.lambda-url.ap-south-1.on.aws/")

# SF Symbols, drawn as template images so they follow light/dark menu bars.
# Not a record dot: a mic app showing one reads as "always recording".
SYMBOL = {"ready": "waveform", "downloading": "arrow.down.circle", "loading": "ellipsis.circle",
          "starting": "ellipsis.circle", "stopped": "waveform.slash", "error": "exclamationmark.triangle",
          "paused": "mic.slash"}


def fetch_health():
    try:
        with urllib.request.urlopen(HEALTH, timeout=1) as r:
            return json.load(r)
    except Exception:
        return None


def describe(h, running: bool) -> str:
    if h is None:
        return "Starting engine…" if running else "Engine stopped"
    st = h.get("state")
    if st == "downloading":
        total = h.get("total_mb") or 0
        have = h.get("downloaded_mb") or 0
        if total:
            return f"Downloading models… {int(h.get('progress', 0) * 100)}% ({have / 1000:.1f} of {total / 1000:.1f} GB)"
        return f"Downloading models… {have / 1000:.1f} GB"
    if st == "loading":
        return "Loading models…"
    if st == "unloaded":
        return "Voice paused — models unloaded to save memory"
    if st == "ready":
        return "Ready — type /larmor in your agent"
    if st == "error":
        return f"Error: {h.get('detail', '')[:60]}"
    return "Starting engine…"


class Engine:
    """Owns the engine child process. If something already serves the port (a dev
    copy, a second menu-bar instance), we watch it instead of starting another."""

    def __init__(self):
        self.proc = None
        self.wanted = True
        self.fails = 0
        self.next_try = 0.0

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        self.wanted = True
        if self.running or fetch_health() is not None:
            return
        HOME.mkdir(exist_ok=True)
        log = open(ENGINE_LOG, "ab")
        self.proc = subprocess.Popen(
            [sys.executable, str(HERE / "engine" / "larmor_engine.py")],
            stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE),
            env=dict(os.environ, LARMOR_ENGINE_PORT=str(PORT), PYTHONUNBUFFERED="1",
                     LARMOR_ENGINE_PARENT=str(os.getpid())))

    def stop(self):
        self.wanted = False
        if self.running:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def tick(self):
        """Restart a crashed engine, backing off so a broken install doesn't spin."""
        if not self.wanted or self.running:
            if self.running:
                self.fails = 0
            return
        if self.proc is not None:                      # it was ours and it died
            self.fails += 1
            self.proc = None
            self.next_try = time.time() + min(60, 2 ** self.fails)
        if time.time() >= self.next_try:
            self.start()


class App(rumps.App):
    def __init__(self):
        super().__init__("Larmor", title="Larmor", quit_button=None)
        self.symbol = None
        self.engine = Engine()
        self.status = rumps.MenuItem("Starting engine…")
        self.toggle = rumps.MenuItem("Stop engine", callback=self.on_toggle)
        self.pause = rumps.MenuItem("Pause voice", callback=self.on_pause)
        self.bridge = PhoneBridge()
        self.away_autostart = AwayAutostart(self.bridge, log=self.log)
        self.bridge_item = rumps.MenuItem("Start phone bridge", callback=self.on_bridge)
        self.away_status = rumps.MenuItem("Away: off")
        self.away_toggle = rumps.MenuItem(away_menu.TURN_ON_TITLE, callback=self.on_away_toggle)
        self.menu = [self.status,                                  # what Larmor is doing
                     None, self.pause, self.toggle,                # voice
                     None, self.away_status, self.away_toggle, self.bridge_item,   # phone and Away
                     None, rumps.MenuItem("Send feedback…", callback=self.on_feedback),   # support
                     rumps.MenuItem("Open engine log", callback=self.on_log),
                     None, rumps.MenuItem("Quit Larmor", callback=self.on_quit)]
        self.was_ready = None
        self.engine.start()
        rumps.Timer(self.refresh, 1).start()

    @staticmethod
    def log(*parts):
        print(time.strftime("%H:%M:%S"), *parts, file=sys.stderr, flush=True)

    def refresh(self, _=None):
        self.engine.tick()
        try:
            self.away_autostart.tick()
        except Exception as e:  # noqa: BLE001  (never take the menu bar down)
            self.log("away autostart failed:", e)
        h = fetch_health()
        st = (h or {}).get("state") or ("starting" if self.engine.wanted else "stopped")
        paused = PAUSED.exists()
        away = phone_contracts.read_away()
        bridge_running = self.bridge.running
        self.set_symbol(away_menu.symbol(SYMBOL.get(st, SYMBOL["starting"]), st, paused,
                                         away["on"], SYMBOL["paused"]))
        self.title = f" {int(h['progress'] * 100)}%" if st == "downloading" and h.get("total_mb") else ""
        self.status.title = describe(h, self.engine.wanted)
        if paused and st == "ready":
            self.status.title = "Voice paused — microphone released"
        self.pause.title = "Resume voice" if paused else "Pause voice"
        self.toggle.title = "Stop engine" if self.engine.wanted else "Start engine"
        self.bridge_item.title = "Stop phone bridge" if bridge_running else "Start phone bridge"
        self.away_status.title = away_menu.status_line(away, bridge_running)
        self.away_toggle.title = away_menu.toggle_title(away["on"])
        ready = st == "ready"
        just_ready = ready and self.was_ready is False  # only after we watched it get ready
        self.was_ready = ready                         # before notifying: a failure must not repeat
        if just_ready:
            try:
                rumps.notification("Larmor", "Ready", "Voice mode is ready. Type /larmor in your agent.")
            except RuntimeError as e:                  # no Info.plist next to the venv's python
                print(f"ready notification failed: {e}", file=sys.stderr, flush=True)

    def set_symbol(self, name: str):
        if name == self.symbol:
            return
        try:
            from AppKit import NSImage
            img = NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, "Larmor")
            img.setTemplate_(True)
            self._nsapp.nsstatusitem.button().setImage_(img)
            self.symbol = name
        except Exception:                              # older macOS: fall back to text
            self.title = "Larmor"

    def on_toggle(self, _):
        if self.engine.wanted:
            self.engine.stop()
        else:
            self.engine.start()
        self.refresh()

    def on_pause(self, _):
        """Takes effect within about 40 ms: the ear watches the file and stops or reopens the mic."""
        if PAUSED.exists():
            PAUSED.unlink(missing_ok=True)
        else:
            HOME.mkdir(exist_ok=True)
            PAUSED.touch()
        self.refresh()

    def on_bridge(self, _):
        """Starts or stops larmor_phone.py, the bridge the phone page talks to. It is not
        restarted if it exits, and not started at login."""
        if self.bridge.running:
            self.bridge.stop()
        else:
            verdict = self.bridge.firewall()
            if not verdict.ok:                         # it would start, and no phone could reach it
                rumps.alert("The phone can't reach Larmor", verdict.message)
                return
            self.bridge.start()
        self.refresh()

    def on_away_toggle(self, _):
        """On: the checks and flag set_away(True) uses, and a refusal says why. Off: the
        phone's "I'm back", so replies move back to the Mac. The title follows the flag on
        refresh, so it also changes when the agent or the phone sets it."""
        if phone_contracts.read_away()["on"]:
            away_menu.end_away()
        else:
            why = away_menu.start_away()
            if why:
                rumps.alert("Phone mode didn't start", why)
        self.refresh()

    def on_feedback(self, _):
        """The user writes it and presses Send; nothing is sent otherwise."""
        w = rumps.Window(message="What's working, what isn't? It goes straight to the person building Larmor.",
                         title="Send feedback", default_text="", ok="Send", cancel="Cancel",
                         dimensions=(360, 140))
        r = w.run()
        text = (r.text or "").strip()
        if not r.clicked or not text:
            return
        try:
            email = (HOME / "email").read_text().strip()
        except OSError:
            email = ""
        body = json.dumps({"kind": "feedback", "message": text, "email": email, "version": "beta"}).encode()
        try:
            req = urllib.request.Request(SIGNUP_URL, data=body, headers={"content-type": "application/json"})
            urllib.request.urlopen(req, timeout=8).read()
            rumps.alert("Thank you", "Got it.")
        except Exception as e:  # noqa: BLE001
            rumps.alert("Couldn't send", f"Check your connection and try again. ({e})")

    def on_log(self, _):
        ENGINE_LOG.touch()
        subprocess.Popen(["open", "-a", "Console", str(ENGINE_LOG)])

    def on_quit(self, _):
        self.engine.stop()
        if self.bridge.ours:                           # one started by hand keeps running
            self.bridge.stop()
        rumps.quit_application()


if __name__ == "__main__":
    try:                                               # menu-bar only, no Dock icon
        from AppKit import NSApplication
        NSApplication.sharedApplication().setActivationPolicy_(1)
    except Exception:
        pass
    App().run()
