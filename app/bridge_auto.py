"""Away mode starts the phone bridge; the bridge stops again a while after Away ends.

Nothing starts the bridge at login: it listens on the LAN (0.0.0.0:8443), and a laptop
shouldn't do that on every network it joins. Away mode is the moment the phone is needed,
so that's when it starts:

  * set_away(True) (larmor_server.py) first asks readiness(): will the firewall let the
    bridge's Python take connections, and is the Mac on the network the phone's certificate
    was made for? If not, Away mode doesn't start and the agent hears why. Otherwise it
    turns Away on and waits for the bridge to listen.
  * The menu bar (AwayAutostart.tick, every second) sees Away on with no bridge running and
    starts one. It's the menu bar's child, not the MCP server's, so a /mcp reconnect or a
    closed session doesn't take it down, and the menu item can stop it.
  * A bridge that Away started stops STOP_AFTER_S after Away ends (the phone's own
    "I'm back" button included). One started from the menu or by hand is left alone, and
    so is one still in use when Away comes back within that time.

The network check: the bridge's cert (mkcert, ~/.larmor/phone.pem) names the Mac's home LAN
address. Elsewhere the phone couldn't connect anyway, so the bridge has no reason to listen.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import phone_bridge  # noqa: E402
import phone_contracts  # noqa: E402

STOP_AFTER_S = float(os.getenv("LARMOR_BRIDGE_STOP_AFTER_S", "1800"))


def local_ips() -> set:
    """The Mac's IPv4 addresses, from ifconfig."""
    try:
        output = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {address for address in re.findall(r"\binet (\d+\.\d+\.\d+\.\d+)", output)
            if not address.startswith("127.")}


def cert_ips(base=None) -> set:
    """The IP addresses the bridge's certificate is valid for (empty when unreadable)."""
    try:
        from cryptography import x509
        cert_path = phone_contracts.load_config(base)["cert"]
        cert = x509.load_pem_x509_certificate(Path(cert_path).read_bytes())
        names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except Exception:  # noqa: BLE001  (no cert yet, no SAN, no cryptography)
        return set()
    return {str(address) for address in names.get_values_for_type(x509.IPAddress)}


def readiness(base=None, ips=local_ips):
    """(ok, message): can a bridge started now reach the phone? Read only."""
    verdict = phone_bridge.PhoneBridge(base).firewall()
    if not verdict.ok:
        return False, verdict.message
    wanted = cert_ips(base)
    if wanted and not wanted & ips():
        return False, ("The Mac isn't on the network the phone was set up on (%s), so the "
                       "phone can't reach it here." % ", ".join(sorted(wanted)))
    return True, ""


UNPAIRED = "unpaired"
NOT_READY = "not_ready"
UNPAIRED_WHY = "The phone isn't paired yet."


def away_blocker(base=None):
    """None when Away can start, else (UNPAIRED or NOT_READY, why). The one check behind
    set_away(True) (larmor_server.py) and the menu bar's "Turn on phone mode"."""
    if not phone_contracts.load_secrets(base).get("token_hash"):
        return UNPAIRED, UNPAIRED_WHY
    ok, why = readiness(base)
    return (None if ok else (NOT_READY, why))


def write_away(base=None, by: str = "voice") -> None:
    """Turn Away on: the flag the ear, the menu bar and the phone page all read."""
    keep = bool(phone_contracts.load_config(base).get("keep_mac_mic"))
    phone_contracts.write_json(phone_contracts.away_path(base),
                               phone_contracts.away_record(True, by=by, keep_mac_mic=keep))


class AwayAutostart:
    """The menu bar's half: start the bridge when Away begins, stop it a while after."""

    def __init__(self, bridge, base=None, log=print, stop_after_s: float = STOP_AFTER_S):
        self.bridge = bridge
        self.base = base
        self.log = log
        self.stop_after_s = stop_after_s
        self.started_by_away = False
        self.tried_for = None             # the "since" of the Away we last tried to start for
        self.away_ended_at = None

    def tick(self, now=None) -> None:
        now = time.time() if now is None else now
        away = phone_contracts.read_away(self.base)
        if away["on"]:
            self.away_ended_at = None
            if self.tried_for != away["since"] and not self.bridge.running:
                self.tried_for = away["since"]  # once per Away: a menu Stop sticks
                ok, why = readiness(self.base)
                if not ok:
                    self.log("away: not starting the phone bridge:", why)
                    return
                self.bridge.start()
                self.started_by_away = True
                self.log("away: started the phone bridge")
            return
        if not self.started_by_away:
            return
        if not self.bridge.ours:                   # stopped from the menu, or it exited
            self.started_by_away = False
            return
        if self.away_ended_at is None:
            self.away_ended_at = now
        elif now - self.away_ended_at >= self.stop_after_s:
            self.bridge.stop()
            self.started_by_away = False
            self.away_ended_at = None
            self.log("away ended %d min ago: stopped the phone bridge" % (self.stop_after_s // 60))
