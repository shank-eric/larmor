"""The menu bar's Phone submenu: pair a phone with a QR code, forget phones, and a status line.

Pairing is one token (phone_input.new_pairing_token). Only its hash is stored, in
~/.larmor/phone-secrets.json, so the token can be shown exactly once, in the pairing URL
and the QR code. Making a new one replaces the old hash, and every phone paired before is
refused at its next hello. So "Pair phone..." and "Forget phones" both rotate it; the
difference is that Forget doesn't show a new one.

The QR is drawn locally with segno (pure Python, no dependencies, nothing sent anywhere).
Nothing here logs the URL or the token, and the caller must not either.

Whether a phone is connected right now isn't known to the menu bar: the bridge keeps its
sockets in memory and has no endpoint that reports them. The status line says whether a
phone is paired and whether the bridge is up, which is what the menu bar can see for free.

Runs on Larmor's own Python (phone_input needs aiohttp, the QR needs segno).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bridge_auto  # noqa: E402
import phone_contracts  # noqa: E402
import phone_input  # noqa: E402

SUBMENU_TITLE = "Phone"
PAIR_TITLE = "Pair phone…"
FORGET_TITLE = "Forget phones…"
REPAIR_NOTE = "Opening this made a new pairing code. Phones paired before will need to re-pair."
SCAN_NOTE = "Scan with the phone's camera, on the same Wi-Fi as this Mac."
FORGET_TITLE_TEXT = "Forget all paired phones?"
FORGET_TEXT = ("Every phone paired with this Mac will be locked out until you pair it "
               "again with Pair phone…. Phone mode stays as it is.")
FORGOTTEN_TEXT = "Phones forgotten. Pair a phone again from Phone > Pair phone…."


def is_paired(base=None) -> bool:
    return bool(phone_contracts.load_secrets(base).get("token_hash"))


def status_line(paired: bool, bridge_running: bool) -> str:
    """One line for the top of the submenu."""
    if not paired:
        return "No phone paired"
    return "Phone paired, bridge on" if bridge_running else "Phone paired, bridge off"


def pair_blocker(bridge_running: bool, base=None, readiness=bridge_auto.readiness) -> str:
    """"" when a phone could connect once the bridge is up, else why not (the firewall or the
    wrong network). Checked before the token rotates, so a pairing that can't work doesn't
    lock out the phones that do. A bridge that is already running was checked when it started."""
    if bridge_running:
        return ""
    ok, why = readiness(base)
    return "" if ok else why


def new_pairing(base=None) -> str:
    """Rotates the token and returns the pairing URL, which holds the new token. Shown once
    in the Pair window, never logged."""
    token = phone_input.new_pairing_token(base)
    return phone_input.pairing_url(phone_contracts.load_config(base), token)


def forget_phones(base=None) -> None:
    """Rotates the token and drops it, so no phone's token matches and none is shown."""
    phone_input.new_pairing_token(base)


def qr_png(url: str, scale: int = 8) -> bytes:
    """The URL as a QR code, PNG bytes. Made here with segno; no network. Error level M, a
    4-module quiet zone (the spec's minimum) so the camera finds the edges on any background."""
    import io
    import segno
    out = io.BytesIO()
    segno.make(url, error="m", micro=False).save(out, kind="png", scale=scale, border=4,
                                                   dark="black", light="white")
    return out.getvalue()
