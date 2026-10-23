"""Phone input: auth, pairing and push-to-talk. Agent A fills this file.

Everything here is a stub with a safe default. Auth stubs deny, so the bridge
refuses everyone until A implements them.

Spike decisions (do not revisit): the page keeps the mic track open between
presses and disables it (track.enabled = false), so replies play at normal
volume right after release. Stopping the track is an option, not the default.
Pairing must not depend on a Chrome certificate warning tap-through: see the
trusted-cert note in larmor_phone.py and phone/app.js.

Python 3.9 compatible. No imports of larmor_ear or larmor_server.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from aiohttp import web

import phone_contracts as pc


def check_origin(request: web.Request) -> bool:
    """Agent A. Done when: the WS upgrade's Origin header is accepted only if it
    is the bridge's own https origin (the Mac's LAN IP or Bonjour name on the
    configured port). A missing or foreign Origin is refused. Denies for now."""
    return False


def verify_token(token: str, base: Optional[Any] = None) -> bool:
    """Agent A. Done when: compares the pairing token against the hash in
    phone-secrets.json (pc.load_secrets) in constant time. Denies for now."""
    return False


def new_pairing_token(base: Optional[Any] = None) -> str:
    """Agent A. Done when: makes a 256-bit random token, stores only its hash in
    phone-secrets.json (mode 600), and returns the token once for the pairing QR
    ("Forget phones" calls this again to rotate). Raises until implemented."""
    raise NotImplementedError


def pairing_url(config: Dict[str, Any], token: str) -> str:
    """Agent A. Done when: returns https://<ip>:<port>/#t=<token> for the QR code.
    Never http://. Raises until implemented."""
    raise NotImplementedError


async def handle_hello(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent A. Done when: a good token sets conn.authed = True and the page then
    receives its snapshot (call phone_replies.on_connect(conn)); a bad token sends
    error bad_token and leaves conn.authed False (the WS loop then closes)."""
    raise NotImplementedError


async def handle_ptt_start(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent A. Done when: refuses with error paused while ~/.larmor/paused exists,
    otherwise starts buffering frames in conn.ptt for turn id msg['id']."""
    raise NotImplementedError


async def handle_ptt_end(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent A. Done when: posts the buffered 16 kHz int16 PCM to the ear with
    call_ear_inject, sends `heard {id, text}` on success, and sends error
    too_short / paused / loading for the matching `dropped` value."""
    raise NotImplementedError


async def handle_ptt_cancel(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent A. Done when: the buffered press is discarded and nothing is sent to the ear."""
    conn.ptt.clear()


async def on_audio_frame(conn: Any, frame: bytes) -> None:
    """Agent A. Done when: appends a 20 ms int16 frame to the current press buffer.
    Frames outside a press (no ptt_start accepted) are ignored. No-op for now."""
    return None


async def on_disconnect(conn: Any) -> None:
    """Agent A. Done when: an open press is dropped without sending a turn."""
    conn.ptt.clear()


def read_ear_port(base: Optional[Any] = None) -> Optional[int]:
    """Agent A. Done when: reads the ear's random control port from
    ~/.larmor/ear.json (pc.ear_info_path). None when no ear is running.
    Check the field name in larmor_server._ear_port before relying on it."""
    return None


async def call_ear_inject(pcm: bytes, turn_id: str, interrupt: bool,
                          base: Optional[Any] = None) -> Dict[str, Any]:
    """Agent A. Done when: POSTs pcm to pc.inject_url(port, interrupt) with header
    pc.INJECT_TURN_HEADER and returns the parsed pc.inject_response body.
    Local HTTP only, on 127.0.0.1. Raises until implemented."""
    raise NotImplementedError
