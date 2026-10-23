"""Web Push notifications. Agent C fills this file.

Spike result: Web Push with VAPID from the page's service worker works under the
user-installed CA, so there is no ntfy or Pushover fallback in the contracts.

The bridge tails notify.jsonl (hooks and the server only append) and decides
whether to send: throttle, per-session tag, Mac-idle gate, page-visible gate.

Python 3.9 compatible. pywebpush may be imported lazily inside send_push once C
adds it to requirements.txt. No imports of larmor_ear or larmor_server.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from aiohttp import web

import phone_contracts as pc


async def start(app: web.Application) -> None:
    """Agent C. Done when: starts the background task that tails notify.jsonl and
    passes each event to handle_event. Stored on app['notify_task']. No-op for now."""
    return None


async def stop(app: web.Application) -> None:
    """Agent C. Done when: cancels what start() began. No-op for now."""
    return None


async def handle_push_sub(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent C. Done when: msg['subscription'] is stored in phone-secrets.json
    (mode 600), de-duplicated by endpoint."""
    raise NotImplementedError


def ensure_vapid_keys(base: Optional[Any] = None) -> str:
    """Agent C. Done when: generates a VAPID key pair on first use, stores it in
    phone-secrets.json, and returns the public key for the page. Raises until implemented."""
    raise NotImplementedError


def mac_idle_seconds() -> Optional[float]:
    """Agent C. Done when: returns HID idle time from `ioreg -c IOHIDSystem`,
    or None when unknown. None for now."""
    return None


def page_visible(app: web.Application) -> bool:
    """Agent C. Done when: True if the phone page reports it is visible. The v1
    schema has no visibility message, so C may add one to phone_contracts.py and
    contracts.js (a `visible {on}` client message) and tell the integrator.
    False for now."""
    return False


def should_notify(event: Dict[str, Any], app: web.Application, now: float) -> bool:
    """Agent C. Done when: at most one notification per session per throttle window,
    none while the page is visible, none while the Mac is active unless away mode is
    on. Away skips the idle check; the visible check always applies. False for now."""
    return False


def build_payload(event: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Agent C. Done when: generic text ("Claude needs you . <project>") by default;
    the first ~80 characters of the spoken line only when notify.include_text is on.
    The full message text travels only inside the encrypted payload. Includes a per-session
    `tag` and the `url` "/?m=<msg_id>". Empty payload for now."""
    return {}


async def send_push(subscription: Dict[str, Any], payload: Dict[str, Any],
                    base: Optional[Any] = None) -> bool:
    """Agent C. Done when: sends Web Push with VAPID and Urgency: high, returns
    True on 201. Raises until implemented."""
    raise NotImplementedError


async def handle_event(event: Dict[str, Any], app: web.Application) -> None:
    """Agent C. Done when: should_notify, build_payload and send_push are chained
    for every stored subscription. No-op for now."""
    return None
