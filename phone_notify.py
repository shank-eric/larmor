"""Web Push notifications.

Spike result: Web Push with VAPID from the page's service worker works under the
user-installed CA, so there is no ntfy or Pushover fallback in the contracts.

The bridge tails notify.jsonl (hooks and the server only append) and decides
whether to send: page-visible gate, voice lines only in Away mode, Mac-idle gate
for hook events (skipped in Away mode), a
throttle of one notification per session per window, and a per-session tag so a
new notification replaces the old one.

Every push and its outcome goes to stdout, which the menu bar sends to
~/.larmor/phone.log, and so does every event skipped while Away is on. Each push
carries a receipt id (rid) inside the encrypted payload; the service worker posts
it back to /push-receipt when it shows the notification, so phone.log records
"shown" for pushes that reached the phone, and "no receipt" for ones that did not
within RECEIPT_WAIT_S.

Web Push is built here with `cryptography` only, no pywebpush:
  * VAPID (RFC 8292): an ES256 JWT in the Authorization header.
  * Message encryption (RFC 8291) with the aes128gcm content coding (RFC 8188):
    ECDH with the subscription's p256dh key, HKDF with its auth secret, one
    4096-byte record.

Python 3.9 compatible. Stdlib, aiohttp, cryptography and certifi only. No imports of
larmor_ear or larmor_server.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import ssl
import struct
import subprocess
import time
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import aiohttp
from aiohttp import web
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

import phone_contracts as pc

try:
    import certifi
except ImportError:           # requests pins it, so .venv-app always has it
    certifi = None

TAIL_POLL_S = 0.5
PUSH_TTL_S = 600                  # how long the push service holds a push for an offline phone
PUSH_TIMEOUT_S = 10.0
RECORD_SIZE = 4096                # RFC 8188 record size we announce
PAD_TO = 128                      # plaintext is padded to a multiple of this
HEADER_BYTES = 16 + 4 + 1 + 65     # salt, record size, key id length, our public key
MAX_PLAINTEXT = 4096 - HEADER_BYTES - 16 - 1    # push services accept 4096 bytes in all (RFC 8030)
TEXT_CHARS = 80                   # include_text sends at most this much of the line
MAX_SUBSCRIPTIONS = 10
STALE_EVENT_S = 300               # an event older than this (bridge was down) is not sent
VAPID_EXP_S = 12 * 3600
DEFAULT_VAPID_SUB = "https://localhost"
RECEIPT_WAIT_S = 120              # a push not shown by then is logged as "no receipt"
MAX_PENDING_RECEIPTS = 200

# Tests set this so a local mock endpoint can be http. Real subscriptions are https.
ALLOW_INSECURE_ENDPOINTS = False


def log(*parts: Any) -> None:
    """One line on stdout, which the menu bar sends to ~/.larmor/phone.log."""
    print(time.strftime("%H:%M:%S"), "[phone]", *parts, flush=True)


# ------------------------------------------------------------ encoding ----
def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


# ---------------------------------------------------------------- VAPID ----
def _load_private(secrets: Dict[str, Any]) -> ec.EllipticCurvePrivateKey:
    value = int.from_bytes(b64url_decode(secrets["vapid_private_key"]), "big")
    return ec.derive_private_key(value, ec.SECP256R1())


def _public_bytes(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.public_key().public_bytes(serialization.Encoding.X962,
                                         serialization.PublicFormat.UncompressedPoint)


def ensure_vapid_keys(base: Optional[Any] = None) -> str:
    """Generate a VAPID key pair on first use, keep it in phone-secrets.json (mode 600),
    and return the public key (base64url, uncompressed point) for the page."""
    secrets = pc.load_secrets(base)
    if secrets.get("vapid_private_key"):
        try:
            key = _load_private(secrets)
            public = b64url(_public_bytes(key))
            if secrets.get("vapid_public_key") == public:
                return public
        except (ValueError, TypeError):
            pass                       # broken key: make a new one
    key = ec.generate_private_key(ec.SECP256R1())
    secrets["vapid_private_key"] = b64url(key.private_numbers().private_value.to_bytes(32, "big"))
    secrets["vapid_public_key"] = b64url(_public_bytes(key))
    pc.save_secrets(secrets, base)
    return secrets["vapid_public_key"]


def vapid_header(endpoint: str, base: Optional[Any] = None, sub: str = DEFAULT_VAPID_SUB,
                 now: Optional[float] = None) -> str:
    """The Authorization header value: `vapid t=<jwt>, k=<public key>`."""
    ensure_vapid_keys(base)
    key = _load_private(pc.load_secrets(base))
    parsed = urlparse(endpoint)
    head = b64url(json.dumps({"typ": "JWT", "alg": "ES256"}, separators=(",", ":")).encode())
    claims = b64url(json.dumps({
        "aud": "%s://%s" % (parsed.scheme, parsed.netloc),
        "exp": int((time.time() if now is None else now) + VAPID_EXP_S),
        "sub": sub,
    }, separators=(",", ":")).encode())
    signing_input = ("%s.%s" % (head, claims)).encode("ascii")
    r, s = decode_dss_signature(key.sign(signing_input, ec.ECDSA(hashes.SHA256())))
    signature = b64url(r.to_bytes(32, "big") + s.to_bytes(32, "big"))
    return "vapid t=%s.%s.%s, k=%s" % (head, claims, signature, b64url(_public_bytes(key)))


# ----------------------------------------------------------- encryption ----
def _hkdf(salt: bytes, ikm: bytes, info: bytes, length: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(ikm)


def encrypt_payload(plaintext: bytes, p256dh: bytes, auth_secret: bytes,
                    salt: Optional[bytes] = None,
                    sender_key: Optional[ec.EllipticCurvePrivateKey] = None) -> bytes:
    """RFC 8291 message encryption, aes128gcm coding (RFC 8188), a single record.

    Returns the request body: salt(16) | record size(4) | key id length(1) | key id
    (our 65-byte ephemeral public key) | ciphertext. `salt` and `sender_key` are
    only for tests."""
    if len(plaintext) > MAX_PLAINTEXT:
        raise ValueError("payload too large for one record")
    if len(p256dh) != 65 or p256dh[0] != 4 or len(auth_secret) != 16:
        raise ValueError("bad subscription keys")
    salt = os.urandom(16) if salt is None else salt
    sender = sender_key or ec.generate_private_key(ec.SECP256R1())
    sender_public = _public_bytes(sender)
    receiver = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), p256dh)
    shared = sender.exchange(ec.ECDH(), receiver)
    key_info = b"WebPush: info\x00" + p256dh + sender_public
    ikm = _hkdf(auth_secret, shared, key_info, 32)
    cek = _hkdf(salt, ikm, b"Content-Encoding: aes128gcm\x00", 16)
    nonce = _hkdf(salt, ikm, b"Content-Encoding: nonce\x00", 12)
    padded = plaintext + b"\x02"                      # 0x02 marks the last record
    room = MAX_PLAINTEXT + 1 - len(padded)
    padded += b"\x00" * min((-len(padded)) % PAD_TO, room)
    ciphertext = AESGCM(cek).encrypt(nonce, padded, None)
    header = salt + struct.pack(">IB", RECORD_SIZE, len(sender_public)) + sender_public
    return header + ciphertext


# ------------------------------------------------------- subscriptions ----
def _valid_subscription(sub: Any) -> Optional[Dict[str, Any]]:
    """The subscription trimmed to endpoint and keys, or None when it is not usable."""
    if not isinstance(sub, dict):
        return None
    endpoint = sub.get("endpoint")
    keys = sub.get("keys")
    if not isinstance(endpoint, str) or not isinstance(keys, dict):
        return None
    scheme = urlparse(endpoint).scheme
    if scheme != "https" and not (ALLOW_INSECURE_ENDPOINTS and scheme == "http"):
        return None
    try:
        p256dh = b64url_decode(keys["p256dh"])
        auth = b64url_decode(keys["auth"])
    except (KeyError, TypeError, ValueError):
        return None
    if len(p256dh) != 65 or p256dh[0] != 4 or len(auth) != 16:
        return None
    return {"endpoint": endpoint, "keys": {"p256dh": keys["p256dh"], "auth": keys["auth"]}}


def subscriptions(base: Optional[Any] = None) -> List[Dict[str, Any]]:
    subs = pc.load_secrets(base).get("subscriptions")
    return [s for s in subs if isinstance(s, dict)] if isinstance(subs, list) else []


def add_subscription(sub: Any, base: Optional[Any] = None) -> bool:
    """Store a subscription, de-duplicated by endpoint (the newest wins)."""
    clean = _valid_subscription(sub)
    if clean is None:
        return False
    secrets = pc.load_secrets(base)
    kept = [s for s in subscriptions(base) if s.get("endpoint") != clean["endpoint"]]
    kept.append(clean)
    secrets["subscriptions"] = kept[-MAX_SUBSCRIPTIONS:]
    pc.save_secrets(secrets, base)
    return True


def drop_subscription(endpoint: str, base: Optional[Any] = None) -> None:
    secrets = pc.load_secrets(base)
    secrets["subscriptions"] = [s for s in subscriptions(base) if s.get("endpoint") != endpoint]
    pc.save_secrets(secrets, base)


async def handle_push_sub(conn: Any, msg: Dict[str, Any]) -> None:
    """msg['subscription'] is stored in phone-secrets.json (mode 600), de-duplicated
    by endpoint. A malformed subscription gets a bad_message error."""
    if not add_subscription(msg.get("subscription"), conn.base):
        await conn.error(pc.ERR_BAD_MESSAGE)


async def handle_visible(conn: Any, msg: Dict[str, Any]) -> None:
    """The page says whether it is visible. Kept on the connection, so a closed socket
    counts as not visible."""
    conn.visible = bool(msg.get("on"))


async def vapid_handler(request: web.Request) -> web.StreamResponse:
    """GET /vapid: the public key the page subscribes with. It is public by design."""
    return web.json_response({"key": ensure_vapid_keys(request.app["base"])})


# ---------------------------------------------------------------- gates ----
_IDLE_RE = re.compile(r'"HIDIdleTime"\s*=\s*(\d+)')


def _run_ioreg() -> str:
    return subprocess.run(["ioreg", "-c", "IOHIDSystem"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, universal_newlines=True,
                          timeout=3).stdout


def mac_idle_seconds() -> Optional[float]:
    """HID idle time from `ioreg -c IOHIDSystem`, or None when unknown."""
    try:
        match = _IDLE_RE.search(_run_ioreg())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return int(match.group(1)) / 1e9 if match else None


def page_visible(app: web.Application) -> bool:
    """True when any paired phone page has told us it is visible."""
    return any(getattr(c, "visible", False) for c in app["conns"] if c.authed)


class _Notify:
    """Per-app state. Kept outside the app because aiohttp freezes it at startup."""

    def __init__(self) -> None:
        self.task = None
        self.last_sent = {}         # session key -> time of the last push
        self.last_sent_kind = {}    # session key -> the kind of the last push
        self.pending = {}           # rid -> {what, sent, warned}: pushes not yet shown
        self.waiting_alerted = {}   # session key -> time its "waiting" alert went out


_STATES = weakref.WeakKeyDictionary()


def _st(app: web.Application) -> _Notify:
    st = _STATES.get(app)
    if st is None:
        st = _STATES[app] = _Notify()
    return st


def session_key(event: Dict[str, Any]) -> str:
    return str(event.get("session_id") or event.get("project") or "")


def tag_for(event: Dict[str, Any]) -> str:
    """One tag per session, so a new notification replaces the old one."""
    key = session_key(event)
    return "larmor-" + (re.sub(r"[^A-Za-z0-9_-]", "", key)[:40] or "session")


VOICE_KINDS = (pc.N_SPEAK, pc.N_WAITING)


def block_reason(event: Dict[str, Any], app: web.Application, now: float) -> Optional[str]:
    """Why this event gets no notification ("kind", "stale", "already alerted", "throttled",
    "page visible", "not away", "mac active"), or None to send it.

    One "waiting" alert per wait: a session that goes back into listen() with nothing new
    gets no second one until it speaks again or the user takes a turn. At most one
    notification per session per throttle window, except that a speak line isn't held
    back by an alert of another kind in the window, and none while the page is
    visible. Voice lines and waits (speak, waiting) notify only in Away mode: a voice
    conversation leaves the keyboard and mouse untouched, so the Mac looks idle while the
    user is right there talking. Hook events (permission, idle_input, finished) notify in
    Away mode, or when the Mac is idle. Away skips the idle check, never the visible
    check. An unknown idle time (ioreg failed) counts as idle, so a broken probe makes
    alerts noisier, not silent."""
    notify = app["config"].get("notify", {})
    if event.get("kind") not in pc.NOTIFY_KINDS:
        return "kind"
    wall = event.get("wall")
    if isinstance(wall, (int, float)) and now - wall > STALE_EVENT_S:
        return "stale"
    if event.get("kind") == pc.N_WAITING and _waiting_already_alerted(event, app):
        return "already alerted"
    last = _st(app).last_sent.get(session_key(event))
    if last is not None and now - last < float(notify.get("throttle_s", 60)) \
            and not _speak_after_other_alert(event, app):
        return "throttled"
    if page_visible(app):
        return "page visible"
    if pc.read_away(app["base"]).get("on"):
        return None
    if event.get("kind") in VOICE_KINDS:
        return "not away"
    idle = mac_idle_seconds()
    return None if idle is None or idle > float(notify.get("mac_idle_s", 120)) else "mac active"


def _waiting_already_alerted(event: Dict[str, Any], app: web.Application) -> bool:
    """True when this session's "waiting" alert went out and the user hasn't taken a turn
    since. (A new speak line clears it in handle_event.)"""
    waiting = _st(app).waiting_alerted
    alerted_at = waiting.get(session_key(event))
    if alerted_at is None:
        return False
    last_turn = pc.last_turn_wall(app["base"])
    if last_turn is not None and last_turn > alerted_at:
        del waiting[session_key(event)]
        return False
    return True


def _speak_after_other_alert(event: Dict[str, Any], app: web.Application) -> bool:
    """A speak line is what the user wants to hear about, so a "waiting" or hook alert
    inside the window doesn't hold it back. Two speak lines are still throttled."""
    return event.get("kind") == pc.N_SPEAK and \
        _st(app).last_sent_kind.get(session_key(event)) != pc.N_SPEAK


def should_notify(event: Dict[str, Any], app: web.Application, now: float) -> bool:
    return block_reason(event, app, now) is None


# -------------------------------------------------------------- payload ----
def _spoken_text(event: Dict[str, Any], base: Optional[Any]) -> str:
    if event.get("text"):
        return str(event["text"])
    msg_id = event.get("msg_id")
    if msg_id:
        rec = pc.last_by_id(pc.read_jsonl(pc.spoken_log_path(base))).get(msg_id)
        if rec:
            return str(rec.get("text") or "")
    return ""


def build_payload(event: Dict[str, Any], config: Dict[str, Any],
                  base: Optional[Any] = None) -> Dict[str, Any]:
    """What gets encrypted: {msg_id, project, kind, tag, text?}. The service worker shows
    the generic text ("Claude needs you . <project>"). `text` (the first 80 characters
    of the line) is added only when notify.include_text is on."""
    payload = {"msg_id": event.get("msg_id"), "project": event.get("project"),
               "kind": event.get("kind"), "tag": tag_for(event)}
    if config.get("notify", {}).get("include_text"):
        text = " ".join(_spoken_text(event, base).split())[:TEXT_CHARS]
        if text:
            payload["text"] = text
    return payload


# --------------------------------------------------------------- sender ----
_PUSH_SSL = None


def push_ssl_context() -> ssl.SSLContext:
    """TLS for the push service, verified against certifi's CA bundle. python.org's Python
    has no CA bundle until its Install Certificates step runs, and without one every push
    fails with CERTIFICATE_VERIFY_FAILED before it reaches the push service."""
    global _PUSH_SSL
    if _PUSH_SSL is None:
        _PUSH_SSL = ssl.create_default_context(cafile=certifi.where() if certifi else None)
    return _PUSH_SSL


def _error_detail(exc: BaseException) -> str:
    text = str(exc).strip()
    return "%s: %s" % (type(exc).__name__, text[:200]) if text else type(exc).__name__


async def _deliver(subscription: Dict[str, Any], payload: Dict[str, Any],
                   base: Optional[Any], config: Optional[Dict[str, Any]],
                   timeout_s: float) -> Tuple[str, str]:
    """One push. Returns the result and a detail for the log. The result is "sent" (2xx),
    "gone" (404 or 410, or 403 when the subscription was made with another VAPID key, so it
    can never be reached) or "failed"."""
    clean = _valid_subscription(subscription)
    if clean is None:
        return "gone", "bad subscription"
    sub = (config or {}).get("vapid_sub") or DEFAULT_VAPID_SUB
    body = encrypt_payload(json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                           b64url_decode(clean["keys"]["p256dh"]),
                           b64url_decode(clean["keys"]["auth"]))
    headers = {"Authorization": vapid_header(clean["endpoint"], base, sub),
               "Content-Encoding": "aes128gcm", "Content-Type": "application/octet-stream",
               "TTL": str(PUSH_TTL_S), "Urgency": "high"}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as http:
            async with http.post(clean["endpoint"], data=body, headers=headers,
                                 ssl=push_ssl_context()) as resp:
                text = " ".join((await resp.text()).split())[:200]
                detail = ("HTTP %d %s" % (resp.status, text)).strip()
                if resp.status in (404, 410):
                    return "gone", detail
                if resp.status == 403 and "credentials" in text.lower():
                    return "gone", detail
                return ("sent" if 200 <= resp.status < 300 else "failed"), detail
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
        return "failed", _error_detail(exc)


async def deliver(subscription: Dict[str, Any], payload: Dict[str, Any],
                  base: Optional[Any] = None, config: Optional[Dict[str, Any]] = None,
                  timeout_s: float = PUSH_TIMEOUT_S) -> Tuple[str, str]:
    """Send one Web Push with VAPID, Urgency: high and a TTL, and return (result, detail)
    as _deliver does. A gone subscription (the phone unsubscribed) is dropped. A timeout
    or other failure keeps it."""
    result, detail = await _deliver(subscription, payload, base, config, timeout_s)
    if result == "gone" and isinstance(subscription, dict) and subscription.get("endpoint"):
        drop_subscription(subscription["endpoint"], base)
    return result, detail


async def send_push(subscription: Dict[str, Any], payload: Dict[str, Any],
                    base: Optional[Any] = None, config: Optional[Dict[str, Any]] = None,
                    timeout_s: float = PUSH_TIMEOUT_S) -> bool:
    """deliver(), as True on 2xx (the push service answers 201)."""
    result, _ = await deliver(subscription, payload, base, config, timeout_s)
    return result == "sent"


# ------------------------------------------------------------- receipts ----
def describe(event: Dict[str, Any]) -> str:
    """The event as the log names it: kind, msg_id when there is one, and project."""
    parts = [str(event.get("kind"))]
    if event.get("msg_id"):
        parts.append(str(event["msg_id"]))
    if event.get("project"):
        parts.append("(%s)" % event["project"])
    return " ".join(parts)


def _expect_receipt(app: web.Application, rid: str, what: str, now: float) -> None:
    pending = _st(app).pending
    pending[rid] = {"what": what, "sent": now, "warned": False}
    while len(pending) > MAX_PENDING_RECEIPTS:
        pending.pop(next(iter(pending)))


def check_receipts(app: web.Application, now: float) -> None:
    """Log "no receipt" once for a push not shown within RECEIPT_WAIT_S, and forget pushes
    older than the push service would hold them."""
    pending = _st(app).pending
    for rid, entry in list(pending.items()):
        age = now - entry["sent"]
        if age > PUSH_TTL_S:
            del pending[rid]
        elif age > RECEIPT_WAIT_S and not entry["warned"]:
            entry["warned"] = True
            log("no receipt", entry["what"], "after %ds" % RECEIPT_WAIT_S, "rid=" + rid,
                "(not shown yet, or the phone can't reach this Mac)")


async def receipt_handler(request: web.Request) -> web.StreamResponse:
    """POST /push-receipt {rid}: the service worker showed the notification for that push.
    Only rids this bridge sent count. The rid travels inside the encrypted payload, so
    nothing but the phone can make a receipt."""
    try:
        data = await request.json()
    except ValueError:
        return web.Response(status=400)
    rid = data.get("rid") if isinstance(data, dict) else None
    entry = _st(request.app).pending.pop(rid, None) if isinstance(rid, str) else None
    if entry is None:
        return web.Response(status=404)
    log("shown", entry["what"], "after %.1fs" % (time.time() - entry["sent"]), "rid=" + rid)
    return web.Response(status=204)


def _log_skip(event: Dict[str, Any], reason: str, app: web.Application) -> None:
    """Log a skipped event while Away is on, where a silent skip looks like a lost push.
    Unknown kinds, throttled waits (one every few seconds) and repeat waits are left out."""
    if reason in ("kind", "already alerted") or (reason == "throttled" and event.get("kind") == pc.N_WAITING):
        return
    if pc.read_away(app["base"]).get("on"):
        log("skip", describe(event), reason)


async def handle_event(event: Dict[str, Any], app: web.Application) -> bool:
    """Chain the gates, the payload and the sender for every stored subscription, logging
    each push's outcome. Each push gets its own rid in the payload, for the receipt.
    Returns True when at least one push was accepted, and starts the throttle window."""
    now = time.time()
    if event.get("kind") != pc.N_WAITING:
        _st(app).waiting_alerted.pop(session_key(event), None)     # something new: next wait alerts
    reason = block_reason(event, app, now)
    if reason is not None:
        _log_skip(event, reason, app)
        return False
    base = app["base"]
    subs = subscriptions(base)
    if not subs:
        log("skip", describe(event), "no push subscription (open the page on the phone)")
        return False
    payload = build_payload(event, app["config"], base)
    what = describe(event)
    sent = False
    for sub in subs:
        rid = b64url(os.urandom(9))
        result, detail = await deliver(sub, dict(payload, rid=rid), base, app["config"])
        log("push", what, "to", urlparse(str(sub.get("endpoint"))).netloc, result, detail,
            "rid=" + rid)
        if result == "sent":
            sent = True
            _expect_receipt(app, rid, what, now)
    if sent:
        _st(app).last_sent[session_key(event)] = now
        _st(app).last_sent_kind[session_key(event)] = event.get("kind")
        if event.get("kind") == pc.N_WAITING:
            _st(app).waiting_alerted[session_key(event)] = now
    return sent


# ----------------------------------------------------------------- tail ----
def read_new_events(path: Any, offset: int) -> Tuple[List[Dict[str, Any]], int]:
    """Complete lines appended after `offset`. Returns (events, new offset). A partial
    last line waits for the next call. A file that shrank is read again from the start."""
    p = Path(path)
    try:
        size = p.stat().st_size
    except OSError:
        return [], 0
    if size < offset:
        offset = 0
    if size == offset:
        return [], offset
    with open(str(p), "rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    events = []
    for line in data[:end].splitlines():
        try:
            rec = json.loads(line.decode("utf-8"))
        except ValueError:
            continue
        if isinstance(rec, dict):
            events.append(rec)
    return events, offset + end + 1


async def _tail(app: web.Application) -> None:
    path = pc.notify_log_path(app["base"])
    try:
        offset = path.stat().st_size          # only new lines: old ones are history
    except OSError:
        offset = 0
    while True:
        await asyncio.sleep(TAIL_POLL_S)
        try:
            events, offset = read_new_events(path, offset)
            for event in events:
                await handle_event(event, app)
            check_receipts(app, time.time())
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001  one bad event must not stop the tail
            log("notify error", _error_detail(exc))


async def start(app: web.Application) -> None:
    """Start the task that tails notify.jsonl and passes each new event to handle_event."""
    log("notify ready:", len(subscriptions(app["base"])), "push subscription(s), CA bundle",
        certifi.where() if certifi else "missing (pushes may fail TLS)")
    _st(app).task = asyncio.ensure_future(_tail(app))


async def stop(app: web.Application) -> None:
    st = _st(app)
    if st.task is not None:
        st.task.cancel()
        try:
            await st.task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
        st.task = None
