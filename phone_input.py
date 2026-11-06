"""Phone input: auth, pairing and push-to-talk.

Auth is a pairing token plus an Origin check on the WS upgrade. Only the token's
SHA-256 is stored (phone-secrets.json, mode 600). Push-to-talk buffers the 16 kHz
frames of one press, posts them to the ear's /inject on release and echoes the
transcript back as `heard`.

Spike decisions (do not revisit): the page keeps the mic track open between
presses and disables it (track.enabled = false), so replies play at normal
volume right after release. Stopping the track is an option, not the default.
Pairing must not depend on a Chrome certificate warning tap-through: see the
trusted-cert note in larmor_phone.py and phone/app.js.

Python 3.9 compatible. No imports of larmor_ear or larmor_server.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import secrets
import socket
import time
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

import phone_contracts as pc
import phone_openmic
import phone_replies

MAX_PRESS_S = 60.0                                   # same cap as the ear's MAX_TURN_S
MAX_PRESS_BYTES = int(MAX_PRESS_S * pc.PTT_RATE) * 2
MIN_PRESS_BYTES = int(pc.MIN_SPEECH_S * pc.PTT_RATE) * 2   # less than this cannot hold 0.3 s of speech
INJECT_TIMEOUT_S = 90                                # VAD plus a cold transcribe
LOCAL_TIMEOUT_S = 3


class EarUnavailable(Exception):
    """No ear is running (no ear.json, or nothing answers on its port)."""


# ----------------------------------------------------------------- auth ----
def _host_ok(host: str, config: Dict[str, Any]) -> bool:
    """An Origin host the bridge may be served from: an IP literal (the Mac's LAN IP),
    a Bonjour .local name, localhost, or a name listed in phone.json "hosts"."""
    host = host.lower()
    if host == "localhost" or host.endswith(".local"):
        return True
    if host in [str(h).lower() for h in config.get("hosts", [])]:
        return True
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def check_origin(request: web.Request) -> bool:
    """The WS upgrade's Origin must be https and the same origin as the Host header the
    page was loaded from (host and port), and that host must be a LAN-style name (see
    _host_ok). A missing or foreign Origin is refused, so a web page on another site
    cannot open the socket from the phone's browser."""
    origin = request.headers.get("Origin")
    host_header = request.headers.get("Host")
    if not origin or not host_header:
        return False
    try:
        parts = urlsplit(origin)
        origin_host, origin_port = parts.hostname, parts.port
        server = urlsplit("//" + host_header)
        server_host, server_port = server.hostname, server.port
    except ValueError:
        return False
    if parts.scheme != "https" or not origin_host or parts.path not in ("", "/") or parts.query or parts.fragment:
        return False
    if origin_host != server_host or origin_port != server_port:
        return False
    return _host_ok(origin_host, request.app["config"])


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def verify_token(token: str, base: Optional[Any] = None) -> bool:
    """Compares the SHA-256 of the token with the stored hash in constant time.
    No stored hash (never paired, or rotated away) means everything is refused."""
    stored = pc.load_secrets(base).get("token_hash")
    if not isinstance(token, str) or not token or not isinstance(stored, str) or not stored:
        return False
    return hmac.compare_digest(_hash_token(token), stored)


def new_pairing_token(base: Optional[Any] = None) -> str:
    """Makes a 256-bit random token, stores only its hash in phone-secrets.json
    (mode 600, other secrets kept) and returns the token once for the pairing QR.
    Calling it again rotates: every phone paired with the old token is locked out
    at its next hello ("Forget phones")."""
    token = secrets.token_urlsafe(32)
    stored = pc.load_secrets(base)
    stored["token_hash"] = _hash_token(token)
    pc.save_secrets(stored, base)
    return token


def lan_ip() -> str:
    """The Mac's LAN address, found by asking the OS which interface reaches the
    internet. Nothing is sent: a UDP connect only picks a route."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def pairing_url(config: Dict[str, Any], token: str) -> str:
    """https://<host>:<port>/#t=<token> for the QR code. The host is phone.json "host"
    when set, else the detected LAN IP. Always https."""
    host = config.get("host") or lan_ip()
    return "https://%s:%d/#t=%s" % (host, int(config.get("port", pc.DEFAULT_PORT)), token)


async def handle_hello(conn: Any, msg: Dict[str, Any]) -> None:
    """A good token sets conn.authed and the page receives its snapshot. A bad token
    sends error bad_token and leaves conn.authed False (the WS loop then closes)."""
    if not verify_token(msg.get("token", ""), conn.base):
        conn.authed = False
        await conn.error(pc.ERR_BAD_TOKEN)
        return
    conn.authed = True
    try:
        await phone_replies.on_connect(conn)
    except NotImplementedError:
        pass                                          # B's snapshot is not built yet


# ------------------------------------------------------------------ ear ----
def read_ear_port(base: Optional[Any] = None) -> Optional[int]:
    """The ear's random control port from ~/.larmor/ear.json, the same field
    larmor_server._ear_port reads ("port"). None when no ear is running."""
    data = pc.read_json(pc.ear_info_path(base))
    try:
        return int(data["port"])
    except (TypeError, KeyError, ValueError):
        return None


async def call_ear_inject(pcm: bytes, turn_id: str, interrupt: bool,
                          base: Optional[Any] = None) -> Dict[str, Any]:
    """POSTs the press to the ear's /inject (local HTTP, 127.0.0.1 only) with the turn
    id header, and returns the parsed {ok, text, dropped} body. Raises EarUnavailable
    when no ear answers, and aiohttp errors for a bad reply."""
    port = read_ear_port(base)
    if port is None:
        raise EarUnavailable("no ear.json")
    headers = {pc.INJECT_TURN_HEADER: turn_id, "Content-Type": pc.INJECT_CONTENT_TYPE}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=INJECT_TIMEOUT_S)) as session:
            async with session.post(pc.inject_url(port, interrupt), data=pcm, headers=headers) as resp:
                body = await resp.json(content_type=None)
                if resp.status != 200:
                    raise aiohttp.ClientError("inject status %d" % resp.status)
    except aiohttp.ClientConnectorError as e:
        raise EarUnavailable(str(e)) from e
    return pc.inject_response(bool(body.get("ok")), body.get("text") or "", body.get("dropped"))


async def stop_ear_mouth(base: Optional[Any] = None) -> bool:
    """POST /stop on the ear (its existing "stop talking now"). True when it was speaking.
    Best effort: any failure counts as "was not speaking"."""
    port = read_ear_port(base)
    if port is None:
        return False
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=LOCAL_TIMEOUT_S)) as session:
            async with session.post("http://127.0.0.1:%d/stop" % port, json={}) as resp:
                return bool((await resp.json(content_type=None)).get("was_speaking"))
    except Exception:  # noqa: BLE001  (refused, timed out, bad body: all mean "not speaking")
        return False


async def ensure_away(conn: Any) -> None:
    """Open mic and a press mean the user is on the phone: turn Away on when it is off, with the
    phone's own Away button handler (same flag, same `state` push). Never turns it off."""
    if not pc.read_away(conn.base)["on"]:
        await phone_replies.handle_away(conn, {"on": True})


# ------------------------------------------------------------------ PTT ----
async def handle_ptt_start(conn: Any, msg: Dict[str, Any]) -> None:
    """Refuses with error paused while ~/.larmor/paused exists. Otherwise turns Away on if it is
    off, stops the Mac's Mouth if it is talking (the press interrupts it) and starts buffering
    frames in conn.ptt for turn id msg['id']. A second start replaces an unfinished press."""
    conn.ptt.clear()
    if conn.open_mic is not None:
        conn.open_mic.reset()                         # a held press beats a hands-free turn
        conn.open_press = {}
    if pc.paused_path(conn.base).exists():
        await conn.error(pc.ERR_PAUSED)
        return
    turn_id = str(msg["id"])
    try:
        pc.check_id(turn_id)
    except pc.ContractError:
        await conn.error(pc.ERR_BAD_MESSAGE)
        return
    interrupted = await stop_ear_mouth(conn.base)
    await ensure_away(conn)                           # after /stop: the ear stops the line itself once it sees Away
    conn.ptt.update({"id": turn_id, "buf": bytearray(), "interrupt": interrupted})


async def handle_ptt_end(conn: Any, msg: Dict[str, Any]) -> None:
    """Takes the buffered press and finishes it in the background (the transcript can
    take a few seconds, and the socket must keep reading, so a new press is not held up)."""
    press = dict(conn.ptt)
    if not press or press.get("id") != msg.get("id"):
        return                                        # no accepted press, or a stale end
    conn.ptt.clear()
    _spawn_press(conn, press)


def _spawn_press(conn: Any, press: Dict[str, Any]) -> None:
    task = asyncio.ensure_future(_finish_press(conn, press))
    conn.app["press_tasks"].add(task)
    task.add_done_callback(conn.app["press_tasks"].discard)


async def _finish_press(conn: Any, press: Dict[str, Any]) -> None:
    """Posts the 16 kHz int16 PCM to the ear, sends `heard {id, text}` on success, and
    an error (too_short / paused / loading / no_session) otherwise."""
    try:
        pcm = bytes(press["buf"])
        quiet = bool(press.get("quiet"))              # open mic: noise is not worth an error
        if len(pcm) < MIN_PRESS_BYTES:
            if not quiet:
                await conn.error(pc.ERR_TOO_SHORT)    # cannot hold 0.3 s of speech
            return
        try:
            result = await call_ear_inject(pcm, press["id"], press["interrupt"], conn.base)
        except EarUnavailable:
            await conn.error(pc.ERR_NO_SESSION)
            return
        except Exception:  # noqa: BLE001
            await conn.error(pc.ERR_INTERNAL)
            return
        dropped = result["dropped"]
        if dropped == pc.DROP_TOO_SHORT:
            if not quiet:
                await conn.error(pc.ERR_TOO_SHORT)
        elif dropped == pc.DROP_PAUSED:
            await conn.error(pc.ERR_PAUSED)
        elif dropped == pc.DROP_LOADING:
            await conn.error(pc.ERR_LOADING)
        elif result["ok"]:
            await conn.send(pc.S_HEARD, id=press["id"], text=result["text"])
        else:
            await conn.error(pc.ERR_INTERNAL)
    except (ConnectionError, RuntimeError):
        pass                                          # the phone went away while we waited


async def handle_ptt_cancel(conn: Any, msg: Dict[str, Any]) -> None:
    """The buffered press is discarded and nothing is sent to the ear."""
    conn.ptt.clear()


async def on_audio_frame(conn: Any, frame: bytes) -> None:
    """Appends a frame to the current press buffer. Frames outside a press (no ptt_start
    accepted) are ignored, and a press stops growing at MAX_PRESS_S."""
    buf = conn.ptt.get("buf")
    if buf is None:
        if conn.open_mic is not None:
            await _open_mic_frame(conn, frame)
        return
    if len(buf) + len(frame) > MAX_PRESS_BYTES:
        return
    buf.extend(frame)


# ------------------------------------------------------------ open mic ----
def echo_hold(conn: Any) -> bool:
    """True while the phone is playing a reply (or just stopped), or a Mac reply was just heard."""
    now = phone_openmic.clock()
    tail = float(conn.open_mic.cfg["echo_tail_s"])
    return now < conn.play_until + tail or now < conn.hold_until


async def mac_is_speaking(base: Optional[Any] = None) -> bool:
    """The ear's /state: a reply is playing on the Mac speaker (route not the phone). The phone
    mic hears it, with no echo reference, so it is not the user. Failure means "no"."""
    port = read_ear_port(base)
    if port is None:
        return False
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=LOCAL_TIMEOUT_S)) as session:
            async with session.get("http://127.0.0.1:%d/state" % port) as resp:
                st = await resp.json(content_type=None)
    except Exception:  # noqa: BLE001
        return False
    return bool(st.get("speaking")) and st.get("route", pc.ROUTE_MAC) != pc.ROUTE_PHONE


async def release_ear_floor(base: Optional[Any] = None) -> None:
    """Closes the ear's open press without a turn. The onset /stop opened it (the Mac mic is
    deaf to turns while a press is open, up to PRESS_OPEN_S), and only an /inject closes it.
    An empty /inject does: the ear marks the press over, then drops the empty audio as
    too_short before it would touch the Mouth. Best effort."""
    port = read_ear_port(base)
    if port is None:
        return
    headers = {pc.INJECT_TURN_HEADER: "release", "Content-Type": pc.INJECT_CONTENT_TYPE}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=INJECT_TIMEOUT_S)) as session:
            async with session.post(pc.inject_url(port, False), data=b"", headers=headers) as resp:
                await resp.read()
    except Exception:  # noqa: BLE001
        pass


async def drop_open_press(conn: Any) -> None:
    """An open-mic turn that ends without being sent (mic turned off, page gone or hidden, a
    reply started playing, the Mac began speaking, too short): dropped on purpose, never sent
    as a partial turn, and the ear's press floor is released."""
    press, conn.open_press = conn.open_press, {}
    if conn.open_mic is not None:
        conn.open_mic.reset()
    if press:
        # A task, so the close still lands when the socket (and this handler) is going away.
        task = asyncio.ensure_future(release_ear_floor(conn.base))
        conn.app["press_tasks"].add(task)
        task.add_done_callback(conn.app["press_tasks"].discard)


async def handle_open_mic(conn: Any, msg: Dict[str, Any]) -> None:
    """on: start cutting streamed frames into turns (refused while paused). off: drop any
    open segment (and release the ear's floor)."""
    await drop_open_press(conn)
    if not msg.get("on"):
        conn.open_mic = None
        return
    if pc.paused_path(conn.base).exists():
        conn.open_mic = None
        await conn.error(pc.ERR_PAUSED)
        return
    conn.open_mic = phone_openmic.Segmenter(conn.config.get("open_mic"))
    conn.hold_until = 0.0
    await ensure_away(conn)


def _log(*parts: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[phone]", *parts, flush=True)


async def _open_mic_frame(conn: Any, frame: bytes) -> None:
    seg = conn.open_mic
    held = echo_hold(conn)
    event = seg.feed(frame, held)
    if event == "start":
        if pc.paused_path(conn.base).exists():
            seg.reset()
            return
        if await mac_is_speaking(conn.base):
            seg.reset()                               # the Mac's own reply, heard by the phone
            conn.hold_until = phone_openmic.clock() + float(seg.cfg["echo_tail_s"])
            _log("open mic: ignored the Mac speaker (floor %.0f)" % seg.floor)
            return
        # The same /stop a press makes: it also marks the phone floor the Mac mic honours.
        interrupted = await stop_ear_mouth(conn.base)
        conn.open_press = {"id": "o%s%s" % (format(int(time.time() * 1000), "x"), secrets.token_hex(2)),
                           "interrupt": interrupted}
    elif event == "end":
        press = conn.open_press
        pcm = seg.take()
        if held or (press and await mac_is_speaking(conn.base)):
            # A reply began (here, or on the Mac speaker): this audio is the reply or the user
            # talking over it. /inject would stop the Mouth, which open mic must not do.
            _log("open mic: dropped a turn that overlapped a reply")
            await drop_open_press(conn)
            return
        conn.open_press = {}
        if press:
            _log("open mic: turn %.1fs peak %.0f floor %.0f" % (len(pcm) / 2.0 / pc.PTT_RATE, seg.peak, seg.floor))
            if len(pcm) < MIN_PRESS_BYTES:
                await release_ear_floor(conn.base)    # too short to send: close the press
                return
            press = dict(press, buf=bytearray(pcm), quiet=True)
            _spawn_press(conn, press)


async def on_disconnect(conn: Any) -> None:
    """An open press is dropped without sending a turn."""
    conn.ptt.clear()
    await drop_open_press(conn)
    conn.open_mic = None
