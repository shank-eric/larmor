"""Replies and the latest message.

Tails spoken.jsonl and pushes each new record to the phone, tails turns.jsonl and
tells the phone when the user takes a turn (the page lists the lines since then), sends
the snapshot on connect, relays TTS audio from the ear's sink connection (127.0.0.1:<sink_port>/sink)
to the phone, and plays a stored message on request: from the audio cache when it is
complete, else re-synthesized through the engine's /speak_stream. Also owns the page's
pause, stop and away messages.

Python 3.9 compatible. No imports of larmor_ear or larmor_server. Talks to the ear
over its local HTTP port and to the engine over 127.0.0.1:8160 only.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import time
import weakref
from typing import Any, Dict, Optional

import aiohttp
from aiohttp import WSMsgType, web

import phone_contracts as pc

ENGINE = os.getenv("LARMOR_ENGINE_URL", "http://127.0.0.1:8160")
TAIL_POLL_S = 0.25          # spoken.jsonl and turns.jsonl
STATE_POLL_S = 1.0          # paused, away, route, session
ENGINE_POLL_S = 5.0
CACHE_CHUNK = pc.TTS_FRAME_BYTES * 5      # 100 ms per frame when playing from the cache
SENT = re.compile(r"(?<=[.!?…])\s+")   # the ear's sentence split


class _Replies:
    """Per-app state. Kept outside the app because aiohttp freezes it at startup."""

    def __init__(self) -> None:
        self.tasks = []             # background tasks from start()
        self.sinks = set()          # the ear's sink sockets
        self.target = None          # the phone connection that gets live audio (newest)
        self.live = None            # {"msg_id", "conn", "muted"} while the ear streams
        self.plays = {}             # conn -> Play task
        self.engine = "down"
        self.last_state = None


_STATES = weakref.WeakKeyDictionary()


def _st(app: web.Application) -> _Replies:
    st = _STATES.get(app)
    if st is None:
        st = _STATES[app] = _Replies()
    return st


def _authed(app: web.Application):
    return [c for c in app["conns"] if c.authed]


async def _send(conn: Any, type_: str, **fields: Any) -> None:
    try:
        await conn.send(type_, **fields)
    except (ConnectionError, RuntimeError):
        pass                        # that phone went away; its disconnect cleans up


async def _broadcast(app: web.Application, type_: str, **fields: Any) -> None:
    for conn in _authed(app):
        await _send(conn, type_, **fields)


# ------------------------------------------------------------- lifecycle ----
async def start(app: web.Application) -> None:
    """Tails spoken.jsonl (pushes each new record as `message`) and turns.jsonl (pushes
    each user turn as `turn`), and watches the state files and the engine (pushes `state`
    when anything changes)."""
    st = _st(app)
    prune_cache(app["base"])
    st.tasks = [asyncio.ensure_future(_follow(pc.spoken_log_path(app["base"]), _on_spoken, app)),
                asyncio.ensure_future(_follow(pc.turns_log_path(app["base"]), _on_turn, app)),
                asyncio.ensure_future(_watch(app))]


async def stop(app: web.Application) -> None:
    st = _st(app)
    for t in st.tasks + list(st.plays.values()):
        t.cancel()
    for t in st.tasks:
        try:
            await t
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass
    for ws in list(st.sinks):
        await ws.close()


async def _on_spoken(app: web.Application, rec: Dict[str, Any]) -> None:
    if all(k in rec for k in ("id", "text", "status")):
        rec.pop("type", None)
        rec.pop("v", None)
        await _broadcast(app, pc.S_MESSAGE, **rec)


async def _on_turn(app: web.Application, rec: Dict[str, Any]) -> None:
    if pc.is_user_turn(rec):
        await _broadcast(app, pc.S_TURN, wall=rec["wall_clock"])


async def _follow(path: Any, on_record: Any, app: web.Application) -> None:
    """Pass each JSON line appended to `path` to on_record(app, rec)."""
    try:
        pos = path.stat().st_size           # history arrives through the snapshot
    except OSError:
        pos = 0
    while True:
        await asyncio.sleep(TAIL_POLL_S)
        try:
            size = path.stat().st_size
        except OSError:
            pos = 0
            continue
        if size < pos:
            pos = 0                         # truncated or replaced
        if size == pos:
            continue
        with open(str(path), "rb") as f:
            f.seek(pos)
            data = f.read(size - pos)
        whole = data[:data.rfind(b"\n") + 1]  # a line still being written waits
        pos += len(whole)
        for line in whole.splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                await on_record(app, rec)


async def _watch(app: web.Application) -> None:
    st = _st(app)
    since_engine = ENGINE_POLL_S
    while True:
        if since_engine >= ENGINE_POLL_S:
            st.engine = await engine_state()
            since_engine = 0.0
        state = build_state(app)
        if state != st.last_state:
            st.last_state = state
            await _broadcast(app, pc.S_STATE, **state)
        await asyncio.sleep(STATE_POLL_S)
        since_engine += STATE_POLL_S


async def engine_state() -> str:
    """One of pc.ENGINE_STATES, from the engine's /health."""
    try:
        timeout = aiohttp.ClientTimeout(total=2)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.get(ENGINE + "/health") as r:
                state = (await r.json(content_type=None)).get("state")
    except Exception:  # noqa: BLE001
        return "down"
    if state == "ready":
        return "ready"
    if state in ("loading", "downloading", "starting"):
        return "loading"
    if state == "unloaded":
        return "unloaded"
    return "down"


# ----------------------------------------------------------------- state ----
def build_state(app: web.Application) -> Dict[str, Any]:
    """The `state` fields: owner and project from ~/.larmor/session (None when voice
    mode is off), paused, away, engine (one of pc.ENGINE_STATES) and route."""
    base = app["base"]
    sess = pc.read_json(pc.session_path(base))
    sess = sess if isinstance(sess, dict) and sess.get("on") else {}
    return {"owner": sess.get("session_id") or sess.get("owner"),
            "project": sess.get("project"),
            "paused": pc.paused_path(base).exists(),
            "away": bool(pc.read_away(base)["on"]),
            "engine": _st(app).engine,
            "route": pc.read_route(base)}


def build_snapshot(app: web.Application) -> Dict[str, Any]:
    """{last: the latest spoken record (last line per id wins) or None, lines: the records
    since the user's last turn (or the latest alone), last_turn: its wall time or None,
    state}."""
    records = pc.read_jsonl(pc.spoken_log_path(app["base"]))
    last_turn = pc.last_turn_wall(app["base"])
    return {"last": pc.latest_spoken(records), "lines": pc.lines_since(records, last_turn),
            "last_turn": last_turn, "state": build_state(app)}


async def _announce(app: web.Application) -> None:
    """Tell the ear whether a phone is connected (it routes replies by this)."""
    text = json.dumps({"type": pc.SINK_PHONE, "connected": phone_connected(app)})
    for ws in list(_st(app).sinks):
        try:
            await ws.send_str(text)
        except (ConnectionError, RuntimeError):
            pass


async def on_connect(conn: Any) -> None:
    """A newly authed phone gets the snapshot, and becomes the one live audio goes to."""
    st = _st(conn.app)
    st.target = conn
    await conn.send(pc.S_SNAPSHOT, **build_snapshot(conn.app))
    await _announce(conn.app)


async def on_disconnect(conn: Any) -> None:
    st = _st(conn.app)
    task = st.plays.pop(conn, None)
    if task is not None:
        task.cancel()
    if st.live is not None and st.live["conn"] is conn:
        st.live["conn"] = None
    if st.target is conn:
        rest = _authed(conn.app)
        st.target = rest[-1] if rest else None
    await _announce(conn.app)


async def on_visibility(conn: Any) -> None:
    """Runs after phone_notify.handle_visible has set conn.visible. Tells the ear whether a
    phone is available now. A page that just hid stops its live line and any replay at
    once. A page that just showed gets the snapshot (the latest message, with Play).
    Nothing plays by itself."""
    st = _st(conn.app)
    if not getattr(conn, "visible", False):
        task = st.plays.pop(conn, None)
        if task is not None:
            task.cancel()
        if st.live is not None and st.live["conn"] is conn:
            st.live["conn"] = None          # the ear's remaining frames are dropped
        await _send(conn, pc.S_FLUSH)
    elif conn.authed:
        await _send(conn, pc.S_SNAPSHOT, **build_snapshot(conn.app))
    await _announce(conn.app)


# ------------------------------------------------------------------ play ----
async def handle_play(conn: Any, msg: Dict[str, Any]) -> None:
    """Plays a stored message on this phone: <id>.pcm from the cache when it is complete,
    else re-synthesized through the engine's /speak_stream. audio_start, binary frames,
    audio_end. A live reply streaming to this phone is muted until its next message."""
    try:
        msg_id = pc.check_id(str(msg["msg_id"]))
    except pc.ContractError:
        await conn.error(pc.ERR_BAD_MESSAGE)
        return
    st = _st(conn.app)
    old = st.plays.pop(conn, None)
    if old is not None:
        old.cancel()
    if st.live is not None and st.live["conn"] is conn:
        st.live["muted"] = True
    task = asyncio.ensure_future(_play(conn, msg_id))
    st.plays[conn] = task

    def done(t: "asyncio.Future[None]") -> None:
        if st.plays.get(conn) is t:
            del st.plays[conn]
    task.add_done_callback(done)


def _log_start(msg_id: Any, rate: Any, how: str) -> None:
    """One line on stdout (the menu bar sends it to ~/.larmor/phone.log) each time audio_start
    goes to a page, so a silent reply can be told apart from one that never reached the phone."""
    print(time.strftime("%H:%M:%S"), "[phone] audio_start sent", msg_id, "rate", rate, how, flush=True)


async def _play(conn: Any, msg_id: str) -> None:
    try:
        pcm = pc.pcm_path(msg_id, conn.base)
        if pcm.exists():
            await conn.send(pc.S_AUDIO_START, msg_id=msg_id, rate=pc.TTS_RATE)
            _log_start(msg_id, pc.TTS_RATE, "(replay)")
            with open(str(pcm), "rb") as f:
                while True:
                    chunk = f.read(CACHE_CHUNK)
                    if not chunk:
                        break
                    await conn.send_audio(chunk)
            await conn.send(pc.S_AUDIO_END, msg_id=msg_id)
            return
        rec = pc.last_by_id(pc.read_jsonl(pc.spoken_log_path(conn.base))).get(msg_id)
        if rec is None:
            await conn.error(pc.ERR_BAD_MESSAGE)
            return
        await _resynth(conn, msg_id, str(rec.get("text") or ""))
    except (ConnectionError, RuntimeError):
        pass


async def _resynth(conn: Any, msg_id: str, text: str) -> None:
    """Re-synthesize sentence by sentence (as the ear does). Sounds a little different
    from the original, and can't run while the engine is unloaded."""
    state = await engine_state()
    if state != "ready":
        await conn.error(pc.ERR_LOADING if state in ("loading", "unloaded") else pc.ERR_INTERNAL)
        return
    started = False
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=2, sock_read=60)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as s:
            for sentence in [x.strip() for x in SENT.split(text.strip()) if x.strip()]:
                async with s.post(resynth_url(ENGINE), json={"text": sentence}) as r:
                    if r.status != 200:
                        raise aiohttp.ClientResponseError(r.request_info, (), status=r.status)
                    if not started:
                        rate = int(r.headers.get("X-Sample-Rate") or pc.TTS_RATE)
                        await conn.send(pc.S_AUDIO_START, msg_id=msg_id, rate=rate)
                        _log_start(msg_id, rate, "(re-synth)")
                        started = True
                    odd = b""
                    async for chunk in r.content.iter_any():
                        b = odd + chunk
                        cut = len(b) - len(b) % 2
                        b, odd = b[:cut], b[cut:]
                        if b:
                            await conn.send_audio(b)
    except aiohttp.ClientError:
        if not started:
            await conn.error(pc.ERR_INTERNAL)
            return
    if started:
        await conn.send(pc.S_AUDIO_END, msg_id=msg_id)


# --------------------------------------------------------- page controls ----
async def handle_stop(conn: Any, msg: Dict[str, Any]) -> None:
    """Stops playback on this phone now (flush, and any Play in progress) and the ear's
    Mouth (POST /stop on the ear, marked as the Stop button)."""
    st = _st(conn.app)
    task = st.plays.pop(conn, None)
    if task is not None:
        task.cancel()
    if st.live is not None and st.live["conn"] is conn:
        st.live["muted"] = True
    await conn.send(pc.S_FLUSH)
    port = _ear_port(conn.base)
    if port is None:
        return
    try:
        timeout = aiohttp.ClientTimeout(total=3)
        async with aiohttp.ClientSession(timeout=timeout) as s:
            async with s.post("http://127.0.0.1:%d/stop" % port, json={"why": pc.EAR_STOP_BUTTON}) as r:
                await r.read()
    except Exception:  # noqa: BLE001  best effort
        pass


async def handle_pause(conn: Any, msg: Dict[str, Any]) -> None:
    """msg['on'] creates or removes ~/.larmor/paused, then every phone gets `state`."""
    path = pc.paused_path(conn.base)
    if msg["on"]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    else:
        pc.clear_pause(conn.base, "phone")
    await _push_state(conn.app)


async def handle_away(conn: Any, msg: Dict[str, Any]) -> None:
    """msg['on'] writes ~/.larmor/away (by "phone", keep_mac_mic from phone.json) or
    removes it, then every phone gets `state`. Refused with no_session when no phone is
    paired (can't happen on an authed socket, unless the token was rotated since)."""
    path = pc.away_path(conn.base)
    if msg["on"]:
        if not pc.load_secrets(conn.base).get("token_hash"):
            await conn.error(pc.ERR_NO_SESSION)
            return
        pc.write_json(path, pc.away_record(True, by="phone",
                                           keep_mac_mic=bool(conn.config.get("keep_mac_mic"))))
    else:
        try:
            path.unlink()
        except OSError:
            pass
    await _push_state(conn.app)


async def _push_state(app: web.Application) -> None:
    st = _st(app)
    st.last_state = build_state(app)
    await _broadcast(app, pc.S_STATE, **st.last_state)


def _ear_port(base: Optional[Any]) -> Optional[int]:
    data = pc.read_json(pc.ear_info_path(base))
    try:
        return int(data["port"])
    except (TypeError, KeyError, ValueError):
        return None


# ------------------------------------------------------------------ sink ----
def _loopback(remote: Optional[str]) -> bool:
    try:
        return ipaddress.ip_address((remote or "").split("%")[0]).is_loopback
    except ValueError:
        return False


async def sink_handler(request: web.Request) -> web.StreamResponse:
    """The ear's PhoneSink connects here (127.0.0.1 only). audio_start, binary frames,
    audio_end and flush are relayed to the newest phone connection, one stream at a
    time (a new audio_start implies flush on the page). The ear is told whether a phone
    is connected, now and whenever that changes."""
    if not _loopback(request.remote) or request.headers.get("Origin"):
        return web.Response(status=403, text="local programs only")
    app = request.app["lan_app"]
    st = _st(app)
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
    await ws.prepare(request)
    st.sinks.add(ws)
    try:
        await ws.send_str(json.dumps({"type": pc.SINK_PHONE, "connected": phone_connected(app)}))
        async for raw in ws:
            if raw.type == WSMsgType.BINARY:
                live = st.live
                if live is not None and live["conn"] is not None and not live["muted"]:
                    try:
                        await live["conn"].send_audio(raw.data)
                    except (ConnectionError, RuntimeError):
                        pass
            elif raw.type == WSMsgType.TEXT:
                try:
                    m = json.loads(raw.data)
                except ValueError:
                    continue
                if isinstance(m, dict):
                    await _relay(st, m)
            elif raw.type == WSMsgType.ERROR:
                break
    finally:
        st.sinks.discard(ws)
    return ws


async def _relay(st: _Replies, m: Dict[str, Any]) -> None:
    kind = m.get("type")
    if kind == pc.S_AUDIO_START:
        conn = st.target
        if conn is not None and not getattr(conn, "visible", False):
            conn = None                         # a hidden page gets no audio
        st.live = {"msg_id": m.get("msg_id"), "conn": conn, "muted": False}
        if conn is not None:
            task = st.plays.pop(conn, None)
            if task is not None:
                task.cancel()                   # Claude talking now beats a replay
            rate = int(m.get("rate") or pc.TTS_RATE)
            await _send(conn, pc.S_AUDIO_START, msg_id=m.get("msg_id"), rate=rate)
            _log_start(m.get("msg_id"), rate, "(live)")
    elif kind == pc.S_AUDIO_END:
        live, st.live = st.live, None
        if live is not None and live["conn"] is not None and not live["muted"]:
            await _send(live["conn"], pc.S_AUDIO_END, msg_id=m.get("msg_id"))
    elif kind == pc.S_FLUSH:
        live, st.live = st.live, None
        conn = live["conn"] if live is not None else st.target
        if conn is not None:
            task = st.plays.pop(conn, None)     # a press or Stop also ends a replay
            if task is not None:
                task.cancel()
            await _send(conn, pc.S_FLUSH)


def phone_connected(app: web.Application) -> bool:
    """True if at least one authed phone page is open AND visible. A hidden page (a locked
    phone) is not available for reply audio, so the ear treats it like no phone."""
    return any(c.authed and getattr(c, "visible", False) for c in app["conns"])


def resynth_url(engine: str = "http://127.0.0.1:8160") -> str:
    """The engine's streaming TTS endpoint used for re-synthesis (24 kHz int16)."""
    return engine + "/speak_stream"


def prune_cache(base: Optional[Any] = None) -> None:
    """Deletes cache files beyond the newest pc.CACHE_KEEP messages, by mtime. The ear
    prunes as it writes; this catches anything left from before."""
    d = pc.spoken_dir(base)
    found = []
    try:
        for p in d.iterdir():
            try:
                found.append((p.stat().st_mtime, p.name))
            except OSError:
                pass
    except OSError:
        return
    for name in pc.cache_names_to_prune([n for _, n in sorted(found)]):
        try:
            (d / name).unlink()
        except OSError:
            pass
