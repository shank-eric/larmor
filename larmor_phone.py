"""Larmor phone bridge: the only browser-facing piece.

Serves the page in phone/ and one WebSocket (/ws) over TLS on the LAN port,
using the mkcert cert named in phone.json. A second, local-only listener on
127.0.0.1:<sink_port> (/sink) receives TTS audio from the ear and is never
reachable from the LAN. The bridge talks to the ear only over its local HTTP
control port and to the engine only over 127.0.0.1:8160.

Rules baked in by the spike:
  * No plain HTTP anywhere. SentinelOne rewrites plain HTTP on the LAN address,
    so the CA download, pairing and everything else go over the HTTPS port.
  * Pairing must not depend on a Chrome certificate warning tap-through. A
    tap-through leaves a per-site exception: the page looks fine but the service
    worker is refused. phone/app.js registers the service worker on load and
    shows an "install the CA" banner when that fails (the "page is on a
    trusted cert" check). Agent A: keep that check when you build pairing.
  * Runs on Larmor's one Python (.venv-app). Whether the macOS firewall lets that
    Python take LAN connections is checked before start (app/firewall.py, and
    install.sh picks a signed python.org build when it must). Stdlib, aiohttp and
    cryptography only, and still 3.9-compatible, which costs nothing. Never
    import larmor_ear, larmor_server or anything that loads speech models.

Ownership of this file: Agent A fills the WS core (auth flow, binary frames).
The dispatch table is the seam: each handler lives in phone_input, phone_replies
or phone_notify, so B and C should not edit this file beyond adding a table row
if a new message type is ever needed.
"""
from __future__ import annotations

import argparse
import asyncio
import ssl
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

from aiohttp import WSMsgType, web

import phone_contracts as pc
import phone_input
import phone_notify
import phone_openmic
import phone_replies

PHONE_DIR = Path(__file__).resolve().parent / "phone"
HELLO_TIMEOUT_S = 10    # a socket that has not said hello by then is closed


class Conn:
    """One phone WebSocket connection. Handlers get this and the parsed message."""

    def __init__(self, app: web.Application, ws: web.WebSocketResponse, request: web.Request):
        self.app = app
        self.ws = ws
        self.request = request
        self.authed = False           # set by phone_input.handle_hello
        self.ptt: Dict[str, Any] = {}  # Agent A's per-connection press state
        self.open_mic: Optional[Any] = None   # phone_openmic.Segmenter while hands-free is on
        self.open_press: Dict[str, Any] = {}  # the open-mic turn being recorded
        self.play_until = 0.0         # when the page finishes playing what we have sent it
        self.hold_until = 0.0         # open mic is shut until then (a Mac reply was heard)

    @property
    def base(self) -> Optional[Path]:
        return self.app["base"]

    @property
    def config(self) -> Dict[str, Any]:
        return self.app["config"]

    async def send(self, type_: str, **fields: Any) -> None:
        if type_ in (pc.S_FLUSH, pc.S_AUDIO_START):
            self.play_until = 0.0         # the page drops what it had scheduled
        await self.ws.send_str(pc.encode_msg(type_, **fields))

    async def send_audio(self, frame: bytes) -> None:
        self.play_until = phone_openmic.advance_playhead(self.play_until, len(frame))
        await self.ws.send_bytes(frame)

    async def error(self, code: str) -> None:
        await self.send(pc.S_ERROR, code=code)


Handler = Callable[[Conn, Dict[str, Any]], Awaitable[None]]

async def handle_visible(conn: Conn, msg: Dict[str, Any]) -> None:
    """C records the page's visibility, then B reacts: tell the ear, flush on hide."""
    await phone_notify.handle_visible(conn, msg)
    await phone_replies.on_visibility(conn)


# The dispatch table. One row per client message type, one owner per handler.
DISPATCH: Dict[str, Handler] = {
    pc.C_HELLO: phone_input.handle_hello,            # A
    pc.C_PTT_START: phone_input.handle_ptt_start,    # A
    pc.C_PTT_END: phone_input.handle_ptt_end,        # A
    pc.C_PTT_CANCEL: phone_input.handle_ptt_cancel,  # A
    pc.C_PLAY: phone_replies.handle_play,            # B
    pc.C_STOP: phone_replies.handle_stop,            # B
    pc.C_PAUSE: phone_replies.handle_pause,          # B
    pc.C_AWAY: phone_replies.handle_away,            # B
    pc.C_PUSH_SUB: phone_notify.handle_push_sub,     # C
    pc.C_VISIBLE: handle_visible,                    # C, then B
    pc.C_OPEN_MIC: phone_input.handle_open_mic,      # A
}
# Binary frames (PTT audio) go to phone_input.on_audio_frame.
# On disconnect, phone_input.on_disconnect and phone_replies.on_disconnect run.


async def ws_handler(request: web.Request) -> web.StreamResponse:
    """The WS loop. Agent A owns the auth flow and the loop's edge cases.

    Done means: Origin checked before the upgrade (phone_input.check_origin),
    hello with a good token required before anything else, bad token closes the
    socket after an error message, and binary frames are ignored until a
    ptt_start has been accepted."""
    if not phone_input.check_origin(request):
        return web.Response(status=403, text="bad origin")
    ws = web.WebSocketResponse(max_msg_size=1 << 20, heartbeat=20)
    await ws.prepare(request)
    conn = Conn(request.app, ws, request)
    request.app["conns"].add(conn)

    async def hello_deadline() -> None:
        await asyncio.sleep(HELLO_TIMEOUT_S)
        if not conn.authed:
            await ws.close()

    deadline = asyncio.ensure_future(hello_deadline())
    try:
        async for raw in ws:
            if raw.type == WSMsgType.TEXT:
                try:
                    msg = pc.parse_client_msg(raw.data)
                except pc.ContractError:
                    await conn.error(pc.ERR_BAD_MESSAGE)
                    continue
                if not conn.authed and msg["type"] != pc.C_HELLO:
                    await conn.error(pc.ERR_BAD_TOKEN)
                    break
                try:
                    await DISPATCH[msg["type"]](conn, msg)
                except NotImplementedError:
                    await conn.error(pc.ERR_INTERNAL)   # stub not filled in yet
                except (ConnectionError, RuntimeError):
                    break                                 # socket closed under a handler
                except Exception:  # noqa: BLE001  one bad message must not end the loop
                    await conn.error(pc.ERR_INTERNAL)
                if msg["type"] == pc.C_HELLO and not conn.authed:
                    break                                 # bad token: handle_hello sent the error
            elif raw.type == WSMsgType.BINARY:
                if conn.authed:
                    await phone_input.on_audio_frame(conn, raw.data)
            elif raw.type == WSMsgType.ERROR:
                break
    finally:
        deadline.cancel()
        request.app["conns"].discard(conn)
        await phone_input.on_disconnect(conn)
        await phone_replies.on_disconnect(conn)
    return ws


async def index(request: web.Request) -> web.StreamResponse:
    return web.FileResponse(PHONE_DIR / "index.html")


def make_app(base: Optional[Any] = None, config: Optional[Dict[str, Any]] = None) -> web.Application:
    """The LAN-facing app (TLS is applied by the runner, not here, so tests can
    use aiohttp's test client). `base` is the Larmor home dir (default ~/.larmor)."""
    app = web.Application()
    app["base"] = Path(base) if base is not None else None
    app["config"] = config if config is not None else pc.load_config(base)
    app["conns"] = set()
    app["press_tasks"] = set()    # Agent A: finishing presses (transcripts in flight)
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.router.add_get("/vapid", phone_notify.vapid_handler)    # C: the page's push key
    app.router.add_post("/push-receipt", phone_notify.receipt_handler)   # C: shown by the phone
    app.router.add_static("/", str(PHONE_DIR), show_index=False)
    app.on_startup.append(phone_replies.start)
    app.on_startup.append(phone_notify.start)
    app.on_cleanup.append(phone_replies.stop)
    app.on_cleanup.append(phone_notify.stop)
    return app


def make_sink_app(lan_app: web.Application) -> web.Application:
    """The local-only app on 127.0.0.1:<sink_port>. The ear connects to /sink and
    sends audio_start, frames, audio_end and flush; Agent B relays them to the phone."""
    app = web.Application()
    app["lan_app"] = lan_app
    app.router.add_get(pc.SINK_PATH, phone_replies.sink_handler)
    return app


def make_ssl_context(config: Dict[str, Any]) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(config["cert"], config["key"])
    return ctx


async def serve(base: Optional[Any] = None) -> None:
    config = pc.load_config(base)
    lan_app = make_app(base, config)
    sink_app = make_sink_app(lan_app)
    lan_runner = web.AppRunner(lan_app)
    sink_runner = web.AppRunner(sink_app)
    await lan_runner.setup()
    await sink_runner.setup()
    await web.TCPSite(lan_runner, config["bind"], config["port"],
                      ssl_context=make_ssl_context(config)).start()
    # Local only: bound to loopback, never to config["bind"].
    await web.TCPSite(sink_runner, pc.SINK_HOST, config["sink_port"]).start()
    try:
        await asyncio.Event().wait()
    finally:
        await lan_runner.cleanup()
        await sink_runner.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Larmor phone bridge")
    parser.add_argument("--home", help="Larmor home dir (default ~/.larmor)")
    args = parser.parse_args()
    try:
        asyncio.run(serve(args.home))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
