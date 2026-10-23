"""Replies and the latest message. Agent B fills this file.

Tails spoken.jsonl, builds the snapshot sent on connect, relays TTS audio from
the ear's sink connection (127.0.0.1:<sink_port>/sink) to the phone, and plays a
cached or re-synthesized message on request. Also owns the pause and away
buttons from the page.

Python 3.9 compatible. No imports of larmor_ear or larmor_server. Talks to the
ear over its local HTTP port and to the engine over 127.0.0.1:8160 only.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from aiohttp import web

import phone_contracts as pc


async def start(app: web.Application) -> None:
    """Agent B. Done when: starts the background task that tails spoken.jsonl and
    pushes each new record to authed connections as `message`. Stored on
    app['replies_task']. No-op for now."""
    return None


async def stop(app: web.Application) -> None:
    """Agent B. Done when: cancels what start() began. No-op for now."""
    return None


def build_state(app: web.Application) -> Dict[str, Any]:
    """Agent B. Done when: returns the `state` fields: owner, project (from
    ~/.larmor/session), paused, away, engine (one of pc.ENGINE_STATES) and route.
    Safe default for now: nothing known."""
    return {"owner": None, "project": None, "paused": False, "away": False,
            "engine": "down", "route": pc.ROUTE_MAC}


def build_snapshot(app: web.Application) -> Dict[str, Any]:
    """Agent B. Done when: returns {last: latest spoken record or None, state}
    using pc.latest_spoken(pc.read_jsonl(...)) so the last line for an id wins."""
    return {"last": None, "state": build_state(app)}


async def on_connect(conn: Any) -> None:
    """Agent B. Done when: sends the `snapshot` message to a newly authed connection.
    Called by phone_input.handle_hello. No-op for now."""
    return None


async def on_disconnect(conn: Any) -> None:
    """Agent B. Done when: an in-flight audio stream to this connection is dropped. No-op."""
    return None


async def handle_play(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent B. Done when: streams <id>.pcm from the cache if complete, else
    re-synthesizes through the engine's /speak_stream; sends audio_start, binary
    frames, audio_end. If the engine is unloaded, sends error loading."""
    raise NotImplementedError


async def handle_stop(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent B. Done when: sends `flush` to the phone, and the ear's Mouth stops
    (POST /stop on the ear). Playback stops within one frame."""
    raise NotImplementedError


async def handle_pause(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent B. Done when: msg['on'] creates or removes ~/.larmor/paused, then
    a `state` message goes to every connection."""
    raise NotImplementedError


async def handle_away(conn: Any, msg: Dict[str, Any]) -> None:
    """Agent B. Done when: msg['on'] writes or removes ~/.larmor/away
    (pc.away_record, by="phone") and a `state` message goes to every connection.
    Refuses (error no_session) when no phone is paired."""
    raise NotImplementedError


async def sink_handler(request: web.Request) -> web.StreamResponse:
    """Agent B. The ear's PhoneSink connects here (127.0.0.1 only). Done when:
    audio_start, binary frames, audio_end and flush from the ear are relayed to the
    phone connection, one stream at a time (a new audio_start implies flush), and
    the ear is told whether a phone is connected. Refuses non-loopback peers.
    Closes the socket for now."""
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    await ws.close()
    return ws


def phone_connected(app: web.Application) -> bool:
    """Agent B. Done when: True if at least one authed phone connection is open.
    Used for the "away: phone not connected" note."""
    return any(c.authed for c in app["conns"])


def resynth_url(engine: str = "http://127.0.0.1:8160") -> str:
    """The engine's streaming TTS endpoint used for re-synthesis (24 kHz int16)."""
    return engine + "/speak_stream"


def prune_cache(base: Optional[Any] = None) -> None:
    """Agent B. Done when: deletes cache files beyond the newest pc.CACHE_KEEP,
    ordered by mtime, using pc.cache_names_to_prune. No-op for now."""
    return None
