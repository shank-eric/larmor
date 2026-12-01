"""A stand-in for Larmor's engine: /health and /speak_stream (a sine wave, 24 kHz int16).

Runs under both Pythons, stdlib and aiohttp only. Async tests serve FakeEngine.app()
with aiohttp's TestServer; sync tests use ThreadedEngine, which runs it on its own loop
in a daemon thread. Chunks are an odd number of bytes on purpose, so readers have to
keep samples aligned across chunks.
"""
import array
import asyncio
import math
import sys
import threading

from aiohttp import web

RATE = 24000


def sine(seconds, freq=440.0, amp=0.3):
    n = int(seconds * RATE)
    a = array.array("h", (int(amp * 32767 * math.sin(2 * math.pi * freq * i / RATE)) for i in range(n)))
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


class FakeEngine:
    def __init__(self, seconds=0.3, chunk_s=0.05, pace_s=0.0, state="ready", fail=False):
        self.seconds = seconds          # audio per sentence
        self.chunk_s = chunk_s
        self.pace_s = pace_s            # sleep between chunks (0: as fast as possible)
        self.state = state
        self.fail = fail                # /speak_stream and /speak answer 500
        self.texts = []

    async def health(self, request):
        return web.json_response({"state": self.state})

    async def speak_stream(self, request):
        body = await request.json()
        self.texts.append(body.get("text"))
        if self.fail:
            return web.Response(status=500, text="engine failed")
        pcm = sine(self.seconds)
        resp = web.StreamResponse(headers={"X-Sample-Rate": str(RATE),
                                           "Content-Type": "application/octet-stream"})
        await resp.prepare(request)
        step = int(self.chunk_s * RATE) * 2 + 1
        try:
            for i in range(0, len(pcm), step):
                await resp.write(pcm[i:i + step])
                if self.pace_s:
                    await asyncio.sleep(self.pace_s)
            await resp.write_eof()
        except ConnectionError:
            pass                        # the caller hung up (a stop), as the real engine allows
        return resp

    async def speak(self, request):
        self.texts.append((await request.json()).get("text"))
        return web.Response(status=500, text="engine failed")

    def app(self):
        app = web.Application()
        app.router.add_get("/health", self.health)
        app.router.add_post("/speak_stream", self.speak_stream)
        app.router.add_post("/speak", self.speak)
        return app


class ThreadedEngine:
    """A FakeEngine served on 127.0.0.1 from a background thread. .url, .close()."""

    def __init__(self, engine=None):
        self.engine = engine or FakeEngine()
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()
        self.port = None

        async def serve():
            self.runner = web.AppRunner(self.engine.app(), access_log=None)
            await self.runner.setup()
            site = web.TCPSite(self.runner, "127.0.0.1", 0)
            await site.start()
            self.port = site._server.sockets[0].getsockname()[1]
            ready.set()

        def run():
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(serve())
            self.loop.run_forever()

        threading.Thread(target=run, daemon=True).start()
        ready.wait(5)
        self.url = "http://127.0.0.1:%d" % self.port

    def close(self):
        fut = asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop)
        try:
            fut.result(5)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
