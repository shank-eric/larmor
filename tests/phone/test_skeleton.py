import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aiohttp import web  # noqa: E402
from aiohttp.test_utils import AioHTTPTestCase  # noqa: E402

import larmor_phone  # noqa: E402
import phone_contracts as pc  # noqa: E402
import phone_replies  # noqa: E402

phone_replies.ENGINE = "http://127.0.0.1:9"   # the bridge's state watcher never reaches the real engine


class SkeletonTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        return larmor_phone.make_app(self._tmp.name)

    async def test_static_files(self):
        for path in ("/", "/app.js", "/contracts.js", "/sw.js", "/manifest.json"):
            resp = await self.client.get(path)
            self.assertEqual(resp.status, 200, path)

    async def test_dispatch_covers_every_client_type(self):
        self.assertEqual(set(larmor_phone.DISPATCH), set(pc.CLIENT_TYPES))

    async def test_ws_refused_until_a_does_origin_check(self):
        resp = await self.client.get("/ws")
        self.assertEqual(resp.status, 403)

    async def test_sink_app_serves_only_the_sink_path(self):
        sink = larmor_phone.make_sink_app(self.app)
        paths = [r.resource.canonical for r in sink.router.routes()]
        self.assertEqual(set(paths), {pc.SINK_PATH})


if __name__ == "__main__":
    unittest.main()
