"""Notifications: Web Push encryption (RFC 8291), the VAPID header, the gates, throttle and
tag, the sender against a local mock push endpoint, the notify.jsonl tail, and the hook.

Runs under both Pythons (3.9 bridge, 3.12 Larmor). Nothing here talks to a real push service.
"""
import asyncio
import base64
import json
import os
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from aiohttp import web  # noqa: E402
from aiohttp.test_utils import AioHTTPTestCase, TestServer  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature  # noqa: E402
from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: E402
from cryptography.hazmat.primitives.kdf.hkdf import HKDF  # noqa: E402

import larmor_phone  # noqa: E402
import phone_contracts as pc  # noqa: E402
import phone_input  # noqa: E402
import phone_notify as pn  # noqa: E402
import phone_replies  # noqa: E402

phone_replies.ENGINE = "http://127.0.0.1:9"      # the state watcher never reaches the real engine
pn.ALLOW_INSECURE_ENDPOINTS = True               # the mock push endpoint is plain http on loopback
LOG = []                                         # phone.log lines, kept here instead of stdout
pn.log = lambda *parts: LOG.append(" ".join(str(p) for p in parts))
HOOK = ROOT / "hooks" / "larmor_notify_hook.py"


def b64d(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def b64e(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class Receiver:
    """A phone's push subscription: the browser's p256dh key pair and auth secret."""

    def __init__(self):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.public = self.key.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        self.auth = os.urandom(16)

    def subscription(self, endpoint="https://push.example/send/abc"):
        return {"endpoint": endpoint, "keys": {"p256dh": b64e(self.public), "auth": b64e(self.auth)}}

    def decrypt(self, body):
        """RFC 8291 section 3.4 and RFC 8188, written out step by step from the receiver's side."""
        salt, rs, idlen = body[:16], int.from_bytes(body[16:20], "big"), body[20]
        as_public = body[21:21 + idlen]
        ciphertext = body[21 + idlen:]
        assert rs == 4096 and idlen == 65 and len(body) <= 4096
        sender = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), as_public)
        ecdh_secret = self.key.exchange(ec.ECDH(), sender)
        key_info = b"WebPush: info\x00" + self.public + as_public
        prk_key = HKDF(hashes.SHA256(), 32, self.auth, key_info).derive(ecdh_secret)
        cek = HKDF(hashes.SHA256(), 16, salt, b"Content-Encoding: aes128gcm\x00").derive(prk_key)
        nonce = HKDF(hashes.SHA256(), 12, salt, b"Content-Encoding: nonce\x00").derive(prk_key)
        record = AESGCM(cek).decrypt(nonce, ciphertext, None)
        record = record.rstrip(b"\x00")
        assert record[-1:] == b"\x02", "last record delimiter"
        return record[:-1]


class MockPush:
    """A local push endpoint that records requests and answers with a chosen status."""

    def __init__(self, status=201, delay=0.0):
        self.status = status
        self.delay = delay
        self.requests = []
        self.server = None

    async def handle(self, request):
        self.requests.append({"headers": dict(request.headers), "body": await request.read()})
        if self.delay:
            await asyncio.sleep(self.delay)
        return web.Response(status=self.status)

    async def start(self):
        app = web.Application()
        app.router.add_post("/push/{tail:.*}", self.handle)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()

    def url(self, tail="abc"):
        return "http://127.0.0.1:%d/push/%s" % (self.server.port, tail)

    async def close(self):
        if self.server:
            await self.server.close()


class TempBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)


class EncryptionTests(TempBase):
    def test_round_trip_decrypts_with_the_receivers_keys(self):
        rx = Receiver()
        text = '{"project":"ClariFi","kind":"waiting","msg_id":"m1","text":"café ready"}'.encode()
        body = pn.encrypt_payload(text, rx.public, rx.auth)
        self.assertEqual(rx.decrypt(body), text)

    def test_fixed_salt_and_key_are_deterministic_and_header_is_laid_out_per_rfc_8188(self):
        rx = Receiver()
        sender = ec.generate_private_key(ec.SECP256R1())
        salt = bytes(range(16))
        a = pn.encrypt_payload(b"hi", rx.public, rx.auth, salt=salt, sender_key=sender)
        b = pn.encrypt_payload(b"hi", rx.public, rx.auth, salt=salt, sender_key=sender)
        self.assertEqual(a, b)
        self.assertEqual(a[:16], salt)
        self.assertEqual(int.from_bytes(a[16:20], "big"), 4096)
        self.assertEqual(a[20], 65)
        self.assertEqual(a[21:86][0], 4)
        self.assertEqual(rx.decrypt(a), b"hi")

    def test_two_messages_use_fresh_salt_and_sender_key(self):
        rx = Receiver()
        a = pn.encrypt_payload(b"x", rx.public, rx.auth)
        b = pn.encrypt_payload(b"x", rx.public, rx.auth)
        self.assertNotEqual(a[:16], b[:16])
        self.assertNotEqual(a[21:86], b[21:86])

    def test_wrong_auth_secret_does_not_decrypt(self):
        rx = Receiver()
        body = pn.encrypt_payload(b"secret", rx.public, rx.auth)
        rx.auth = os.urandom(16)
        with self.assertRaises(Exception):
            rx.decrypt(body)

    def test_padding_hides_length_and_stays_inside_one_record(self):
        rx = Receiver()
        short = pn.encrypt_payload(b"a", rx.public, rx.auth)
        longer = pn.encrypt_payload(b"a" * 100, rx.public, rx.auth)
        self.assertEqual(len(short), len(longer))
        biggest = pn.encrypt_payload(b"z" * pn.MAX_PLAINTEXT, rx.public, rx.auth)
        self.assertEqual(len(biggest), 4096)        # the whole body, the push service limit
        self.assertEqual(rx.decrypt(biggest), b"z" * pn.MAX_PLAINTEXT)
        with self.assertRaises(ValueError):
            pn.encrypt_payload(b"z" * (pn.MAX_PLAINTEXT + 1), rx.public, rx.auth)

    def test_bad_subscription_keys_are_refused(self):
        rx = Receiver()
        with self.assertRaises(ValueError):
            pn.encrypt_payload(b"x", rx.public[:-1], rx.auth)
        with self.assertRaises(ValueError):
            pn.encrypt_payload(b"x", rx.public, b"short")


class VapidTests(TempBase):
    def parse(self, header):
        self.assertTrue(header.startswith("vapid "))
        parts = dict(p.strip().split("=", 1) for p in header[len("vapid "):].split(","))
        return parts["t"], parts["k"]

    def test_keys_are_created_once_stored_mode_600_and_stable(self):
        public = pn.ensure_vapid_keys(self.base)
        self.assertEqual(len(b64d(public)), 65)
        self.assertEqual(pn.ensure_vapid_keys(self.base), public)
        mode = stat.S_IMODE(os.stat(str(pc.secrets_path(self.base))).st_mode)
        self.assertEqual(mode, 0o600)
        secrets = pc.load_secrets(self.base)
        self.assertEqual(secrets["vapid_public_key"], public)
        self.assertEqual(len(b64d(secrets["vapid_private_key"])), 32)

    def test_header_has_a_valid_es256_jwt_for_the_endpoint_origin(self):
        pn.ensure_vapid_keys(self.base)
        now = 1_800_000_000
        header = pn.vapid_header("https://fcm.googleapis.com/fcm/send/xyz", self.base,
                                 sub="mailto:me@example.com", now=now)
        jwt, k = self.parse(header)
        head, claims, sig = jwt.split(".")
        self.assertEqual(json.loads(b64d(head)), {"typ": "JWT", "alg": "ES256"})
        body = json.loads(b64d(claims))
        self.assertEqual(body["aud"], "https://fcm.googleapis.com")
        self.assertEqual(body["sub"], "mailto:me@example.com")
        self.assertEqual(body["exp"], now + 12 * 3600)
        self.assertLessEqual(body["exp"] - now, 24 * 3600)      # RFC 8292 maximum
        self.assertEqual(k, pc.load_secrets(self.base)["vapid_public_key"])
        raw = b64d(sig)
        self.assertEqual(len(raw), 64)
        der = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
        public = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), b64d(k))
        public.verify(der, ("%s.%s" % (head, claims)).encode(), ec.ECDSA(hashes.SHA256()))


class FakeConn:
    def __init__(self, authed=True, visible=False):
        self.authed, self.visible = authed, visible


def make_app(base, notify=None, away=False, visible=False, conns=True):
    config = pc.load_config(base)
    config["notify"].update(notify or {})
    app = larmor_phone.make_app(base, config)
    if away:
        pc.write_json(pc.away_path(base), pc.away_record(True))
    if conns:
        app["conns"].add(FakeConn(authed=True, visible=visible))
    return app


def ev(kind="waiting", session="s1", project="ClariFi", msg_id="m1", wall=None, **extra):
    out = pc.notify_event(kind, session, project, wall=wall, msg_id=msg_id)
    out.update(extra)
    return out


class GateTests(TempBase):
    def idle(self, seconds):
        return mock.patch.object(pn, "mac_idle_seconds", return_value=seconds)

    def test_mac_active_blocks(self):
        app = make_app(self.base)
        with self.idle(5.0):
            self.assertFalse(pn.should_notify(ev("permission"), app, time.time()))

    def test_mac_idle_allows(self):
        app = make_app(self.base)
        with self.idle(500.0):
            self.assertTrue(pn.should_notify(ev("permission"), app, time.time()))

    def test_idle_threshold_comes_from_config(self):
        app = make_app(self.base, notify={"mac_idle_s": 10})
        with self.idle(11.0):
            self.assertTrue(pn.should_notify(ev("permission"), app, time.time()))
        with self.idle(9.0):
            self.assertFalse(pn.should_notify(ev("permission"), app, time.time()))

    def test_unknown_idle_time_still_notifies(self):
        app = make_app(self.base)
        with self.idle(None):
            self.assertTrue(pn.should_notify(ev("permission"), app, time.time()))

    def test_page_visible_blocks_even_when_mac_is_idle(self):
        app = make_app(self.base, visible=True)
        with self.idle(500.0):
            self.assertFalse(pn.should_notify(ev("permission"), app, time.time()))

    def test_visible_only_counts_authed_connections(self):
        app = make_app(self.base, conns=False)
        app["conns"].add(FakeConn(authed=False, visible=True))
        self.assertFalse(pn.page_visible(app))
        app["conns"].add(FakeConn(authed=True, visible=True))
        self.assertTrue(pn.page_visible(app))

    def test_voice_lines_and_waits_notify_only_in_away_mode(self):
        # Talking by voice leaves the keyboard and mouse alone, so the Mac looks idle.
        app = make_app(self.base)
        with self.idle(500.0):
            for kind in ("speak", "waiting"):
                self.assertFalse(pn.should_notify(ev(kind), app, time.time()), kind)
            for kind in ("permission", "idle_input", "finished"):
                self.assertTrue(pn.should_notify(ev(kind), app, time.time()), kind)
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        for kind in ("speak", "waiting"):
            self.assertTrue(pn.should_notify(ev(kind), app, time.time()), kind)

    def test_away_skips_the_idle_gate(self):
        app = make_app(self.base, away=True)
        with mock.patch.object(pn, "mac_idle_seconds", side_effect=AssertionError("ioreg must not run")):
            self.assertTrue(pn.should_notify(ev(), app, time.time()))

    def test_away_does_not_skip_the_visible_gate(self):
        app = make_app(self.base, away=True, visible=True)
        self.assertFalse(pn.should_notify(ev(), app, time.time()))

    def test_unknown_kind_and_stale_event_are_refused(self):
        app = make_app(self.base, away=True)
        bad = ev()
        bad["kind"] = "nonsense"
        self.assertFalse(pn.should_notify(bad, app, time.time()))
        self.assertFalse(pn.should_notify(ev(wall=time.time() - 3600), app, time.time()))

    def test_block_reason_names_the_gate(self):
        bad = ev()
        bad["kind"] = "nonsense"
        app = make_app(self.base)
        self.assertEqual(pn.block_reason(bad, app, time.time()), "kind")
        self.assertEqual(pn.block_reason(ev(wall=time.time() - 3600), app, time.time()), "stale")
        with self.idle(5.0):
            self.assertEqual(pn.block_reason(ev("permission"), app, time.time()), "mac active")
        with self.idle(500.0):
            self.assertEqual(pn.block_reason(ev(), app, time.time()), "not away")
        pn._st(app).last_sent["s1"] = time.time()
        self.assertEqual(pn.block_reason(ev(), app, time.time()), "throttled")
        app = make_app(self.base, away=True, visible=True)
        self.assertEqual(pn.block_reason(ev(), app, time.time()), "page visible")
        app = make_app(self.base, away=True, visible=False, conns=False)
        self.assertIsNone(pn.block_reason(ev(), app, time.time()))


class IoregTests(unittest.TestCase):
    SAMPLE = '''+-o IOHIDSystem  <class IOHIDSystem>
    | {
    |   "HIDIdleTime" = 5901886458
    |   "HIDParameters" = {"HIDClickTime"=500000000}
    | }'''

    def test_parses_nanoseconds_to_seconds(self):
        with mock.patch.object(pn, "_run_ioreg", return_value=self.SAMPLE):
            self.assertAlmostEqual(pn.mac_idle_seconds(), 5.901886458)

    def test_unknown_when_ioreg_fails_or_has_no_idle_line(self):
        with mock.patch.object(pn, "_run_ioreg", side_effect=OSError("no ioreg")):
            self.assertIsNone(pn.mac_idle_seconds())
        with mock.patch.object(pn, "_run_ioreg", side_effect=subprocess.TimeoutExpired("ioreg", 3)):
            self.assertIsNone(pn.mac_idle_seconds())
        with mock.patch.object(pn, "_run_ioreg", return_value="nothing here"):
            self.assertIsNone(pn.mac_idle_seconds())


class ThrottleAndTagTests(TempBase):
    def test_second_event_in_the_window_is_dropped_then_allowed_after_it(self):
        app = make_app(self.base, away=True)
        pn._st(app).last_sent["s1"] = 1000.0
        self.assertFalse(pn.should_notify(ev(wall=1030.0), app, 1030.0))
        self.assertTrue(pn.should_notify(ev(wall=1061.0), app, 1061.0))

    def test_throttle_is_per_session(self):
        app = make_app(self.base, away=True)
        pn._st(app).last_sent["s1"] = 1000.0
        self.assertFalse(pn.should_notify(ev(session="s1", wall=1010.0), app, 1010.0))
        self.assertTrue(pn.should_notify(ev(session="s2", wall=1010.0), app, 1010.0))

    def test_throttle_window_comes_from_config(self):
        app = make_app(self.base, away=True, notify={"throttle_s": 5})
        pn._st(app).last_sent["s1"] = 1000.0
        self.assertTrue(pn.should_notify(ev(wall=1006.0), app, 1006.0))

    def test_tag_is_stable_per_session_and_differs_between_sessions(self):
        a, b = ev(session="abc-123"), ev(session="def-456", kind="speak")
        self.assertEqual(pn.tag_for(a), pn.tag_for(ev(session="abc-123", kind="finished")))
        self.assertNotEqual(pn.tag_for(a), pn.tag_for(b))
        self.assertEqual(pn.build_payload(a, pc.default_config(self.base))["tag"], pn.tag_for(a))

    def test_tag_without_a_session_uses_the_project(self):
        self.assertEqual(pn.tag_for(ev(session=None, project="ClariFi")), "larmor-ClariFi")
        self.assertEqual(pn.tag_for(ev(session=None, project=None)), "larmor-session")


class PayloadTests(TempBase):
    def test_default_payload_has_no_text(self):
        pc.append_jsonl(pc.spoken_log_path(self.base), pc.spoken_record("m1", "Tests are green", "spoken"))
        payload = pn.build_payload(ev(), pc.default_config(self.base), self.base)
        self.assertEqual(set(payload), {"msg_id", "project", "kind", "tag"})
        self.assertEqual((payload["msg_id"], payload["project"], payload["kind"]), ("m1", "ClariFi", "waiting"))

    def test_include_text_adds_first_80_chars_of_the_spoken_line(self):
        long_line = "word " * 40
        pc.append_jsonl(pc.spoken_log_path(self.base), pc.spoken_record("m1", long_line, "spoken"))
        config = pc.default_config(self.base)
        config["notify"]["include_text"] = True
        text = pn.build_payload(ev(), config, self.base)["text"]
        self.assertEqual(len(text), 80)
        self.assertTrue(text.startswith("word word"))

    def test_include_text_uses_a_hook_message_when_there_is_no_spoken_line(self):
        config = pc.default_config(self.base)
        config["notify"]["include_text"] = True
        payload = pn.build_payload(ev("permission", msg_id=None, text="Claude needs permission"),
                                   config, self.base)
        self.assertEqual(payload["text"], "Claude needs permission")


class SubscriptionTests(TempBase):
    def test_add_dedups_by_endpoint_and_keeps_the_newest(self):
        a = Receiver()
        b = Receiver()
        self.assertTrue(pn.add_subscription(a.subscription("https://push.example/1"), self.base))
        self.assertTrue(pn.add_subscription(b.subscription("https://push.example/1"), self.base))
        self.assertTrue(pn.add_subscription(a.subscription("https://push.example/2"), self.base))
        subs = pn.subscriptions(self.base)
        self.assertEqual([s["endpoint"] for s in subs], ["https://push.example/1", "https://push.example/2"])
        self.assertEqual(subs[0]["keys"]["p256dh"], b64e(b.public))
        self.assertEqual(stat.S_IMODE(os.stat(str(pc.secrets_path(self.base))).st_mode), 0o600)

    def test_bad_subscriptions_are_refused(self):
        rx = Receiver()
        sub = rx.subscription()
        for bad in (None, "x", {}, {"endpoint": "https://p/1"},
                    dict(sub, keys={"p256dh": "AAAA", "auth": sub["keys"]["auth"]}),
                    dict(sub, keys={"p256dh": sub["keys"]["p256dh"], "auth": "AAAA"})):
            self.assertFalse(pn.add_subscription(bad, self.base), bad)
        with mock.patch.object(pn, "ALLOW_INSECURE_ENDPOINTS", False):
            self.assertFalse(pn.add_subscription(dict(sub, endpoint="http://remote.example/x"), self.base))
        self.assertEqual(pn.subscriptions(self.base), [])

    def test_other_secrets_survive(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="abc"), self.base)
        pn.add_subscription(Receiver().subscription(), self.base)
        pn.ensure_vapid_keys(self.base)
        self.assertEqual(pc.load_secrets(self.base)["token_hash"], "abc")


class SenderTests(AioHTTPTestCase):
    async def get_application(self):
        return web.Application()

    async def asyncSetUp(self):
        await super().asyncSetUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.rx = Receiver()
        self.push = MockPush()
        await self.push.start()

    async def asyncTearDown(self):
        await self.push.close()
        await super().asyncTearDown()

    def sub(self):
        return self.rx.subscription(self.push.url())

    async def test_201_sends_an_encrypted_payload_with_urgency_high_and_ttl(self):
        pn.add_subscription(self.sub(), self.base)
        payload = {"msg_id": "m1", "project": "ClariFi", "kind": "waiting", "tag": "larmor-s1"}
        self.assertTrue(await pn.send_push(self.sub(), payload, self.base))
        req = self.push.requests[0]
        h = req["headers"]
        self.assertEqual(h["Urgency"], "high")
        self.assertEqual(h["TTL"], "600")
        self.assertEqual(h["Content-Encoding"], "aes128gcm")
        self.assertTrue(h["Authorization"].startswith("vapid t="))
        self.assertIn(", k=" + pc.load_secrets(self.base)["vapid_public_key"], h["Authorization"])
        self.assertEqual(json.loads(self.rx.decrypt(req["body"])), payload)
        self.assertEqual(len(pn.subscriptions(self.base)), 1)

    async def test_vapid_audience_is_the_endpoint_origin(self):
        await pn.send_push(self.sub(), {"kind": "waiting"}, self.base)
        jwt = self.push.requests[0]["headers"]["Authorization"].split("t=")[1].split(",")[0]
        claims = json.loads(b64d(jwt.split(".")[1]))
        self.assertEqual(claims["aud"], "http://127.0.0.1:%d" % self.push.server.port)

    async def test_404_and_410_drop_the_subscription(self):
        for status in (404, 410):
            pn.add_subscription(self.sub(), self.base)
            self.push.status = status
            self.assertFalse(await pn.send_push(self.sub(), {"kind": "waiting"}, self.base))
            self.assertEqual(pn.subscriptions(self.base), [], status)

    async def test_server_error_keeps_the_subscription(self):
        pn.add_subscription(self.sub(), self.base)
        self.push.status = 500
        self.assertFalse(await pn.send_push(self.sub(), {"kind": "waiting"}, self.base))
        self.assertEqual(len(pn.subscriptions(self.base)), 1)

    async def test_timeout_returns_false_and_keeps_the_subscription(self):
        pn.add_subscription(self.sub(), self.base)
        self.push.delay = 2.0
        ok = await pn.send_push(self.sub(), {"kind": "waiting"}, self.base, timeout_s=0.2)
        self.assertFalse(ok)
        self.assertEqual(len(pn.subscriptions(self.base)), 1)

    async def test_unreachable_endpoint_returns_false(self):
        sub = self.rx.subscription("http://127.0.0.1:9/push/x")
        self.assertFalse(await pn.send_push(sub, {"kind": "waiting"}, self.base, timeout_s=1.0))

    async def test_deliver_reports_the_status_or_the_error_for_the_log(self):
        self.assertEqual(await pn.deliver(self.sub(), {"kind": "waiting"}, self.base), ("sent", "HTTP 201"))
        self.push.status = 500
        self.assertEqual(await pn.deliver(self.sub(), {"kind": "waiting"}, self.base), ("failed", "HTTP 500"))
        sub = self.rx.subscription("http://127.0.0.1:9/push/x")
        result, detail = await pn.deliver(sub, {"kind": "waiting"}, self.base, timeout_s=1.0)
        self.assertEqual(result, "failed")
        self.assertTrue(detail.startswith("ClientConnectorError"), detail)


class WaitingOnceTests(AioHTTPTestCase):
    """One "Claude is waiting" alert per wait: listen() timing out and starting again with
    nothing new in between must not alert again."""

    async def get_application(self):
        return web.Application()

    async def asyncSetUp(self):
        await super().asyncSetUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.push = MockPush()
        await self.push.start()
        pn.add_subscription(Receiver().subscription(self.push.url()), self.base)
        self.bridge = make_app(self.base, notify={"throttle_s": 0}, away=True, conns=False)

    async def asyncTearDown(self):
        await self.push.close()
        await super().asyncTearDown()

    async def send(self, kind, **kw):
        return await pn.handle_event(ev(kind, **kw), self.bridge)

    async def test_repeated_waits_alert_once(self):
        self.assertTrue(await self.send("waiting"))
        self.assertFalse(await self.send("waiting"))
        self.assertFalse(await self.send("waiting"))
        self.assertEqual(len(self.push.requests), 1)
        self.assertEqual(pn.block_reason(ev("waiting"), self.bridge, time.time()), "already alerted")

    async def test_a_new_line_lets_the_next_wait_alert(self):
        await self.send("waiting")
        self.assertTrue(await self.send("speak", msg_id="m2"))
        self.assertTrue(await self.send("waiting"))
        self.assertEqual(len(self.push.requests), 3)

    async def test_a_user_turn_lets_the_next_wait_alert(self):
        await self.send("waiting")
        pc.append_jsonl(pc.turns_log_path(self.base), {"type": "turn", "channel": "phone", "text": "hi",
                                                       "is_turn_end": True, "wall_clock": time.time() + 1})
        self.assertTrue(await self.send("waiting"))
        self.assertEqual(len(self.push.requests), 2)

    async def test_waits_are_per_session(self):
        await self.send("waiting", session="s1")
        self.assertTrue(await self.send("waiting", session="s2"))

    async def test_a_wait_that_was_not_sent_does_not_count(self):
        self.push.status = 500
        self.assertFalse(await self.send("waiting"))
        self.push.status = 201
        self.assertTrue(await self.send("waiting"))

    async def test_repeat_waits_stay_out_of_the_log(self):
        await self.send("waiting")
        del LOG[:]
        await self.send("waiting")
        self.assertEqual(LOG, [])


class SpeakAfterWaitTests(AioHTTPTestCase):
    """The 60 s throttle doesn't hold a speak line back behind a "waiting" or hook alert."""

    async def get_application(self):
        return web.Application()

    async def asyncSetUp(self):
        await super().asyncSetUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.push = MockPush()
        await self.push.start()
        pn.add_subscription(Receiver().subscription(self.push.url()), self.base)
        self.bridge = make_app(self.base, away=True, conns=False)      # the default 60 s window

    async def asyncTearDown(self):
        await self.push.close()
        await super().asyncTearDown()

    async def send(self, kind, **kw):
        return await pn.handle_event(ev(kind, **kw), self.bridge)

    async def test_a_speak_line_right_after_a_wait_alert_still_alerts(self):
        self.assertTrue(await self.send("waiting"))
        self.assertTrue(await self.send("speak", msg_id="m2"))
        self.assertEqual(len(self.push.requests), 2)

    async def test_a_speak_line_right_after_a_hook_alert_still_alerts(self):
        self.assertTrue(await self.send("permission", msg_id=None))
        self.assertTrue(await self.send("speak", msg_id="m2"))

    async def test_two_speak_lines_in_the_window_alert_once(self):
        self.assertTrue(await self.send("speak", msg_id="m1"))
        self.assertFalse(await self.send("speak", msg_id="m2"))
        self.assertEqual(len(self.push.requests), 1)

    async def test_a_wait_right_after_a_speak_alert_is_still_throttled(self):
        await self.send("speak", msg_id="m1")
        self.assertFalse(await self.send("waiting"))


class PushTlsTests(unittest.TestCase):
    def test_push_tls_verifies_against_a_loaded_ca_bundle(self):
        # python.org's Python has no CA bundle of its own, so the default context
        # failed every push with CERTIFICATE_VERIFY_FAILED.
        ctx = pn.push_ssl_context()
        self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ctx.check_hostname)
        self.assertGreater(ctx.cert_store_stats()["x509_ca"], 100)


class ReceiptTests(TempBase):
    def test_missing_receipt_is_logged_once_and_forgotten_after_the_push_ttl(self):
        app = make_app(self.base)
        pn._expect_receipt(app, "r1", "speak m1 (ClariFi)", 1000.0)
        del LOG[:]
        pn.check_receipts(app, 1000.0 + pn.RECEIPT_WAIT_S - 1)
        self.assertEqual(LOG, [])
        pn.check_receipts(app, 1000.0 + pn.RECEIPT_WAIT_S + 1)
        pn.check_receipts(app, 1000.0 + pn.RECEIPT_WAIT_S + 2)
        self.assertEqual(len(LOG), 1)
        self.assertTrue(LOG[0].startswith("no receipt speak m1 (ClariFi)"), LOG[0])
        self.assertIn("r1", pn._st(app).pending)                # a late receipt still counts
        pn.check_receipts(app, 1000.0 + pn.PUSH_TTL_S + 1)
        self.assertEqual(pn._st(app).pending, {})

    def test_pending_receipts_are_capped(self):
        app = make_app(self.base)
        for i in range(pn.MAX_PENDING_RECEIPTS + 5):
            pn._expect_receipt(app, "r%d" % i, "waiting", 1000.0)
        pending = pn._st(app).pending
        self.assertEqual(len(pending), pn.MAX_PENDING_RECEIPTS)
        self.assertNotIn("r0", pending)


class FlowTests(AioHTTPTestCase):
    """The bridge end to end: notify.jsonl tail, gates, send, and the page's WS messages."""

    async def get_application(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.token = phone_input.new_pairing_token(self.base)
        self.rx = Receiver()
        self.push = MockPush()
        await self.push.start()
        self.addCleanup(lambda: asyncio.ensure_future(self.push.close()))
        self.write_event(msg_id="old")                       # on disk before the bridge starts
        self.patch = mock.patch.object(pn, "TAIL_POLL_S", 0.05)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        return larmor_phone.make_app(self.base)

    def origin(self):
        return "https://127.0.0.1:%d" % self.server.port

    async def connect(self):
        ws = await self.client.ws_connect("/ws", headers={"Origin": self.origin()})
        await ws.send_str(pc.encode_msg(pc.C_HELLO, token=self.token))
        while True:
            msg = pc.parse_server_msg((await ws.receive(timeout=5)).data)
            if msg["type"] == pc.S_SNAPSHOT:
                return ws

    async def settle(self, seconds=0.4):
        await asyncio.sleep(seconds)

    def write_event(self, **kw):
        pc.append_jsonl(pc.notify_log_path(self.base), ev(**kw))

    async def test_vapid_route_serves_the_public_key(self):
        resp = await self.client.get("/vapid")
        key = (await resp.json())["key"]
        self.assertEqual(key, pc.load_secrets(self.base)["vapid_public_key"])
        self.assertEqual(len(b64d(key)), 65)

    async def test_push_sub_message_is_stored_and_a_bad_one_errors(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_PUSH_SUB, subscription=self.rx.subscription()))
        await ws.send_str(pc.encode_msg(pc.C_PUSH_SUB, subscription={"endpoint": "nope"}))
        msg = pc.parse_server_msg((await ws.receive(timeout=5)).data)
        self.assertEqual((msg["type"], msg["code"]), (pc.S_ERROR, pc.ERR_BAD_MESSAGE))
        self.assertEqual(len(pn.subscriptions(self.base)), 1)

    async def test_visible_message_sets_the_gate_and_a_closed_socket_clears_it(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_VISIBLE, on=True))
        await self.settle(0.1)
        self.assertTrue(pn.page_visible(self.app))
        await ws.send_str(pc.encode_msg(pc.C_VISIBLE, on=False))
        await self.settle(0.1)
        self.assertFalse(pn.page_visible(self.app))
        await ws.send_str(pc.encode_msg(pc.C_VISIBLE, on=True))
        await self.settle(0.1)
        await ws.close()
        await self.settle(0.2)
        self.assertFalse(pn.page_visible(self.app))

    async def test_tailed_event_sends_one_encrypted_push_and_old_lines_are_history(self):
        pn.add_subscription(self.rx.subscription(self.push.url()), self.base)
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        pc.append_jsonl(pc.spoken_log_path(self.base), pc.spoken_record("m2", "hello", "spoken"))
        await self.settle()
        self.assertEqual(self.push.requests, [])
        self.write_event(msg_id="m2")
        self.write_event(msg_id="m3")                        # same session inside the window
        await self.settle()
        self.assertEqual(len(self.push.requests), 1)
        data = json.loads(self.rx.decrypt(self.push.requests[0]["body"]))
        self.assertEqual((data["msg_id"], data["project"], data["kind"]), ("m2", "ClariFi", "waiting"))
        self.assertNotIn("text", data)

    async def test_push_is_logged_and_the_phones_receipt_marks_it_shown_once(self):
        pn.add_subscription(self.rx.subscription(self.push.url()), self.base)
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        await self.settle()
        del LOG[:]
        self.write_event(kind="speak", msg_id="m2")
        await self.settle()
        data = json.loads(self.rx.decrypt(self.push.requests[0]["body"]))
        rid = data["rid"]
        self.assertEqual(LOG, ["push speak m2 (ClariFi) to 127.0.0.1:%d sent HTTP 201 rid=%s"
                               % (self.push.server.port, rid)])
        resp = await self.client.post("/push-receipt", json={"rid": rid})
        self.assertEqual(resp.status, 204)
        self.assertTrue(LOG[1].startswith("shown speak m2 (ClariFi) after "), LOG[1])
        self.assertEqual((await self.client.post("/push-receipt", json={"rid": rid})).status, 404)
        self.assertEqual((await self.client.post("/push-receipt", json={"rid": "forged"})).status, 404)
        self.assertEqual((await self.client.post("/push-receipt", data="not json")).status, 400)
        self.assertEqual(len(LOG), 2)

    async def test_failed_push_and_skips_while_away_are_logged(self):
        pn.add_subscription(self.rx.subscription(self.push.url()), self.base)
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        self.push.status = 500
        await self.settle()
        del LOG[:]
        self.write_event(kind="speak", msg_id="m2")
        await self.settle()
        self.assertTrue(LOG[0].startswith("push speak m2 (ClariFi) to "), LOG)
        self.assertIn(" failed HTTP 500 ", LOG[0])
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_VISIBLE, on=True))
        await self.settle(0.1)
        self.write_event(kind="speak", msg_id="m3")
        await self.settle()
        self.assertEqual(LOG[1:], ["skip speak m3 (ClariFi) page visible"])

    async def test_visible_page_gets_no_push(self):
        ws = await self.connect()
        await ws.send_str(pc.encode_msg(pc.C_VISIBLE, on=True))
        pn.add_subscription(self.rx.subscription(self.push.url()), self.base)
        pc.write_json(pc.away_path(self.base), pc.away_record(True))
        await self.settle(0.1)
        self.write_event()
        await self.settle()
        self.assertEqual(self.push.requests, [])

    async def test_mac_active_without_away_gets_no_push(self):
        pn.add_subscription(self.rx.subscription(self.push.url()), self.base)
        with mock.patch.object(pn, "mac_idle_seconds", return_value=1.0):
            self.write_event()
            await self.settle()
        self.assertEqual(self.push.requests, [])


class TailTests(TempBase):
    def test_reads_only_new_complete_lines(self):
        path = pc.notify_log_path(self.base)
        pc.append_jsonl(path, ev(msg_id="a"))
        events, offset = pn.read_new_events(path, 0)
        self.assertEqual([e["msg_id"] for e in events], ["a"])
        self.assertEqual(pn.read_new_events(path, offset), ([], offset))
        with open(str(path), "a") as f:
            f.write('{"kind":"waiting","msg_id":"half"')            # a partial line waits
        self.assertEqual(pn.read_new_events(path, offset), ([], offset))
        with open(str(path), "a") as f:
            f.write("}\nnot json\n")
        pc.append_jsonl(path, ev(msg_id="c"))
        events, offset2 = pn.read_new_events(path, offset)
        self.assertEqual([e["msg_id"] for e in events], ["half", "c"])
        self.assertEqual(offset2, path.stat().st_size)

    def test_missing_file_and_truncated_file(self):
        path = pc.notify_log_path(self.base)
        self.assertEqual(pn.read_new_events(path, 0), ([], 0))
        pc.append_jsonl(path, ev(msg_id="a"))
        pc.append_jsonl(path, ev(msg_id="b"))
        _, offset = pn.read_new_events(path, 0)
        path.write_text("")
        pc.append_jsonl(path, ev(msg_id="z"))
        events, _ = pn.read_new_events(path, offset)
        self.assertEqual([e["msg_id"] for e in events], ["z"])


class HookTests(TempBase):
    def run_hook(self, payload, env=None):
        full = dict(os.environ, LARMOR_HOME=str(self.base))
        full.update(env or {})
        proc = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload).encode(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=full, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, b"")
        return pc.read_jsonl(pc.notify_log_path(self.base))

    def transcript(self, age_s, with_tool_results=True):
        """A transcript whose last human prompt was age_s seconds ago."""
        def stamp(sec):
            return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() - sec))
        lines = [{"type": "user", "timestamp": stamp(age_s + 5000), "message": {"content": "older prompt"}},
                 {"type": "user", "timestamp": stamp(age_s), "message": {"content": [{"type": "text", "text": "go"}]}}]
        if with_tool_results:
            lines += [{"type": "assistant", "timestamp": stamp(age_s - 10), "message": {"content": []}},
                      {"type": "user", "timestamp": stamp(age_s - 5),
                       "message": {"content": [{"type": "tool_result", "content": "ok"}]}},
                      {"type": "user", "timestamp": stamp(age_s - 4), "isSidechain": True,
                       "message": {"content": "sub-agent prompt"}}]
        path = self.base / "t.jsonl"
        path.write_text("\n".join(json.dumps(x) for x in lines) + "\nbroken line\n")
        return str(path)

    def test_permission_notification_appends_an_event(self):
        events = self.run_hook({"hook_event_name": "Notification", "session_id": "s1",
                                "cwd": "/Users/eric/Development/ClariFi",
                                "message": "Claude needs your permission to use Bash",
                                "notification_type": "permission_prompt"})
        self.assertEqual(len(events), 1)
        e = events[0]
        self.assertEqual((e["kind"], e["session_id"], e["project"]), ("permission", "s1", "ClariFi"))
        self.assertEqual(e["text"], "Claude needs your permission to use Bash")
        self.assertAlmostEqual(e["wall"], time.time(), delta=30)

    def test_permission_is_recognized_from_the_message_alone(self):
        events = self.run_hook({"hook_event_name": "Notification", "session_id": "s1", "cwd": "/a/b",
                                "message": "Claude needs your permission to use Edit"})
        self.assertEqual(events[0]["kind"], "permission")

    def test_idle_notification_becomes_idle_input(self):
        events = self.run_hook({"hook_event_name": "Notification", "session_id": "s1", "cwd": "/a/b",
                                "message": "Claude is waiting for your input", "notification_type": "idle_prompt"})
        self.assertEqual(events[0]["kind"], "idle_input")

    def test_other_notifications_are_ignored(self):
        events = self.run_hook({"hook_event_name": "Notification", "session_id": "s1", "cwd": "/a/b",
                                "message": "Signed in", "notification_type": "auth_success"})
        self.assertEqual(events, [])

    def test_stop_after_a_long_turn_appends_finished(self):
        events = self.run_hook({"hook_event_name": "Stop", "session_id": "s1", "cwd": "/a/ClariFi",
                                "transcript_path": self.transcript(age_s=900)})
        self.assertEqual([(e["kind"], e["project"]) for e in events], [("finished", "ClariFi")])

    def test_stop_after_a_short_turn_appends_nothing(self):
        self.assertEqual(self.run_hook({"hook_event_name": "Stop", "session_id": "s1", "cwd": "/a/b",
                                        "transcript_path": self.transcript(age_s=30)}), [])

    def test_finished_after_s_comes_from_phone_json_and_env(self):
        pc.write_json(pc.config_path(self.base), {"notify": {"finished_after_s": 10}})
        payload = {"hook_event_name": "Stop", "session_id": "s1", "cwd": "/a/b",
                   "transcript_path": self.transcript(age_s=60)}
        self.assertEqual(len(self.run_hook(payload)), 1)
        pc.notify_log_path(self.base).unlink()
        self.assertEqual(self.run_hook(payload, env={"LARMOR_PHONE_NOTIFY_FINISHED_AFTER_S": "600"}), [])

    def test_stop_hook_active_and_voice_owner_are_skipped(self):
        payload = {"hook_event_name": "Stop", "session_id": "s1", "cwd": "/a/b",
                   "transcript_path": self.transcript(age_s=900)}
        self.assertEqual(self.run_hook(dict(payload, stop_hook_active=True)), [])
        pc.write_json(pc.session_path(self.base), {"on": True, "session_id": "s1"})
        self.assertEqual(self.run_hook(payload), [])
        self.assertEqual(len(self.run_hook(dict(payload, session_id="other"))), 1)

    def test_bad_input_never_fails_the_hook(self):
        for raw in (b"", b"not json", b"[1]", b'{"hook_event_name":"Stop","transcript_path":"/nope"}'):
            proc = subprocess.run([sys.executable, str(HOOK)], input=raw, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, env=dict(os.environ, LARMOR_HOME=str(self.base)),
                                  timeout=20)
            self.assertEqual(proc.returncode, 0)
        self.assertEqual(pc.read_jsonl(pc.notify_log_path(self.base)), [])

    def test_unwritable_home_never_fails_the_hook(self):
        blocker = self.base / "file"
        blocker.write_text("x")
        proc = subprocess.run([sys.executable, str(HOOK)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              input=json.dumps({"hook_event_name": "Notification", "session_id": "s",
                                                "cwd": "/a/b", "message": "needs permission"}).encode(),
                              env=dict(os.environ, LARMOR_HOME=str(blocker / "sub")), timeout=20)
        self.assertEqual(proc.returncode, 0)

    def test_hook_is_fast(self):
        start = time.time()
        self.run_hook({"hook_event_name": "Notification", "session_id": "s", "cwd": "/a/b",
                       "message": "needs permission"})
        self.assertLess(time.time() - start, 1.5)


class ContractTests(unittest.TestCase):
    def test_visible_is_in_both_contracts_files(self):
        self.assertIn(pc.C_VISIBLE, pc.CLIENT_TYPES)
        self.assertEqual(pc.parse_client_msg(pc.encode_msg(pc.C_VISIBLE, on=True))["on"], True)
        self.assertIn('C_VISIBLE: "visible"', (ROOT / "phone" / "contracts.js").read_text())

    def test_notify_event_text_is_optional(self):
        self.assertNotIn("text", pc.notify_event(pc.N_WAITING))
        self.assertEqual(pc.notify_event(pc.N_PERMISSION, text="hi")["text"], "hi")


if __name__ == "__main__":
    unittest.main()
