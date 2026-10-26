"""app/phone_menu.py: the Phone submenu's pairing, forgetting and status line. A temp Larmor
home throughout: the real ~/.larmor token is never touched. Larmor's own Python only
(phone_input needs aiohttp, the QR needs segno).
"""
import io
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import phone_contracts as pc  # noqa: E402
import phone_input  # noqa: E402
import phone_menu  # noqa: E402

try:
    import segno
except ImportError:
    segno = None


def token_in(url: str) -> str:
    return urlsplit(url).fragment.removeprefix("t=")


class TempHome(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        pc.write_json(pc.config_path(self.base), {"host": "mac.local"})


class StatusLineTests(unittest.TestCase):
    def test_says_paired_or_not_and_whether_the_bridge_is_up(self):
        self.assertEqual(phone_menu.status_line(False, False), "No phone paired")
        self.assertEqual(phone_menu.status_line(False, True), "No phone paired")
        self.assertEqual(phone_menu.status_line(True, True), "Phone paired, bridge on")
        self.assertEqual(phone_menu.status_line(True, False), "Phone paired, bridge off")


class PairTests(TempHome):
    def test_pairing_rotates_the_token_and_the_url_holds_the_new_one(self):
        old = phone_input.new_pairing_token(self.base)
        url = phone_menu.new_pairing(self.base)
        self.assertTrue(url.startswith("https://mac.local:%d/#t=" % pc.DEFAULT_PORT))
        token = token_in(url)
        self.assertTrue(phone_input.verify_token(token, self.base))
        self.assertFalse(phone_input.verify_token(old, self.base), "phones paired before are locked out")

    def test_is_paired_follows_the_stored_hash(self):
        self.assertFalse(phone_menu.is_paired(self.base))
        phone_menu.new_pairing(self.base)
        self.assertTrue(phone_menu.is_paired(self.base))

    def test_the_token_is_never_stored_only_its_hash(self):
        token = token_in(phone_menu.new_pairing(self.base))
        self.assertNotIn(token, pc.secrets_path(self.base).read_text())

    def test_pairing_logs_nothing(self):
        with self.assertNoLogs(level=logging.DEBUG):
            captured = io.StringIO()
            saved, sys.stdout, sys.stderr = (sys.stdout, sys.stderr), captured, captured
            try:
                phone_menu.new_pairing(self.base)
            finally:
                sys.stdout, sys.stderr = saved
        self.assertEqual(captured.getvalue(), "")


class ForgetTests(TempHome):
    def test_rotates_without_returning_a_token_and_locks_out_the_old_one(self):
        old = token_in(phone_menu.new_pairing(self.base))
        self.assertIsNone(phone_menu.forget_phones(self.base))
        self.assertFalse(phone_input.verify_token(old, self.base))
        self.assertTrue(phone_menu.is_paired(self.base), "a hash stays, but no phone holds its token")

    def test_keeps_the_other_secrets(self):
        secrets = pc.load_secrets(self.base)
        secrets["vapid_private"] = "keep-me"
        pc.save_secrets(secrets, self.base)
        phone_menu.forget_phones(self.base)
        self.assertEqual(pc.load_secrets(self.base)["vapid_private"], "keep-me")


class PairBlockerTests(unittest.TestCase):
    def test_a_running_bridge_is_not_rechecked(self):
        def boom(base):
            raise AssertionError("readiness must not run")
        self.assertEqual(phone_menu.pair_blocker(True, readiness=boom), "")

    def test_a_bridge_that_would_not_be_reachable_says_why(self):
        self.assertEqual(phone_menu.pair_blocker(False, readiness=lambda base: (False, "Firewall.")),
                         "Firewall.")
        self.assertEqual(phone_menu.pair_blocker(False, readiness=lambda base: (True, "")), "")


@unittest.skipIf(segno is None, "needs Larmor's Python with segno")
class QrTests(unittest.TestCase):
    def test_is_a_png_of_the_url_made_locally(self):
        url = "https://mac.local:8443/#t=" + "a" * 43
        png = phone_menu.qr_png(url)
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        width = int.from_bytes(png[16:20], "big")          # IHDR width
        self.assertEqual(width, segno.make(url, error="m", micro=False).symbol_size(scale=8, border=4)[0])


if __name__ == "__main__":
    unittest.main()
