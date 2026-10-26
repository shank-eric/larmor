"""app/away_menu.py: the menu bar's Away icon, its status line and its "I'm back" item.
Pure functions over the away flag; runs on both Pythons.
"""
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import away_menu  # noqa: E402
import bridge_auto  # noqa: E402
import firewall  # noqa: E402
import phone_bridge  # noqa: E402
import phone_contracts as pc  # noqa: E402

PAUSED_SYMBOL = "mic.slash"


class SymbolTests(unittest.TestCase):
    def test_away_replaces_the_waveform_when_the_engine_is_fine(self):
        for state in ("ready", "unloaded"):
            self.assertEqual(away_menu.symbol("waveform", state, False, True, PAUSED_SYMBOL),
                             away_menu.AWAY_SYMBOL)
        self.assertEqual(away_menu.symbol("waveform", "ready", False, False, PAUSED_SYMBOL), "waveform")

    def test_pause_and_engine_trouble_win_over_away(self):
        self.assertEqual(away_menu.symbol("waveform", "ready", True, True, PAUSED_SYMBOL), PAUSED_SYMBOL)
        for state, engine_symbol in (("downloading", "arrow.down.circle"),
                                     ("error", "exclamationmark.triangle")):
            self.assertEqual(away_menu.symbol(engine_symbol, state, False, True, PAUSED_SYMBOL),
                             engine_symbol)


class StatusLineTests(unittest.TestCase):
    def test_off(self):
        self.assertEqual(away_menu.status_line(pc.away_record(False), True), "Away: off")

    def test_on_says_since_when_who_and_where_replies_go(self):
        since = time.mktime((2026, 10, 23, 12, 10, 0, 0, 0, -1))
        away = pc.away_record(True, by="voice", since=since)
        self.assertEqual(away_menu.status_line(away, True),
                         "Away: on since 12:10 PM by voice, replies go to your phone")
        phone = pc.away_record(True, by="phone", since=since)
        self.assertEqual(away_menu.status_line(phone, False),
                         "Away: on since 12:10 PM from the phone, phone bridge not running, "
                         "replies are saved")


class EndAwayTests(unittest.TestCase):
    def test_removes_the_flag_like_the_phone_button_and_is_safe_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pc.write_json(pc.away_path(base), pc.away_record(True, by="voice"))
            away_menu.end_away(base)
            self.assertFalse(pc.read_away(base)["on"])
            away_menu.end_away(base)


class StartAwayTests(unittest.TestCase):
    """The menu's "Turn on phone mode" makes the checks set_away(True) makes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.verdict = firewall.Verdict("signed", "/py")
        saved = (phone_bridge.PhoneBridge.firewall, bridge_auto.local_ips)
        phone_bridge.PhoneBridge.firewall = lambda bridge: self.verdict
        bridge_auto.local_ips = lambda: set()
        self.addCleanup(lambda: (setattr(phone_bridge.PhoneBridge, "firewall", saved[0]),
                                 setattr(bridge_auto, "local_ips", saved[1])))

    def pair(self):
        pc.save_secrets(dict(pc.default_secrets(), token_hash="x"), self.base)

    def test_toggle_title_follows_the_flag(self):
        self.assertEqual(away_menu.toggle_title(False), "Turn on phone mode")
        self.assertEqual(away_menu.toggle_title(True), "Phone mode on, turn off")

    def test_unpaired_is_refused_with_the_reason_and_nothing_written(self):
        why = away_menu.start_away(self.base)
        self.assertIn("isn't paired", why)
        self.assertFalse(pc.away_path(self.base).exists())

    def test_a_blocked_firewall_is_refused_with_its_message(self):
        self.pair()
        self.verdict = firewall.Verdict("blocked", "/py", "Allow Python in the firewall.")
        why = away_menu.start_away(self.base)
        self.assertIn("firewall", why.lower())
        self.assertFalse(pc.away_path(self.base).exists())

    def test_ready_writes_the_flag_set_by_the_menu_and_off_removes_it(self):
        self.pair()
        self.assertEqual(away_menu.start_away(self.base), "")
        away = pc.read_away(self.base)
        self.assertEqual((away["on"], away["by"]), (True, "menu"))
        away_menu.end_away(self.base)
        self.assertFalse(pc.read_away(self.base)["on"])

    def test_keep_mac_mic_carries_over_like_set_away(self):
        self.pair()
        pc.write_json(pc.config_path(self.base), {"keep_mac_mic": True})
        away_menu.start_away(self.base)
        self.assertTrue(pc.read_away(self.base)["keep_mac_mic"])


if __name__ == "__main__":
    unittest.main()
