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


if __name__ == "__main__":
    unittest.main()
