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


class AwayEnv(unittest.TestCase):
    """A temp Larmor home, a signed firewall and no network check."""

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


class StartAwayTests(AwayEnv):
    """The menu's "Turn on phone mode" makes the checks set_away(True) makes."""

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


class FakeBridge:
    """A bridge process that is spawned, then binds its port after `bind_after` checks of
    listening (None: never), and that lingers for `stop_lag` checks of running after stop()
    (None: forever), like SIGINT to a bridge this process didn't start."""

    def __init__(self, base, running=False, bind_after=0, stop_lag=0):
        self.base, self.calls = base, []
        self.spawned = self.bound = running
        self.bind_after, self.stop_lag, self.stopping = bind_after, stop_lag, False

    @property
    def is_running(self):
        return self.running

    @is_running.setter
    def is_running(self, value):
        self.spawned = self.bound = bool(value)

    @property
    def running(self):
        if self.stopping:
            if self.stop_lag is None:
                return True
            if self.stop_lag > 0:
                self.stop_lag -= 1
                return True
            self.stopping = self.spawned = self.bound = False
        return self.spawned or self.bound

    @property
    def listening(self):
        if self.spawned and not self.bound and self.bind_after is not None:
            if self.bind_after <= 0:
                self.bound = True
            else:
                self.bind_after -= 1
        return self.bound

    @property
    def starting(self):
        return self.spawned and not self.bound

    def start(self, detach=False):
        self.calls.append(("start", detach))
        self.spawned = True

    def stop(self):
        self.calls.append(("stop", pc.read_away(self.base)["on"]))   # was phone mode already off?
        self.stopping = True


class FakeAutostart:
    def __init__(self, bridge):
        self.bridge, self.ticks = bridge, 0

    def tick(self):
        self.ticks += 1
        self.bridge.start()


class StopBridgeTests(AwayEnv):
    def test_title(self):
        self.assertEqual(away_menu.STOP_BRIDGE_TITLE, "Stop phone bridge")

    def test_phone_mode_ends_before_the_bridge_stops(self):
        self.pair()
        away_menu.start_away(self.base)
        bridge = FakeBridge(self.base, running=True)
        away_menu.stop_bridge(bridge, self.base)
        self.assertEqual(bridge.calls, [("stop", False)])           # the flag was gone when it stopped
        self.assertFalse(pc.read_away(self.base)["on"])

    def test_with_phone_mode_off_it_only_stops_the_bridge(self):
        bridge = FakeBridge(self.base, running=True)
        away_menu.stop_bridge(bridge, self.base)
        self.assertEqual(bridge.calls, [("stop", False)])
        self.assertFalse(bridge.running)            # a lag-free fake

    def test_turn_on_ticks_the_menu_bars_autostart_once(self):
        self.pair()
        bridge = FakeBridge(self.base)
        auto = FakeAutostart(bridge)
        self.assertEqual(away_menu.start_phone_mode(bridge, auto, self.base), "")
        self.assertEqual((auto.ticks, bridge.spawned, pc.read_away(self.base)["on"]), (1, True, True))

    def test_turn_on_refused_starts_nothing(self):
        bridge = FakeBridge(self.base)
        auto = FakeAutostart(bridge)
        self.assertIn("isn't paired", away_menu.start_phone_mode(bridge, auto, self.base))
        self.assertEqual((auto.ticks, bridge.calls), (0, []))

    def test_turn_on_without_the_menu_bar_starts_a_bridge_that_is_not_running(self):
        self.pair()
        bridge = FakeBridge(self.base)
        away_menu.start_phone_mode(bridge, None, self.base)
        self.assertEqual(bridge.calls, [("start", False)])
        away_menu.start_phone_mode(bridge, None, self.base)          # already running: not again
        self.assertEqual(len(bridge.calls), 1)


if __name__ == "__main__":
    unittest.main()
