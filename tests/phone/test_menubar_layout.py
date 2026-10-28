"""The menu bar's menu: its groups and order. Builds the App without starting the engine or
its timer. Larmor's own Python only (rumps); skipped elsewhere.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

try:
    import rumps
    import larmor_menubar
except Exception as exc:  # noqa: BLE001
    larmor_menubar = None
    SKIP = "needs Larmor's Python with rumps: %s" % exc
else:
    SKIP = ""


class NoTimer:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass


@unittest.skipIf(larmor_menubar is None, SKIP)
class MenuLayoutTests(unittest.TestCase):
    def test_groups_in_order(self):
        saved = (larmor_menubar.Engine.start, rumps.Timer)
        larmor_menubar.Engine.start = lambda engine: None
        rumps.Timer = NoTimer
        try:
            app = larmor_menubar.App()
        finally:
            larmor_menubar.Engine.start, rumps.Timer = saved
        titles = ["---" if type(item).__name__ == "SeparatorMenuItem" else item.title
                  for item in app.menu.values()]
        self.assertEqual(titles, [
            "Starting engine…",
            "---", "Start voice", "Pause voice", "Stop engine",
            "---", "Phone",
            "---", "Send feedback…", "Open engine log",
            "---", "Quit Larmor",
        ])
        phone = app.menu["Phone"]
        subtitles = ["---" if type(item).__name__ == "SeparatorMenuItem" else item.title
                     for item in phone.values()]
        self.assertEqual(subtitles, [
            "No phone paired", "Pair phone…", "Forget phones…",
            "---", "Away: off", "Turn on phone mode", "Start phone bridge",
        ])


    def test_start_voice_rows_on_a_fresh_menu(self):
        # the first redraw clears an item that has no submenu yet: rumps' clear() fails on that
        saved = (larmor_menubar.Engine.start, rumps.Timer)
        larmor_menubar.Engine.start = lambda engine: None
        rumps.Timer = NoTimer
        try:
            app = larmor_menubar.App()
        finally:
            larmor_menubar.Engine.start, rumps.Timer = saved
        vs = larmor_menubar.voice_start
        saved_rows = vs.rows
        vs.rows = lambda *args: [{"title": "No idle Claude Code session", "enabled": False, "session": None}]
        try:
            app.start_checked = 0
            app.refresh_start_voice(True)
        finally:
            vs.rows = saved_rows
        self.assertEqual(list(app.menu["Start voice"].keys()), ["No idle Claude Code session"])


if __name__ == "__main__":
    unittest.main()
