"""app/listen_menu.py: the Start / Stop listen-only menu rows over listen_ctl. Fakes only: listen_ctl's
start and stop are replaced (nothing starts a capture, opens the mic or screen, or touches ~/.larmor);
the live-state check reads a temp base. Larmor's Python (rumps); skipped elsewhere.
"""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

try:
    import rumps
    import listen_ctl
    import listen_menu
    import larmor_menubar
except Exception as exc:  # noqa: BLE001
    listen_menu = None
    SKIP = "needs Larmor's Python with rumps: %s" % exc
else:
    SKIP = ""


def lc_info(base):
    return Path(base) / "listen.json"


class NoTimer:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass


@unittest.skipIf(listen_menu is None, SKIP)
class ListenMenuTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.commands = []                                      # every `ps` identity check
        self.cmd = "python larmor_listen.py"
        patch = mock.patch.object(listen_menu.lc, "_command_of", lambda pid: self.commands.append(pid) or self.cmd)
        patch.start()
        self.addCleanup(patch.stop)
        self.live = False
        self.notices = []
        self.rows = listen_menu.ListenRows(self.notices, base=self.base)

    @property
    def live(self):
        return lc_info(self.base).exists()

    @live.setter
    def live(self, on):
        path = lc_info(self.base)
        if on:
            path.write_text('{"pid": %d}' % os.getpid())        # this test process: alive, never killed
        elif path.exists():
            path.unlink()

    def wait_idle(self):
        end = time.time() + 5
        while self.rows.busy and time.time() < end:
            time.sleep(0.01)
        self.assertEqual(self.rows.busy, "")

    def shown(self):
        return [not r._menuitem.isHidden() for r in (self.rows.start_row, self.rows.stop_row)]

    def test_start_row_calls_listen_ctl_start_with_the_base(self):
        calls = []
        with mock.patch.object(listen_ctl, "start", lambda base=None: calls.append(("start", base)) or ""), \
                mock.patch.object(listen_ctl, "stop", lambda base=None: calls.append(("stop", base)) or ""):
            self.rows.on_start(self.rows.start_row)
            self.wait_idle()
        self.assertEqual(calls, [("start", self.base)])
        self.assertEqual(self.notices, [])          # success is silent: the Stop row appears instead

    def test_stop_row_calls_listen_ctl_stop(self):
        calls = []
        with mock.patch.object(listen_ctl, "start", lambda base=None: calls.append(("start", base)) or ""), \
                mock.patch.object(listen_ctl, "stop", lambda base=None: calls.append(("stop", base)) or ""):
            self.rows.on_stop(self.rows.stop_row)
            self.wait_idle()
        self.assertEqual(calls, [("stop", self.base)])
        self.assertEqual(self.notices, [])

    def test_the_rows_are_wired_to_the_handlers(self):
        self.assertEqual(self.rows.start_row.title, "Start listen-only")
        self.assertEqual(self.rows.stop_row.title, "Stop listen-only")
        self.assertEqual(self.rows.start_row.callback.__func__, listen_menu.ListenRows.on_start)
        self.assertEqual(self.rows.stop_row.callback.__func__, listen_menu.ListenRows.on_stop)

    def test_rows_reflect_the_running_state(self):
        self.live = False
        self.rows.draw(False)
        self.assertEqual((self.shown(), self.rows.start_row.title), ([True, False], "Start listen-only"))
        self.live = True
        self.rows.draw(False)
        self.assertEqual(self.shown(), [False, True])           # running: Stop only
        self.live = False
        self.rows.draw(False)
        self.assertEqual(self.shown(), [True, False])           # it ended (stopped, or crashed)

    def test_a_live_pid_costs_no_subprocess_per_tick(self):
        self.live = True
        with mock.patch.object(listen_menu.lc.subprocess, "run", side_effect=AssertionError("forked")) as run:
            self.commands.clear()
            for _ in range(5):
                self.assertTrue(self.rows.draw(False))
            self.assertEqual(self.commands, [os.getpid()])      # checked once for the pid, then os.kill only
            self.live = False
            self.assertFalse(self.rows.draw(False))
            self.live = True
            self.assertTrue(self.rows.draw(False))
            self.assertEqual(len(self.commands), 2)             # a new run re-checks
        run.assert_not_called()

    def test_a_pid_that_is_not_larmor_listen_is_not_cached_as_live(self):
        self.live = True
        self.cmd = "vim notes.md"
        self.assertFalse(self.rows.draw(False))
        self.assertFalse(self.rows.draw(False))
        self.assertEqual(len(self.commands), 2)

    def test_start_says_voice_is_on_but_stays_clickable(self):
        self.rows.draw(True)
        self.assertEqual(self.rows.start_row.title, "Start listen-only (stop voice first)")
        self.assertEqual(self.shown(), [True, False])
        self.assertIsNotNone(self.rows.start_row.callback)

    def test_start_while_voice_is_on_posts_listen_ctls_refusal(self):
        on = {"on": True, "session_id": "s1", "paused": False}
        with mock.patch.object(listen_ctl.voice_start, "voice_state", lambda *a, **k: on), \
                mock.patch.object(listen_ctl.os.path, "exists", lambda p: True):
            self.rows.on_start(self.rows.start_row)
            self.wait_idle()
        self.assertEqual(self.notices, [("Listen-only", "Voice is on. Stop voice first (menu: Stop voice), "
                                                        "then start listen-only.")])

    def test_a_refused_stop_and_a_crash_become_notices(self):
        with mock.patch.object(listen_ctl, "stop", lambda base=None: "Listen-only isn't running"):
            self.rows.on_stop()
            self.wait_idle()
        with mock.patch.object(listen_ctl, "start", mock.Mock(side_effect=RuntimeError("boom"))):
            self.rows.on_start()
            self.wait_idle()
        self.assertEqual(self.notices, [("Listen-only", "Listen-only isn't running"),
                                        ("Listen-only", "Start failed: boom")])

    def test_a_slow_call_runs_off_the_thread_latches_and_shows_progress(self):
        release, calls = threading.Event(), []
        with mock.patch.object(listen_ctl, "start", lambda base=None: calls.append(1) or release.wait(5) and ""):
            self.rows.on_start()
            self.rows.on_start()                                # a second click while it waits
            self.rows.on_stop()                                 # and a Stop click: ignored too
            self.assertEqual(self.rows.busy, "start")
            self.rows.draw(False)
            self.assertEqual((self.rows.start_row.title, self.shown()), ("Starting listen-only…", [True, False]))
            release.set()
            self.wait_idle()
        self.assertEqual(len(calls), 1)

    def test_titles_while_stopping(self):
        self.assertEqual(listen_menu.titles(True, False, "stop"),
                         {"start": ("Start listen-only", False), "stop": ("Stopping listen-only…", True)})

    def test_menu_hook_draws_the_rows_and_shares_the_notices_list(self):
        saved = (larmor_menubar.Engine.start, rumps.Timer)
        larmor_menubar.Engine.start = lambda engine: None
        rumps.Timer = NoTimer
        try:
            app = larmor_menubar.App()
        finally:
            larmor_menubar.Engine.start, rumps.Timer = saved
        self.assertIs(app.listen.notices, app.notices)
        app.listen.base = self.base                              # never the real ~/.larmor
        self.assertEqual([app.menu[t].title for t in ("Start listen-only", "Stop listen-only")],
                         ["Start listen-only", "Stop listen-only"])
        self.live = True
        with mock.patch.object(larmor_menubar.Engine, "tick", lambda engine: None), \
                mock.patch.object(larmor_menubar, "fetch_health", lambda: None), \
                mock.patch.object(larmor_menubar.voice_start, "voice_state",
                                  lambda *a, **k: {"on": False, "session_id": None, "paused": False}), \
                mock.patch.object(larmor_menubar.voice_start, "voice_items",
                                  lambda v: {"start": True, "pause": False, "stop": False, "pause_title": "Pause voice"}):
            app.start_checked = time.time()                      # skip the Start voice rows (session files, iTerm)
            app.pending = None
            app.refresh()
        self.assertEqual([not r._menuitem.isHidden() for r in app.listen.rows], [False, True])
        self.assertTrue(app.start_voice._menuitem.isHidden())       # listening: no Start voice rows
        self.assertTrue(app.resume._menuitem.isHidden())
        self.live = False
        with mock.patch.object(larmor_menubar.Engine, "tick", lambda engine: None), \
                mock.patch.object(larmor_menubar, "fetch_health", lambda: None), \
                mock.patch.object(larmor_menubar.voice_start, "voice_state",
                                  lambda *a, **k: {"on": False, "session_id": None, "paused": False}), \
                mock.patch.object(larmor_menubar.voice_start, "voice_items",
                                  lambda v: {"start": True, "pause": False, "stop": False, "pause_title": "Pause voice"}):
            app.refresh()
        self.assertFalse(app.start_voice._menuitem.isHidden())      # not listening: shown again


if __name__ == "__main__":
    unittest.main()
