"""The menu bar's menu: its groups and order. Builds the App without starting the engine or
its timer. Larmor's own Python only (rumps); skipped elsewhere.
"""
import sys
import time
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
            "---", "Start voice in last session", "Start voice", "Pause voice", "Stop voice", "Stop engine", "Turn on noisy room",
            "---", "Phone",
            "---", "Send feedback…", "Open engine log",
            "---", "Quit Larmor",
        ])
        phone = app.menu["Phone"]
        subtitles = ["---" if type(item).__name__ == "SeparatorMenuItem" else item.title
                     for item in phone.values()]
        self.assertEqual(subtitles, [
            "No phone paired", "Pair phone…", "Forget phones…",
            "---", "Away: off", "Turn on phone mode", "Stop phone bridge",
        ])


    def test_the_room_item_flips_the_file_and_its_title_follows(self):
        import tempfile
        import room_ctl
        saved = (larmor_menubar.Engine.start, rumps.Timer, room_ctl.BASE)
        larmor_menubar.Engine.start = lambda engine: None
        rumps.Timer = NoTimer
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        room_ctl.BASE = Path(tmp.name)                  # never the real ~/.larmor
        try:
            app = larmor_menubar.App()
            self.assertEqual(app.room_item.title, "Turn on noisy room")
            app.on_room_toggle(None)
            self.assertEqual(room_ctl.read_room(), "noisy")
            self.assertEqual(app.room_item.title, "Turn off noisy room")
            (Path(tmp.name) / "speaker-gate.json").write_text('{"room": "quiet"}')    # set elsewhere
            app.refresh_room()
            self.assertEqual(app.room_item.title, "Turn on noisy room")
        finally:
            larmor_menubar.Engine.start, rumps.Timer, room_ctl.BASE = saved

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
        vs.rows = lambda *args, **kw: [{"title": "No idle Claude Code session", "enabled": False, "session": None}]
        try:
            app.start_checked = 0
            app.refresh_start_voice(True)
        finally:
            vs.rows = saved_rows
        self.assertEqual(list(app.menu["Start voice"].keys()), ["No idle Claude Code session"])

    def test_voice_items_follow_the_voice_state(self):
        app = self.make_app()
        vs = larmor_menubar.voice_start
        shown = lambda: [not item._menuitem.isHidden() for item in (app.start_voice, app.pause, app.stop_voice)]
        app.draw_voice_items(vs.voice_items({"on": False, "paused": False}))
        self.assertEqual(shown(), [True, False, False])        # off: Start voice only
        app.draw_voice_items(vs.voice_items({"on": True, "paused": False}))
        self.assertEqual(shown(), [False, True, True])         # on: Pause and Stop, no Start
        app.draw_voice_items(vs.voice_items({"on": True, "paused": True}))
        self.assertEqual(shown(), [False, True, True])
        app.draw_voice_items(vs.voice_items({"on": False, "paused": True}))   # a pause that outlived voice
        self.assertEqual(shown(), [True, True, False])                       # Resume stays, no Stop

    def test_a_refused_stop_is_posted_from_the_main_thread_not_the_worker(self):
        app = self.make_app()
        vs = larmor_menubar.voice_start
        saved = vs.stop_voice
        vs.stop_voice = lambda base=None: "Voice isn't on"
        self.addCleanup(lambda: setattr(vs, "stop_voice", saved))
        posted = []
        app.notify = lambda title, why, data=None: posted.append((title, why))
        app.on_stop_voice(app.stop_voice)
        end = time.time() + 5
        while app.stopping and time.time() < end:
            time.sleep(0.01)
        self.assertEqual((posted, app.notices), ([], [("Voice", "Voice isn't on")]))

    def test_a_failed_start_is_posted_from_the_main_thread_not_the_worker(self):
        app = self.make_app()
        vs = larmor_menubar.voice_start
        saved = vs.start_in
        vs.start_in = lambda session: "iTerm isn't running"
        self.addCleanup(lambda: setattr(vs, "start_in", saved))
        posted = []
        saved_note = rumps.notification
        rumps.notification = lambda *a, **k: posted.append(a)
        self.addCleanup(lambda: setattr(rumps, "notification", saved_note))
        app.start_session({"id": "s1", "name": "demo"})
        end = time.time() + 5
        while app.firing and time.time() < end:
            time.sleep(0.01)
        self.assertEqual((posted, app.notices), ([], [("Voice didn't start", "iTerm isn't running")]))

    def test_stop_phone_bridge_is_hidden_until_the_bridge_runs(self):
        app = self.make_app()
        app.hide(app.bridge_item, True)
        self.assertTrue(app.bridge_item._menuitem.isHidden())
        app.hide(app.bridge_item, False)
        self.assertFalse(app.bridge_item._menuitem.isHidden())
        self.assertEqual(app.bridge_item.title, "Stop phone bridge")

    def test_stop_voice_runs_off_the_menu_thread_and_latches(self):
        app = self.make_app()
        vs = larmor_menubar.voice_start
        calls, release = [], __import__("threading").Event()
        saved = vs.stop_voice
        vs.stop_voice = lambda base=None: (calls.append(base), release.wait(5), "")[2]
        self.addCleanup(lambda: setattr(vs, "stop_voice", saved))
        app.on_stop_voice(app.stop_voice)
        app.on_stop_voice(app.stop_voice)                      # a second click while it waits
        self.assertTrue(app.stopping)
        release.set()
        end = time.time() + 5
        while app.stopping and time.time() < end:
            time.sleep(0.01)
        self.assertEqual(len(calls), 1)
        self.assertFalse(app.stopping)

    def make_app(self):
        saved = (larmor_menubar.Engine.start, rumps.Timer)
        larmor_menubar.Engine.start = lambda engine: None
        rumps.Timer = NoTimer
        try:
            return larmor_menubar.App()
        finally:
            larmor_menubar.Engine.start, rumps.Timer = saved

    def test_resume_item_follows_the_last_session_and_the_armed_wait(self):
        app = self.make_app()
        vs = larmor_menubar.voice_start
        busy = {"id": "m", "name": "main", "status": "busy", "pid": 1, "cwd": "", "updated": 1}
        saved = vs.live_sessions
        vs.live_sessions = lambda *a: [dict(busy)]
        self.addCleanup(lambda: setattr(vs, "live_sessions", saved))
        app.resume_row = {"title": "Start voice in main when idle", "session": busy, "busy": True}
        app.draw_resume()
        self.assertEqual(app.resume.title, "Start voice in main when idle")
        self.assertFalse(app.resume._menuitem.isHidden())
        app.on_resume(app.resume)                      # arms the wait
        self.assertIsNotNone(app.pending)
        self.assertEqual(app.resume.title, vs.armed_title("main"))
        app.on_resume(app.resume)                      # second click cancels
        self.assertIsNone(app.pending)
        self.assertEqual(app.resume.title, "Start voice in main when idle")
        app.resume_row = None
        app.draw_resume()
        self.assertTrue(app.resume._menuitem.isHidden())

    def armed(self, status="busy"):
        """An app with a wait armed on a session; stubs for the session files and the notifier."""
        app = self.make_app()
        vs = larmor_menubar.voice_start
        self.sess = {"id": "m", "name": "main", "status": "busy", "pid": 1, "cwd": "", "updated": 1}
        self.live = [dict(self.sess, status=status)]
        self.on = False
        self.started, self.notes = [], []
        app.start_session = self.started.append
        app.notify = lambda title, why, data=None: self.notes.append((title, why, data))
        saved = (vs.live_sessions, vs.voice_state)
        vs.live_sessions = lambda *a: [dict(s) for s in self.live]
        vs.voice_state = lambda *a: {"on": self.on, "session_id": None, "paused": False}
        self.addCleanup(lambda: setattr(vs, "live_sessions", saved[0]) or setattr(vs, "voice_state", saved[1]))
        app.pending = vs.Pending(self.sess, time.time())
        return app

    def test_idle_notifies_and_never_types(self):
        app = self.armed()
        app.tick_pending(True)
        self.assertEqual(self.notes, [])
        self.live[0]["status"] = "idle"
        app.tick_pending(True)
        self.assertEqual(self.started, [])             # the turn ending doesn't mean the prompt is empty
        self.assertIsNone(app.pending)
        self.assertEqual(self.notes, [("Larmor", "main is idle \u2014 click to start voice", {"larmor": "resume"})])
        self.assertEqual(app.start_checked, 0)         # the item is redrawn as "Start voice in main"

    def test_wait_cancels_itself_when_voice_comes_on(self):
        app = self.armed()
        self.on = True
        self.live[0]["status"] = "idle"
        app.tick_pending(True)
        self.assertIsNone(app.pending)
        self.assertEqual((self.started, self.notes), ([], []))

    def test_engine_not_ready_when_it_would_fire_cancels_with_a_note(self):
        app = self.armed()
        self.live[0]["status"] = "idle"
        app.tick_pending(False)
        self.assertIsNone(app.pending)
        self.assertEqual(self.started, [])
        self.assertIn("engine isn't ready", self.notes[0][1])

    def test_timeout_and_ended_notify(self):
        app = self.armed()
        app.pending.deadline = time.time() - 1
        app.tick_pending(True)
        self.assertIsNone(app.pending)
        self.assertEqual(self.notes[-1][1], "main stayed busy for 5 minutes.")
        app = self.armed()
        self.live = []
        app.tick_pending(True)
        self.assertEqual(self.notes[-1][1], "main ended.")

    def test_click_on_a_stale_idle_row_arms_when_the_session_went_busy(self):
        app = self.armed(status="busy")
        app.pending = None
        app.resume_row = {"title": "Start voice in main", "session": dict(self.sess, status="idle"), "busy": False}
        app.on_resume()
        self.assertEqual(self.started, [])
        self.assertIsNotNone(app.pending)

    def test_click_on_a_stale_busy_row_fires_when_the_session_went_idle(self):
        app = self.armed(status="idle")
        app.pending = None
        app.resume_row = {"title": "x", "session": dict(self.sess), "busy": True}
        app.on_resume()
        self.assertEqual([s["id"] for s in self.started], ["m"])
        self.assertIsNone(app.pending)

    def test_click_on_an_ended_session_says_so(self):
        app = self.armed()
        app.pending = None
        self.live = []
        app.resume_row = {"title": "x", "session": dict(self.sess), "busy": False}
        app.on_resume()
        self.assertEqual(self.started, [])
        self.assertEqual(self.notes[0][1], "main has ended.")

    def test_clicks_are_ignored_while_a_start_is_in_flight(self):
        app = self.armed(status="idle")
        app.pending = None
        app.resume_row = {"title": "x", "session": dict(self.sess), "busy": False}
        app.firing = self.sess
        app.on_resume()
        self.assertEqual(self.started, [])
        app.draw_resume()
        self.assertEqual(app.resume.title, "Starting voice in main\u2026")

    def test_start_session_latches_until_the_work_finishes(self):
        app = self.make_app()
        vs = larmor_menubar.voice_start
        calls, release = [], __import__("threading").Event()
        saved = (vs.start_in, vs.confirmed)
        vs.start_in = lambda s: calls.append(s["id"]) or release.wait(5) and None
        vs.confirmed = lambda sid: True
        try:
            app.start_session({"id": "m", "name": "main"})
            app.start_session({"id": "m", "name": "main"})   # a second click while the first is in flight
            self.assertEqual(calls, ["m"])
            self.assertIsNotNone(app.firing)
            release.set()
            for _ in range(100):
                if app.firing is None:
                    break
                time.sleep(0.02)
            self.assertIsNone(app.firing)
        finally:
            vs.start_in, vs.confirmed = saved

    def test_picking_a_row_by_hand_cancels_the_wait(self):
        app = self.armed()
        class Row: session = {"id": "other", "name": "other"}
        app.on_start_voice(Row)
        self.assertIsNone(app.pending)
        self.assertEqual([s["id"] for s in self.started], ["other"])

    def test_notification_click_starts_voice(self):
        app = self.armed(status="idle")
        app.pending = None
        app.resume_row = {"title": "x", "session": dict(self.sess), "busy": False}
        app.on_notification({"larmor": "resume"})
        self.assertEqual([s["id"] for s in self.started], ["m"])
        self.started.clear()
        app.on_notification({"other": 1})
        app.on_notification(None)
        self.assertEqual(self.started, [])

    def test_submenu_is_retitled_when_the_one_click_item_is_there(self):
        app = self.make_app()
        vs = larmor_menubar.voice_start
        saved = (vs.live_sessions, vs.last_voice, vs.voice_state, vs.find_it2)
        idle = {"id": "m", "name": "main", "status": "idle", "pid": 1, "cwd": "", "updated": 1}
        vs.live_sessions = lambda *a: [idle]
        vs.last_voice = lambda *a: {"session_id": "m"}
        vs.voice_state = lambda *a: {"on": False, "session_id": None, "paused": False}
        vs.find_it2 = lambda *a: "it2"
        try:
            app.start_checked = 0
            app.refresh_start_voice(True)
        finally:
            vs.live_sessions, vs.last_voice, vs.voice_state, vs.find_it2 = saved
        self.assertEqual(app.start_voice.title, "Start voice in another session")
        self.assertEqual(app.resume_row["title"], "Start voice in main")

if __name__ == "__main__":
    unittest.main()
