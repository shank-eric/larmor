"""app/room_ctl.py: reading and writing the `room` key of speaker-gate.json in a temp Larmor home
(never ~/.larmor). Runs on both Pythons."""
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT))

import room_ctl  # noqa: E402


class RoomCtlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.gate = self.base / "speaker-gate.json"

    def test_read_room(self):
        self.assertEqual(room_ctl.read_room(self.base), "quiet")                 # no file
        for text, expected in (('{"room": "noisy"}', "noisy"), ('{"room": "quiet"}', "quiet"),
                               ('{"room": "Noisy"}', "noisy"), ('{"room": "loud"}', "quiet"),
                               ('{"room": 5}', "quiet"), ('{"mode": "on"}', "quiet"),
                               ("[1]", "quiet"), ("{nope", "quiet"), ("", "quiet")):
            self.gate.write_text(text)
            self.assertEqual(room_ctl.read_room(self.base), expected, text)

    def test_set_room_keeps_the_other_keys_their_order_and_the_indent(self):
        original = '{\n  "mode": "on",\n  "min_s": 0.5,\n  "windows": true,\n  "threshold": 0.3\n}\n'
        self.gate.write_text(original)
        self.assertEqual(room_ctl.set_room("noisy", self.base), "")
        self.assertEqual(self.gate.read_text(), original.replace('0.3\n}', '0.3,\n  "room": "noisy"\n}'))
        self.assertEqual(room_ctl.set_room("quiet", self.base), "")
        body = json.loads(self.gate.read_text())
        self.assertEqual(list(body), ["mode", "min_s", "windows", "threshold", "room"])
        self.assertEqual(body["room"], "quiet")
        self.assertEqual((body["mode"], body["min_s"], body["windows"], body["threshold"]), ("on", 0.5, True, 0.3))

    def test_a_room_already_in_the_file_changes_in_place(self):
        self.gate.write_text('{"room": "quiet", "mode": "on"}')
        room_ctl.set_room("noisy", self.base)
        self.assertEqual(list(json.loads(self.gate.read_text())), ["room", "mode"])
        self.assertFalse(self.gate.read_text().endswith("\n"))                 # the original had no newline

    def test_the_write_is_atomic_and_keeps_the_mode(self):
        self.gate.write_text("{}\n")
        self.gate.chmod(0o640)
        replaced = []
        real = os.replace
        with mock.patch("os.replace", side_effect=lambda a, b: (replaced.append((a, b)), real(a, b))[1]):
            room_ctl.set_room("noisy", self.base)
        [(src, dst)] = replaced
        self.assertEqual(Path(dst), self.gate)
        self.assertEqual(Path(src).parent, self.base)                            # same directory: atomic
        self.assertEqual(os.listdir(self.base), ["speaker-gate.json"])           # temp file gone
        self.assertEqual(stat.S_IMODE(self.gate.stat().st_mode), 0o640)

    def test_a_failed_write_leaves_the_file_and_no_temp_file(self):
        self.gate.write_text('{"mode": "on"}')
        with mock.patch("os.replace", side_effect=OSError("disk")):
            why = room_ctl.set_room("noisy", self.base)
        self.assertIn("Couldn't write", why)
        self.assertEqual(self.gate.read_text(), '{"mode": "on"}')
        self.assertEqual(os.listdir(self.base), ["speaker-gate.json"])

    def test_a_missing_file_is_created_with_just_the_room(self):
        self.assertEqual(room_ctl.set_room("noisy", self.base), "")
        self.assertEqual(json.loads(self.gate.read_text()), {"room": "noisy"})
        self.assertEqual(room_ctl.read_room(self.base), "noisy")

    def test_invalid_json_and_a_non_object_are_refused_and_left_unchanged(self):
        for text in ('{"mode": "on",', "[1, 2]", "", '"noisy"'):
            self.gate.write_text(text)
            why = room_ctl.set_room("noisy", self.base)
            self.assertIn("left alone", why, text)
            self.assertEqual(self.gate.read_text(), text)
            self.assertEqual(os.listdir(self.base), ["speaker-gate.json"])

    def test_only_quiet_and_noisy_are_accepted(self):
        for room in ("loud", "", None, "NOISY"):
            self.assertIn("Unknown room", room_ctl.set_room(room, self.base))
        self.assertFalse(self.gate.exists())

    def test_toggle_flips(self):
        self.assertEqual(room_ctl.toggle(self.base), "")
        self.assertEqual(room_ctl.read_room(self.base), "noisy")
        self.assertEqual(room_ctl.toggle(self.base), "")
        self.assertEqual(room_ctl.read_room(self.base), "quiet")
        self.gate.write_text("{nope")
        self.assertIn("left alone", room_ctl.toggle(self.base))

    def test_titles(self):
        self.assertEqual(room_ctl.toggle_title("quiet"), "Turn on noisy room")
        self.assertEqual(room_ctl.toggle_title("noisy"), "Turn off noisy room")
        self.assertEqual(room_ctl.status_line("quiet"), "Room: quiet")
        self.assertEqual(room_ctl.status_line("noisy"), "Room: noisy")

    def test_the_default_base_can_be_pointed_elsewhere(self):
        with mock.patch.object(room_ctl, "BASE", self.base):
            room_ctl.toggle()
            self.assertEqual(room_ctl.read_room(), "noisy")
        self.assertEqual(room_ctl.read_room(self.base), "noisy")


if __name__ == "__main__":
    unittest.main()
