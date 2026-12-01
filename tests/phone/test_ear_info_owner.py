"""The ear's exit removes ear.json only when its pid is ours."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import larmor_ear as ear
except Exception as exc:  # noqa: BLE001
    ear = None
    SKIP = "needs Larmor's Python: %s" % exc
else:
    SKIP = ""


@unittest.skipIf(ear is None, SKIP)
class InfoOwnerTests(unittest.TestCase):
    def run_with(self, pid):
        with tempfile.TemporaryDirectory() as home:
            info = Path(home) / "ear.json"
            info.write_text(json.dumps({"port": 1, "pid": pid}))
            with mock.patch.object(ear, "INFO", info):
                ear.remove_info_if_ours()
            return info.exists()

    def test_other_pid_is_left_alone(self):
        self.assertTrue(self.run_with(os.getpid() + 1))

    def test_own_pid_is_removed(self):
        self.assertFalse(self.run_with(os.getpid()))


if __name__ == "__main__":
    unittest.main()
