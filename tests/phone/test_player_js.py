import shutil
import subprocess
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")


@unittest.skipUnless(NODE, "node not found on PATH")
class PlayerJsTests(unittest.TestCase):
    def test_player_unlocked(self):
        # phone/player.js: only a running AudioContext counts as unlocked
        r = subprocess.run([NODE, "--test", str(HERE / "player_unlocked.test.mjs")],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
