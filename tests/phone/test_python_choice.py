"""Which Python Larmor runs on: install.sh's pick_python, driven in bash with LARMOR_NO_MAIN=1 and a
stub uv, so no real Python is installed or looked up. Runs on any Python 3.
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class PickPythonTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.tmp = Path(os.path.realpath(self.tmp_dir.name))   # pick_python resolves links
        self.uv_python = self.tmp / "uv-python3.14"
        self.uv_python.write_text("#!/bin/sh\nexit 0\n")
        self.uv_python.chmod(0o755)

    def pick(self, override=None):
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir(exist_ok=True)
        (bin_dir / "uv").write_text("#!/bin/sh\necho '%s'\n" % self.uv_python)
        (bin_dir / "uv").chmod(0o755)
        env = dict(os.environ, PATH="%s:%s" % (bin_dir, os.environ["PATH"]), LARMOR_NO_MAIN="1")
        env.pop("LARMOR_PYTHON", None)
        if override:
            env["LARMOR_PYTHON"] = override
        script = 'source "%s"; pick_python; printf "%%s\\n%%s\\n" "$VENV_PYTHON" "$PYTHON_NOTE"' % (
            ROOT / "install.sh")
        out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
        python, note = out.stdout.split("\n")[:2]
        return python, note

    def test_uv_by_default(self):
        self.assertEqual(self.pick(), (str(self.uv_python), ""))

    def test_larmor_python_overrides_uv_and_says_so(self):
        python, note = self.pick(override="/opt/py/bin/python3.14")
        self.assertEqual(python, "/opt/py/bin/python3.14")
        self.assertIn("LARMOR_PYTHON", note)


if __name__ == "__main__":
    unittest.main()
