"""Which Python Larmor runs on, and whether the macOS firewall lets it take the phone's
connections: app/firewall.py (the menu bar's check) and install.sh's pick_python. Both only
read; these tests drive them with a stub socketfilterfw, a stub codesign and a temp
"managed profile" path, so the real firewall is never asked. Runs on any Python 3.
"""
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))

import firewall  # noqa: E402

UV_PYTHON = "/Users/someone/.local/share/uv/python/cpython-3.14.8-macos-aarch64-none/bin/python3.14"
ORG_APP = "/Library/Frameworks/Python.framework/Versions/3.14/Resources/Python.app"


def listapps(entries):
    lines = ["ALF: total number of apps = %d " % len(entries), ""]
    for number, (path, allowed) in enumerate(entries, start=1):
        lines.append("%d : %s " % (number, path))
        lines.append("             ( %s incoming connections )".replace(
            "%s", "Allow" if allowed else "Block"))
    return "\n".join(lines)


class StubTools:
    """A fake socketfilterfw (and codesign on PATH) that print what a test wants."""

    def __init__(self, tmp: Path, entries=(), state=1, signing="adhoc", allow_signed=True):
        self.tmp = tmp
        self.tool = tmp / "socketfilterfw"
        (tmp / "listapps.txt").write_text(listapps(entries))
        self.tool.write_text(textwrap.dedent("""\
            #!/bin/sh
            case "$1" in
              --listapps) cat "%s" ;;
              --getglobalstate) echo "Firewall is enabled. (State = %d)" ;;
              --getallowsigned) echo "Automatically allow downloaded signed software %s." ;;
            esac
            """ % (tmp / "listapps.txt", state, "ENABLED" if allow_signed else "DISABLED")))
        self.tool.chmod(self.tool.stat().st_mode | stat.S_IEXEC)
        bin_dir = tmp / "bin"
        bin_dir.mkdir(exist_ok=True)
        authority = {"adhoc": "Signature=adhoc",
                     "developer-id": "Authority=Developer ID Application: Python Software Foundation",
                     "apple": "Authority=Software Signing"}[signing]
        codesign = bin_dir / "codesign"
        codesign.write_text("#!/bin/sh\necho 'Executable=x' >&2\necho '%s' >&2\n" % authority)
        codesign.chmod(0o755)
        self.bin = bin_dir


class FirewallCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.tmp = Path(self.tmp_dir.name)
        self.profile = self.tmp / "managed-firewall.plist"
        self.saved = (firewall.MANAGED_PROFILE, os.environ["PATH"])
        firewall.MANAGED_PROFILE = self.profile
        self.addCleanup(self._restore)

    def _restore(self):
        firewall.MANAGED_PROFILE, os.environ["PATH"] = self.saved

    def check(self, python=UV_PYTHON, **stub):
        tools = StubTools(self.tmp, **stub)
        os.environ["PATH"] = "%s:%s" % (tools.bin, self.saved[1])
        return firewall.check(python, tool=str(tools.tool))

    def test_firewall_off_is_fine(self):
        self.assertEqual(self.check(state=0).state, "off")

    def test_an_allow_entry_is_fine_and_a_block_entry_says_where_to_fix_it(self):
        self.assertEqual(self.check(entries=[(UV_PYTHON, True)]).state, "allowed")
        verdict = self.check(entries=[(UV_PYTHON, False)])
        self.assertEqual(verdict.state, "blocked")
        self.assertFalse(verdict.ok)
        self.assertIn(firewall.SETTINGS_PATH, verdict.message)

    def test_a_block_entry_on_a_managed_mac_points_to_python_org(self):
        self.profile.write_text("<plist/>")
        verdict = self.check(entries=[(UV_PYTHON, False)])
        self.assertEqual(verdict.state, "blocked")
        self.assertIn("python.org", verdict.message)
        self.assertNotIn(firewall.SETTINGS_PATH, verdict.message)

    def test_framework_python_is_matched_by_its_python_app(self):
        python = "/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14"
        self.assertEqual(firewall.candidates(python)[0], ORG_APP)
        self.assertEqual(self.check(python, entries=[(ORG_APP, True)]).state, "allowed")

    def test_signed_python_with_no_entry_gets_through(self):
        self.profile.write_text("<plist/>")
        self.assertEqual(self.check(signing="developer-id").state, "signed")
        self.assertEqual(self.check(signing="developer-id", allow_signed=False).state, "unallowable")

    def test_ad_hoc_python_with_no_entry(self):
        self.assertEqual(self.check().state, "ask")       # macOS will ask; click Allow
        self.assertTrue(self.check().ok)
        self.profile.write_text("<plist/>")
        verdict = self.check()                             # managed: nobody can click Allow
        self.assertEqual(verdict.state, "unallowable")
        self.assertIn("Python 3.14", verdict.message)

    def test_entries_are_parsed_from_the_real_listapps_layout(self):
        tools = StubTools(self.tmp, entries=[(ORG_APP, True), (UV_PYTHON, False)])
        self.assertEqual(firewall.app_entries(str(tools.tool)), {ORG_APP: True, UV_PYTHON: False})


class PickPythonTests(unittest.TestCase):
    """install.sh's pick_python, run in bash with LARMOR_NO_MAIN=1 and stubs."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp_dir.cleanup)
        self.tmp = Path(os.path.realpath(self.tmp_dir.name))   # pick_python resolves links
        self.uv_python = self.tmp / "uv-python3.14"
        self.uv_python.write_text("#!/bin/sh\nexit 0\n")
        self.uv_python.chmod(0o755)
        self.org_python = self.tmp / "org-python3.14"

    def pick(self, entries=(), state=1, managed=False, org_installed=False, org_minor=14):
        tools = StubTools(self.tmp, entries=entries, state=state)
        (tools.bin / "uv").write_text("#!/bin/sh\necho '%s'\n" % self.uv_python)
        (tools.bin / "uv").chmod(0o755)
        if org_installed:
            self.org_python.write_text("#!/bin/sh\nexit %d\n" % (0 if org_minor == 14 else 1))
            self.org_python.chmod(0o755)
        profile = self.tmp / "managed.plist"
        if managed:
            profile.write_text("<plist/>")
        env = dict(os.environ, PATH="%s:%s" % (tools.bin, os.environ["PATH"]), LARMOR_NO_MAIN="1",
                   LARMOR_FW_TOOL=str(tools.tool), LARMOR_FW_PROFILE=str(profile),
                   LARMOR_PYTHON_ORG=str(self.org_python))
        env.pop("LARMOR_PYTHON", None)
        script = 'source "%s"; pick_python; printf "%%s\\n%%s\\n" "$VENV_PYTHON" "$PYTHON_NOTE"' % (
            ROOT / "install.sh")
        out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
        python, note = out.stdout.split("\n")[:2]
        return python, note

    def test_uv_by_default(self):
        self.assertEqual(self.pick(), (str(self.uv_python), ""))
        self.assertEqual(self.pick(entries=[(str(self.uv_python), True)], managed=True)[0],
                         str(self.uv_python))
        self.assertEqual(self.pick(state=0, managed=True)[0], str(self.uv_python))

    def test_blocked_or_managed_uses_python_org_when_installed(self):
        for kwargs in ({"entries": [(str(self.uv_python), False)]}, {"managed": True}):
            python, note = self.pick(org_installed=True, **kwargs)
            self.assertEqual(python, str(self.org_python))
            self.assertIn("python.org", note)

    def test_blocked_without_python_org_stays_on_uv_and_says_what_to_install(self):
        python, note = self.pick(managed=True)
        self.assertEqual(python, str(self.uv_python))
        self.assertIn("install Python 3.14 from https://www.python.org/downloads/macos/", note)

    def test_a_python_org_of_another_minor_is_not_used(self):
        python, note = self.pick(managed=True, org_installed=True, org_minor=13)
        self.assertEqual(python, str(self.uv_python))
        self.assertIn("install Python 3.14", note)


if __name__ == "__main__":
    unittest.main()
