"""Will the macOS firewall let this Python accept connections from the phone? Read only.

The phone bridge listens on the LAN, so the Python that runs it needs the application
firewall's OK. This reads the firewall's state, its per-app list, a management profile
if there is one, and the Python's code signature, and says plainly what to do. It never
changes a setting and never asks for an admin password.

  * Firewall off, or an "Allow incoming connections" entry: fine.
  * A "Block incoming connections" entry: blocked. The user can switch it to Allow in
    System Settings, unless an MDM profile manages the firewall (then they can't).
  * No entry, but signed with a Developer ID or by Apple, and "allow signed software" on:
    fine (python.org's installer Python is signed; uv's is ad-hoc).
  * No entry, unsigned or ad-hoc, managed firewall: blocked, with no way to allow it.
  * No entry otherwise: macOS asks the first time; the user clicks Allow.

Stdlib only.
"""
import os
import plistlib
import re
import subprocess
from pathlib import Path

FIREWALL_TOOL = os.getenv("LARMOR_FW_TOOL", "/usr/libexec/ApplicationFirewall/socketfilterfw")
MANAGED_PROFILE = Path(os.getenv("LARMOR_FW_PROFILE",
                                 "/Library/Managed Preferences/com.apple.security.firewall.plist"))
PYTHON_MINOR = "3.14"                 # Larmor's Python; install.sh pins the patch
PYTHON_ORG_URL = "https://www.python.org/downloads/macos/"
SETTINGS_PATH = "System Settings → Network → Firewall → Options"

OK_STATES = ("off", "allowed", "signed", "ask")


class Verdict:
    def __init__(self, state: str, python: str, message: str = ""):
        self.state = state                # off | allowed | blocked | signed | unallowable | ask
        self.python = python
        self.message = message

    @property
    def ok(self) -> bool:
        return self.state in OK_STATES

    def __repr__(self):
        return "Verdict(%r, %r)" % (self.state, self.python)


def _run(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout + result.stderr


def firewall_on(tool: str = FIREWALL_TOOL) -> bool:
    return "State = 0" not in _run([tool, "--getglobalstate"])


def allows_signed(tool: str = FIREWALL_TOOL) -> bool:
    return "downloaded signed software ENABLED" in _run([tool, "--getallowsigned"])


def app_entries(tool: str = FIREWALL_TOOL) -> dict:
    """{path: True for Allow, False for Block} from socketfilterfw --listapps."""
    entries, path = {}, None
    for line in _run([tool, "--listapps"]).splitlines():
        match = re.match(r"\s*\d+\s*:\s*(.+?)\s*$", line)
        if match:
            path = match.group(1)
            continue
        if path and "incoming connections" in line:
            entries[path] = "Allow" in line
            path = None
    return entries


def managed() -> bool:
    return MANAGED_PROFILE.exists()


def candidates(python: str) -> list:
    """The paths the firewall may list for this Python: the real binary, and for a
    framework build (python.org, Xcode) the Python.app that actually runs."""
    real = os.path.realpath(python)
    paths = [real]
    match = re.match(r"(.*/Python3?\.framework/Versions/[^/]+)/", real)
    if match:
        paths.insert(0, match.group(1) + "/Resources/Python.app")
    return paths


def signature(path: str) -> str:
    """"apple", "developer-id", "adhoc" or "unsigned"."""
    details = _run(["codesign", "-dv", "--verbose=2", path])
    if "Authority=Developer ID Application" in details:
        return "developer-id"
    if "Authority=Software Signing" in details or "Authority=Apple Code Signing" in details:
        return "apple"
    if "Signature=adhoc" in details:
        return "adhoc"
    return "unsigned"


def check(python: str, tool: str = FIREWALL_TOOL) -> Verdict:
    if not firewall_on(tool):
        return Verdict("off", python)
    paths = candidates(python)
    entries = app_entries(tool)
    for path in paths:
        if path in entries:
            if entries[path]:
                return Verdict("allowed", python)
            return Verdict("blocked", python, _blocked_message(path))
    if signature(paths[0]) in ("developer-id", "apple") and allows_signed(tool):
        return Verdict("signed", python)
    if managed():
        return Verdict("unallowable", python, _managed_message(paths[-1]))
    return Verdict("ask", python, "The first time the phone bridge starts, macOS asks whether "
                   "Python may accept incoming connections. Click Allow.")


def _blocked_message(path: str) -> str:
    if managed():
        return _managed_message(path)
    return ("The Mac's firewall blocks incoming connections to %s, so the phone can't reach "
            "Larmor. Open %s and set it to \"Allow incoming connections\"." % (path, SETTINGS_PATH))


def _managed_message(path: str) -> str:
    return ("This Mac's firewall is managed by your organization and won't let %s accept "
            "connections, and the setting can't be changed here. Install Python %s from "
            "python.org (%s), which is signed, then run ./install.sh again to rebuild "
            "Larmor's Python on it." % (path, PYTHON_MINOR, PYTHON_ORG_URL))


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else sys.executable
    verdict = check(target)
    print("%s: %s" % (verdict.state, target))
    if verdict.message:
        print(verdict.message)
    sys.exit(0 if verdict.ok else 1)
