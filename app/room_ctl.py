"""The noisy-room switch: the `room` key in ~/.larmor/speaker-gate.json ("quiet" or "noisy").

speaker_log.SpeakerLog.gate_config rereads the file on every call, so a change applies from the
next turn with no restart. Anything but "noisy" (missing file, bad JSON, another value) reads as
quiet. Writing keeps every other key and the 2-space indent. It is a read-modify-write that is not
locked against a hand edit made in the same instant; the write itself is atomic (temp file in the
same directory, fsync, replace), so a reader sees the old file or the new one whole. A file that
isn't a JSON object is refused and left as it is, so a hand edit mid-typo is never destroyed.

No Larmor imports beyond phone_contracts (no numpy), so the menu bar and voice_ctl can load it.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import phone_contracts  # noqa: E402

BASE = None                          # the default base when none is passed (None: ~/.larmor); tests point it at a temp dir
GATE_FILE = "speaker-gate.json"      # speaker_log.GATE_FILE
ROOMS = ("quiet", "noisy")
TURN_ON_TITLE = "Turn on noisy room"
TURN_OFF_TITLE = "Turn off noisy room"


def _path(base=None) -> Path:
    return phone_contracts.home(BASE if base is None else base) / GATE_FILE


def read_room(base=None) -> str:
    try:
        body = json.loads(_path(base).read_text())
    except (OSError, ValueError):
        return "quiet"
    room = body.get("room") if isinstance(body, dict) else None
    return "noisy" if isinstance(room, str) and room.strip().lower() == "noisy" else "quiet"


def set_room(room: str, base=None) -> str:
    """Write the room. "" on success, else why nothing was written."""
    if room not in ROOMS:
        return "Unknown room %r (quiet or noisy)" % (room,)
    path = _path(base)
    body, newline, mode = {}, True, 0o644
    try:
        text = path.read_text()
        mode = path.stat().st_mode & 0o7777
    except FileNotFoundError:
        text = None
    except OSError as e:
        return "Couldn't read %s: %s" % (path.name, e)
    if text is not None:
        try:
            body = json.loads(text)
        except ValueError:
            return "%s isn't valid JSON, left alone" % path.name
        if not isinstance(body, dict):
            return "%s isn't a JSON object, left alone" % path.name
        newline = text.endswith("\n")
    body["room"] = room
    data = json.dumps(body, indent=2) + ("\n" if newline else "")
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".speaker-gate.", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            os.fchmod(f.fileno(), mode)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, str(path))
        tmp = None
    except OSError as e:
        return "Couldn't write %s: %s" % (path.name, e)
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    return ""


def toggle(base=None) -> str:
    """Flip the room. "" on success, else why not."""
    return set_room("quiet" if read_room(base) == "noisy" else "noisy", base)


def toggle_title(room: str) -> str:
    return TURN_OFF_TITLE if room == "noisy" else TURN_ON_TITLE


def status_line(room: str) -> str:
    return "Room: noisy" if room == "noisy" else "Room: quiet"
