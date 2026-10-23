#!/usr/bin/env python3
"""Notification and Stop hook: tell the phone bridge that Claude needs the user.

Appends one line to ~/.larmor/notify.jsonl and does nothing else. The phone bridge
decides whether to send a push (page visible, Mac active, throttle), so this hook stays
small and fast. Register it for two events, Notification and Stop (see the stage C report).

  * Notification: a permission prompt becomes {kind: "permission"}, and Claude idle and
    waiting for input becomes {kind: "idle_input"}. Other notifications are ignored.
  * Stop: a turn that ran longer than notify.finished_after_s (default 300 s, from
    ~/.larmor/phone.json) becomes {kind: "finished"}. The turn start is the last
    human prompt in the transcript. The voice-mode owner is skipped, because Larmor's
    own Stop hook keeps that session going until the user ends the conversation.

Standalone on purpose: standard library only, no imports from the Larmor checkout.
LARMOR_HOME overrides ~/.larmor (the tests use it).

Any exception => exit 0. Never blocks anything and prints nothing.
"""
import json
import os
import sys
import time
from datetime import datetime

DEFAULT_FINISHED_AFTER_S = 300
CHUNK = 1 << 20
MAX_READ = 32 << 20


def home():
    return os.environ.get("LARMOR_HOME") or os.path.expanduser("~/.larmor")


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def finished_after_s():
    raw = os.environ.get("LARMOR_PHONE_NOTIFY_FINISHED_AFTER_S")
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    cfg = read_json(os.path.join(home(), "phone.json")) or {}
    value = (cfg.get("notify") or {}).get("finished_after_s", DEFAULT_FINISHED_AFTER_S)
    try:
        return float(value)
    except (TypeError, ValueError):
        return DEFAULT_FINISHED_AFTER_S


def notification_kind(payload):
    """permission, idle_input, or None for a notification we do not forward."""
    note_type = str(payload.get("notification_type") or "")
    message = str(payload.get("message") or "").lower()
    if note_type in ("permission_prompt", "elicitation_dialog") or "permission" in message:
        return "permission"
    if note_type == "idle_prompt" or "waiting for your input" in message or "waiting for input" in message:
        return "idle_input"
    return None


def parse_time(text):
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def is_human_prompt(entry):
    if entry.get("type") != "user" or entry.get("isSidechain") or entry.get("isMeta"):
        return False
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content)
    return False


def turn_started(path):
    """Epoch seconds of the last human prompt in the transcript, or None."""
    size = os.path.getsize(path)
    window = CHUNK
    while True:
        window = min(window, size)
        with open(path, "rb") as f:
            f.seek(size - window)
            data = f.read()
        lines = data.split(b"\n")
        if window < size:
            lines = lines[1:]                 # the first line may be cut in half
        for raw in reversed(lines):
            try:
                entry = json.loads(raw.decode("utf-8"))
            except ValueError:
                continue
            if isinstance(entry, dict) and is_human_prompt(entry):
                return parse_time(entry.get("timestamp"))
        if window >= size or window >= MAX_READ:
            return None
        window *= 4


def voice_owner(session_id):
    s = read_json(os.path.join(home(), "session")) or {}
    return bool(s.get("on")) and bool(session_id) and s.get("session_id") == session_id \
        and not os.path.exists(os.path.join(home(), "paused"))


def build_event(payload, now):
    """The notify.jsonl line for this hook payload, or None when nothing should be sent."""
    name = payload.get("hook_event_name")
    session_id = payload.get("session_id")
    project = os.path.basename((payload.get("cwd") or "").rstrip("/")) or None
    event = {"session_id": session_id, "project": project, "wall": now}
    if name == "Notification":
        kind = notification_kind(payload)
        if kind is None:
            return None
        event["kind"] = kind
        if payload.get("message"):
            event["text"] = str(payload["message"])
        return event
    if name == "Stop":
        if payload.get("stop_hook_active") or voice_owner(session_id):
            return None
        path = payload.get("transcript_path")
        if not path:
            return None
        started = turn_started(path)
        if started is None or now - started < finished_after_s():
            return None
        event["kind"] = "finished"
        return event
    return None


def main():
    payload = json.loads(sys.stdin.read() or "{}")
    event = build_event(payload, time.time())
    if event is None:
        return 0
    os.makedirs(home(), exist_ok=True)
    line = json.dumps(event, separators=(",", ":")) + "\n"
    with open(os.path.join(home(), "notify.jsonl"), "a") as f:
        f.write(line)
    return 0


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
