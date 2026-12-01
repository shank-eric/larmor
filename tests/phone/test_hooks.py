"""The Claude Code hooks (stop, heard, claim), run as subprocesses the way Claude Code runs
them, with HOME at a temp dir so ~/.larmor is never the real one."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HOOKS = Path(__file__).resolve().parents[2] / "hooks"
OWNER = "owner-session"


class HookBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.larmor = self.home / ".larmor"
        self.larmor.mkdir()

    def session(self, **kw):
        (self.larmor / "session").write_text(json.dumps(dict({"on": True, "session_id": OWNER}, **kw)))

    def run_hook(self, name, payload):
        env = dict(os.environ, HOME=str(self.home))
        return subprocess.run([sys.executable, str(HOOKS / name)], input=json.dumps(payload).encode(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=20)

    def ok(self, name, payload):
        """Run a hook that must exit 0; return its parsed stdout."""
        proc = self.run_hook(name, payload)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)


class StopHookTests(HookBase):
    HOOK = "larmor_stop_hook.py"

    def test_blocks_the_owner_while_voice_is_on(self):
        self.session()
        proc = self.run_hook(self.HOOK, {"session_id": OWNER})
        self.assertEqual(proc.returncode, 2)
        self.assertIn(b"listen", proc.stderr)

    def test_allows_while_paused(self):
        self.session()
        (self.larmor / "paused").write_text("")
        self.assertEqual(self.ok(self.HOOK, {"session_id": OWNER}), {})

    def test_allows_a_session_that_does_not_own_voice(self):
        self.session()
        self.assertEqual(self.ok(self.HOOK, {"session_id": "someone-else"}), {})

    def test_allows_when_voice_is_off_or_unclaimed(self):
        self.session(on=False)
        self.assertEqual(self.ok(self.HOOK, {"session_id": OWNER}), {})
        self.session(session_id=None)
        self.assertEqual(self.ok(self.HOOK, {}), {})

    def test_never_re_blocks_a_stop_it_already_forced(self):
        self.session()
        self.assertEqual(self.ok(self.HOOK, {"session_id": OWNER, "stop_hook_active": True}), {})

    def test_missing_or_torn_session_file_allows(self):
        self.assertEqual(self.ok(self.HOOK, {"session_id": OWNER}), {})
        (self.larmor / "session").write_text('{"on": tr')
        self.assertEqual(self.ok(self.HOOK, {"session_id": OWNER}), {})


class HeardHookTests(HookBase):
    HOOK = "larmor_heard_hook.py"

    def turns(self, *events):
        (self.larmor / "turns.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    def turn(self, text, ago=5.0, **kw):
        return dict({"type": "turn", "text": text, "wall_clock": time.time() - ago}, **kw)

    def payload(self, **kw):
        return dict({"session_id": OWNER, "tool_name": "Bash"}, **kw)

    def context(self, out):
        return out["hookSpecificOutput"]["additionalContext"]

    def test_hands_the_main_thread_what_the_user_said(self):
        self.session(since=0)
        self.turns(self.turn("no, the other file"))
        out = self.ok(self.HOOK, self.payload())
        self.assertIn('"no, the other file"', self.context(out))
        self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "PostToolUse")
        self.assertGreater(float((self.larmor / "delivered_until").read_text()), 0)

    def test_a_subagent_tool_call_gets_nothing_and_leaves_the_turn(self):
        self.session(since=0)
        self.turns(self.turn("no, the other file"))
        self.assertEqual(self.ok(self.HOOK, self.payload(agent_id="agent-1")), {})
        self.assertFalse((self.larmor / "delivered_until").exists())
        # the turn is still there for the main thread's next tool call
        self.assertIn("the other file", self.context(self.ok(self.HOOK, self.payload())))

    def test_a_turn_is_delivered_once(self):
        self.session(since=0)
        self.turns(self.turn("only once"))
        self.assertIn("only once", self.context(self.ok(self.HOOK, self.payload())))
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})

    def test_larmor_own_tools_and_other_sessions_are_skipped(self):
        self.session(since=0)
        self.turns(self.turn("hello"))
        self.assertEqual(self.ok(self.HOOK, self.payload(tool_name="mcp__larmor__speak")), {})
        self.assertEqual(self.ok(self.HOOK, self.payload(session_id="someone-else")), {})
        self.assertFalse((self.larmor / "delivered_until").exists())

    def test_turns_before_since_are_not_replayed(self):
        self.session(since=time.time() - 2)
        self.turns(self.turn("old", ago=60), {"type": "other", "text": "x", "wall_clock": time.time()})
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})

    def test_marks_a_cut_off_turn(self):
        self.session(since=0)
        self.turns(self.turn("stop that", interrupted_agent=True))
        self.assertIn("(you were cut off mid-sentence) stop that", self.context(self.ok(self.HOOK, self.payload())))

    def test_missing_or_torn_session_file_exits_clean(self):
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})
        (self.larmor / "session").write_text('{"on": tr')
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})

    def test_missing_turns_file_exits_clean(self):
        self.session(since=0)
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})


class ClaimHookTests(HookBase):
    HOOK = "larmor_claim_hook.py"

    def payload(self, **kw):
        return dict({"session_id": "claimer", "tool_name": "mcp__larmor__start_voice", "cwd": "/work/here",
                     "tool_response": "voice mode ON"}, **kw)

    def read(self, name):
        return json.loads((self.larmor / name).read_text())

    def test_claims_voice_and_remembers_the_session(self):
        self.session(session_id=None, since=12.5)
        before = time.time()
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})
        s = self.read("session")
        self.assertEqual((s["on"], s["session_id"], s["since"]), (True, "claimer", 12.5))
        last = self.read("last-voice.json")
        self.assertEqual((last["session_id"], last["cwd"]), ("claimer", "/work/here"))
        self.assertGreaterEqual(last["at"], before)

    def test_a_refused_start_claims_nothing(self):
        self.session(session_id=OWNER)
        self.ok(self.HOOK, self.payload(tool_response="another agent holds the mic"))
        self.assertEqual(self.read("session")["session_id"], OWNER)
        self.assertFalse((self.larmor / "last-voice.json").exists())

    def test_other_tools_and_missing_session_id_claim_nothing(self):
        self.session(session_id=OWNER)
        self.ok(self.HOOK, self.payload(tool_name="mcp__larmor__speak"))
        self.ok(self.HOOK, self.payload(session_id=None))
        self.assertEqual(self.read("session")["session_id"], OWNER)
        self.assertFalse((self.larmor / "last-voice.json").exists())

    def test_voice_off_claims_nothing(self):
        self.session(on=False, session_id=None)
        self.ok(self.HOOK, self.payload())
        self.assertIsNone(self.read("session")["session_id"])
        self.assertFalse((self.larmor / "last-voice.json").exists())

    def test_missing_or_torn_session_file_exits_clean(self):
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})
        (self.larmor / "session").write_text('{"on": tr')
        self.assertEqual(self.ok(self.HOOK, self.payload()), {})
        self.assertFalse((self.larmor / "last-voice.json").exists())


if __name__ == "__main__":
    unittest.main()
