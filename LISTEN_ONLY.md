# Listen-only capture (meeting mode)

Fork-owned doc, like PARKED.md. Listen-only continuously captures two audio channels, Eric's mic and a
meeting app's audio, runs local Parakeet on each, and appends one line per utterance to a transcript
stream file that roomboard reads. It never speaks. Nothing leaves the machine and no audio is kept.

The stream format's source of truth is roomboard's `docs/stream-format.md`; this file is Larmor's side of
it. Where they differ, adopt roomboard's and change `StreamWriter` in `larmor_listen.py` (one small class).

## Run it

    .venv-app/bin/python app/listen_ctl.py start [--out PATH] [--app BUNDLE_ID]... [--mic-only]
    .venv-app/bin/python app/listen_ctl.py status
    .venv-app/bin/python app/listen_ctl.py stop

Each prints one JSON line (`ok`, `why`, `listening`, `pid`, `started_at`, `stream`, `last_utterance_t`, plus `mode` for a mic-only run)
and exits 1 on a refusal. Off by default. Use headphones: the mic channel is plain capture with no echo
canceller, so speaker bleed lands in the `eric` channel.

## Mic-only mode

`start --mic-only` listens to the Mac mic alone: only `ch: "eric"` lines, no meeting-app audio, no capture
helper (`native/larmor_listen`) needed. It is for rehearsing against roomboard solo. The stream format
is unchanged (v1, above); `status` adds `"mode": "mic-only"` (meeting mode has no `mode` key). `--app` is ignored.

The mic comes from `larmor_listen.py --mic-only` (`MicSource`), which runs the ear's own capture helper,
`native/larmor_audio` (override: `LARMOR_AUDIO_BIN`), on the default input device, and resamples its PCM to
16 kHz. So the first run may raise the macOS Microphone prompt, and while it runs the helper's voice-processing
unit lowers other apps' mic level (the same reason regular voice yields to a call): use mic-only for
rehearsal, not during a real call. If the mic helper never announces its format or exits on its own, the
process ends with the notice "The microphone didn't start..." in `why` (and `listen.log`), writing no stream
lines. Every `start` guard still applies: refused while voice is on or listen-only is already live, engine
not ready, stale pause cleared first. Regular voice is refused while it runs, as in meeting mode.

## Regular voice and listen-only never run together

- `start` is refused while voice is on, while another listen-only process is live, when the engine isn't
  ready, or (meeting mode, not `--mic-only`) when the capture helper (`native/larmor_listen`) isn't built. It clears a pause file left
  by a dead voice session first (the engine would unload Parakeet 10 minutes in).
- Regular voice is refused while `~/.larmor/listen.json` holds a live pid: `larmor_server.start_voice`
  returns "Listen-only capture is running (meeting mode). Stop it first, then ask for voice again." and
  `app/voice_ctl.py start` returns the same line. A dead pid in `listen.json`, or a live pid that isn't a `larmor_listen` process (reused
  after a crash or reboot), does not count.
- `stop` ends the process; regular voice works again with no restart of the ear, engine or menu bar.

## Process

`larmor_listen.py` is its own process (log `~/.larmor/listen.log`, marker `~/.larmor/listen.json`:
`{pid, started_at, stream, ready}`, removed on a clean stop). It does not use the ear, `/say`, `ear.json`,
`turns.jsonl`, `spoken.jsonl`, `session`, `paused` or any speaker gate, and it has no end-of-turn model
(Silero VAD only), no 10/20-minute auto-off and no yield to other apps. It ends on `listen_ctl stop`
(SIGTERM) or when the helper reports a permission failure. If the process crashes (an exception), it
terminates the helper, writes no `end` line and leaves `listen.json` for `stop` to clear. `--out` is
resolved to an absolute path (`~` expanded) by both `listen_ctl` and the process, so `listen.json` names the
same file from any cwd.

Audio comes from a frame source. `HelperSource` runs the capture helper; `MicSource` is the Mac mic alone
(`--mic-only`, above); `FileSource` replays a recorded two-channel 16 kHz WAV
(`larmor_listen.py --sample FILE [--hold]`).

### Helper contract (`native/larmor_listen`)

Stdout, little-endian, repeated: `u8 channel` (0 = mic "eric", 1 = app "others") | `u32 pts_ms` (ms since
the helper's first buffer of either channel) | `u32 nbytes` | int16 mono 16 kHz pcm. Stderr: `FORMAT sr=16000 ch=2`, then log lines.
Exit codes: 0 clean stop (SIGTERM, or the user ending the share from the macOS screen-sharing indicator: SCK's
userStopped, mapped to 0 so it is not restarted), 2 Screen & System Audio Recording permission missing, 3 the app isn't running,
4 Microphone permission missing, anything else is a stream error (restarted with backoff). After a
restart `t` keeps pace with the wall clock (the outage shows as a gap, which also closes an open utterance).

`native/larmor_listen.swift` is one ScreenCaptureKit stream: the app's audio (`capturesAudio`, our own
process excluded) and the microphone (`captureMicrophone`, macOS 15+), so both channels share one clock. The
mic is plain capture, not VoiceProcessingIO (that would duck Teams' view of your mic). Args: `--app BUNDLE_ID`
(repeatable; default `com.microsoft.teams2`; a helper process whose id starts with `<id>.` counts too),
`--rate`, `--synthetic`, `--help`. SCK needs a display, so video is cut to 2x2 at 1 fps and dropped. Order
of checks: app running (else exit 3, no prompt) -> Screen & System Audio Recording (raises the prompt once,
then exit 2: allow it and start again) -> Microphone (exit 4 if refused) -> stream.

Build (in `native/`, the binary is committed like `larmor_audio`; rebuilding changes its signature, so macOS
may ask for the grants again):

    swiftc -O larmor_listen.swift -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist \
        -Xlinker larmor_listen_Info.plist -o larmor_listen

The embedded Info.plist (`native/larmor_listen_Info.plist`) carries the microphone usage text a bare
command-line tool needs to be asked for the mic.

`larmor_listen --synthetic` writes a fixed two-channel sample (the same tone bursts as
`tests/phone/fake_listen_helper.py`) in the framing above and exits 0, before touching ScreenCaptureKit,
AVFoundation capture, any permission call or the mic, so it never raises a privacy prompt. The tests feed
it through `HelperSource` and expect the exact stream lines. First run on a real Mac is still to do:
whichever process macOS holds responsible for the helper (the binary itself, or the app that launched
`listen_ctl`) gets the Screen & System Audio Recording and Microphone prompts, and whether Teams' audio
comes from the main app or its helper processes is unverified (`listen.log` names what was captured).

### Utterances

Per channel: Silero VAD (start 0.6, end 0.35), 0.3 s pre-roll, an utterance ends after 0.8 s of silence
(`LARMOR_LISTEN_END_S`), speech under 0.3 s is dropped, a monologue is cut every 25 s. A jump in the
helper's pts over 250 ms (the app sent nothing) ends the open utterance. One POST to the engine's
`/transcribe` per utterance (30 s timeout, one retry, then dropped); at most 20 waiting per channel.

## Stream file

`~/.larmor/listen-stream.jsonl` (override: `--out`, or `LARMOR_LISTEN_STREAM`). UTF-8, LF, append-only JSON
Lines, one `write()` per line (tail by byte offset). Not size-rotated. On the first audio the previous file is renamed
`listen-stream.jsonl.prev` (one generation) and a fresh file is created, so a start that never gets audio
(Teams closed, permission missing, timeout) leaves the previous transcript in place and writes nothing.

    {"type":"start","v":1,"started_at":"2026-12-08T14:00:00.000Z","source":"larmor"}
    {"type":"utterance","id":1,"t":12340,"end":15200,"ch":"others","text":"We could show a list."}
    {"type":"utterance","id":2,"t":16010,"end":17020,"ch":"eric","text":"Sure."}
    {"type":"end","t":3600000}

- `start` is written on the first audio, `started_at` is that moment (UTC). `t` and `end` are ms offsets
  from it: first and last speech sample of the utterance.
- `id` is 1, 2, 3 in append order. `ch` is `eric` (mic) or `others` (app audio).
- Lines are appended when STT finishes, per channel. **`t` is not monotonic across channels**: an `others`
  utterance that started earlier can land after an `eric` one. Ids define order; readers that want
  chronological order sort on `t`.
- Text is the stripped Parakeet output. Empty or punctuation-only text is dropped and takes no id.
- `end` is written only on a clean stop (SIGTERM) or when the helper exits fatally (permission or app
  missing) after audio began, so a reader can tell "meeting over" from "Larmor died" (no end line and a
  stale file). A crash writes none. Readers ignore unknown types.
