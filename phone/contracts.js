// Schema constants for the phone page. Mirrors phone_contracts.py: keep the two in step.
// Plain script (no modules): everything hangs off window.LarmorContracts.
(function () {
  "use strict";
  var C = {
    SCHEMA_VERSION: 1,
    PTT_RATE: 16000,       // phone to Mac, int16 LE mono
    TTS_RATE: 24000,       // Mac to phone, int16 LE mono
    FRAME_MS: 20,
    PTT_FRAME_SAMPLES: 320,
    TTS_FRAME_SAMPLES: 480,

    // client to server
    C_HELLO: "hello",
    C_PTT_START: "ptt_start",
    C_PTT_END: "ptt_end",
    C_PTT_CANCEL: "ptt_cancel",
    C_PLAY: "play",
    C_STOP: "stop",
    C_PAUSE: "pause",
    C_AWAY: "away",
    C_PUSH_SUB: "push_sub",
    C_VISIBLE: "visible",
    C_OPEN_MIC: "open_mic",

    // server to client
    S_SNAPSHOT: "snapshot",
    S_STATE: "state",
    S_MESSAGE: "message",
    S_HEARD: "heard",
    S_AUDIO_START: "audio_start",
    S_AUDIO_END: "audio_end",
    S_FLUSH: "flush",
    S_ERROR: "error",
    S_TURN: "turn",          // {wall}: the user took a turn; the page lists the lines since

    // error codes
    ERR_BAD_TOKEN: "bad_token",
    ERR_BAD_ORIGIN: "bad_origin",
    ERR_PAUSED: "paused",
    ERR_LOADING: "loading",
    ERR_NO_SESSION: "no_session",
    ERR_TOO_SHORT: "too_short",
    ERR_BAD_MESSAGE: "bad_message",
    ERR_INTERNAL: "internal",

    // spoken record statuses
    ST_QUEUED: "queued",
    ST_SPOKEN: "spoken",
    ST_CUT_OFF: "cut_off",
    ST_NOT_SPOKEN_PAUSED: "not_spoken_paused",
    ST_NOT_SPOKEN_LOADING: "not_spoken_loading",
    ST_NOT_SPOKEN_AWAY: "not_spoken_away",
    ST_NOT_SPOKEN_FAILED: "not_spoken_failed",

    ROUTE_PHONE: "phone",
    ROUTE_MAC: "mac",

    // Build a JSON frame with the schema version.
    msg: function (type, fields) {
      var m = { type: type, v: 1 };
      for (var k in fields || {}) { m[k] = fields[k]; }
      return JSON.stringify(m);
    }
  };
  window.LarmorContracts = C;
})();
