// Push-to-talk input. Agent A fills this file (and capture-worklet.js).
// Done when: holding the button captures mic audio, downsamples to 16 kHz int16 in
// 20 ms frames (C.PTT_FRAME_SAMPLES), and sends ptt_start, binary frames, ptt_end.
// Spike decision: keep the mic track open between presses and disable it
// (track.enabled = false). Stopping the track is an option, not the default.
(function () {
  "use strict";
  LarmorApp.register("input", {
    init: function (ctx) {
      var el = ctx.region("input");
      el.textContent = "Hold to talk (not built yet)";
    }
  });
})();
