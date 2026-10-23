// Latest message and playback. Agent B fills this file.
// Done when: the snapshot's last message shows with a working Play button, new
// `message` records replace it, audio_start / binary frames / audio_end play through
// a small jitter buffer at C.TTS_RATE, and `flush` drops scheduled audio within a frame.
(function () {
  "use strict";
  LarmorApp.register("player", {
    init: function (ctx) {
      var el = ctx.region("player");
      el.textContent = "No message yet (not built yet)";
    }
  });
})();
