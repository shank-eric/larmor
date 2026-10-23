// Latest message, playback and the Away button.
// The snapshot's last message shows on open with a Play button, and each new `message`
// replaces it. audio_start / binary 24 kHz int16 frames / audio_end play through a small
// jitter buffer (buffers scheduled back to back on one AudioContext), and `flush` stops
// everything scheduled at once. Chrome needs one tap before audio can play: the first tap
// anywhere on the page unlocks it. A reply that arrives before that shows Play instead.
(function () {
  "use strict";
  var C = window.LarmorContracts;
  var JITTER_S = 0.12;            // lead at the start of a stream, and after running dry

  var STATUS = {
    queued: "Speaking…",
    spoken: "",
    cut_off: "Cut off",
    not_spoken_paused: "Not spoken: voice was paused",
    not_spoken_loading: "Not spoken: voice was loading",
    not_spoken_away: "Not spoken: this phone wasn't connected"
  };

  LarmorApp.register("player", {
    init: function (ctx) {
      var el = ctx.region("player");
      el.innerHTML = "";
      function make(tag, style, text) {
        var node = document.createElement(tag);
        if (style) { node.setAttribute("style", style); }
        if (text) { node.textContent = text; }
        return node;
      }
      var awayBanner = make("p", "margin:0 0 10px;padding:8px 10px;border-radius:8px;" +
        "background:#1d3b5a;color:#cfe6ff;display:none;", "Away: Claude's replies come to this phone.");
      var meta = make("p", "margin:0 0 6px;color:#999;font-size:0.85rem;min-height:1.2em;");
      var text = make("p", "margin:0 0 12px;font-size:1.15rem;line-height:1.4;white-space:pre-wrap;",
        "No message yet.");
      var row = make("div", "display:flex;gap:8px;flex-wrap:wrap;");
      var buttonStyle = "flex:1;min-width:6rem;min-height:3rem;font:inherit;border:0;" +
        "border-radius:10px;color:#fff;";
      var play = make("button", buttonStyle + "background:#2a6fdb;", "Play");
      var stop = make("button", buttonStyle + "background:#555;", "Stop");
      var away = make("button", buttonStyle + "background:#6b4fa0;", "I'm away");
      var note = make("p", "margin:8px 0 0;color:#9cf;min-height:1.2em;");
      [play, stop, away].forEach(function (b) { b.type = "button"; row.appendChild(b); });
      [awayBanner, meta, text, row, note].forEach(function (n) { el.appendChild(n); });

      var last = null;            // the message shown
      var isAway = false;
      var audio = null;           // AudioContext, made on the first tap
      var sources = [];           // scheduled AudioBufferSourceNodes
      var playAt = 0;
      var rate = C.TTS_RATE;
      var streaming = null;       // msg_id of the stream being received, or null
      var accepting = false;      // play this stream's frames (audio was unlocked when it began)

      function say(t) { note.textContent = t || ""; }

      // The context is only ever made inside a tap, so once it exists audio is allowed
      // (it may still be finishing its resume when the first frames arrive).
      function unlocked() { return !!audio && audio.state !== "closed"; }

      // Chrome's autoplay rule: an AudioContext can only start from a user gesture.
      function unlock() {
        if (!audio) {
          try { audio = new AudioContext(); } catch (e) { return; }
        }
        if (audio.state !== "running") { audio.resume().catch(function () {}); }
      }
      document.addEventListener("pointerdown", unlock, true);

      function flush() {
        sources.forEach(function (s) {
          s.onended = null;
          try { s.stop(); } catch (e) {}
          s.disconnect();
        });
        sources = [];
        playAt = 0;
      }

      function schedule(buffer) {
        var samples = new Int16Array(buffer);
        if (!samples.length) { return; }
        var ab = audio.createBuffer(1, samples.length, rate);
        var ch = ab.getChannelData(0);
        for (var i = 0; i < samples.length; i++) { ch[i] = samples[i] / 32768; }
        var src = audio.createBufferSource();
        src.buffer = ab;
        src.connect(audio.destination);
        if (playAt < audio.currentTime) { playAt = audio.currentTime + JITTER_S; }
        src.start(playAt);
        playAt += ab.duration;
        sources.push(src);
        src.onended = function () {
          var k = sources.indexOf(src);
          if (k >= 0) { sources.splice(k, 1); }
          if (!sources.length && !streaming) { render(); }
        };
      }

      function playing() { return sources.length > 0 || !!streaming; }

      function render() {
        if (last) {
          var when = last.wall ? new Date(last.wall * 1000).toLocaleTimeString([], {
            hour: "numeric", minute: "2-digit" }) : "";
          var status = STATUS[last.status] || "";
          meta.textContent = [last.project, when, status].filter(Boolean).join(" · ");
          text.textContent = last.text;
        }
        play.disabled = !last || !ctx.isConnected();
        stop.disabled = !playing();
        away.disabled = !ctx.isConnected();
        away.textContent = isAway ? "I'm back" : "I'm away";
        awayBanner.style.display = isAway ? "block" : "none";
        [play, stop, away].forEach(function (b) { b.style.opacity = b.disabled ? "0.45" : "1"; });
      }

      function show(rec) {
        if (!rec) { return; }
        // The newest message wins; a status update for the shown one replaces it.
        if (last && rec.id !== last.id && (rec.wall || 0) < (last.wall || 0)) { return; }
        last = rec;
        render();
      }

      play.addEventListener("click", function () {
        if (!last) { return; }
        unlock();
        flush();
        say("");
        ctx.send(C.C_PLAY, { msg_id: last.id });
      });
      stop.addEventListener("click", function () {
        flush();
        streaming = null;
        ctx.send(C.C_STOP, {});
        render();
      });
      away.addEventListener("click", function () {
        ctx.send(C.C_AWAY, { on: !isAway });
      });

      ctx.on(C.S_SNAPSHOT, function (msg) {
        if (msg.last) { last = null; show(msg.last); }
        if (msg.state) { isAway = !!msg.state.away; }
        render();
      });
      ctx.on(C.S_STATE, function (msg) { isAway = !!msg.away; render(); });
      ctx.on(C.S_MESSAGE, function (msg) { show(msg); });

      // One stream at a time: a new audio_start drops whatever was scheduled.
      ctx.on(C.S_AUDIO_START, function (msg) {
        flush();
        streaming = msg.msg_id;
        rate = msg.rate || C.TTS_RATE;
        accepting = unlocked();
        if (!accepting) { say("New reply. Tap Play to hear it."); }
        render();
      });
      ctx.onBinary(function (data) {
        if (streaming && accepting && unlocked()) { schedule(data); }
      });
      ctx.on(C.S_AUDIO_END, function (msg) {
        if (msg.msg_id === streaming) { streaming = null; }
        render();
      });
      ctx.on(C.S_FLUSH, function () {
        flush();
        streaming = null;
        render();
      });
      ctx.on(C.S_ERROR, function (msg) {
        if (msg.code === C.ERR_LOADING) { say("Voice is loading on the Mac. Try Play again in a moment."); }
      });
      ctx.onConnection(function (on) {
        if (!on) { flush(); streaming = null; }
        render();
      });
      render();
    }
  });
})();
