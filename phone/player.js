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
      // The message, Play and Stop go in the middle region; the Away line and its button
      // go at the top (index.html has the styles).
      var el = ctx.region("player");
      var awayRow = ctx.region("away");
      el.innerHTML = "";
      awayRow.innerHTML = "";
      function make(tag, className, text) {
        var node = document.createElement(tag);
        if (className) { node.className = className; }
        if (text) { node.textContent = text; }
        return node;
      }
      var awayText = make("span", "away-text", "Away: replies come to this phone");
      var away = make("button", "away-button", "I'm away");
      var bubble = make("div", "bubble");
      var meta = make("span", "who");
      var text = make("p", "said", "No message yet.");
      var row = make("div", "controls");
      var play = make("button", "play", "Play");
      var stop = make("button", "stop", "Stop");
      var note = make("p", "note");
      [play, stop, away].forEach(function (b) { b.type = "button"; });
      awayRow.appendChild(awayText);
      awayRow.appendChild(away);
      bubble.appendChild(meta);
      bubble.appendChild(text);
      row.appendChild(play);
      row.appendChild(stop);
      [bubble, row, note].forEach(function (n) { el.appendChild(n); });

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
        awayText.style.display = isAway ? "" : "none";
        awayRow.classList.toggle("on", isAway);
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
