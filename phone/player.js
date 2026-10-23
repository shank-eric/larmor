// Claude's lines since the user's last turn, playback and the Away button.
// The snapshot's `lines` show on open, oldest first, each with its own Play button. Each new
// `message` is added (or updates its line), and a `turn` (the user spoke, on the Mac or the
// phone) starts the list over. With nothing newer than the last turn, the latest line stays,
// so the page always holds the last thing Claude said. audio_start / binary 24 kHz int16 frames / audio_end play through a small
// jitter buffer (buffers scheduled back to back on one AudioContext), and `flush` stops
// everything scheduled at once. Chrome needs one tap before audio can play: the first tap
// anywhere on the page unlocks it. A reply that arrives before that shows Play instead.
(function () {
  "use strict";
  var C = window.LarmorContracts;
  var JITTER_S = 0.12;            // lead at the start of a stream, and after running dry
  var LINES_KEEP = 20;            // as phone_contracts.LINES_KEEP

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
      // The lines and Stop go in the middle region; the Away line and its button go at the
      // top (index.html has the styles).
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
      var list = make("div", "lines");
      var row = make("div", "controls");
      var stop = make("button", "stop", "Stop");
      var note = make("p", "note");
      [stop, away].forEach(function (b) { b.type = "button"; });
      awayRow.appendChild(awayText);
      awayRow.appendChild(away);
      row.appendChild(stop);
      [list, row, note].forEach(function (n) { el.appendChild(n); });

      var lines = [];             // spoken records the page knows, oldest first
      var lastTurn = null;        // wall time of the user's last turn
      var playingId = null;       // msg_id of the stream playing, or last played
      var shownCount = 0;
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

      // The lines after the last turn, or the latest line alone when there are none.
      function visibleLines() {
        var newer = lines.filter(function (rec) {
          return lastTurn === null || (rec.wall || 0) > lastTurn;
        });
        return newer.length ? newer : lines.slice(-1);
      }

      function lineNode(rec) {
        var when = rec.wall ? new Date(rec.wall * 1000).toLocaleTimeString([], {
          hour: "numeric", minute: "2-digit" }) : "";
        var status = STATUS[rec.status] || "";
        var bubble = make("div", "bubble");
        var head = make("div", "bubble-head");
        var meta = make("span", "who", [rec.project, when, status].filter(Boolean).join(" · "));
        var play = make("button", "line-play", "Play");
        play.type = "button";
        play.disabled = !ctx.isConnected();
        play.addEventListener("click", function () { playLine(rec.id); });
        if (playing() && rec.id === playingId) { bubble.classList.add("playing"); }
        head.appendChild(meta);
        head.appendChild(play);
        bubble.appendChild(head);
        bubble.appendChild(make("p", "said", rec.text));
        return bubble;
      }

      function render() {
        var shown = visibleLines();
        var scrolled = list.scrollTop;
        list.innerHTML = "";
        if (!shown.length) {
          list.appendChild(make("p", "since", "No message yet."));
        } else if (shown.length > 1) {
          list.appendChild(make("p", "since", shown.length + " lines since you last spoke"));
        }
        shown.forEach(function (rec) { list.appendChild(lineNode(rec)); });
        list.scrollTop = shown.length > shownCount ? list.scrollHeight : scrolled;   // a new line: show it
        shownCount = shown.length;
        stop.disabled = !playing();
        away.disabled = !ctx.isConnected();
        away.textContent = isAway ? "I'm back" : "I'm away";
        awayText.style.display = isAway ? "" : "none";
        awayRow.classList.toggle("on", isAway);
      }

      // Add a line, or replace it when a status update for it arrives. Oldest first.
      function upsert(rec) {
        if (!rec || !rec.id) { return; }
        var index = lines.findIndex(function (known) { return known.id === rec.id; });
        if (index >= 0) {
          lines[index] = rec;
        } else {
          lines.push(rec);
          lines.sort(function (a, b) { return (a.wall || 0) - (b.wall || 0); });
          if (lines.length > LINES_KEEP) { lines = lines.slice(-LINES_KEEP); }
        }
      }

      function playLine(msgId) {
        unlock();
        flush();
        say("");
        playingId = msgId;
        ctx.send(C.C_PLAY, { msg_id: msgId });
        render();
      }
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
        lines = [];
        (msg.lines || (msg.last ? [msg.last] : [])).forEach(upsert);
        lastTurn = typeof msg.last_turn === "number" ? msg.last_turn : null;
        if (msg.state) { isAway = !!msg.state.away; }
        render();
      });
      ctx.on(C.S_STATE, function (msg) { isAway = !!msg.away; render(); });
      ctx.on(C.S_MESSAGE, function (msg) { upsert(msg); render(); });
      ctx.on(C.S_TURN, function (msg) { lastTurn = msg.wall; render(); });

      // One stream at a time: a new audio_start drops whatever was scheduled.
      ctx.on(C.S_AUDIO_START, function (msg) {
        flush();
        streaming = msg.msg_id;
        playingId = msg.msg_id;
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
