// Push-to-talk input. Hold the button: ptt_start, 20 ms binary frames of 16 kHz int16
// (made by capture-worklet.js), then ptt_end on release.
// Spike decisions: the mic is acquired on the first press and the track is kept open
// between presses, only disabled (track.enabled = false), so replies play at normal
// volume right after release. It is stopped fully only when the page is hidden or voice
// is paused. A press while the permission prompt is open reuses the same pending
// getUserMedia call, so no second stream is ever opened.
(function () {
  "use strict";
  var C = window.LarmorContracts;

  LarmorApp.register("input", {
    init: function (ctx) {
      var el = ctx.region("input");
      var button = document.createElement("button");
      var status = document.createElement("p");
      button.type = "button";
      button.className = "ptt";
      button.textContent = "Hold to talk";
      status.className = "ptt-status";
      status.setAttribute("aria-live", "polite");
      var openBtn = document.createElement("button");
      openBtn.type = "button";
      openBtn.className = "openmic";
      el.appendChild(status);         // the status sits above the button (styles in index.html)
      el.appendChild(button);
      el.appendChild(openBtn);

      var audioContext = null;
      var worklet = null;
      var stream = null;
      var micPromise = null;      // the one pending or finished mic acquisition
      var paused = false;
      var held = false;           // the finger is down
      var live = false;           // ptt_start was sent for this press
      var pressNumber = 0;        // identifies the current press; late async work checks it
      var turnId = "";
      var openMic = false;        // hands-free: frames stream all the time, the bridge cuts turns
      var wakeLock = null;
      var openGen = 0;            // which startOpenMic call is current (a tap off and on again)

      function say(text) { status.textContent = text; }

      function render() {
        var online = ctx.isConnected();
        button.disabled = paused || !online;
        openBtn.disabled = paused || !online;
        openBtn.textContent = openMic ? "Open mic: on" : "Open mic: off";
        openBtn.classList.toggle("on", openMic);
        openBtn.setAttribute("aria-pressed", openMic ? "true" : "false");
        button.classList.toggle("down", held);
        if (paused) { say("Voice is paused"); }
        else if (!online) { say("Connecting…"); }
        else if (status.textContent === "Connecting…" || status.textContent === "Voice is paused") { say(""); }
        else if (openMic && !held && !status.textContent) { say("Listening…"); }
      }

      // Hands-free. The mic track stays on and every frame goes to the bridge; it cuts the
      // turns and shuts itself while a reply plays (so there is no echo handling here).
      async function startOpenMic() {
        openMic = true;
        var mine = ++openGen;
        render();
        try {
          await ensureMic();
        } catch (error) {
          if (mine !== openGen) { return; }
          openMic = false;
          say("The microphone is blocked. Allow it for this site in Chrome, then try again.");
          render();
          return;
        }
        if (!openMic || mine !== openGen) { return; }    // switched off while the mic was opening
        track().enabled = true;
        worklet.port.postMessage({ type: "active", on: true });
        ctx.send(C.C_OPEN_MIC, { on: true });
        try {
          if (navigator.wakeLock) {
            var lock = await navigator.wakeLock.request("screen");
            if (openMic && mine === openGen) { wakeLock = lock; }
            else { lock.release(); }                  // turned off while it was being granted
          }
        } catch (error) { wakeLock = null; }          // best effort: the screen may sleep
        render();
      }

      function stopOpenMic(tellBridge) {
        if (!openMic) { return; }
        openMic = false;
        openGen += 1;
        if (tellBridge) { ctx.send(C.C_OPEN_MIC, { on: false }); }
        if (!live && track()) { track().enabled = false; }
        if (!live && worklet) { worklet.port.postMessage({ type: "active", on: false }); }
        if (wakeLock) { try { wakeLock.release(); } catch (error) {} wakeLock = null; }
        if (status.textContent === "Listening…") { say(""); }
        render();
      }

      function newTurnId() {
        return "p" + Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
      }

      // Acquire the mic once. Every caller shares micPromise, including a second press
      // that arrives while the permission prompt is still showing.
      function ensureMic() {
        if (micPromise) {
          return micPromise;
        }
        micPromise = (async function () {
          if (!audioContext) {
            audioContext = new AudioContext();
            await audioContext.audioWorklet.addModule("/capture-worklet.js");
          }
          if (audioContext.state !== "running") {
            await audioContext.resume();
          }
          var acquired = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
          });
          acquired.getAudioTracks()[0].enabled = false;
          var source = audioContext.createMediaStreamSource(acquired);
          worklet = new AudioWorkletNode(audioContext, "larmor-capture");
          worklet.port.onmessage = function (event) {
            if (live || openMic) { ctx.sendBinary(event.data); }
          };
          source.connect(worklet);
          stream = acquired;
        })();
        micPromise.catch(function () { micPromise = null; });
        return micPromise;
      }

      // Stop the mic for real (page hidden, voice paused). The next press asks again.
      function releaseMic() {
        stopOpenMic(true);                            // the bridge drops the open turn and frees the Mac mic
        endPress(true);
        if (stream) {
          stream.getTracks().forEach(function (track) { track.stop(); });
        }
        if (worklet) { worklet.disconnect(); }
        stream = null;
        worklet = null;
        micPromise = null;
      }

      function track() { return stream && stream.getAudioTracks()[0]; }

      function endPress(cancel) {
        var wasLive = live;
        held = false;
        live = false;
        pressNumber += 1;
        if (track()) { track().enabled = openMic; }
        if (worklet) { worklet.port.postMessage({ type: "active", on: openMic }); }
        if (wasLive) {
          ctx.send(cancel ? C.C_PTT_CANCEL : C.C_PTT_END, cancel ? {} : { id: turnId });
        }
        render();
      }

      async function press(event) {
        event.preventDefault();
        if (button.disabled || held) { return; }
        held = true;
        var mine = ++pressNumber;
        render();
        say("Listening…");
        try {
          await ensureMic();
        } catch (error) {
          held = false;
          say("The microphone is blocked. Allow it for this site in Chrome, then try again.");
          render();
          return;
        }
        if (mine !== pressNumber || !held) {
          return;                 // let go (or paused) while the mic was opening
        }
        turnId = newTurnId();
        if (!ctx.send(C.C_PTT_START, { id: turnId })) {
          held = false;
          render();
          return;
        }
        live = true;
        track().enabled = true;
        worklet.port.postMessage({ type: "active", on: true });
      }

      function release() {
        if (!held) { return; }
        if (live) { endPress(false); say("Sent. Waiting for the words…"); }
        else { held = false; pressNumber += 1; say(""); render(); }
      }

      openBtn.addEventListener("click", function () {
        if (openMic) { stopOpenMic(true); } else { startOpenMic(); }
      });
      button.addEventListener("pointerdown", press);
      button.addEventListener("pointerup", release);
      button.addEventListener("pointercancel", function () {
        if (held) { endPress(true); say("Cancelled"); }
      });
      button.addEventListener("contextmenu", function (e) { e.preventDefault(); });

      ctx.onConnection(function (on) {
        if (!on && live) { endPress(true); }
        if (!on) { stopOpenMic(false); }              // the bridge forgets it with the socket
        render();
      });
      ctx.on(C.S_HEARD, function (msg) { say("Heard: " + msg.text); });
      ctx.on(C.S_STATE, function (msg) {
        var nowPaused = !!msg.paused;
        if (nowPaused && !paused) { paused = true; releaseMic(); }
        else { paused = nowPaused; }
        render();
      });
      ctx.on(C.S_ERROR, function (msg) {
        var text = {
          too_short: openMic ? "" : "Too short, nothing heard. Hold a little longer.",
          paused: "Voice is paused on the Mac.",
          loading: "Still loading. Try again in a moment.",
          no_session: "No Claude session is listening.",
          bad_token: "Not paired.",
          internal: "Something went wrong on the Mac."
        }[msg.code];
        if (text) { say(text); }
      });

      document.addEventListener("visibilitychange", function () {
        if (document.visibilityState === "hidden") { releaseMic(); }
      });
      render();
    }
  });
})();
