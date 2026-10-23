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
      button.textContent = "Hold to talk";
      button.setAttribute("style",
        "width:100%;height:9rem;font:inherit;font-size:1.4rem;border:0;border-radius:16px;" +
        "background:#2a5;color:#fff;touch-action:none;user-select:none;-webkit-user-select:none;");
      status.setAttribute("style", "margin:8px 0 0;min-height:1.4em;color:#9cf;");
      status.setAttribute("aria-live", "polite");
      el.appendChild(button);
      el.appendChild(status);

      var audioContext = null;
      var worklet = null;
      var stream = null;
      var micPromise = null;      // the one pending or finished mic acquisition
      var paused = false;
      var held = false;           // the finger is down
      var live = false;           // ptt_start was sent for this press
      var pressNumber = 0;        // identifies the current press; late async work checks it
      var turnId = "";

      function say(text) { status.textContent = text; }

      function render() {
        var online = ctx.isConnected();
        button.disabled = paused || !online;
        button.style.opacity = button.disabled ? "0.45" : "1";
        button.style.background = held ? "#c33" : "#2a5";
        if (paused) { say("Voice is paused"); }
        else if (!online) { say("Connecting…"); }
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
            if (live) { ctx.sendBinary(event.data); }
          };
          source.connect(worklet);
          stream = acquired;
        })();
        micPromise.catch(function () { micPromise = null; });
        return micPromise;
      }

      // Stop the mic for real (page hidden, voice paused). The next press asks again.
      function releaseMic() {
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
        if (track()) { track().enabled = false; }
        if (worklet) { worklet.port.postMessage({ type: "active", on: false }); }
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

      button.addEventListener("pointerdown", press);
      button.addEventListener("pointerup", release);
      button.addEventListener("pointercancel", function () {
        if (held) { endPress(true); say("Cancelled"); }
      });
      button.addEventListener("contextmenu", function (e) { e.preventDefault(); });

      ctx.onConnection(function (on) {
        if (!on && live) { endPress(true); }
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
          too_short: "Too short, nothing heard. Hold a little longer.",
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
