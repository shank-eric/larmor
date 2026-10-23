// Page shell. Owns the WebSocket, the module registry and the trusted-cert check.
// Modules (input.js, player.js, notify.js) call LarmorApp.register(name, {init(ctx)}).
// A fills input.js, B player.js, C notify.js. Do not put module logic in this file.
(function () {
  "use strict";
  var C = window.LarmorContracts;
  var modules = {};
  var handlers = {};
  var binaryHandlers = [];
  var ws = null;

  var ctx = {
    contracts: C,
    // Send a JSON frame. Returns false if the socket is not open.
    send: function (type, fields) {
      if (!ws || ws.readyState !== 1) { return false; }
      ws.send(C.msg(type, fields));
      return true;
    },
    sendBinary: function (buffer) {
      if (!ws || ws.readyState !== 1) { return false; }
      ws.send(buffer);
      return true;
    },
    // Subscribe to a server message type, for example ctx.on(C.S_MESSAGE, fn).
    on: function (type, fn) { (handlers[type] = handlers[type] || []).push(fn); },
    onBinary: function (fn) { binaryHandlers.push(fn); },
    region: function (name) { return document.getElementById(name); },
    // Resolves to the service worker registration, or rejects when it is refused.
    swReady: null
  };

  function banner(text) {
    var el = document.getElementById("banner");
    el.textContent = text;
    el.style.display = "block";
  }

  // Trusted-cert check. Chrome keeps a per-site exception after a certificate warning
  // tap-through, so the page can load fine while the service worker is refused.
  // Registration failure here means the Larmor CA is not installed as a user CA.
  function registerServiceWorker() {
    if (!("serviceWorker" in navigator)) {
      ctx.swReady = Promise.reject(new Error("no service worker support"));
      ctx.swReady.catch(function () {});
      return;
    }
    ctx.swReady = navigator.serviceWorker.register("/sw.js");
    ctx.swReady.catch(function () {
      banner("This page is not on a trusted certificate, so alerts cannot work. " +
             "Install the Larmor root CA as a user CA in Android settings, then reload.");
    });
  }

  function token() {
    var m = /[#&]t=([^&]+)/.exec(location.hash);
    if (m) {
      try { localStorage.setItem("larmor_token", m[1]); } catch (e) {}
      history.replaceState(null, "", location.pathname + location.search);
      return m[1];
    }
    try { return localStorage.getItem("larmor_token") || ""; } catch (e) { return ""; }
  }

  function connect() {
    // Agent A: reconnect with backoff and on visibilitychange belongs here.
    ws = new WebSocket("wss://" + location.host + "/ws");
    ws.binaryType = "arraybuffer";
    ws.onopen = function () { ws.send(C.msg(C.C_HELLO, { token: token() })); };
    ws.onmessage = function (ev) {
      if (typeof ev.data !== "string") {
        binaryHandlers.forEach(function (fn) { fn(ev.data); });
        return;
      }
      var msg = JSON.parse(ev.data);
      (handlers[msg.type] || []).forEach(function (fn) { fn(msg); });
    };
  }

  window.LarmorApp = {
    register: function (name, mod) { modules[name] = mod; },
    start: function () {
      registerServiceWorker();
      Object.keys(modules).forEach(function (n) { modules[n].init(ctx); });
      connect();
    }
  };
})();
