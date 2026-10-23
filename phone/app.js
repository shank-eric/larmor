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
  var connected = false;          // true once the socket is open
  var connectionHandlers = [];
  var retryMs = 500;              // reconnect backoff: 0.5 s doubling to 8 s
  var retryTimer = null;
  var hiddenAt = 0;
  var notPaired = false;          // the bridge refused our token: reconnecting will not help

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
    // fn(true|false) when the socket opens or goes away.
    onConnection: function (fn) { connectionHandlers.push(fn); },
    isConnected: function () { return connected && ws && ws.readyState === 1; },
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

  // The status line's connection dot.
  function showConnection(on) {
    var el = document.getElementById("conn");
    if (!el) { return; }
    el.textContent = on ? "connected" : "connecting…";
    el.classList.toggle("on", on);
  }

  function setConnected(on) {
    if (connected === on) { return; }
    connected = on;
    showConnection(on);
    connectionHandlers.forEach(function (fn) { fn(on); });
  }

  function scheduleReconnect() {
    if (retryTimer || notPaired) { return; }
    retryTimer = setTimeout(function () { retryTimer = null; connect(); }, retryMs);
    retryMs = Math.min(retryMs * 2, 8000);
  }

  // One socket at a time. A dead socket can look open after a long screen-off, so every
  // close or error schedules a reconnect, and coming back to a page that was hidden for a
  // while replaces the socket outright. hello {token} is re-sent on every open.
  function connect() {
    if (notPaired) { return; }
    if (ws) {
      var old = ws;
      ws = null;
      old.onopen = old.onmessage = old.onclose = old.onerror = null;
      try { old.close(); } catch (e) {}
    }
    var sock = new WebSocket("wss://" + location.host + "/ws");
    ws = sock;
    sock.binaryType = "arraybuffer";
    sock.onopen = function () {
      if (ws !== sock) { return; }
      retryMs = 500;
      sock.send(C.msg(C.C_HELLO, { token: token() }));
      setConnected(true);
    };
    sock.onmessage = function (ev) {
      if (ws !== sock) { return; }
      if (typeof ev.data !== "string") {
        binaryHandlers.forEach(function (fn) { fn(ev.data); });
        return;
      }
      var msg = JSON.parse(ev.data);
      if (msg.type === C.S_ERROR && msg.code === C.ERR_BAD_TOKEN) {
        notPaired = true;
        banner("This phone is not paired. Scan the pairing QR code on the Mac again.");
      }
      (handlers[msg.type] || []).forEach(function (fn) { fn(msg); });
    };
    function gone() {
      if (ws !== sock) { return; }
      setConnected(false);
      scheduleReconnect();
    }
    sock.onclose = gone;
    sock.onerror = gone;
  }

  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "hidden") {
      hiddenAt = Date.now();
      return;
    }
    var away = hiddenAt ? Date.now() - hiddenAt : 0;
    hiddenAt = 0;
    if (away > 10000 || !ws || ws.readyState > 1) {
      clearTimeout(retryTimer);
      retryTimer = null;
      retryMs = 500;
      setConnected(false);
      connect();
    }
  });

  window.LarmorApp = {
    register: function (name, mod) { modules[name] = mod; },
    start: function () {
      registerServiceWorker();
      Object.keys(modules).forEach(function (n) { modules[n].init(ctx); });
      connect();
    }
  };
})();
