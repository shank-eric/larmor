// Alerts: the "Turn on alerts" button, push permission, the subscription, and the page's
// visible / hidden state for the bridge's gate. Needs LarmorApp (app.js) and ctx.swReady.
(function () {
  "use strict";
  var C = window.LarmorContracts;

  function keyBytes(text) {
    var padded = text + "=".repeat((4 - (text.length % 4)) % 4);
    var raw = atob(padded.replace(/-/g, "+").replace(/_/g, "/"));
    var out = new Uint8Array(raw.length);
    for (var i = 0; i < raw.length; i++) { out[i] = raw.charCodeAt(i); }
    return out;
  }

  LarmorApp.register("notify", {
    init: function (ctx) {
      var el = ctx.region("notify");
      var status = document.createElement("p");
      var button = document.createElement("button");
      button.type = "button";
      button.textContent = "Turn on alerts";
      button.style.cssText = "font: inherit; padding: 10px 16px; border-radius: 8px; border: 0; background: #2b6; color: #111;";
      el.textContent = "";
      el.appendChild(status);
      el.appendChild(button);

      function show(text, canTap) {
        status.textContent = text;
        button.style.display = canTap ? "" : "none";
      }

      function sendVisible() {
        ctx.send(C.C_VISIBLE, { on: document.visibilityState === "visible" });
      }

      function sendSubscription(sub) {
        ctx.send(C.C_PUSH_SUB, { subscription: sub.toJSON() });
      }

      function sameKey(sub, key) {
        var current = sub.options && sub.options.applicationServerKey;
        if (!current) { return false; }
        var a = new Uint8Array(current);
        if (a.length !== key.length) { return false; }
        for (var i = 0; i < a.length; i++) {
          if (a[i] !== key[i]) { return false; }
        }
        return true;
      }

      // A subscription made with another key (an older bridge, or the spike on the same
      // origin) can't receive this bridge's pushes, so replace it.
      function subscribe(reg) {
        return fetch("/vapid").then(function (r) { return r.json(); }).then(function (v) {
          var key = keyBytes(v.key);
          return reg.pushManager.getSubscription().then(function (sub) {
            if (sub && sameKey(sub, key)) { return sub; }
            var cleared = sub ? sub.unsubscribe() : Promise.resolve(true);
            return cleared.then(function () {
              return reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: key });
            });
          });
        });
      }

      function turnOn() {
        button.disabled = true;
        Notification.requestPermission().then(function (permission) {
          if (permission !== "granted") {
            show("Alerts are blocked. Allow notifications for this site in Chrome's site settings.", false);
            return null;
          }
          return ctx.swReady.then(subscribe).then(function (sub) {
            sendSubscription(sub);
            show("Alerts are on", false);
          });
        }).catch(function () {
          show("Alerts could not be turned on. If a banner above mentions a certificate, fix that first.", true);
        }).then(function () { button.disabled = false; });
      }

      // Called on every (re)connect: tell the bridge about the page, and re-send the
      // subscription so the bridge recovers if its copy was lost. subscribe() also replaces
      // a subscription made with another key, which the bridge's pushes can't reach.
      function onConnect() {
        sendVisible();
        if (!("Notification" in window) || Notification.permission !== "granted" || !ctx.swReady) { return; }
        ctx.swReady.then(subscribe)
          .then(function (sub) { if (sub) { sendSubscription(sub); } })
          .catch(function () {});
      }

      if (!("Notification" in window) || !("PushManager" in window)) {
        show("This browser cannot show alerts.", false);
      } else if (Notification.permission === "denied") {
        show("Alerts are blocked. Allow notifications for this site in Chrome's site settings.", false);
      } else if (Notification.permission === "granted") {
        show("Alerts are on", false);
      } else {
        show("Alerts are off", true);
      }

      button.addEventListener("click", turnOn);
      document.addEventListener("visibilitychange", sendVisible);
      window.addEventListener("pagehide", function () { ctx.send(C.C_VISIBLE, { on: false }); });
      ctx.onConnection(function (on) { if (on) { onConnect(); } });

      // A tap on a notification focuses this page. Tell the other modules which message it was.
      if ("serviceWorker" in navigator) {
        navigator.serviceWorker.addEventListener("message", function (ev) {
          if (ev.data && ev.data.type === "larmor_open_message") {
            window.dispatchEvent(new CustomEvent("larmor:open_message", { detail: { msg_id: ev.data.msg_id } }));
          }
        });
      }
    }
  });
})();
