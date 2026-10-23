// Service worker: shows Web Push notifications and handles taps on them.
// The push payload is encrypted end to end. It carries {msg_id, project, kind, tag, rid, text?}.
// The visible text is generic. `text` is present only when the Mac has include_text on.
// `rid` goes back to the bridge once the notification is shown, so phone.log can show delivery.
self.addEventListener("install", function () { self.skipWaiting(); });
self.addEventListener("activate", function (event) { event.waitUntil(self.clients.claim()); });

var TITLES = {
  finished: "Claude finished",
  waiting: "Claude is waiting for you",
  speak: "Claude has something for you"
};

function readPayload(event) {
  if (!event.data) { return {}; }
  try { return event.data.json() || {}; } catch (e) { return {}; }
}

// Best effort: the receipt only gets through while the phone can reach the Mac.
function sendReceipt(rid) {
  if (!rid) { return Promise.resolve(); }
  return fetch("/push-receipt", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rid: rid })
  }).catch(function () {});
}

self.addEventListener("push", function (event) {
  var data = readPayload(event);
  var project = data.project ? " · " + data.project : "";
  var generic = data.kind === "finished" ? "Claude finished" : "Claude needs you";
  var body = data.text || (generic + project);
  var url = data.msg_id ? "/?m=" + encodeURIComponent(data.msg_id) : "/";
  event.waitUntil(self.registration.showNotification(TITLES[data.kind] || "Larmor", {
    body: body,
    tag: data.tag || "larmor",
    renotify: true,              // a replacement under the same tag still alerts
    data: { url: url, msg_id: data.msg_id || null }
  }).then(function () { return sendReceipt(data.rid); }));
});

// Tap: focus an open Larmor page and tell it which message was meant, or open /?m=<msg_id>.
// Navigating an open page would drop its socket, so a page that is already open is not reloaded.
self.addEventListener("notificationclick", function (event) {
  event.notification.close();
  var info = event.notification.data || {};
  var url = info.url || "/";
  event.waitUntil(self.clients.matchAll({ type: "window", includeUncontrolled: true }).then(function (windows) {
    for (var i = 0; i < windows.length; i++) {
      if (new URL(windows[i].url).origin === self.location.origin) {
        windows[i].postMessage({ type: "larmor_open_message", msg_id: info.msg_id });
        return windows[i].focus();
      }
    }
    return self.clients.openWindow(url);
  }));
});
