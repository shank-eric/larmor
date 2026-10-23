// Service worker. Agent C fills this file.
// Done when: it shows push notifications (payload tag and url), and notificationclick
// focuses an open page or opens "/?m=<msg_id>". Cache the app shell for off-LAN taps.
self.addEventListener("install", function () { self.skipWaiting(); });
self.addEventListener("activate", function (event) { event.waitUntil(self.clients.claim()); });
