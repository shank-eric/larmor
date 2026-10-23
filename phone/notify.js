// Alerts. Agent C fills this file.
// Done when: a "Turn on alerts" button asks for notification permission, subscribes with
// the bridge's VAPID public key through ctx.swReady, and sends push_sub {subscription}.
// ctx.swReady also carries the trusted-cert check: app.js shows the install-the-CA banner
// when service worker registration fails.
(function () {
  "use strict";
  LarmorApp.register("notify", {
    init: function (ctx) {
      var el = ctx.region("notify");
      el.textContent = "Alerts are off (not built yet)";
    }
  });
})();
