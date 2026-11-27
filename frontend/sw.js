// Minimal service worker so the app can be installed to the home screen.
// It does not cache: the companion needs the local server to work anyway.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", () => {});
