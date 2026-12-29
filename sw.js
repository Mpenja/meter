// Offline cache: the app and its models are stored on the phone after the
// first visit, so Meter opens instantly and works without a connection.
// VERSION is set by tools/release.py; a new VERSION makes phones download the
// update in the background, and it takes over when the user taps "Restart to
// update" in Settings (or next time the app is fully closed and reopened).
const VERSION = "meter-1.1.0";
const FILES = [
  "./", "index.html", "manifest.webmanifest", "version.json",
  "icons/icon-180.png", "icons/icon-192.png", "icons/icon-512.png",
  "js/app.js", "js/worker.js", "js/store.js", "js/zip.js", "js/downbeat.js", "js/bars.js",
  "js/features.js", "js/analysis.js", "js/key.js",
  "models/downbeat.json", "models/downbeat.bin", "models/bars.json", "models/bars.bin",
  "models/features.json", "models/features.bin", "models/key.json", "models/key.bin",
];
self.addEventListener("install", e => {
  // cache: "reload" so the new version is fetched fresh, not from the HTTP cache
  e.waitUntil(caches.open(VERSION)
    .then(c => c.addAll(FILES.map(f => new Request(f, { cache: "reload" }))))
    // The first release (cache "meter-v1") had no Settings panel to offer a
    // restart, so replace it straight away; later updates wait for the user.
    .then(() => caches.keys()).then(keys => { if (keys.includes("meter-v1")) self.skipWaiting(); }));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== VERSION).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("message", e => { if (e.data === "skipWaiting") self.skipWaiting(); });
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  const url = new URL(e.request.url);
  if (url.pathname.endsWith("/version.json")) {
    // always ask the network for the latest version number; fall back offline
    e.respondWith(fetch(e.request, { cache: "no-store" }).catch(() => caches.match(e.request, { ignoreSearch: true })));
    return;
  }
  e.respondWith(caches.match(e.request, { ignoreSearch: true }).then(hit => hit || fetch(e.request)));
});
