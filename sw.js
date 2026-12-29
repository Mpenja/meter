// Offline cache: the app and its models are stored on the phone after the
// first visit, so Meter opens instantly and works without a connection.
// Bump VERSION whenever any file changes so phones pick up the update.
const VERSION = "meter-v1";
const FILES = [
  "./", "index.html", "manifest.webmanifest", "icons/icon-180.png", "icons/icon-192.png", "icons/icon-512.png",
  "js/app.js", "js/worker.js", "js/store.js", "js/zip.js", "js/downbeat.js", "js/bars.js",
  "js/features.js", "js/analysis.js", "js/key.js",
  "models/downbeat.json", "models/downbeat.bin", "models/bars.json", "models/bars.bin",
  "models/features.json", "models/features.bin", "models/key.json", "models/key.bin",
];
self.addEventListener("install", e => {
  e.waitUntil(caches.open(VERSION).then(c => c.addAll(FILES)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== VERSION).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  e.respondWith(caches.match(e.request, { ignoreSearch: true }).then(hit => hit || fetch(e.request)));
});
