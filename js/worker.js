// Background analysis thread: loads the models once, then analyzes each
// recording sent from the page. Runs entirely on the device.

import { loadDownbeatModel, downbeatActivations } from "./downbeat.js";
import { loadBarModels } from "./bars.js";
import { loadFeatureFilters } from "./features.js";
import { analyzeMeter, relativeKey } from "./analysis.js";
import { loadKeyModel, detectKey } from "./key.js";

const FILES = ["downbeat", "bars", "features", "key"];
let models = null;

async function fetchWithProgress(url, onBytes) {
  const res = await fetch(url);
  if (!res.ok) throw new Error("Couldn't download " + url + " (" + res.status + ")");
  if (!res.body || !res.body.getReader) { const b = await res.arrayBuffer(); onBytes(b.byteLength); return b; }
  const reader = res.body.getReader(), parts = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); n += value.length; onBytes(value.length);
  }
  const out = new Uint8Array(n);
  let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}

async function load() {
  if (models) return models;
  const base = new URL("../models/", import.meta.url);
  const idx = await Promise.all(FILES.map(f => fetch(new URL(f + ".json", base)).then(r => r.json())));
  let got = 0;
  const bins = [];
  for (const f of FILES) {
    bins.push(await fetchWithProgress(new URL(f + ".bin", base), b => { got += b; postMessage({ type: "loading", bytes: got }); }));
  }
  models = {
    downbeat: loadDownbeatModel(idx[0], bins[0]), bars: loadBarModels(idx[1], bins[1]),
    filters: loadFeatureFilters(idx[2], bins[2]), key: loadKeyModel(idx[3], bins[3]),
  };
  return models;
}

onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === "load") { await load(); postMessage({ type: "ready" }); return; }
    if (msg.type === "analyze") {
      const m = await load();
      const y = msg.audio;                                   // Float32Array @ 44100 Hz
      let peak = 0; for (let i = 0; i < y.length; i++) peak = Math.max(peak, Math.abs(y[i]));
      if (peak < 1e-4) { postMessage({ type: "result", id: msg.id, result: { time_signature: null, note: "That recording was silent. Is the microphone allowed?" } }); return; }
      for (let i = 0; i < y.length; i++) y[i] = y[i] / peak * 0.9;   // same normalisation as meter.py
      const t0 = performance.now();
      postMessage({ type: "progress", stage: "Finding the beat", fraction: 0 });
      const act = downbeatActivations(y, m.downbeat, f => postMessage({ type: "progress", stage: "Finding the beat", fraction: 0.7 * f }));
      postMessage({ type: "progress", stage: "Counting bars", fraction: 0.72 });
      const result = analyzeMeter(y, act, m.bars, m.filters, null);
      postMessage({ type: "progress", stage: "Finding the key", fraction: 0.9 });
      const k = detectKey(y, m.key);
      Object.assign(result, { key: k.key, key_confidence: k.p, key_runner_up: k.key2,
                              key_runner_up_confidence: k.p2, relative_key: relativeKey(k.key) });
      result.analysis_ms = Math.round(performance.now() - t0);
      postMessage({ type: "result", id: msg.id, result });
    }
  } catch (err) {
    postMessage({ type: "error", id: msg.id, message: String(err && err.message || err) });
  }
};
