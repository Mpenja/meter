import fs from "fs";
import { loadDownbeatModel, downbeatActivations } from "/home/claude/meter-web/js/downbeat.js";
import { loadBarModels } from "/home/claude/meter-web/js/bars.js";
import { loadFeatureFilters } from "/home/claude/meter-web/js/features.js";
import { analyzeMeter } from "/home/claude/meter-web/js/analysis.js";
const M = "/home/claude/meter-web/models/";
const ab = p => { const b = fs.readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const db = loadDownbeatModel(JSON.parse(fs.readFileSync(M + "downbeat.json")), ab(M + "downbeat.bin"));
const bars = loadBarModels(JSON.parse(fs.readFileSync(M + "bars.json")), ab(M + "bars.bin"));
const filt = loadFeatureFilters(JSON.parse(fs.readFileSync(M + "features.json")), ab(M + "features.bin"));
const names = JSON.parse(fs.readFileSync("/tmp/ref/real/names.json")), out = {};
names.forEach((name, i) => {
  const y = new Float32Array(ab(`/tmp/ref/real/${String(i).padStart(2, "0")}.f32`));
  const t0 = Date.now(); const act = downbeatActivations(y, db); const r = analyzeMeter(y, act, bars, filt);
  r.ms = Date.now() - t0; out[name] = r;
  console.log(name.slice(0, 36).padEnd(36), r.time_signature, (r.feel_confidence * 100).toFixed(1) + "%", Math.round(r.bpm), "BPM", (r.ms / 1000).toFixed(1) + "s");
});
fs.writeFileSync("/tmp/ref/real/js_results.json", JSON.stringify(out));
