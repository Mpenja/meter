// Meter analysis: a line-for-line JavaScript port of analyze() in
// python/meter.py. Takes the beat/downbeat activations, the bar-tracking
// models and the spectral features, and returns the feel family, time
// signature, tempo and (if a key detector is given) key.

import { scoreBarLengths, decodeBeats } from "./bars.js";
import { accentFeatures } from "./features.js";

export const FPS = 100, SR = 44100;
const CONF_SHARPNESS = 2.0;
const PRIOR = { 2: -0.15, 3: 0.0, 4: 0.0, 5: -0.35, 6: -0.25, 7: -0.35 };
const FAST_BEAT_BPM = 175;

export const FAMILY = {
  "2/4": "simple duple", "4/4": "simple duple", "2/2": "simple duple",
  "3/4": "simple triple", "3/8": "simple triple", "6/4": "simple triple",
  "6/8": "compound duple", "12/8": "compound duple",
  "9/8": "compound triple",
  "5/4": "odd 5", "5/8": "odd 5",
  "7/4": "odd 7", "7/8": "odd 7",
};
export const FAMILY_LABEL = {
  "simple duple": "Straight 2 or 4 (4/4, 2/4, 2/2)",
  "simple triple": "Waltz 1-2-3 (3/4)",
  "compound duple": "Beats in threes, counted in 2s or 4s (6/8, 12/8)",
  "compound triple": "Slip-jig: three beats, each in threes (9/8)",
  "odd 5": "Five beats per bar (5/4, 5/8)",
  "odd 7": "Seven beats per bar (7/4, 7/8)",
};
export const familyOf = s => FAMILY[s] || "other";

// ---------------------------------------------------------------- helpers
// Python's round(): halves go to the nearest even integer.
function pyRound(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}
const mean = a => { let s = 0; for (const v of a) s += v; return s / a.length; };
function median(a) {
  const s = Float64Array.from(a).sort(), n = s.length;
  return n % 2 ? s[(n - 1) >> 1] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}
const diff = a => { const d = []; for (let i = 1; i < a.length; i++) d.push(a[i] - a[i - 1]); return d; };
const sigmoid = x => 1 / (1 + Math.exp(-x));
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

function peak(env, t, w = 2) {
  const i = pyRound(t * FPS), lo = Math.max(i - w, 0), hi = Math.min(i + w + 1, env.length);
  if (hi <= lo) return 0;
  let m = -Infinity;
  for (let j = lo; j < hi; j++) if (env[j] > m) m = env[j];
  return m;
}

// ---------------------------------------------------------------- pulses
function pulseGrid(env, beatTimes) {
  const beatE = [], halfE = [], thirdE = [];
  for (let i = 0; i + 1 < beatTimes.length; i++) {
    const t0 = beatTimes[i], d = beatTimes[i + 1] - t0;
    beatE.push(peak(env, t0));
    halfE.push(peak(env, t0 + d / 2));
    thirdE.push(0.5 * (peak(env, t0 + d / 3) + peak(env, t0 + 2 * d / 3)));
  }
  const floor = mean(beatE) * 0.15 + 1e-6;
  const b = mean(beatE) + floor, h = mean(halfE) + floor, th = mean(thirdE) + floor;
  const period = median(diff(beatTimes));
  let k;
  if (Math.max(h, th) / b < 0.3 || period < 0.25) k = 1;
  else k = th > 1.15 * h ? 3 : 2;
  const pulses = [];
  for (let i = 0; i + 1 < beatTimes.length; i++) {
    const t0 = beatTimes[i], t1 = beatTimes[i + 1];
    for (let j = 0; j < k; j++) pulses.push(t0 + (t1 - t0) * j / k);
  }
  pulses.push(beatTimes[beatTimes.length - 1]);
  return { pulses, k, ratio: th / h };
}

function zscore(x) {
  const m = mean(x);
  let v = 0; for (const a of x) v += (a - m) * (a - m);
  const sd = Math.sqrt(v / x.length);
  return x.map(a => (a - m) / (sd + 1e-9));
}

function pulseAccents(feats, pulses) {
  const { onset, bass, chroma } = feats, n = feats.frames;
  const aOn = [], aBass = [], aHarm = [];
  const w = Math.trunc(Math.max(0.12, pulses.length > 1 ? pulses[1] - pulses[0] : 0.2) * FPS * 2);
  for (const t of pulses) {
    aOn.push(peak(onset, t)); aBass.push(peak(bass, t));
    const f = pyRound(t * FPS);
    const pre0 = Math.max(f - w, 0), pre1 = Math.min(f, n), post0 = Math.min(f, n), post1 = Math.min(f + w, n);
    if (pre1 > pre0 && post1 > post0) {
      const u = new Float64Array(12), v = new Float64Array(12);
      for (let j = pre0; j < pre1; j++) for (let c = 0; c < 12; c++) u[c] += chroma[j * 12 + c];
      for (let j = post0; j < post1; j++) for (let c = 0; c < 12; c++) v[c] += chroma[j * 12 + c];
      let dot = 0, nu = 0, nv = 0;
      for (let c = 0; c < 12; c++) {
        u[c] /= pre1 - pre0; v[c] /= post1 - post0;
        dot += u[c] * v[c]; nu += u[c] * u[c]; nv += v[c] * v[c];
      }
      aHarm.push(1 - dot / (Math.sqrt(nu) * Math.sqrt(nv) + 1e-9));
    } else aHarm.push(0);
  }
  const zo = zscore(aOn), zb = zscore(aBass), zh = zscore(aHarm);
  return zo.map((v, i) => v + zb[i] + 1.5 * zh[i]);
}

// {N: {score, phase, prof}} for bar lengths of N pulses.
function barLengthInPulses(acc, nMin = 2, nMax = 16) {
  const out = new Map();
  for (let N = nMin; N <= nMax; N++) {
    const bars = Math.floor(acc.length / N);
    if (bars < 3) continue;
    let best = null;
    for (let phase = 0; phase < N; phase++) {
      let len = Math.min(bars * N, acc.length - phase);
      if (len < bars * N) len = Math.min((bars - 1) * N, acc.length - phase);
      const rows = len / N, prof = new Float64Array(N);
      for (let r = 0; r < rows; r++) for (let j = 0; j < N; j++) prof[j] += acc[phase + r * N + j];
      for (let j = 0; j < N; j++) prof[j] /= rows;
      let rest = 0; for (let j = 1; j < N; j++) rest += prof[j];
      const s = prof[0] - rest / (N - 1);
      if (best === null || s > best.score) best = { score: s, phase, prof };
    }
    out.set(N, best);
  }
  return out;
}

function grouping(prof) {
  const N = prof.length, two = [], three = [];
  for (let i = 1; i < N; i++) {
    if (i % 2 === 0 && i % 3 !== 0) two.push(i);
    if (i % 3 === 0 && i % 2 !== 0) three.push(i);
  }
  if (!two.length || !three.length) return { grp: null, margin: 0 };
  const d = mean(three.map(i => prof[i])) - mean(two.map(i => prof[i]));
  return { grp: d > 0 ? 3 : 2, margin: d };
}

function nameEighths(N, group) {
  if (N === 9) return "9/8";
  if (N === 6 || N === 12) return group === 3 ? (N === 6 ? "6/8" : "12/8") : "3/4";
  if ([2, 4, 8, 16].includes(N)) return N <= 4 ? "2/4" : "4/4";
  return N + "/8";
}

function groupedNames(N, nscores, w) {
  const { grp, margin } = grouping(nscores.get(N).prof);
  const c = sigmoid(2.5 * Math.abs(margin));
  return [[nameEighths(N, grp), w * c], [nameEighths(N, 5 - grp), w * (1 - c)]];
}

function refineFamily(b, k, fast, nscores) {
  const eighths = k >= 2 || fast;
  if (!eighths) return [[b === 6 ? "6/8" : b + "/4", 1.0]];
  const s = N => nscores.has(N) ? nscores.get(N).score : -Infinity;
  let N0 = b * k;
  if (N0 > 12) N0 = Math.floor(N0 / 2);
  if (fast && N0 <= 3) {
    const base = Math.max(s(N0), 1e-6);
    const weights = [["q", N0, 1.0]];
    for (const m of [2, 3]) weights.push(["e", m * N0, 2.0 * sigmoid((s(m * N0) / base - 1.2) * 10)]);
    const total = weights.reduce((a, x) => a + x[2], 0), out = [];
    for (const [kind, N, w0] of weights) {
      const w = w0 / total;
      if (w < 0.01) continue;
      if (kind === "q") out.push([b + "/4", w]);
      else if ((N === 6 || N === 12) && nscores.has(N)) out.push(...groupedNames(N, nscores, w));
      else out.push([nameEighths(N, null), w]);
    }
    return out;
  }
  const weights = [[N0, 1.0]];
  const base = Math.max(s(N0), 1e-6);
  if ((N0 * 3) % 2 === 0 && (N0 * 3) / 2 <= 12) weights.push([(N0 * 3) / 2, 2.0 * sigmoid((s((N0 * 3) / 2) / base - 1.25) * 10)]);
  if (2 * N0 <= 12) {
    const w2 = 2.0 * sigmoid((s(2 * N0) / base - 1.4) * 10), i = weights.findIndex(x => x[0] === 2 * N0);
    if (i >= 0) weights[i][1] = w2; else weights.push([2 * N0, w2]);   // same key overwrites, as in a dict
  }
  const total = weights.reduce((a, x) => a + x[1], 0), out = [];
  for (const [N, w0] of weights) {
    const w = w0 / total;
    if (w < 0.01) continue;
    if ((N === 6 || N === 12) && nscores.has(N)) out.push(...groupedNames(N, nscores, w));
    else out.push([nameEighths(N, null), w]);
  }
  return out;
}

function nameMeter(b, compound, bpm) {
  if (compound && [2, 3, 4].includes(b)) return { 2: "6/8", 3: "9/8", 4: "12/8" }[b];
  if (b === 6) return "6/8";
  if (b === 5 || b === 7) return bpm >= 180 ? b + "/8" : b + "/4";
  return b + "/4";
}

function phrasing6vs12(acc, pulses, eighthsArePulses, beatPeriod) {
  const eighth = eighthsArePulses && pulses.length > 2 ? median(diff(pulses)) : beatPeriod / 3;
  const dotted = 60 / (3 * eighth);
  const cues = { dotted_quarter_bpm: dotted, tempo: clip((72 - dotted) / 12, -2.5, 2.5) };
  let logit = cues.tempo;
  if (eighthsArePulses) {
    const sc = barLengthInPulses(acc, 6, 12);
    if (sc.has(6) && sc.has(12)) {
      const s6 = sc.get(6).score, s12 = sc.get(12).score, prof = sc.get(12).prof;
      cues.bar = clip(2 * (s12 - s6) / (Math.abs(s6) + Math.abs(s12) + 1e-6), -1.5, 1.5);
      cues.backbeat = clip(0.5 * (0.5 * (prof[3] + prof[9]) - prof[6]), -1.5, 1.5);
      logit += cues.bar + cues.backbeat;
    }
  }
  return { p12: sigmoid(logit), cues };
}

export function relativeKey(key) {
  const names = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
  const alias = { "C#": "Db", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb" };
  const [tonic, mode] = key.split(" ");
  const i = names.indexOf(alias[tonic] || tonic);
  return mode === "minor" ? names[(i + 3) % 12] + " major" : names[(i + 9) % 12] + " minor";
}

// ---------------------------------------------------------------- main
// y: mono Float32Array at 44100 Hz, peak-normalised to 0.9.
// act: { beat, downbeat } from downbeatActivations().
// barModels, filters: loaded models. keyResult: optional {key, p, key2, p2}.
export function analyzeMeter(y, act, barModels, filters, keyResult) {
  const seconds = y.length / SR;
  const scores = scoreBarLengths(act, barModels);
  const bars = Object.keys(scores).map(Number).sort((a, b) => a - b);
  if (!bars.length) return { time_signature: null, confidence: 0, note: "No steady beat found." };
  const raw = bars.map(b => scores[b]), mx = Math.max(...raw);
  const z = bars.map((b, i) => (raw[i] - mx) / seconds * CONF_SHARPNESS + PRIOR[b]);
  const zm = Math.max(...z), e = z.map(v => Math.exp(v - zm)), es = e.reduce((a, v) => a + v, 0);
  const probs = new Map(bars.map((b, i) => [b, e[i] / es]));
  let bestB = bars[0];
  for (const [b, p] of probs) if (p > probs.get(bestB)) bestB = b;

  const beats = decodeBeats(act, barModels, bestB);
  const beatTimes = beats.map(x => x[0]);
  if (beatTimes.length < 4) return { time_signature: null, confidence: 0, note: "Too few beats detected." };
  const beatPeriod = median(diff(beatTimes)), bpm = 60 / beatPeriod;

  const feats = accentFeatures(y, filters);
  const { pulses, k, ratio } = pulseGrid(feats.env, beatTimes);
  const fast = k === 1 && bpm >= FAST_BEAT_BPM;
  const acc = pulseAccents(feats, pulses);
  const nscores = barLengthInPulses(acc);

  const sigProbs = new Map();
  for (const [b, p] of probs) {
    const alts = (b === 5 || b === 7) ? [[nameMeter(b, false, bpm), 1.0]] : refineFamily(b, k, fast, nscores);
    for (const [name, share] of alts) sigProbs.set(name, (sigProbs.get(name) || 0) + p * share);
  }
  const famProbs = new Map();
  for (const [s, p] of sigProbs) famProbs.set(familyOf(s), (famProbs.get(familyOf(s)) || 0) + p);
  const famRanked = [...famProbs.entries()].sort((a, b) => b[1] - a[1]);
  const [feel, feelP] = famRanked[0];
  const [feel2, feel2P] = famRanked[1] || [null, 0];

  let inFam = new Map([...sigProbs].filter(([s]) => familyOf(s) === feel).map(([s, p]) => [s, p / feelP]));
  let phrasingCues = null;
  const eighthsArePulses = k >= 2 || fast || bestB === 6;
  if (feel === "compound duple") {
    const r = phrasing6vs12(acc, pulses, eighthsArePulses, beatPeriod);
    phrasingCues = r.cues;
    inFam = new Map([["12/8", r.p12], ["6/8", 1 - r.p12]]);
  } else if (feel === "simple duple") {
    const p24 = inFam.get("2/4") || 0;
    inFam = p24 > 0.75 ? new Map([["2/4", p24], ["4/4", 1 - p24]])
                       : new Map([["4/4", Math.max(1 - p24, 0.5)], ["2/4", Math.min(p24, 0.5)]]);
  }
  let exact = null, exactP = -Infinity;
  for (const [s, p] of inFam) if (p > exactP) { exact = s; exactP = p; }
  const alt = [...inFam.entries()].sort((a, b) => b[1] - a[1]).map(x => x[0]).filter(s => s !== exact);

  let tapBpm;
  if (feel.startsWith("compound")) {
    const eighth = eighthsArePulses && pulses.length > 2 ? median(diff(pulses)) : beatPeriod / 3;
    tapBpm = 60 / (3 * eighth);
  } else tapBpm = bpm;

  const out = {
    feel, feel_label: FAMILY_LABEL[feel] || feel, feel_confidence: feelP,
    feel_runner_up: feel2, feel_runner_up_label: feel2 ? (FAMILY_LABEL[feel2] || feel2) : null,
    feel_runner_up_confidence: feel2P,
    time_signature: exact, phrasing_confidence: exactP, phrasing_alternative: alt[0] || null,
    phrasing_cues: phrasingCues, confidence: feelP * exactP,
    signature_probabilities: Object.fromEntries([...sigProbs.entries()].sort((a, b) => b[1] - a[1])),
    beats_per_bar: bestB, pulses_per_beat: k, subdivision_ratio: ratio,
    beat_tempo_bpm: bpm, bpm: tapBpm, bpm_alternatives: [tapBpm / 2, tapBpm * 2],
    bar_length_probabilities: Object.fromEntries(probs),
    first_downbeats_s: beats.filter(x => x[1] === 1).slice(0, 8).map(x => x[0]),
    seconds_analyzed: seconds,
  };
  if (keyResult) Object.assign(out, {
    key: keyResult.key, key_confidence: keyResult.p, key_runner_up: keyResult.key2,
    key_runner_up_confidence: keyResult.p2, relative_key: relativeKey(keyResult.key),
  });
  return out;
}
