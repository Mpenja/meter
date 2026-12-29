// Beat & downbeat activations: a JavaScript port of madmom's RNNDownBeatProcessor
// (Böck, Krebs & Widmer 2016). Same front-end and the same 8 trained BLSTM
// networks, loaded from models/downbeat.{json,bin}, which were exported from
// madmom by tools/export_downbeat_model.py.
//
// Input: mono Float32Array at 44100 Hz. Output: { beat, downbeat } activation
// arrays at 100 frames per second.

export const SR = 44100;
export const FPS = 100;

export function loadDownbeatModel(index, buffer) {
  const all = new Float32Array(buffer);
  const get = d => ({ data: all.subarray(d.offset, d.offset + d.shape.reduce((a, b) => a * b, 1)), shape: d.shape });
  const frontend = index.frontend.map(f => ({
    frameSize: f.frame_size, hop: f.hop, numBins: f.num_fft_bins, diffFrames: f.diff_frames,
    window: get(f.window).data, filterbank: get(f.filterbank),
  }));
  const nets = index.nets.map(n => ({
    lstm: n.lstm.map(layer => {
      const side = s => Object.fromEntries(Object.entries(s).map(([g, w]) =>
        [g, { W: get(w.W), R: get(w.R), b: get(w.b).data, p: w.p ? get(w.p).data : null }]));
      return { fwd: side(layer.fwd), bwd: side(layer.bwd) };
    }),
    out: { W: get(n.out.W), b: get(n.out.b).data },
  }));
  return { frontend, nets };
}

// ---------------------------------------------------------------- FFT
const fftCache = new Map();
function fftPlan(n) {
  if (fftCache.has(n)) return fftCache.get(n);
  const levels = Math.log2(n);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < levels; b++) r |= ((i >> b) & 1) << (levels - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = -Math.sin(2 * Math.PI * i / n); }
  const plan = { n, rev, cos, sin, re: new Float64Array(n), im: new Float64Array(n) };
  fftCache.set(n, plan);
  return plan;
}

// In-place iterative radix-2 FFT of a real frame; returns magnitudes of bins 0..numBins-1.
export function magnitudeSpectrum(frame, numBins, out) {
  const n = frame.length, p = fftPlan(n), re = p.re, im = p.im;
  for (let i = 0; i < n; i++) { re[p.rev[i]] = frame[i]; im[p.rev[i]] = 0; }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1, step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < half; k++) {
        const c = p.cos[k * step], s = p.sin[k * step];
        const a = start + k, b = a + half;
        const tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
  for (let k = 0; k < numBins; k++) out[k] = Math.hypot(re[k], im[k]);
  return out;
}

// ---------------------------------------------------------------- features
// For each resolution: framed signal (window centred on round(i*441)), STFT
// magnitude, logarithmic filterbank, log10(1 + x), positive temporal
// difference; then [spec, diff] per resolution, resolutions side by side.
export function downbeatFeatures(signal, model) {
  const numFrames = Math.ceil(signal.length / 441);
  const parts = [];
  for (const f of model.frontend) {
    const { frameSize, numBins, window, filterbank, diffFrames } = f;
    const bands = filterbank.shape[1], fb = filterbank.data;
    const spec = new Float32Array(numFrames * bands);
    const frame = new Float64Array(frameSize), mag = new Float64Array(numBins);
    for (let i = 0; i < numFrames; i++) {
      const ref = Math.floor(i * f.hop), start = ref - (frameSize >> 1);
      for (let j = 0; j < frameSize; j++) {
        const s = start + j;
        frame[j] = (s >= 0 && s < signal.length ? signal[s] : 0) * window[j];
      }
      magnitudeSpectrum(frame, numBins, mag);
      const row = i * bands;
      for (let k = 0; k < numBins; k++) {
        const m = mag[k];
        if (m === 0) continue;
        const fr = k * bands;
        for (let b = 0; b < bands; b++) spec[row + b] += m * fb[fr + b];
      }
      for (let b = 0; b < bands; b++) spec[row + b] = Math.log10(spec[row + b] + 1);
    }
    const diff = new Float32Array(numFrames * bands);
    for (let i = diffFrames; i < numFrames; i++)
      for (let b = 0; b < bands; b++) {
        const d = spec[i * bands + b] - spec[(i - diffFrames) * bands + b];
        diff[i * bands + b] = d > 0 ? d : 0;
      }
    parts.push([spec, bands], [diff, bands]);
  }
  const width = parts.reduce((a, [, w]) => a + w, 0);
  const feats = new Float32Array(numFrames * width);
  let col = 0;
  for (const [arr, w] of parts) {
    for (let i = 0; i < numFrames; i++) feats.set(arr.subarray(i * w, (i + 1) * w), i * width + col);
    col += w;
  }
  return { data: feats, frames: numFrames, width };
}

// ---------------------------------------------------------------- networks
const sigmoid = x => 1 / (1 + Math.exp(-x));

// x: Float32Array (T x I) row-major. Returns Float32Array (T x H).
function project(x, T, I, W, b) {
  const H = W.shape[1], w = W.data, out = new Float32Array(T * H);
  for (let t = 0; t < T; t++) {
    const xo = t * I, oo = t * H;
    for (let h = 0; h < H; h++) out[oo + h] = b[h];
    for (let i = 0; i < I; i++) {
      const v = x[xo + i];
      if (v === 0) continue;
      const wo = i * H;
      for (let h = 0; h < H; h++) out[oo + h] += v * w[wo + h];
    }
  }
  return out;
}

// One LSTM direction with peephole connections, matching madmom's LSTMLayer.
function lstm(x, T, I, g, reverse) {
  const H = g.cell.b.length;
  const pi = project(x, T, I, g.input_gate.W, g.input_gate.b);
  const pf = project(x, T, I, g.forget_gate.W, g.forget_gate.b);
  const pc = project(x, T, I, g.cell.W, g.cell.b);
  const po = project(x, T, I, g.output_gate.W, g.output_gate.b);
  const Ri = g.input_gate.R.data, Rf = g.forget_gate.R.data, Rc = g.cell.R.data, Ro = g.output_gate.R.data;
  const Pi = g.input_gate.p, Pf = g.forget_gate.p, Po = g.output_gate.p;
  const out = new Float32Array(T * H);
  let prev = new Float64Array(H), state = new Float64Array(H);
  const ig = new Float64Array(H), fg = new Float64Array(H), cc = new Float64Array(H), og = new Float64Array(H);
  for (let s = 0; s < T; s++) {
    const t = reverse ? T - 1 - s : s, o = t * H;
    for (let h = 0; h < H; h++) { ig[h] = pi[o + h] + state[h] * Pi[h]; fg[h] = pf[o + h] + state[h] * Pf[h]; cc[h] = pc[o + h]; og[h] = po[o + h]; }
    for (let j = 0; j < H; j++) {
      const v = prev[j];
      if (v === 0) continue;
      const r = j * H;
      for (let h = 0; h < H; h++) { ig[h] += v * Ri[r + h]; fg[h] += v * Rf[r + h]; cc[h] += v * Rc[r + h]; og[h] += v * Ro[r + h]; }
    }
    for (let h = 0; h < H; h++) state[h] = Math.tanh(cc[h]) * sigmoid(ig[h]) + state[h] * sigmoid(fg[h]);
    const next = new Float64Array(H);
    for (let h = 0; h < H; h++) {
      const ogv = sigmoid(og[h] + state[h] * Po[h]);
      next[h] = Math.tanh(state[h]) * ogv;
      out[o + h] = next[h];
    }
    prev = next;
  }
  return out;
}

function runNet(net, feats) {
  let x = feats.data, T = feats.frames, I = feats.width;
  for (const layer of net.lstm) {
    const f = lstm(x, T, I, layer.fwd, false), b = lstm(x, T, I, layer.bwd, true);
    const H = f.length / T, y = new Float32Array(T * 2 * H);
    for (let t = 0; t < T; t++) { y.set(f.subarray(t * H, (t + 1) * H), t * 2 * H); y.set(b.subarray(t * H, (t + 1) * H), t * 2 * H + H); }
    x = y; I = 2 * H;
  }
  const z = project(x, T, I, net.out.W, net.out.b), K = net.out.b.length;
  for (let t = 0; t < T; t++) {           // softmax
    let m = -Infinity, s = 0;
    for (let k = 0; k < K; k++) m = Math.max(m, z[t * K + k]);
    for (let k = 0; k < K; k++) { z[t * K + k] = Math.exp(z[t * K + k] - m); s += z[t * K + k]; }
    for (let k = 0; k < K; k++) z[t * K + k] /= s;
  }
  return z;
}

// Average the 8 networks; return beat and downbeat activations (non-beat dropped).
export function downbeatActivations(signal, model, onProgress) {
  const feats = downbeatFeatures(signal, model);
  const T = feats.frames, sum = new Float64Array(T * 3);
  model.nets.forEach((net, i) => {
    const z = runNet(net, feats);
    for (let j = 0; j < z.length; j++) sum[j] += z[j];
    if (onProgress) onProgress((i + 1) / model.nets.length);
  });
  const n = model.nets.length, beat = new Float32Array(T), downbeat = new Float32Array(T);
  for (let t = 0; t < T; t++) { beat[t] = sum[t * 3 + 1] / n; downbeat[t] = sum[t * 3 + 2] / n; }
  return { beat, downbeat, frames: T, features: feats };
}
