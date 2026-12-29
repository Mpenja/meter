// Key detection: a JavaScript port of madmom's CNNKeyRecognitionProcessor
// (Korzeniowski & Widmer 2018). Model data exported by tools/export_key_model.py.

import { magnitudeSpectrum } from "./downbeat.js";

// madmom's key label order (key_prediction_to_label)
const KEY_LABELS = ["A major", "Bb major", "B major", "C major", "Db major", "D major",
  "Eb major", "E major", "F major", "F# major", "G major", "Ab major",
  "A minor", "Bb minor", "B minor", "C minor", "C# minor", "D minor",
  "D# minor", "E minor", "F minor", "F# minor", "G minor", "G# minor"];

export function loadKeyModel(index, buffer) {
  const all = new Float32Array(buffer);
  const get = d => ({ data: all.subarray(d.offset, d.offset + d.shape.reduce((a, b) => a * b, 1)), shape: d.shape });
  return {
    frameSize: index.frame_size, hop: index.hop, numBins: index.num_fft_bins,
    window: get(index.window).data, filterbank: get(index.filterbank), mul: index.log_mul, add: index.log_add,
    layers: index.layers.map(l => {
      if (l.type === "conv") return { type: "conv", W: get(l.W), b: get(l.b).data };
      if (l.type === "bn_elu") return { type: "bn_elu", mean: get(l.mean).data, scale: get(l.scale).data, beta: get(l.beta).data };
      return l;
    }),
  };
}

// Log-filtered spectrogram at 5 frames/s: T x F, row-major.
function keySpectrogram(y, m) {
  const T = Math.ceil(y.length / m.hop), F = m.filterbank.shape[1], fb = m.filterbank.data;
  const out = new Float32Array(T * F), frame = new Float64Array(m.frameSize), mag = new Float64Array(m.numBins);
  for (let i = 0; i < T; i++) {
    const start = Math.floor(i * m.hop) - (m.frameSize >> 1);
    for (let j = 0; j < m.frameSize; j++) {
      const s = start + j;
      frame[j] = (s >= 0 && s < y.length ? y[s] : 0) * m.window[j];
    }
    magnitudeSpectrum(frame, m.numBins, mag);
    const row = new Float64Array(F);
    for (let k = 0; k < m.numBins; k++) {
      const v = mag[k];
      if (v === 0) continue;
      for (let b = 0; b < F; b++) row[b] += v * fb[k * F + b];
    }
    for (let b = 0; b < F; b++) out[i * F + b] = Math.log10(m.mul * row[b] + m.add);
  }
  return { data: out, T, F, C: 1 };
}

// Tensors are { data, T, F, C } with data[(t * F + f) * C + c].
function pad(x, w) {
  const T = x.T + 2 * w, F = x.F + 2 * w, C = x.C, d = new Float32Array(T * F * C);
  for (let t = 0; t < x.T; t++)
    d.set(x.data.subarray(t * x.F * C, (t + 1) * x.F * C), ((t + w) * F + w) * C);
  return { data: d, T, F, C };
}

// 'valid' true convolution (kernel flipped), weights shape (Cin, Cout, kt, kf).
function conv(x, W, bias) {
  const [Cin, Cout, kt, kf] = W.shape, w = W.data;
  const T = x.T - kt + 1, F = x.F - kf + 1, out = new Float32Array(T * F * Cout);
  const b0 = bias.length === 1 ? bias[0] : null;
  for (let t = 0; t < T; t++) for (let f = 0; f < F; f++) {
    const o = (t * F + f) * Cout;
    for (let co = 0; co < Cout; co++) out[o + co] = b0 !== null ? b0 : bias[co];
    for (let a = 0; a < kt; a++) for (let bb = 0; bb < kf; bb++) {
      const xi = ((t + a) * x.F + (f + bb)) * Cin, ka = kt - 1 - a, kb = kf - 1 - bb;
      for (let ci = 0; ci < Cin; ci++) {
        const v = x.data[xi + ci];
        if (v === 0) continue;
        const wo = ((ci * Cout) * kt + ka) * kf + kb, step = kt * kf;
        for (let co = 0; co < Cout; co++) out[o + co] += v * w[wo + co * step];
      }
    }
  }
  return { data: out, T, F, C: Cout };
}

function bnElu(x, mean, scale, beta) {
  const C = x.C, d = x.data;
  for (let i = 0; i < d.length; i++) {
    const c = i % C, v = (d[i] - mean[c]) * scale[c] + beta[c];
    d[i] = v < 0 ? Math.exp(v) - 1 : v;
  }
  return x;
}

// 2x2 max pool, stride 2 (madmom: maximum_filter then [1::2, 1::2]).
function maxpool2(x) {
  const T = Math.floor(x.T / 2), F = Math.floor(x.F / 2), C = x.C, out = new Float32Array(T * F * C);
  for (let t = 0; t < T; t++) for (let f = 0; f < F; f++) for (let c = 0; c < C; c++) {
    let m = -Infinity;
    for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) m = Math.max(m, x.data[((2 * t + a) * x.F + 2 * f + b) * C + c]);
    out[(t * F + f) * C + c] = m;
  }
  return { data: out, T, F, C };
}

export function detectKey(y, m) {
  let x = keySpectrogram(y, m);
  let avg = null;
  for (const l of m.layers) {
    if (l.type === "pad") x = pad(x, l.width);
    else if (l.type === "conv") x = conv(x, l.W, l.b);
    else if (l.type === "bn_elu") x = bnElu(x, l.mean, l.scale, l.beta);
    else if (l.type === "maxpool2") x = maxpool2(x);
    else if (l.type === "average") {
      avg = new Float64Array(x.C);
      for (let i = 0; i < x.data.length; i++) avg[i % x.C] += x.data[i];
      for (let c = 0; c < x.C; c++) avg[c] /= x.T * x.F;
    }
  }
  const mx = Math.max(...avg), e = Array.from(avg, v => Math.exp(v - mx)), s = e.reduce((a, v) => a + v, 0);
  const p = e.map(v => v / s), order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]);
  return { key: KEY_LABELS[order[0]], p: p[order[0]], key2: KEY_LABELS[order[1]], p2: p[order[1]], probabilities: p };
}
