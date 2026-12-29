// Spectral features used by the meter analysis: librosa-equivalent onset
// strength (mel flux), a bass-only onset strength, and chroma (pitch-class
// energy, for chord changes). Filters are exported from librosa by
// tools/export_feature_filters.py so the numbers match the Python version.

import { magnitudeSpectrum } from "./downbeat.js";

export function loadFeatureFilters(index, buffer) {
  const all = new Float32Array(buffer);
  const dense = d => ({ data: all.subarray(d.offset, d.offset + d.shape.reduce((a, b) => a * b, 1)), shape: d.shape });
  const sparse = s => {
    const v = dense(s.values).data, rows = [];
    let o = 0;
    for (let r = 0; r < s.starts.length; r++) {
      const n = s.ends[r] - s.starts[r];
      rows.push({ start: s.starts[r], values: v.subarray(o, o + n) }); o += n;
    }
    return rows;
  };
  return {
    hop: index.hop, window2048: dense(index.window2048).data, window8192: dense(index.window8192).data,
    mel96: sparse(index.mel96), mel128: sparse(index.mel128), mel32: sparse(index.mel32_250),
    chroma: dense(index.chroma),
  };
}

// Power spectrogram like librosa.stft(center=True, pad_mode="constant") ** 2.
// Returns { data: Float32Array(frames x bins), frames, bins }.
export function powerSpectrogram(y, nfft, hop, window) {
  const frames = 1 + Math.floor(y.length / hop), bins = nfft / 2 + 1, half = nfft / 2;
  const out = new Float32Array(frames * bins), frame = new Float64Array(nfft), mag = new Float64Array(bins);
  for (let t = 0; t < frames; t++) {
    const start = t * hop - half;
    for (let j = 0; j < nfft; j++) {
      const s = start + j;
      frame[j] = (s >= 0 && s < y.length ? y[s] : 0) * window[j];
    }
    magnitudeSpectrum(frame, bins, mag);
    for (let k = 0; k < bins; k++) out[t * bins + k] = mag[k] * mag[k];
  }
  return { data: out, frames, bins };
}

function median(arr) {
  const a = Float64Array.from(arr).sort(), n = a.length;
  return n % 2 ? a[(n - 1) >> 1] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

// librosa.onset.onset_strength(S from mel bank, lag=1, center=True) with the
// given aggregate ("mean" or "median") across mel bands.
export function onsetStrength(P, melRows, aggregate, nfft = 2048, hop = 441) {
  const T = P.frames, B = P.bins, M = melRows.length, db = new Float32Array(T * M);
  let maxDb = -Infinity;
  for (let t = 0; t < T; t++) {
    const row = t * B;
    for (let m = 0; m < M; m++) {
      const { start, values } = melRows[m];
      let s = 0;
      for (let k = 0; k < values.length; k++) s += values[k] * P.data[row + start + k];
      const v = 10 * Math.log10(Math.max(1e-10, s));
      db[t * M + m] = v; if (v > maxDb) maxDb = v;
    }
  }
  const floor = maxDb - 80;
  for (let i = 0; i < db.length; i++) if (db[i] < floor) db[i] = floor;
  const pad = 1 + Math.floor(nfft / (2 * hop)), env = new Float32Array(T), tmp = new Float64Array(M);
  for (let t = 1; t < T && t - 1 + pad < T; t++) {
    for (let m = 0; m < M; m++) { const d = db[t * M + m] - db[(t - 1) * M + m]; tmp[m] = d > 0 ? d : 0; }
    let v;
    if (aggregate === "median") v = median(tmp);
    else { v = 0; for (let m = 0; m < M; m++) v += tmp[m]; v /= M; }
    env[t - 1 + pad] = v;
  }
  return env;
}

// meter.py onset_envelope: median-aggregated mel flux minus its 31-frame
// moving average, clipped at zero.
export function onsetEnvelope(P2048, filters) {
  const env = onsetStrength(P2048, filters.mel96, "median");
  const T = env.length, out = new Float32Array(T), w = 31, h = 15;
  for (let t = 0; t < T; t++) {
    let s = 0;
    for (let j = t - h; j <= t + h; j++) if (j >= 0 && j < T) s += env[j];
    const v = env[t] - s / w;
    out[t] = v > 0 ? v : 0;
  }
  return out;
}

// librosa.feature.chroma_stft(tuning=0, norm=inf): 12 x frames, stored frame-major.
export function chroma(P8192, filters) {
  const T = P8192.frames, B = P8192.bins, fb = filters.chroma.data, out = new Float32Array(T * 12);
  for (let t = 0; t < T; t++) {
    let mx = 0;
    for (let c = 0; c < 12; c++) {
      let s = 0;
      const fo = c * B, po = t * B;
      for (let k = 0; k < B; k++) s += fb[fo + k] * P8192.data[po + k];
      out[t * 12 + c] = s; if (Math.abs(s) > mx) mx = Math.abs(s);
    }
    if (mx > 1.1754944e-38) for (let c = 0; c < 12; c++) out[t * 12 + c] /= mx;
  }
  return out;
}

// meter.py accent_features: (onset mean over 128 mel bands, bass onset below
// 250 Hz over 32 bands, chroma).
export function accentFeatures(y, filters) {
  const P2048 = powerSpectrogram(y, 2048, filters.hop, filters.window2048);
  const P8192 = powerSpectrogram(y, 8192, filters.hop, filters.window8192);
  return {
    onset: onsetStrength(P2048, filters.mel128, "mean"),
    bass: onsetStrength(P2048, filters.mel32, "mean"),
    chroma: chroma(P8192, filters),
    env: onsetEnvelope(P2048, filters),
    frames: P2048.frames,
  };
}
