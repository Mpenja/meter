// Bar tracking: a JavaScript port of madmom's DBNDownBeatTrackingProcessor
// (Böck, Krebs & Widmer 2016), one hidden Markov model per bar length.
// The models are exported from madmom by tools/export_bar_models.py, so the
// numbers are identical; only the decoder is reimplemented here.

export function loadBarModels(index, buffer) {
  const view = (d) => {
    const T = { uint32: Uint32Array, float64: Float64Array, uint8: Uint8Array }[d.dtype];
    return new T(buffer, d.offset, d.length);
  };
  const bars = {};
  for (const [b, m] of Object.entries(index.bars)) {
    bars[b] = {
      beatsPerBar: +b, numStates: m.num_states, logInitial: m.log_initial,
      states: view(m.states), pointers: view(m.pointers), logProb: view(m.log_probabilities),
      obsPointers: view(m.obs_pointers), beatNumbers: view(m.beat_numbers),
    };
  }
  return { fps: index.fps, threshold: index.threshold, lambda: index.observation_lambda, bars };
}

// Keep only the part of the activations from the first to the last frame
// where either activation reaches the threshold (madmom threshold_activations).
export function thresholdActivations(beat, downbeat, threshold) {
  let first = -1, last = -1;
  for (let t = 0; t < beat.length; t++)
    if (beat[t] >= threshold || downbeat[t] >= threshold) { if (first < 0) first = t; last = t; }
  if (first < 0) return { beat: new Float32Array(0), downbeat: new Float32Array(0), first: 0 };
  return { beat: beat.subarray(first, last + 1), downbeat: downbeat.subarray(first, last + 1), first };
}

function logDensities(beat, downbeat, lambda) {
  const T = beat.length, d = new Float64Array(T * 3);
  for (let t = 0; t < T; t++) {
    d[3 * t] = Math.log((1 - (beat[t] + downbeat[t])) / (lambda - 1));
    d[3 * t + 1] = Math.log(beat[t]);
    d[3 * t + 2] = Math.log(downbeat[t]);
  }
  return d;
}

// Viterbi decoding, same recursion as madmom's HiddenMarkovModel.viterbi.
// Back-pointers are stored as a 1-byte offset into each state's list of
// predecessors (at most 60), not as full state numbers, to save memory.
function viterbi(m, dens, T, withPath) {
  const N = m.numStates, { states, pointers, logProb, obsPointers } = m;
  let prev = new Float64Array(N).fill(m.logInitial), cur = new Float64Array(N);
  const back = withPath ? new Uint8Array(T * N) : null;
  for (let t = 0; t < T; t++) {
    const d0 = dens[3 * t], d1 = dens[3 * t + 1], d2 = dens[3 * t + 2], row = t * N;
    for (let s = 0; s < N; s++) {
      const op = obsPointers[s], density = op === 0 ? d0 : op === 1 ? d1 : d2;
      let best = -Infinity, arg = 0;
      for (let p = pointers[s], e = pointers[s + 1]; p < e; p++) {
        const v = prev[states[p]] + logProb[p] + density;
        if (v > best) { best = v; arg = p - pointers[s]; }
      }
      cur[s] = best;
      if (back) back[row + s] = arg;
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  let state = 0, logP = -Infinity;
  for (let s = 0; s < N; s++) if (prev[s] > logP) { logP = prev[s]; state = s; }
  if (!withPath) return { logP };
  if (!isFinite(logP)) return { logP, path: new Uint32Array(0) };
  const path = new Uint32Array(T);
  for (let t = T - 1; t >= 0; t--) {
    path[t] = state;
    state = states[pointers[state] + back[t * N + state]];
  }
  return { logP, path };
}

// Log-likelihood of each bar length (meter.py score_bar_lengths).
export function scoreBarLengths(act, models) {
  const a = thresholdActivations(act.beat, act.downbeat, models.threshold);
  const scores = {};
  if (!a.beat.length) return scores;
  const dens = logDensities(a.beat, a.downbeat, models.lambda);
  for (const m of Object.values(models.bars)) scores[m.beatsPerBar] = viterbi(m, dens, a.beat.length, false).logP;
  return scores;
}

// Beat times (seconds) and their position in the bar, for one bar length
// (madmom DBNDownBeatTrackingProcessor.process with correct=True).
export function decodeBeats(act, models, beatsPerBar) {
  const m = models.bars[beatsPerBar];
  const a = thresholdActivations(act.beat, act.downbeat, models.threshold);
  const T = a.beat.length;
  if (!T) return [];
  const { path } = viterbi(m, logDensities(a.beat, a.downbeat, models.lambda), T, true);
  if (!path.length) return [];
  // beat ranges: runs of frames whose state observes a beat or downbeat
  const inBeat = t => m.obsPointers[path[t]] >= 1;
  const out = [];
  let t = 0;
  while (t < T) {
    if (!inBeat(t)) { t++; continue; }
    const left = t;
    while (t < T && inBeat(t)) t++;
    // madmom takes argmax over the flattened (frames x 2) slice, then // 2
    let best = -Infinity, arg = 0;
    for (let i = left; i < t; i++) {
      if (a.beat[i] > best) { best = a.beat[i]; arg = 2 * (i - left); }
      if (a.downbeat[i] > best) { best = a.downbeat[i]; arg = 2 * (i - left) + 1; }
    }
    const frame = (arg >> 1) + left;
    out.push([(frame + a.first) / models.fps, m.beatNumbers[path[frame]]]);
  }
  return out;
}
