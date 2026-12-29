#!/usr/bin/env python3
"""
meter.py - estimate the time signature of a piece of music.

Pipeline
  1. Load audio (anything ffmpeg can read), mono, 44.1 kHz.
  2. A pretrained recurrent network (madmom, Böck et al. 2016) gives, for every
     10 ms frame, the probability of a beat and of a downbeat.
  3. A bar-aware hidden Markov model is decoded once per candidate bar length
     (2..7 beats). Each decode returns a log-likelihood; comparing them tells us
     how many beats per bar fit the music best, and by how much.
  4. Along the winning beat grid we measure whether each beat divides into two
     (simple meter: 2/4, 3/4, 4/4) or three (compound: 6/8, 9/8, 12/8).
  5. Bar length + subdivision + tempo -> time signature, with a confidence and
     the runner-up.

Usage
  python meter.py song.mp3
  python meter.py song.wav --start 30 --duration 45 --json
"""

import argparse
import json
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

SR = 44100
FPS = 100                       # frame rate of the madmom activations
CANDIDATE_BARS = [2, 3, 4, 5, 6, 7]
# How sharply log-likelihood differences turn into probabilities.
# Calibrated on the test set (see test_meter.py): differences are divided by
# the clip length in seconds, then multiplied by this.
CONF_SHARPNESS = 2.0
# Small prior against bar lengths that are rare in real music, so that an
# ambiguous clip falls back to the common answer.
PRIOR = {2: -0.15, 3: 0.0, 4: 0.0, 5: -0.35, 6: -0.25, 7: -0.35}
# Above this tempo, an un-subdivided tracked beat is treated as an eighth note.
FAST_BEAT_BPM = 175


# ----------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------
def _ffmpeg_decode(path, start, duration):
    """Decode anything ffmpeg understands (m4a/aac, mp3, ...) to mono float32."""
    import subprocess
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", path]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def load_audio(path, start=0.0, duration=None):
    import librosa
    try:
        y, _ = librosa.load(path, sr=SR, mono=True, offset=start, duration=duration)
    except Exception:
        y = _ffmpeg_decode(path, start, duration)
    if y.size < SR * 4:
        raise ValueError("Need at least ~4 seconds of audio (got %.1f s)." % (y.size / SR))
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak * 0.9
    return y.astype(np.float32)


# ----------------------------------------------------------------------------
# beat / downbeat evidence
# ----------------------------------------------------------------------------
def downbeat_activations(y):
    from madmom.audio.signal import Signal
    from madmom.features.downbeats import RNNDownBeatProcessor
    sig = Signal(y, sample_rate=SR, num_channels=1)
    return RNNDownBeatProcessor()(sig)            # (frames, 2): beat, downbeat


def score_bar_lengths(act, min_bpm=55.0, max_bpm=215.0):
    """Decode the bar-aware HMM for each candidate bar length.

    Returns {beats_per_bar: log_likelihood} and the decoder objects.
    """
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor

    scores, procs = {}, {}
    for b in CANDIDATE_BARS:
        proc = DBNDownBeatTrackingProcessor(beats_per_bar=[b], fps=FPS,
                                            min_bpm=min_bpm, max_bpm=max_bpm,
                                            threshold=0.05)
        a = act
        if proc.threshold:
            from madmom.features.beats import threshold_activations
            a, _ = threshold_activations(act, proc.threshold)
        if not a.any():
            continue
        _, logp = proc.hmms[0].viterbi(a)
        scores[b] = float(logp)
        procs[b] = proc
    return scores, procs


# ----------------------------------------------------------------------------
# subdivision: does a beat split into 2 or 3?
# ----------------------------------------------------------------------------
def onset_envelope(y):
    import librosa
    hop = SR // FPS
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop,
                                       aggregate=np.median, n_mels=96)
    env = env - np.convolve(env, np.ones(31) / 31, mode="same")  # remove slow trend
    return np.maximum(env, 0)


def subdivision(env, beat_times):
    """Compare onset energy at 1/2 of the beat vs at 1/3 and 2/3 of the beat.

    Returns (triple_ratio, n_beats_used). ratio > ~1.2 means compound meter.
    """
    def peak(t):
        i = int(round(t * FPS))
        lo, hi = max(i - 2, 0), min(i + 3, env.size)
        return env[lo:hi].max() if hi > lo else 0.0

    halves, thirds = [], []
    for t0, t1 in zip(beat_times[:-1], beat_times[1:]):
        d = t1 - t0
        if d <= 0.15:          # beats too fast to subdivide meaningfully
            continue
        halves.append(peak(t0 + d / 2))
        thirds.append(0.5 * (peak(t0 + d / 3) + peak(t0 + 2 * d / 3)))
    if len(halves) < 4:
        return 1.0, len(halves)
    h, th = np.mean(halves), np.mean(thirds)
    ratio = (th + 1e-6) / (h + 1e-6)
    return float(ratio), len(halves)


# ----------------------------------------------------------------------------
# bar-level analysis on the fastest pulse ("tatum")
# ----------------------------------------------------------------------------
def _peak(env, t, w=2):
    i = int(round(t * FPS))
    lo, hi = max(i - w, 0), min(i + w + 1, env.size)
    return float(env[lo:hi].max()) if hi > lo else 0.0


def pulse_grid(env, beat_times):
    """Find how many pulses each tracked beat holds (1, 2 or 3) and return the
    pulse times. Robust to silence at a subdivision point (no division by ~0)."""
    beat_e, half_e, third_e = [], [], []
    for t0, t1 in zip(beat_times[:-1], beat_times[1:]):
        d = t1 - t0
        beat_e.append(_peak(env, t0))
        half_e.append(_peak(env, t0 + d / 2))
        third_e.append(0.5 * (_peak(env, t0 + d / 3) + _peak(env, t0 + 2 * d / 3)))
    floor = np.mean(beat_e) * 0.15 + 1e-6
    b, h, th = np.mean(beat_e) + floor, np.mean(half_e) + floor, np.mean(third_e) + floor
    period = np.median(np.diff(beat_times))
    if max(h, th) / b < 0.3 or period < 0.25:
        k = 1                                   # beats are already the fastest pulse
    else:
        k = 3 if th > 1.15 * h else 2
    pulses = []
    for t0, t1 in zip(beat_times[:-1], beat_times[1:]):
        pulses.extend(t0 + (t1 - t0) * np.arange(k) / k)
    pulses.append(beat_times[-1])
    return np.asarray(pulses), k, float(th / h), False


def accent_features(y):
    """Per-frame cues that tend to mark the start of a bar."""
    import librosa
    hop = SR // FPS
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    bass = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop, fmax=250, n_mels=32)
    chroma = librosa.feature.chroma_stft(y=y, sr=SR, hop_length=hop, n_fft=8192, tuning=0.0)
    return onset, bass, chroma


def pulse_accents(feats, pulses):
    onset, bass, chroma = feats
    n = chroma.shape[1]
    a_on, a_bass, a_harm = [], [], []
    for i, t in enumerate(pulses):
        a_on.append(_peak(onset, t))
        a_bass.append(_peak(bass, t))
        # harmonic change: chroma just after the pulse vs just before it
        w = int(max(0.12, (pulses[1] - pulses[0]) if len(pulses) > 1 else 0.2) * FPS * 2)
        f = int(round(t * FPS))
        pre = chroma[:, max(f - w, 0):f]; post = chroma[:, f:min(f + w, n)]
        if pre.shape[1] and post.shape[1]:
            u, v = pre.mean(1), post.mean(1)
            a_harm.append(1 - np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
        else:
            a_harm.append(0.0)

    def z(x):
        x = np.asarray(x, float)
        return (x - x.mean()) / (x.std() + 1e-9)
    return z(a_on) + z(a_bass) + 1.5 * z(a_harm)


def bar_length_in_pulses(acc, n_min=2, n_max=16):
    """For each bar length N (in pulses), fold the accent series and measure
    how much the best 'bar start' position stands out. Returns
    {N: (score, phase, folded_profile)}."""
    out = {}
    for N in range(n_min, n_max + 1):
        bars = len(acc) // N
        if bars < 3:
            continue
        best = None
        for phase in range(N):
            seg = acc[phase: phase + bars * N]
            if len(seg) < bars * N:
                seg = acc[phase: phase + (bars - 1) * N]
            prof = seg.reshape(-1, N).mean(0)
            s = prof[0] - prof[1:].mean()
            if best is None or s > best[0]:
                best = (float(s), phase, prof)
        out[N] = best
    return out


def grouping(prof):
    """Is the bar made of groups of 2 or of 3 pulses? Compare accents on the
    positions only one of the two groupings predicts."""
    N = len(prof)
    two = [i for i in range(1, N) if i % 2 == 0 and i % 3 != 0]
    three = [i for i in range(1, N) if i % 3 == 0 and i % 2 != 0]
    if not two or not three:
        return None, 0.0
    d = float(np.mean(prof[three]) - np.mean(prof[two]))
    return (3 if d > 0 else 2), d


def _name_eighths(N, group):
    """Name a bar of N eighth-note pulses grouped in 2s or 3s."""
    if N == 9:
        return "9/8"
    if N in (6, 12):
        if group == 3:
            return "6/8" if N == 6 else "12/8"
        return "3/4"                    # 12 grouped in 2s = 3/4 phrased in pairs
    if N in (2, 4, 8, 16):
        return "2/4" if N in (2, 4) else "4/4"
    return "%d/8" % N


def refine_family(b, k, fast, nscores, swing=False):
    """For a bar of b tracked beats (b in 2,3,4,6), decide the time signature
    from the pulse-level accent pattern. Returns ([(name, share), ...], detail)."""
    eighths = k >= 2 or fast
    if not eighths:
        # no audible subdivision: the beat is the pulse, b beats per bar
        return [("6/8" if b == 6 else "%d/4" % b, 1.0)], {"N": b, "eighths": False}

    def s(N):
        return nscores[N][0] if N in nscores else -np.inf

    def sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    N0 = b * k
    if N0 > 12:
        # e.g. 6 tracked beats each split in 3 = 18 pulses: the tracker counted
        # two bars as one. Halve it rather than invent an "18/8".
        N0 //= 2
    if fast and N0 <= 3:
        # Fast, un-subdivided beats: either a quick simple meter (fast waltz,
        # b/4) or eighth notes of a longer compound bar (b=3 -> 6/8 or 9/8).
        # The compound reading needs clearly stronger bar-start evidence.
        base = max(s(N0), 1e-6)
        weights = {("q", N0): 1.0}
        for m in (2, 3):
            weights[("e", m * N0)] = 2.0 * sig((s(m * N0) / base - 1.2) * 10)
        total = sum(weights.values())
        out, detail = [], {"eighths": "fast-beat", "bar_weights": {}}
        for (kind, N), w in weights.items():
            w /= total
            if w < 0.01:
                continue
            detail["bar_weights"]["%s%d" % (kind, N)] = round(w, 2)
            if kind == "q":
                out.append(("%d/4" % b, w))
            elif N in (6, 12) and N in nscores:
                grp, margin = grouping(nscores[N][2])
                c = sig(2.5 * abs(margin))
                if swing:            # swung eighths pair up: groups of 2
                    grp, c = 2, 0.9
                out += [(_name_eighths(N, grp), w * c), (_name_eighths(N, 5 - grp), w * (1 - c))]
            else:
                out.append((_name_eighths(N, None), w))
        return out, detail

    # The tracker may have caught only part of the bar (9/8 heard as 6, 12/8
    # heard as 6). Longer bars get weight only on clearly stronger bar-start
    # evidence; borderline cases split the weight instead of flipping.
    weights = {N0: 1.0}
    base = max(s(N0), 1e-6)
    if (N0 * 3) % 2 == 0 and N0 * 3 // 2 <= 12:
        weights[N0 * 3 // 2] = 2.0 * sig((s(N0 * 3 // 2) / base - 1.25) * 10)
    if 2 * N0 <= 12:
        weights[2 * N0] = 2.0 * sig((s(2 * N0) / base - 1.4) * 10)
    total = sum(weights.values())

    out, detail = [], {"eighths": True, "bar_weights": {}}
    for N, w in weights.items():
        w /= total
        if w < 0.01:
            continue
        detail["bar_weights"][N] = round(w, 2)
        if N in (6, 12) and N in nscores:
            grp, margin = grouping(nscores[N][2])
            c = sig(2.5 * abs(margin))                  # certainty of the grouping
            if swing:                # swung eighths pair up: groups of 2
                grp, c = 2, 0.9
            out += [(_name_eighths(N, grp), w * c), (_name_eighths(N, 5 - grp), w * (1 - c))]
            detail["grouping_%d" % N] = {"groups_of": grp, "margin": round(margin, 2)}
        else:
            out.append((_name_eighths(N, None), w))
    return out, detail


# ----------------------------------------------------------------------------
# naming
# ----------------------------------------------------------------------------
def name_meter(beats_per_bar, compound, bpm):
    """Turn (beats per bar, subdivision, beat tempo) into a time signature."""
    b = beats_per_bar
    if compound and b in (2, 3, 4):
        return {2: "6/8", 3: "9/8", 4: "12/8"}[b]
    if b == 6:
        return "6/8"            # six fast pulses grouped 3+3
    if b in (5, 7):
        return "%d/8" % b if bpm >= 180 else "%d/4" % b
    return "%d/4" % b


# ----------------------------------------------------------------------------
# feel families: what you'd tap your foot to, independent of notation
# ----------------------------------------------------------------------------
FAMILY = {
    "2/4": "simple duple", "4/4": "simple duple", "2/2": "simple duple",
    "3/4": "simple triple", "3/8": "simple triple", "6/4": "simple triple",
    "6/8": "compound duple", "12/8": "compound duple",
    "9/8": "compound triple",
    "5/4": "odd 5", "5/8": "odd 5",
    "7/4": "odd 7", "7/8": "odd 7",
}
FAMILY_LABEL = {
    "simple duple": "Straight 2 or 4 (4/4, 2/4, 2/2)",
    "simple triple": "Waltz 1-2-3 (3/4)",
    "compound duple": "Beats in threes, counted in 2s or 4s (6/8, 12/8)",
    "compound triple": "Slip-jig: three beats, each in threes (9/8)",
    "odd 5": "Five beats per bar (5/4, 5/8)",
    "odd 7": "Seven beats per bar (7/4, 7/8)",
}


def family_of(sig):
    return FAMILY.get(sig, "other")


def phrasing_6_vs_12(acc, pulses, eighths_are_pulses, beat_period):
    """Within the compound-duple feel, guess 12/8 vs 6/8 from the conventions
    musicians use when writing it down. Returns (p_12_8, cues).

    Cues (each pushes toward 12/8 when positive):
      tempo     - dotted-quarter beat slower than ~72 BPM: slow blues/soul
                  ballads are written 12/8; brisk jigs are 6/8.
      bar       - bar-start evidence (bass, chord changes, accents) repeats
                  every 12 eighths rather than every 6.
      backbeat  - accents on beats 2 and 4 of four (the 12/8 ballad snare)
                  stronger than on beat 3 (which would be a 6/8 downbeat).
    """
    eighth = (np.median(np.diff(pulses)) if eighths_are_pulses and len(pulses) > 2
              else beat_period / 3.0)
    dotted_bpm = 60.0 / (3 * eighth)
    cues = {"dotted_quarter_bpm": round(float(dotted_bpm), 1),
            "tempo": float(np.clip((72.0 - dotted_bpm) / 12.0, -2.5, 2.5))}
    logit = cues["tempo"]
    if eighths_are_pulses:
        sc = bar_length_in_pulses(acc, n_min=6, n_max=12)
        if 6 in sc and 12 in sc:
            s6, s12 = sc[6][0], sc[12][0]
            cues["bar"] = float(np.clip(2.0 * (s12 - s6) / (abs(s6) + abs(s12) + 1e-6), -1.5, 1.5))
            prof = sc[12][2]
            cues["backbeat"] = float(np.clip(0.5 * (0.5 * (prof[3] + prof[9]) - prof[6]), -1.5, 1.5))
            logit += cues["bar"] + cues["backbeat"]
    p12 = 1.0 / (1.0 + np.exp(-logit))
    return float(p12), {k: (round(v, 2) if isinstance(v, float) else v) for k, v in cues.items()}


# ----------------------------------------------------------------------------
# key and tempo (extra song info, independent of meter)
# ----------------------------------------------------------------------------
def detect_key(y):
    """Key from a pretrained CNN (madmom, Korzeniowski & Widmer 2018).
    Returns (key, probability, runner_up, runner_up_probability)."""
    from madmom.audio.signal import Signal
    from madmom.features.key import CNNKeyRecognitionProcessor, key_prediction_to_label
    pred = CNNKeyRecognitionProcessor()(Signal(y, sample_rate=SR, num_channels=1))
    p = np.asarray(pred).reshape(-1)
    order = np.argsort(-p)

    def label(i):
        one = np.zeros_like(p); one[i] = 1
        return key_prediction_to_label(one[None, :])
    return label(order[0]), float(p[order[0]]), label(order[1]), float(p[order[1]])


def relative_key(key):
    """'A minor' -> 'C major', 'Eb major' -> 'C minor'."""
    names = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    alias = {"C#": "Db", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
    tonic, mode = key.split()
    i = names.index(alias.get(tonic, tonic))
    return ("%s major" % names[(i + 3) % 12]) if mode == "minor" else ("%s minor" % names[(i - 3) % 12])


def softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max())
    return e / e.sum()


# ----------------------------------------------------------------------------
# main analysis
# ----------------------------------------------------------------------------
def analyze(path, start=0.0, duration=60.0):
    y = load_audio(path, start, duration)
    seconds = y.size / SR

    act = downbeat_activations(y)
    scores, procs = score_bar_lengths(act)
    if not scores:
        return {"file": path, "time_signature": None, "confidence": 0.0,
                "note": "No steady beat found."}

    bars = sorted(scores)
    raw = np.array([scores[b] for b in bars])
    # per-second log-likelihood advantage + prior, then softmax
    z = (raw - raw.max()) / seconds * CONF_SHARPNESS + np.array([PRIOR[b] for b in bars])
    probs = dict(zip(bars, softmax(z)))

    best_b = max(probs, key=probs.get)
    beats = procs[best_b](act)                     # (time, position-in-bar)
    beat_times = beats[:, 0]
    if beat_times.size < 4:
        return {"file": path, "time_signature": None, "confidence": 0.0,
                "note": "Too few beats detected."}
    bpm = 60.0 / np.median(np.diff(beat_times))

    env = onset_envelope(y)
    pulses, k, tri_ratio, swing = pulse_grid(env, beat_times)
    fast = k == 1 and bpm >= FAST_BEAT_BPM      # tracked beats are really eighth notes
    acc = pulse_accents(accent_features(y), pulses)
    nscores = bar_length_in_pulses(acc)

    # Turn bar-length probabilities into time-signature probabilities.
    sig_probs, details = {}, {}
    for b, p in probs.items():
        if b in (5, 7):
            alts = [(name_meter(b, False, bpm), 1.0)]
        else:
            alts, details[b] = refine_family(b, k, fast, nscores, swing)
        for name, share in alts:
            sig_probs[name] = sig_probs.get(name, 0.0) + p * share
    # ---- headline: the feel family ----
    fam_probs = {}
    for s, p in sig_probs.items():
        fam_probs[family_of(s)] = fam_probs.get(family_of(s), 0.0) + p
    fam_ranked = sorted(fam_probs.items(), key=lambda kv: -kv[1])
    feel, feel_p = fam_ranked[0]
    feel2, feel2_p = fam_ranked[1] if len(fam_ranked) > 1 else (None, 0.0)

    # ---- refinement: the exact signature within that family ----
    in_fam = {s: p / feel_p for s, p in sig_probs.items() if family_of(s) == feel}
    phrasing_cues = None
    if feel == "compound duple":
        eighths_are_pulses = k >= 2 or fast or best_b == 6
        p12, phrasing_cues = phrasing_6_vs_12(acc, pulses, eighths_are_pulses,
                                              np.median(np.diff(beat_times)))
        in_fam = {"12/8": p12, "6/8": 1 - p12}
    elif feel == "simple duple":
        # 2/4 vs 4/4 vs 2/2 is notation; default to the far commoner 4/4
        p24 = in_fam.get("2/4", 0.0)
        in_fam = {"2/4": p24, "4/4": 1 - p24} if p24 > 0.75 else {"4/4": max(1 - p24, 0.5), "2/4": min(p24, 0.5)}
    exact, exact_p = max(in_fam.items(), key=lambda kv: kv[1])
    alt_exact = [s for s in sorted(in_fam, key=lambda s: -in_fam[s]) if s != exact]
    compound = feel.startswith("compound")

    # ---- extra song info: key and tempo ----
    key, key_p, key2, key2_p = detect_key(y)
    # Tempo of the beat you'd tap: for a beats-in-threes feel that's the
    # dotted-quarter beat, otherwise the tracked beat. Half/double shown too.
    beat_period = np.median(np.diff(beat_times))
    if feel.startswith("compound"):
        eighths_are_pulses = k >= 2 or fast or best_b == 6
        eighth = (np.median(np.diff(pulses)) if eighths_are_pulses and len(pulses) > 2
                  else beat_period / 3.0)
        tap_bpm = 60.0 / (3 * eighth)               # the dotted-quarter beat
    else:
        tap_bpm = 60.0 / beat_period

    downbeats = beat_times[beats[:, 1] == 1]
    return {
        "file": path,
        "key": key,
        "key_confidence": round(key_p, 3),
        "key_runner_up": key2,
        "key_runner_up_confidence": round(key2_p, 3),
        "relative_key": relative_key(key),
        "bpm": round(float(tap_bpm), 1),
        "bpm_alternatives": [round(float(tap_bpm) / 2, 1), round(float(tap_bpm) * 2, 1)],
        "feel": feel,
        "feel_label": FAMILY_LABEL.get(feel, feel),
        "feel_confidence": round(float(feel_p), 3),
        "feel_runner_up": feel2,
        "feel_runner_up_confidence": round(float(feel2_p), 3),
        "time_signature": exact,
        "phrasing_confidence": round(float(exact_p), 3),
        "phrasing_alternative": alt_exact[0] if alt_exact else None,
        "phrasing_cues": phrasing_cues,
        "confidence": round(float(feel_p * exact_p), 3),
        "signature_probabilities": {s: round(float(p), 3) for s, p in
                                    sorted(sig_probs.items(), key=lambda kv: -kv[1])},
        "beats_per_bar": int(best_b),
        "subdivision": "triple (compound)" if compound else "duple (simple)",
        "pulses_per_beat": k,
        "subdivision_ratio": round(tri_ratio, 2),
        "swing": swing,
        "bar_detail": details.get(best_b),
        "beat_tempo_bpm": round(float(bpm), 1),
        "bar_length_probabilities": {str(b): round(float(p), 3) for b, p in probs.items()},
        "first_downbeats_s": [round(float(t), 2) for t in downbeats[:8]],
        "seconds_analyzed": round(seconds, 1),
    }


def describe(r):
    if not r.get("time_signature"):
        return "%s: no time signature found. %s" % (r["file"], r.get("note", ""))
    def level(p):
        return "high" if p >= 0.75 else "medium" if p >= 0.5 else "low"
    lines = [
        "%s" % r["file"],
        "  Feel           : %s  (%.0f%% - %s confidence)" % (
            r["feel_label"], r["feel_confidence"] * 100, level(r["feel_confidence"])),
        "  Written as     : %s  (%.0f%% within that feel%s)" % (
            r["time_signature"], r["phrasing_confidence"] * 100,
            ", else %s" % r["phrasing_alternative"] if r.get("phrasing_alternative") else ""),
        "  Other feel     : %s  (%.0f%%)" % (
            FAMILY_LABEL.get(r["feel_runner_up"], r["feel_runner_up"]),
            r["feel_runner_up_confidence"] * 100),
        "  Key            : %s  (%.0f%%; same notes as %s; runner-up %s)" % (
            r["key"], r["key_confidence"] * 100, r["relative_key"], r["key_runner_up"]),
        "  Tempo          : %.0f BPM  (if you tap half/double: %.0f / %.0f)" % (
            r["bpm"], r["bpm_alternatives"][0], r["bpm_alternatives"][1]),
        "  Beat           : %.0f BPM, %d beats per bar, %s" % (
            r["beat_tempo_bpm"], r["beats_per_bar"], r["subdivision"]),
        "  Downbeats at   : %s s" % ", ".join("%.2f" % t for t in r["first_downbeats_s"]),
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Estimate the time signature of an audio file.")
    ap.add_argument("files", nargs="+", help="audio files (wav, mp3, m4a, flac, ...)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds to skip at the start")
    ap.add_argument("--duration", type=float, default=60.0, help="seconds to analyze (default 60)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args(argv)

    results = []
    for f in args.files:
        try:
            r = analyze(f, args.start, args.duration)
        except Exception as e:  # keep going on a batch
            r = {"file": f, "time_signature": None, "confidence": 0.0, "note": str(e)}
        results.append(r)
        if not args.json:
            print(describe(r))
            print()
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))


if __name__ == "__main__":
    sys.exit(main())
