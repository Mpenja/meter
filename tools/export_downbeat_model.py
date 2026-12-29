"""Export madmom's downbeat model (front-end filters + 8 BLSTM networks) to
one binary file + JSON index, so the browser version can load the exact same
numbers. Run once; the output goes in models/."""
import json, sys, numpy as np
from madmom.audio.signal import Signal, FramedSignal
from madmom.audio.stft import ShortTimeFourierTransform
from madmom.audio.spectrogram import (FilteredSpectrogram, LogarithmicSpectrogram,
                                      SpectrogramDifference)
from madmom.ml.nn import NeuralNetwork
from madmom.models import DOWNBEATS_BLSTM

out_bin, index, offset = [], {"frontend": [], "nets": []}, 0

def put(arr):
    global offset
    a = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    out_bin.append(a); start = offset; offset += a.size
    return {"offset": start, "shape": list(np.shape(arr))}

sig = Signal(np.zeros(44100 * 2, dtype=np.float32), sample_rate=44100, num_channels=1)
for frame_size, bands in zip([1024, 2048, 4096], [3, 6, 12]):
    frames = FramedSignal(sig, frame_size=frame_size, fps=100)
    stft = ShortTimeFourierTransform(frames)
    filt = FilteredSpectrogram(stft, num_bands=bands, fmin=30, fmax=17000, norm_filters=True)
    log = LogarithmicSpectrogram(filt, mul=1, add=1)
    diff = SpectrogramDifference(log, diff_ratio=0.5, positive_diffs=True)
    index["frontend"].append({
        "frame_size": frame_size, "hop": 441.0,
        "window": put(stft.window), "filterbank": put(np.asarray(filt.filterbank)),
        "num_fft_bins": int(stft.shape[1]), "diff_frames": int(diff.diff_frames)})

for path in DOWNBEATS_BLSTM:
    nn = NeuralNetwork.load(path); layers = []
    for l in nn.layers[:-1]:
        bi = {}
        for side in ("fwd", "bwd"):
            s = getattr(l, side + "_layer"); g = {}
            for gate in ("input_gate", "forget_gate", "cell", "output_gate"):
                G = getattr(s, gate)
                g[gate] = {"W": put(G.weights), "R": put(G.recurrent_weights), "b": put(G.bias)}
                if G.peephole_weights is not None:
                    g[gate]["p"] = put(G.peephole_weights)
            bi[side] = g
        layers.append(bi)
    ff = nn.layers[-1]
    index["nets"].append({"lstm": layers, "out": {"W": put(ff.weights), "b": put(ff.bias)}})

np.concatenate(out_bin).astype("<f4").tofile(sys.argv[1] + ".bin")
json.dump(index, open(sys.argv[1] + ".json", "w"))
print("floats:", offset, "MB:", round(offset * 4 / 1e6, 2), index["frontend"][0]["num_fft_bins"],
      [f["diff_frames"] for f in index["frontend"]], [f["filterbank"]["shape"] for f in index["frontend"]])
