"""Export madmom's key-recognition CNN (Korzeniowski & Widmer 2018) and its
spectrogram filters for the browser."""
import json, sys, numpy as np
from madmom.audio.signal import Signal, FramedSignal
from madmom.audio.stft import ShortTimeFourierTransform
from madmom.audio.spectrogram import LogarithmicFilteredSpectrogram
from madmom.ml.nn import NeuralNetwork
from madmom.models import KEY_CNN
chunks, off = [], 0
def put(a):
    global off
    a = np.ascontiguousarray(a, dtype="<f4"); chunks.append(a.tobytes()); s = off; off += a.size
    return {"offset": s, "shape": list(a.shape)}
sig = Signal(np.zeros(44100 * 3, dtype=np.float32), sample_rate=44100, num_channels=1)
frames = FramedSignal(sig, frame_size=8192, fps=5)
stft = ShortTimeFourierTransform(frames)
spec = LogarithmicFilteredSpectrogram(stft, num_bands=24, fmin=65, fmax=2100, unique_filters=True)
idx = {"frame_size": 8192, "hop": frames.hop_size, "num_fft_bins": int(stft.shape[1]),
       "window": put(stft.window), "filterbank": put(np.asarray(spec.filterbank)),
       "log_mul": float(spec.mul), "log_add": float(spec.add), "layers": []}
nn = NeuralNetwork.load(KEY_CNN[0])
for l in nn.layers:
    t = type(l).__name__
    if t == "PadLayer": idx["layers"].append({"type": "pad", "width": int(l.width)})
    elif t == "ConvolutionalLayer":
        assert l.pad == "valid" and l.stride in (1, (1, 1)) and l.activation_fn.__name__ == "linear"
        idx["layers"].append({"type": "conv", "W": put(l.weights), "b": put(np.atleast_1d(l.bias))})
    elif t == "BatchNormLayer":
        assert l.activation_fn.__name__ == "elu"
        idx["layers"].append({"type": "bn_elu", "mean": put(l.mean), "scale": put(l.gamma * l.inv_std), "beta": put(l.beta)})
    elif t == "MaxPoolLayer":
        assert tuple(l.size) == (2, 2) and tuple(l.stride) == (2, 2)
        idx["layers"].append({"type": "maxpool2"})
    elif t == "AverageLayer": idx["layers"].append({"type": "average"})
    else: raise ValueError(t)
open(sys.argv[1] + ".bin", "wb").write(b"".join(chunks)); json.dump(idx, open(sys.argv[1] + ".json", "w"))
print("MB", round(off * 4 / 1e6, 2), "hop", idx["hop"], "bins", idx["num_fft_bins"], "bands", idx["filterbank"]["shape"], "log", spec.mul, spec.add)
