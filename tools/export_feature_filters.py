"""Export the librosa filters meter.py uses (mel banks for the onset and bass
measures, chroma bank for chord changes) so the browser computes the same
features."""
import json, sys, numpy as np, librosa, scipy.signal
SR, HOP = 44100, 441
idx, chunks, off = {}, [], 0
def put(a):
    global off
    a = np.ascontiguousarray(a, dtype="<f4"); chunks.append(a.tobytes()); s = off; off += a.size
    return {"offset": s, "shape": list(a.shape)}
def sparse_rows(M):
    starts, ends, vals = [], [], []
    for r in M:
        nz = np.nonzero(r)[0]
        a, b = (int(nz[0]), int(nz[-1]) + 1) if nz.size else (0, 0)
        starts.append(a); ends.append(b); vals.append(r[a:b])
    return {"starts": starts, "ends": ends, "values": put(np.concatenate(vals) if vals else np.zeros(0))}
idx["hop"] = HOP; idx["sr"] = SR
idx["window2048"] = put(scipy.signal.get_window("hann", 2048, fftbins=True))
idx["window8192"] = put(scipy.signal.get_window("hann", 8192, fftbins=True))
idx["mel96"] = sparse_rows(librosa.filters.mel(sr=SR, n_fft=2048, n_mels=96, fmax=SR / 2))
idx["mel128"] = sparse_rows(librosa.filters.mel(sr=SR, n_fft=2048, n_mels=128, fmax=SR / 2))
idx["mel32_250"] = sparse_rows(librosa.filters.mel(sr=SR, n_fft=2048, n_mels=32, fmax=250))
idx["chroma"] = put(librosa.filters.chroma(sr=SR, n_fft=8192, tuning=0.0, n_chroma=12))
open(sys.argv[1] + ".bin", "wb").write(b"".join(chunks)); json.dump(idx, open(sys.argv[1] + ".json", "w"))
print("MB", round(off * 4 / 1e6, 2))
