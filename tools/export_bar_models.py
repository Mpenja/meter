"""Export madmom's bar-tracking HMMs (one per bar length 2..7 beats) with the
settings meter.py uses, as sparse transition tables for the browser."""
import json, sys, numpy as np
from madmom.features.downbeats import DBNDownBeatTrackingProcessor

MIN_BPM, MAX_BPM, FPS, THRESH = 55.0, 215.0, 100, 0.05
chunks, index, off = [], {"fps": FPS, "threshold": THRESH, "observation_lambda": None, "bars": {}}, 0

def put(arr, dtype):
    global off
    a = np.ascontiguousarray(arr).astype(dtype)
    raw = a.tobytes(); pad = (-len(raw)) % 8
    chunks.append(raw + b"\0" * pad); start = off; off += len(raw) + pad
    return {"offset": start, "length": int(a.size), "dtype": np.dtype(dtype).name}

for b in [2, 3, 4, 5, 6, 7]:
    p = DBNDownBeatTrackingProcessor(beats_per_bar=[b], fps=FPS, min_bpm=MIN_BPM, max_bpm=MAX_BPM, threshold=THRESH)
    h = p.hmms[0]; tm, om, st = h.transition_model, h.observation_model, h.transition_model.state_space
    init = np.log(h.initial_distribution)
    assert np.allclose(init, init[0]), "initial distribution is not uniform"
    counts = np.diff(tm.pointers); assert counts.max() < 256
    index["observation_lambda"] = float(om.observation_lambda)
    index["bars"][b] = {
        "num_states": int(tm.num_states), "log_initial": float(init[0]),
        "states": put(tm.states, "<u4"), "pointers": put(tm.pointers, "<u4"),
        "log_probabilities": put(tm.log_probabilities, "<f8"),
        "obs_pointers": put(om.pointers, "u1"),
        "beat_numbers": put(st.state_positions.astype(int) + 1, "u1")}
open(sys.argv[1] + ".bin", "wb").write(b"".join(chunks))
json.dump(index, open(sys.argv[1] + ".json", "w"))
print("MB:", round(off / 1e6, 2), "lambda", index["observation_lambda"])
