#!/usr/bin/env python3
"""
Run meter.py over a folder of labeled clips and report accuracy.

  python test_meter.py clips              # uses clips/labels.json
  python test_meter.py clips --save results.json

labels.json maps file name -> time signature, a list of acceptable ones
(e.g. "Heebie Jeebies.m4a": ["4/4", "2/2"]), or for a shuffle written one way
and felt another: {"exact": "4/4", "feel": "compound duple"}.

Two scores:
  Feel  (headline) - right feel family: straight 2/4 (2/4, 4/4, 2/2), waltz
                     (3/4), beats-in-threes (6/8, 12/8), slip jig (9/8),
                     fives, sevens.
  Exact            - right written time signature.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--labels", help="labels file (default <folder>/labels.json)")
    ap.add_argument("--save")
    args = ap.parse_args()

    labels = json.load(open(args.labels or os.path.join(args.folder, "labels.json")))
    rows, per = [], defaultdict(lambda: [0, 0, 0])
    for name, truth in sorted(labels.items()):
        feel_override = None
        if isinstance(truth, dict):            # e.g. a shuffle: written 4/4, felt in threes
            feel_override = truth.get("feel")
            truth = truth["exact"]
        truths = truth if isinstance(truth, list) else [truth]
        r = meter.analyze(os.path.join(args.folder, name))
        pred = r.get("time_signature")
        true_feels = {feel_override} if feel_override else {meter.family_of(t) for t in truths}
        feel_ok = meter.family_of(pred) in true_feels
        exact_ok = pred in truths
        key = truths[0]
        per[key][0] += 1; per[key][1] += feel_ok; per[key][2] += exact_ok
        rows.append(dict(r, truth=truths, feel_correct=feel_ok, exact_correct=exact_ok))
        print("%-34s truth %-9s | feel %-15s %3.0f%% %-4s | written %-5s %3.0f%% %s" % (
            name[:34], "/".join(truths), r.get("feel"), 100 * r.get("feel_confidence", 0),
            "OK" if feel_ok else "MISS", pred, 100 * r.get("phrasing_confidence", 0),
            "OK" if exact_ok else "-"), flush=True)

    n = len(rows)
    f = sum(r["feel_correct"] for r in rows); e = sum(r["exact_correct"] for r in rows)
    print("\nPer true meter (feel / exact):")
    for k, (t, a, b) in sorted(per.items()):
        print("  %-5s %d/%d  %d/%d" % (k, a, t, b, t))
    print("FEEL:  %d/%d (%.0f%%)" % (f, n, 100 * f / n))
    print("EXACT: %d/%d (%.0f%%)" % (e, n, 100 * e / n))
    for lo, hi in ((0.75, 1.01), (0.5, 0.75), (0, 0.5)):
        sel = [r for r in rows if lo <= r.get("feel_confidence", 0) < hi]
        if sel:
            print("  feel confidence %.2f-%.2f: %d clips, %.0f%% feel-correct" % (
                lo, min(hi, 1), len(sel), 100 * sum(r["feel_correct"] for r in sel) / len(sel)))
    if args.save:
        json.dump(rows, open(args.save, "w"), indent=1)


if __name__ == "__main__":
    main()
