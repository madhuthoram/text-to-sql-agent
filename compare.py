"""Compare ideas on the practice questions, by the rules of results/v2/PLAN.md.

    python compare.py results/v2/practice/coder.jsonl results/v2/practice/arctic.jsonl"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from t2s.confidence import predict_unseen
from t2s.metrics import area, auroc, interval
from t2s.pick import ONE, TWO, options, options_of_two, pick_unseen


def main(*paths):
    runs = {Path(p).stem: {r["id"]: r for r in map(json.loads, open(p)) if r["gold_works"]} for p in paths}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())), key=int)
    dbs = np.array([next(iter(runs.values()))[i]["db"] for i in ids])
    results = {}
    for name, r in runs.items():
        rows = [r[i] for i in ids]
        right = np.array([x["correct"] for x in rows])
        results[name] = right, predict_unseen([x["signals"] for x in rows], right, dbs)
        results[f"{name} + pick"] = pick_unseen([options(x) for x in rows], dbs, ONE)
        print(f"{name:16} one answer {np.mean([x['tries'][0]['correct'] for x in rows]):.3f}   any of the tries {np.mean([any(t['correct'] for t in x['tries']) for x in rows]):.3f}"
              f"   {np.median([x['seconds'] for x in rows]):.0f} s")
    for (a, ra), (b, rb) in itertools.combinations(runs.items(), 2):
        results[f"{a} & {b}"] = pick_unseen([options_of_two(ra[i], rb[i]) for i in ids], dbs, TWO)
    base = next(iter(results.values()))
    print(f"\n{len(ids)} questions{'':22} right   average error   knows   answered when 20% / 30% may be wrong   change of average error (95% range)")
    for name, (right, sure) in results.items():
        def share(limit):
            order = np.argsort(-sure, kind="stable")
            wrong = np.cumsum(~right[order]) / np.arange(1, len(order) + 1)
            fine = np.flatnonzero(wrong <= limit)
            return (fine[-1] + 1) / len(order) if len(fine) else 0.0
        low, high = interval(lambda r, s, r0, s0: area(s, r) - area(s0, r0), right, sure, *base, rounds=200)
        print(f"{name:34} {right.mean():.3f}   {area(sure, right):.3f}   {auroc(sure, right):.3f}   {share(0.2):.2f} / {share(0.3):.2f}   {area(sure, right) - area(base[1], base[0]):+.3f} ({low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
