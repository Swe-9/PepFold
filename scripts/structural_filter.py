"""Structural-redundancy check of the test set against every chain used in any training run.

The original test split filters by sequence (30 % identity clusters) and release date only. Here every test chain
is TM-aligned (tmtools / TM-align) against the union of all training manifests. A test chain is flagged as having a
structural homolog in training when the best TM-score, normalised by the test chain length, is >= --threshold
(default 0.5 = same fold, the usual cut-off).

Writes data/structural_filter.json:
  {"threshold", "n_train", "per_target": {id: {"best_tm", "best_train"}}, "novel": [ids], "redundant": [ids]}

Usage: .venv/bin/python scripts/structural_filter.py [--workers 6]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
S = os.path.join(DATA, "structures")
TRAIN_MANIFESTS = ["manifest.json", "manifest_1500.json", "manifest_small.json", "manifest_small_mix.json",
                   "manifest_small_full.json", "manifest_small_full_mix.json"]


def load(i):
    d = np.load(os.path.join(S, f"{i}.npz"))
    m = d["atom_mask"][:, 1] > 0
    seq = "".join(np.array(list(str(d["sequence"])))[m])
    return d["coords"][m, 1].astype(np.float64), seq


_TRAIN = None


def _init(train_ids):
    global _TRAIN
    _TRAIN = [(i, *load(i)) for i in train_ids]


def best_hit(tid):
    from tmtools import tm_align

    ca, seq = load(tid)
    best, who = 0.0, None
    for i, tca, tseq in _TRAIN:
        if len(tca) < 0.5 * len(ca) * 0.5:  # far too short to cover half the test chain at TM >= 0.5
            continue
        tm = tm_align(ca, tca, seq, tseq).tm_norm_chain1  # normalised by the test chain
        if tm > best:
            best, who = tm, i
    return tid, round(float(best), 4), who


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--test-manifest", default="manifest_small_full_mix.json")
    ap.add_argument("--out", default=os.path.join(DATA, "structural_filter.json"))
    args = ap.parse_args()

    train = set()
    for f in TRAIN_MANIFESTS:
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            train |= set(json.load(open(p))["train"])
    test = json.load(open(os.path.join(DATA, args.test_manifest)))["test"]
    train = sorted(t for t in train if t not in set(test) and os.path.exists(os.path.join(S, f"{t}.npz")))
    print(f"test {len(test)} x train {len(train)}", flush=True)

    t0 = time.time()
    part = args.out + ".partial"  # checkpoint so an interrupted run resumes where it stopped
    per = json.load(open(part)) if os.path.exists(part) else {}
    todo = [t for t in test if t not in per]
    print(f"resuming: {len(per)} done, {len(todo)} to go", flush=True)
    with Pool(args.workers, initializer=_init, initargs=(train,)) as pool:
        for n, (tid, tm, who) in enumerate(pool.imap_unordered(best_hit, todo), 1):
            per[tid] = {"best_tm": tm, "best_train": who}
            json.dump(per, open(part, "w"))
            if n % 10 == 0:
                print(f"{len(per)}/{len(test)}  {time.time() - t0:.0f}s", flush=True)
    novel = sorted(t for t in test if per[t]["best_tm"] < args.threshold)
    out = {"threshold": args.threshold, "n_train": len(train), "per_target": per, "novel": novel,
           "redundant": sorted(set(test) - set(novel))}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"novel {len(novel)} / {len(test)} (best TM < {args.threshold})  -> {args.out}")


if __name__ == "__main__":
    main()
