"""Precompute ESM-2 features for every manifest entry (train + test), cached as float16 npz.

  python scripts/build_plm.py [--device mps]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minifold import plm  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--manifest", default="manifest.json")
    ap.add_argument("--variant", default="esm2_150m", choices=list(plm.VARIANTS))
    args = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, args.manifest)))
    ids = man["test"] + man["train"]
    plm.set_model(args.variant)
    todo = [e for e in ids if not os.path.exists(plm.cache_path(ROOT, e))]
    print(f"{len(todo)} / {len(ids)} to embed", flush=True)
    t0 = time.time()
    for i, e in enumerate(todo):
        seq = str(np.load(os.path.join(ROOT, "structures", f"{e}.npz"))["sequence"])
        plm.save(plm.cache_path(ROOT, e), plm.embed(seq, args.device))
        if (i + 1) % 50 == 0:
            rate = (time.time() - t0) / (i + 1)
            print(f"  {i + 1}/{len(todo)}  {rate:.2f} s/seq  eta {rate * (len(todo) - i - 1) / 60:.1f} min", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
