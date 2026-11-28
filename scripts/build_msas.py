"""Fetch MSAs for every manifest entry from the ColabFold MMseqs2 server (cached).

Usage: python scripts/build_msas.py [--batch 40] [--max-seqs 256] [--split test]
Missing MSAs are tolerated by training (single-sequence fallback).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minifold.data.msa import colabfold_msa_batch, encode_msa, parse_a3m  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--split", default=None, help="train / test (default: test first, then train)")
    args = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, "manifest.json")))
    out_dir = os.path.join(ROOT, "msa")
    os.makedirs(out_dir, exist_ok=True)
    splits = [args.split] if args.split else ["test", "train"]
    todo = []
    for sp in splits:
        for e in man[sp]:
            if not os.path.exists(os.path.join(out_dir, f"{e}.npz")):
                todo.append(e)
    print(f"{len(todo)} MSAs to fetch", flush=True)
    for i in range(0, len(todo), args.batch):
        chunk = todo[i:i + args.batch]
        seqs = {e: str(np.load(os.path.join(ROOT, "structures", f"{e}.npz"))["sequence"]) for e in chunk}
        # MMseqs2 cannot handle X-only junk; map non-standard letters to X (already done) and go.
        for attempt in range(3):
            try:
                a3ms = colabfold_msa_batch(seqs)
                break
            except Exception as exc:
                print(f"  batch {i}: {exc}; retry in 120 s", flush=True)
                time.sleep(120)
        else:
            continue
        for e, text in a3ms.items():
            msa = encode_msa(parse_a3m(text), seqs[e], max_seqs=args.max_seqs)
            np.savez_compressed(os.path.join(out_dir, f"{e}.npz"), msa=msa)
        depth = [np.load(os.path.join(out_dir, f"{e}.npz"))["msa"].shape[0] for e in a3ms]
        print(f"  {i + len(chunk)}/{len(todo)} done (median depth {int(np.median(depth)) if depth else 0})",
              flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
