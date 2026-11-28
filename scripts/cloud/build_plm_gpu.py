"""Compute ESM-2 650M MiniFold features (single [L,1280] + pair [L,L,16], float16) for every chain of a dataset, on
GPU. Same maths as minifold/plm.py (it calls plm.embed). Resumable; stops cleanly after --max-hours.

  python scripts/cloud/build_plm_gpu.py --data /kaggle/working/ops --out-dir plm650 --max-hours 1.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from minifold import plm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="plm650")
    ap.add_argument("--variant", default="esm2_650m")
    ap.add_argument("--max-hours", type=float, default=1.5)
    ap.add_argument("--max-len", type=int, default=1022)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    man = json.load(open(os.path.join(args.data, "manifest.json")))
    ids = list(man.get("train", [])) + list(man.get("test", []))
    out = os.path.join(args.data, args.out_dir)
    os.makedirs(out, exist_ok=True)
    todo = [e for e in ids if not os.path.exists(os.path.join(out, f"{e}.npz"))]
    print(f"{len(todo)} / {len(ids)} chains to embed with {args.variant} on {dev}", flush=True)
    plm.set_model(args.variant)
    c = plm.load_esm(dev, args.variant)
    if dev == "cuda":
        c["model"].half()
    t0 = time.time()
    for i, e in enumerate(todo):
        if time.time() - t0 > args.max_hours * 3600:
            print(f"time limit: {i} embedded this session", flush=True)
            break
        seq = str(np.load(os.path.join(args.data, "structures", f"{e}.npz"))["sequence"])
        if len(seq) > args.max_len:
            continue
        try:
            f = plm.embed(seq, dev, args.variant)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        plm.save(os.path.join(out, f"{e}.npz"), f)
        if (i + 1) % 500 == 0:
            r = (time.time() - t0) / (i + 1)
            print(f"  {i + 1}/{len(todo)}  {r:.3f} s/chain  eta {r * (len(todo) - i - 1) / 3600:.1f} h", flush=True)
    print("plm done", flush=True)


if __name__ == "__main__":
    main()
