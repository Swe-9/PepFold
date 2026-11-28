"""Accuracy of the structure the website shows first, on the time-split test chains of 30-150 aa.

The site's primary structure comes from (1) an exact-sequence AlphaFold DB entry, else (2) ESMFold (public ESM Atlas
API, the same request the browser makes), else (3) MiniFold. AlphaFold DB is skipped here: test chains are new PDB
entries whose AFDB model may have been trained on them, so it would flatter the score. This script scores ESMFold
and MiniFold against the experimental structure (TM-score, sequence-dependent, normalised by the native length).

  .venv/bin/python scripts/eval_site_pipeline.py            -> reports/eval_site_pipeline.json
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import time

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from minifold.data.features import load_example  # noqa: E402
from minifold.metrics import tm_score_seq, lddt_ca  # noqa: E402

CACHE = os.path.join(ROOT, "data", "esmfold_cache")


def esmfold_pdb(eid, seq):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{eid}.pdb")
    if os.path.exists(path):
        return open(path).read()
    for k in range(5):
        try:
            r = requests.post("https://api.esmatlas.com/foldSequence/v1/pdb/", data=seq, timeout=300,
                              headers={"Content-Type": "text/plain"})
            if r.status_code == 200 and "ATOM" in r.text:
                open(path, "w").write(r.text)
                return r.text
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    return None


def ca_from_pdb(pdb, L):
    ca = {}
    for line in pdb.splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            ca[int(line[22:26])] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    return np.array([ca[i + 1] for i in range(L)], dtype=np.float32) if len(ca) == L else None


def main():
    import torch

    man = json.load(open(os.path.join(ROOT, "data", "manifest_wide.json")))
    groups = man["test_groups"]
    novel = set(json.load(open(os.path.join(ROOT, "data", "structural_filter.json")))["novel"])
    mf = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "reports", "eval_small650_best.json")))["per_target"]}
    ids = groups["small_30_80"] + groups["mid_81_150"]
    rows = []

    def one(e):
        ex = load_example(os.path.join(ROOT, "data", "structures", f"{e}.npz"), None)
        seq, true_ca, mask = ex["sequence"], ex["coords"][:, 1], ex["atom_mask"][:, 1]
        pdb = esmfold_pdb(e, seq)
        pred = ca_from_pdb(pdb, len(seq)) if pdb else None
        if pred is None:
            return {"id": e, "length": len(seq), "esmfold": None}
        m = mask > 0
        tm = tm_score_seq(pred[m], true_ca[m])
        ld = float(lddt_ca(torch.as_tensor(pred)[None], torch.as_tensor(true_ca)[None], torch.as_tensor(mask)[None]))
        return {"id": e, "length": len(seq), "esmfold": {"tm_seq": tm, "lddt_ca": ld}}

    with cf.ThreadPoolExecutor(4) as pool:
        for n, r in enumerate(pool.map(one, ids), 1):
            r["group"] = "30-80" if r["id"] in set(groups["small_30_80"]) else "81-150"
            r["novel_fold"] = r["id"] in novel
            if r["id"] in mf:
                r["minifold"] = {"tm_seq": mf[r["id"]]["tm_seq"], "lddt_ca": mf[r["id"]]["lddt_ca"]}
            rows.append(r)
            if n % 25 == 0:
                print(f"{n}/{len(ids)}", flush=True)

    def summ(sel, key):
        v = [r[key]["tm_seq"] for r in sel if r.get(key)]
        return {"n": len(v), "correct_fold": int(sum(t >= 0.5 for t in v)),
                "frac": round(float(np.mean([t >= 0.5 for t in v])), 3) if v else None,
                "mean_tm": round(float(np.mean(v)), 3) if v else None}

    out = {"per_target": rows, "summary": {}}
    for name, sel in (("all 30-150", rows), ("30-80", [r for r in rows if r["group"] == "30-80"]),
                      ("81-150", [r for r in rows if r["group"] == "81-150"]),
                      ("novel fold (30-80)", [r for r in rows if r["novel_fold"]])):
        out["summary"][name] = {"esmfold": summ(sel, "esmfold"), "minifold": summ(sel, "minifold")}
        print(f"{name:20s} ESMFold {out['summary'][name]['esmfold']}  MiniFold {out['summary'][name]['minifold']}")
    json.dump(out, open(os.path.join(ROOT, "reports", "eval_site_pipeline.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
