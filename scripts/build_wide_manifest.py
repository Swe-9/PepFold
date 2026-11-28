"""Training manifest for the "wide" fine-tune (30-150 aa) with extra weight on the weak subsets.

train = small-protein mix (30-80 aa + general <= 120 aa) + every general-manifest training chain of 81-150 aa.
test  = the 253-chain small test set + the general test chains of 81-150 aa (tagged in "test_groups").

Sampling weight = cluster weight (1 / cluster size, from the source manifests) x boost, where
boost = 2.0 for chains of 30-50 aa and 1.5 for NMR chains (multiplicative), to target the two weakest groups.

  python scripts/build_wide_manifest.py   ->  data/manifest_wide.json
"""

from __future__ import annotations

import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
BOOST_SHORT, BOOST_NMR = 2.0, 1.5


def length(i):
    return int(np.load(os.path.join(D, "structures", f"{i}.npz"))["atom_mask"].shape[0])


def main():
    sm = json.load(open(os.path.join(D, "manifest_small_full_mix.json")))
    g = json.load(open(os.path.join(D, "manifest.json")))
    train = list(sm["train"])
    weights = dict(sm["sample_weights"])
    clusters = dict(sm["train_clusters"])
    seen = set(train)
    # general-manifest cluster sizes, for 1/size weights on the new chains
    gsize = {}
    for c in g["train_clusters"].values():
        gsize[c] = gsize.get(c, 0) + 1
    added = 0
    for i in g["train"]:
        if i in seen:
            continue
        L = length(i)
        if 81 <= L <= 150:
            train.append(i)
            clusters[i] = g["train_clusters"][i]
            weights[i] = 1.0 / gsize[g["train_clusters"][i]]
            added += 1
    method = sm["method"]
    n_short = n_nmr = 0
    for i in train:
        L = length(i)
        b = 1.0
        if 30 <= L <= 50:
            b *= BOOST_SHORT; n_short += 1
        if method.get(i) == "SOLUTION NMR":
            b *= BOOST_NMR; n_nmr += 1
        weights[i] = weights.get(i, 1.0) * b
    mid_test = [i for i in g["test"] if 81 <= length(i) <= 150]
    out = {
        "train": train, "train_clusters": clusters, "sample_weights": weights, "method": method,
        "test": list(sm["test"]) + mid_test,
        "test_clusters": {**sm["test_clusters"], **{i: g["test_clusters"][i] for i in mid_test}},
        "test_groups": {"small_30_80": list(sm["test"]), "mid_81_150": mid_test},
        "note": f"small mix + {added} general 81-150 aa chains; boost x{BOOST_SHORT} for 30-50 aa, x{BOOST_NMR} for NMR",
    }
    json.dump(out, open(os.path.join(D, "manifest_wide.json"), "w"))
    print(f"train {len(train)} (+{added} chains of 81-150 aa; {n_short} short, {n_nmr} NMR boosted)  "
          f"test {len(out['test'])} ({len(mid_test)} of 81-150 aa)")


if __name__ == "__main__":
    main()
