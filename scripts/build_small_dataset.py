"""Small-protein MiniFold dataset: PDB chains of 30-80 residues.

Same rules as build_dataset.py, adapted to small proteins:
  * protein, single polymer entity per entry, SEQRES length 30-80
  * X-ray <= 2.5 A  OR  solution NMR (first model only; NMR is the main source of small folds)
  * train: released before 2021-01-01; test: released 2022-01-01 or later
  * one representative per RCSB 30 % identity cluster (X-ray preferred, then best resolution)
  * test clusters must contain NO entity released before 2022 (no >= 30 % homolog at training time),
    and no test cluster may appear in train
  * >= 80 % of residues with resolved backbone; >= 25 resolved residues

Output (separate from the main dataset so nothing already running is disturbed):
  data/structures/<ID>.npz         (shared structure cache; same format)
  data/manifest_small.json         {"train": [...], "test": [...], "*_clusters": {...}, "method": {...}}

  python scripts/build_small_dataset.py
"""

from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import os
import random
import sys
import tempfile

import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minifold.data.pdb import parse_entity_chain  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from build_dataset import GRAPHQL, ROOT, load_clusters, search, term  # noqa: E402

MIN_LEN, MAX_LEN = 30, 80


def group(op, nodes):
    return {"type": "group", "logical_operator": op, "nodes": nodes}


def filters():
    method = group("or", [
        group("and", [term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
                      term("rcsb_entry_info.resolution_combined", "less_or_equal", 2.5)]),
        term("exptl.method", "exact_match", "SOLUTION NMR"),
    ])
    return [
        term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
        term("entity_poly.rcsb_sample_sequence_length", "range",
             {"from": MIN_LEN, "to": MAX_LEN, "include_lower": True, "include_upper": True}),
        term("rcsb_entry_info.polymer_entity_count", "equals", 1),
        method,
    ]


def entry_info(entities):
    """entry id -> (method, resolution) via GraphQL."""
    entries = sorted({e.split("_")[0] for e in entities})
    out = {}
    q = ("query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id exptl{method} "
         "rcsb_entry_info{resolution_combined}}}")
    for i in range(0, len(entries), 500):
        r = requests.post(GRAPHQL, json={"query": q, "variables": {"ids": entries[i:i + 500]}}, timeout=300)
        r.raise_for_status()
        for e in r.json()["data"]["entries"]:
            meth = (e.get("exptl") or [{}])[0].get("method", "")
            res = ((e.get("rcsb_entry_info") or {}).get("resolution_combined") or [None])[0]
            out[e["rcsb_id"]] = (meth, float(res) if res else None)
    return out


def rank(e, info):
    meth, res = info.get(e.split("_")[0], ("", None))
    return (0, res or 9.9) if meth.startswith("X-RAY") else (1, 0.0)  # X-ray first, then resolution


def download_and_parse(entity, out_dir):
    out = os.path.join(out_dir, f"{entity}.npz")
    if os.path.exists(out):
        return entity, "cached"
    pdb_id, ent_id = entity.split("_")
    try:
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", timeout=120)
        r.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
            tmp.write(gzip.decompress(r.content))
            path = tmp.name
        try:
            d = parse_entity_chain(path, ent_id)  # uses model 1 (first NMR conformer)
        finally:
            os.unlink(path)
        L = len(d["sequence"])
        resolved = d["atom_mask"][:, 1].sum()
        if resolved < 0.8 * L or resolved < 25:
            return entity, "too_few_resolved"
        if d["sequence"].count("X") > 0.1 * L:
            return entity, "too_many_unknown"
        np.savez_compressed(out, sequence=np.array(d["sequence"]), coords=d["coords"],
                            atom_mask=d["atom_mask"], resolution=d["resolution"])
        return entity, "ok"
    except Exception as exc:
        return entity, f"error:{type(exc).__name__}"


def main():
    rng = random.Random(0)
    os.makedirs(os.path.join(ROOT, "structures"), exist_ok=True)
    print("searching RCSB ...", flush=True)
    train_pool = search(filters() + [term("rcsb_accession_info.initial_release_date", "less", "2021-01-01")])
    test_pool = search(filters() + [term("rcsb_accession_info.initial_release_date", "greater_or_equal", "2022-01-01")])
    old_all = search([term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
                      term("rcsb_accession_info.initial_release_date", "less", "2022-01-01")])
    print(f"train pool {len(train_pool)}  test pool {len(test_pool)}  pre-2022 protein entities {len(old_all)}",
          flush=True)

    ent2c = load_clusters(os.path.join(ROOT, "clusters-by-entity-30.txt"))
    old_clusters = {ent2c[e] for e in old_all if e in ent2c}
    info = entry_info(train_pool + test_pool)

    def reps(pool):
        best = {}
        for e in pool:
            c = ent2c.get(e)
            if c is None:
                continue
            if c not in best or rank(e, info) < rank(best[c], info):
                best[c] = e
        return best

    train_reps = reps(train_pool)
    test_reps = {c: e for c, e in reps(test_pool).items() if c not in old_clusters and c not in train_reps}
    if os.environ.get("ALL_MEMBERS") == "1":
        # --- "full" mode: every pre-2021 entry in the length range (not just one per cluster), sampled at
        # train time with weight 1 / cluster_size so no family dominates. The test set is UNCHANGED (read from
        # the existing manifest_small.json) so results stay comparable; any training entry whose cluster
        # contains a test chain is dropped (defensive: test clusters are novel by construction).
        old = json.load(open(os.path.join(ROOT, "manifest_small.json")))
        test_cl = set(old["test_clusters"].values())
        members = sorted(e for e in train_pool if e in ent2c and ent2c[e] not in test_cl)
        print(f"full mode: {len(members)} training entries from {len({ent2c[e] for e in members})} clusters",
              flush=True)
        kept, stats = [], {}
        with cf.ThreadPoolExecutor(12) as pool:
            for ent, status in pool.map(lambda e: download_and_parse(e, os.path.join(ROOT, "structures")), members):
                key = status.split(":")[0]
                stats[key] = stats.get(key, 0) + 1
                if status in ("ok", "cached"):
                    kept.append(ent)
        print(f"  train: kept {len(kept)} / {len(members)}  {stats}", flush=True)
        size = {}
        for e in kept:
            size[ent2c[e]] = size.get(ent2c[e], 0) + 1
        man = {"train": kept, "test": old["test"], "test_clusters": old["test_clusters"],
               "train_clusters": {e: ent2c[e] for e in kept},
               "sample_weights": {e: 1.0 / size[ent2c[e]] for e in kept},
               "method": {e: info.get(e.split("_")[0], ("", None))[0] for e in kept} | old["method"]}
        with open(os.path.join(ROOT, "manifest_small_full.json"), "w") as f:
            json.dump(man, f, indent=1)
        print(f"done: manifest_small_full.json  train {len(kept)} entries / {len(size)} clusters "
              f"(effective clusters per epoch = {len(size)}), test {len(man['test'])}", flush=True)
        return
    print(f"train clusters {len(train_reps)}  novel test clusters {len(test_reps)}", flush=True)

    man = {}
    for split, rp in (("train", train_reps), ("test", test_reps)):
        ents = sorted(rp.values())
        rng.shuffle(ents)
        kept, stats = [], {}
        with cf.ThreadPoolExecutor(12) as pool:
            for ent, status in pool.map(lambda e: download_and_parse(e, os.path.join(ROOT, "structures")), ents):
                key = status.split(":")[0]
                stats[key] = stats.get(key, 0) + 1
                if status in ("ok", "cached"):
                    kept.append(ent)
        print(f"  {split}: kept {len(kept)} / {len(ents)}  {stats}", flush=True)
        man[split] = kept
        man[f"{split}_clusters"] = {e: ent2c[e] for e in kept}
    man["method"] = {e: info.get(e.split("_")[0], ("", None))[0] for e in man["train"] + man["test"]}
    with open(os.path.join(ROOT, "manifest_small.json"), "w") as f:
        json.dump(man, f, indent=1)
    n_nmr = {s: sum(man["method"][e].startswith("SOLUTION") for e in man[s]) for s in ("train", "test")}
    print(f"done: train {len(man['train'])} (NMR {n_nmr['train']}), test {len(man['test'])} (NMR {n_nmr['test']})",
          flush=True)


if __name__ == "__main__":
    main()
