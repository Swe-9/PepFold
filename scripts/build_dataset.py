"""Build the MiniFold dataset from the live PDB.

Steps
1. RCSB search: X-ray, <= 2.5 A, single-entity single-chain protein entries,
   SEQRES length 40-256. Train pool: released before 2021-01-01.
   Test pool: released 2022-01-01 or later.
2. Redundancy reduction with RCSB's 30 % sequence-identity entity clusters:
   one representative per cluster (best resolution).
3. Novelty filter for test: a test cluster must not contain ANY polymer entity
   released before 2022-01-01 (any method, any oligomeric state). This makes
   the test set "no >30 % identity homolog in the PDB at training time".
4. Download mmCIF, parse backbone, store data/structures/<ID>.npz.

Usage: python scripts/build_dataset.py --n-train 1500 --n-test 100
"""

from __future__ import annotations

import argparse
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

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
CLUSTERS = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-30.txt"
GRAPHQL = "https://data.rcsb.org/graphql"


def term(attr, op, value):
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attr, "operator": op, "value": value}}


def search(nodes, return_type="polymer_entity"):
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes},
         "return_type": return_type, "request_options": {"return_all_hits": True}}
    r = requests.post(SEARCH, json=q, timeout=600)
    r.raise_for_status()
    return [h["identifier"] for h in r.json().get("result_set", [])]


def base_filters():
    return [
        term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
        term("entity_poly.rcsb_sample_sequence_length", "range",
             {"from": 40, "to": 256, "include_lower": True, "include_upper": True}),
        term("rcsb_entry_info.resolution_combined", "less_or_equal", 2.5),
        term("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
        term("rcsb_entry_info.polymer_entity_count", "equals", 1),
        term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
    ]


def load_clusters(path):
    if not os.path.exists(path):
        r = requests.get(CLUSTERS, timeout=600)
        r.raise_for_status()
        with open(path, "w") as f:
            f.write(r.text)
    ent2c = {}
    with open(path) as f:
        for ci, line in enumerate(f):
            for e in line.split():
                ent2c[e.upper()] = ci
    return ent2c


def fetch_resolutions(entities):
    """entry id -> resolution via GraphQL (batched)."""
    entries = sorted({e.split("_")[0] for e in entities})
    res = {}
    for i in range(0, len(entries), 500):
        chunk = entries[i:i + 500]
        q = "query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id rcsb_entry_info{resolution_combined}}}"
        r = requests.post(GRAPHQL, json={"query": q, "variables": {"ids": chunk}}, timeout=300)
        r.raise_for_status()
        for e in r.json()["data"]["entries"]:
            rc = (e.get("rcsb_entry_info") or {}).get("resolution_combined") or [9.9]
            res[e["rcsb_id"]] = float(rc[0])
    return res


def pick_representatives(entities, ent2c, res):
    best = {}
    for e in entities:
        c = ent2c.get(e)
        if c is None:
            continue
        r = res.get(e.split("_")[0], 9.9)
        if c not in best or r < best[c][1]:
            best[c] = (e, r)
    return {c: e for c, (e, _) in best.items()}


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
            d = parse_entity_chain(path, ent_id)
        finally:
            os.unlink(path)
        resolved = d["atom_mask"][:, 1].sum()
        if resolved < 0.8 * len(d["sequence"]) or resolved < 40:
            return entity, "too_few_resolved"
        if d["sequence"].count("X") > 0.1 * len(d["sequence"]):
            return entity, "too_many_unknown"
        np.savez_compressed(out, sequence=np.array(d["sequence"]), coords=d["coords"],
                            atom_mask=d["atom_mask"], resolution=d["resolution"])
        return entity, "ok"
    except Exception as exc:  # network / parse failure: skip entity
        return entity, f"error:{type(exc).__name__}:{exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(os.path.join(ROOT, "structures"), exist_ok=True)

    print("searching RCSB ...", flush=True)
    train_pool = search(base_filters() + [term("rcsb_accession_info.initial_release_date", "less", "2021-01-01")])
    test_pool = search(base_filters() + [term("rcsb_accession_info.initial_release_date", "greater_or_equal", "2022-01-01")])
    old_all = search([term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
                      term("rcsb_accession_info.initial_release_date", "less", "2022-01-01")])
    print(f"train pool {len(train_pool)}  test pool {len(test_pool)}  pre-2022 protein entities {len(old_all)}")

    ent2c = load_clusters(os.path.join(ROOT, "clusters-by-entity-30.txt"))
    old_clusters = {ent2c[e] for e in old_all if e in ent2c}
    res = fetch_resolutions(train_pool + test_pool)

    train_reps = pick_representatives(train_pool, ent2c, res)
    test_reps = {c: e for c, e in pick_representatives(test_pool, ent2c, res).items()
                 if c not in old_clusters}
    print(f"train clusters {len(train_reps)}  novel test clusters {len(test_reps)}")

    def take(reps, n):
        ents = sorted(reps.values())
        rng.shuffle(ents)
        return ents

    manifest = {}
    for split, reps, n in (("train", train_reps, args.n_train), ("test", test_reps, args.n_test)):
        cands = take(reps, n)
        kept, i = [], 0
        with cf.ThreadPoolExecutor(args.workers) as pool:
            while len(kept) < n and i < len(cands):
                batch = cands[i:i + 2 * args.workers]
                i += len(batch)
                for ent, status in pool.map(lambda e: download_and_parse(e, os.path.join(ROOT, "structures")), batch):
                    if status in ("ok", "cached") and len(kept) < n:
                        kept.append(ent)
                    elif not status.startswith(("ok", "cached")):
                        print(f"  skip {ent}: {status[:100]}")
                print(f"  {split}: {len(kept)}/{n}", flush=True)
        manifest[split] = kept
        manifest[f"{split}_clusters"] = {e: ent2c[e] for e in kept}

    with open(os.path.join(ROOT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("done:", {k: len(v) for k, v in manifest.items() if k in ("train", "test")})


if __name__ == "__main__":
    main()
