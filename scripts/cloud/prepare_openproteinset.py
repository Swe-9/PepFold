"""Build an AlphaFold-scale MiniFold training set from OpenProteinSet (public, no AWS account needed).

OpenProteinSet (Ahdritz et al. 2023; https://registry.opendata.aws/openfold/, CC BY 4.0) is the
data OpenFold used to retrain AlphaFold 2: every PDB chain up to 2021-12 with precomputed
UniRef90 / BFD+Uniclust / MGnify MSAs and PDB70 template hits.

  s3://openfold/data_caches/chain_data_cache.json   634k chains: release date, seq, resolution, cluster
  s3://openfold/alignment_db/alignment_db.index     every chain -> (shard, byte offset, length) per file
  s3://openfold/alignment_db/alignment_db_{0..11}.db 12 shards, ~0.65 TB total (read via HTTP byte ranges,
                                                     so only the bytes for selected chains are downloaded)
  RCSB mmCIF (files.rcsb.org)                        coordinates (fetched per entry)

Output (same format as the laptop pipeline, so train.py works unchanged):
  <out>/structures/<ID>.npz   sequence + backbone coords
  <out>/msa/<ID>.npz          int8 MSA [N<=--max-seqs, L] merged from uniref90 + bfd_uniclust + mgnify
  <out>/manifest.json         {"train": [...], "test": [...]} with --train-cutoff / --test-start dates
  <out>/sample_weights.json   chain -> 1 / cluster_size (AF2-style cluster-balanced sampling)

Selection mirrors AlphaFold 2 / OpenFold: resolution <= 9 A, length >= 10, release < cutoff,
no chain dominated (>80 %) by a single residue type; sampling weight 1/cluster_size at train time.

Run on a cloud VM near us-west-2 (where the bucket lives), e.g.:
  python scripts/cloud/prepare_openproteinset.py --out /data/ops --workers 64
  python scripts/cloud/prepare_openproteinset.py --out /data/ops --limit 2000   # quick smoke test
Resumable: existing outputs are skipped.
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
import time

import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from minifold.data.msa import encode_msa, parse_a3m  # noqa: E402
from minifold.data.pdb import entity_of_auth_chain, parse_entity_chain  # noqa: E402

S3 = "https://openfold.s3.amazonaws.com"
RCSB_CIF = "https://files.rcsb.org/download/{}.cif.gz"
MSA_FILES = ("uniref90_hits.a3m", "bfd_uniclust_hits.a3m", "mgnify_hits.a3m")
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "minifold-cloud/0.1"


def get(url, timeout=120, tries=4):
    for i in range(tries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    return None


def load_json_cached(url, path):
    if not os.path.exists(path):
        r = get(url, timeout=1800)
        if r is None:
            raise RuntimeError(f"could not download {url}")
        with open(path, "wb") as f:
            f.write(r.content)
    return open(path).read()


def get_range(url, start, length, timeout=120, tries=4):
    hdr = {"Range": f"bytes={start}-{start + length - 1}"}
    for i in range(tries):
        try:
            r = SESSION.get(url, headers=hdr, timeout=timeout)
            if r.status_code in (200, 206):
                return r.content.decode("utf-8", errors="replace")
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    return None


def merged_msa(chain: str, index: dict, query: str, max_seqs: int) -> np.ndarray | None:
    entry = index.get(chain)
    if entry is None:
        return None
    files = {name: (off, ln) for name, off, ln in entry["files"]}
    seqs, ok = [], False
    for fn in MSA_FILES:
        if fn not in files:
            continue
        text = get_range(f"{S3}/alignment_db/{entry['db']}", *files[fn])
        if text is None:
            continue
        ok = True
        seqs += parse_a3m(text)[1:]  # drop each file's query row
    if not ok:
        return None
    return encode_msa(seqs, query, max_seqs=max_seqs)


def process(chain: str, info: dict, index: dict, out: str, max_seqs: int):
    pdb_id, auth = chain.split("_")
    s_path = os.path.join(out, "structures", f"{chain}.npz")
    m_path = os.path.join(out, "msa", f"{chain}.npz")
    if os.path.exists(s_path) and os.path.exists(m_path):
        return chain, "cached"
    try:
        r = get(RCSB_CIF.format(pdb_id.upper()))
        if r is None:
            return chain, "no_cif"
        with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
            tmp.write(gzip.decompress(r.content))
            path = tmp.name
        try:
            ent = entity_of_auth_chain(path, auth)
            if ent is None:
                return chain, "no_entity"
            d = parse_entity_chain(path, ent)
        finally:
            os.unlink(path)
        if d["sequence"] != info["seq"] and len(d["sequence"]) != len(info["seq"]):
            return chain, "seq_mismatch"
        if d["atom_mask"][:, 1].sum() < 0.5 * len(d["sequence"]) or d["atom_mask"][:, 1].sum() < 10:
            return chain, "too_few_resolved"
        msa = merged_msa(chain, index, d["sequence"], max_seqs)
        if msa is None:
            return chain, "no_msa"
        np.savez_compressed(s_path, sequence=np.array(d["sequence"]), coords=d["coords"],
                            atom_mask=d["atom_mask"], resolution=d["resolution"])
        np.savez_compressed(m_path, msa=msa)
        return chain, "ok"
    except Exception as exc:
        return chain, f"error:{type(exc).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-cutoff", default="2021-01-01")
    ap.add_argument("--max-resolution", type=float, default=9.0)
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=2000)
    ap.add_argument("--max-seqs", type=int, default=1024)
    ap.add_argument("--one-per-sequence", dest="one_per_cluster", action="store_true",
                    help="keep one chain per unique sequence (drops identical copies)")
    ap.add_argument("--limit", type=int, default=0, help="debug: process at most N chains")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for sub in ("structures", "msa"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    print("downloading OpenProteinSet caches ...", flush=True)
    cache = json.loads(load_json_cached(f"{S3}/data_caches/chain_data_cache.json",
                                        os.path.join(args.out, "chain_data_cache.json")))
    index = json.loads(load_json_cached(f"{S3}/alignment_db/alignment_db.index",
                                        os.path.join(args.out, "alignment_db.index")))

    def keep(v):
        s = v["seq"]
        if not (args.min_len <= len(s) <= args.max_len):
            return False
        if v["release_date"] >= args.train_cutoff or (v["resolution"] or 99) > args.max_resolution:
            return False
        return max(s.count(c) for c in set(s)) <= 0.8 * len(s)

    chains = sorted(c for c, v in cache.items() if keep(v))
    if args.one_per_cluster:
        # one chain per unique sequence (identical chains share MSAs and add no information)
        seen, picked = set(), []
        for c in chains:
            key = cache[c]["seq"]
            if key not in seen:
                seen.add(key)
                picked.append(c)
        chains = picked
    random.Random(args.seed).shuffle(chains)
    if args.limit:
        chains = chains[: args.limit]
    print(f"{len(chains)} chains selected (cutoff {args.train_cutoff}, res <= {args.max_resolution} A)", flush=True)

    kept, stats, t0 = [], {}, time.time()
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(process, c, cache[c], index, args.out, args.max_seqs): c for c in chains}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            c, status = fut.result()
            stats[status.split(":")[0]] = stats.get(status.split(":")[0], 0) + 1
            if status in ("ok", "cached"):
                kept.append(c)
            if i % 1000 == 0:
                rate = i / (time.time() - t0)
                print(f"  {i}/{len(chains)}  kept {len(kept)}  {rate:.1f}/s  eta {(len(chains) - i) / rate / 3600:.1f} h  {stats}",
                      flush=True)

    weights = {c: 1.0 / max(1, cache[c]["cluster_size"]) for c in kept}
    manifest_path = os.path.join(args.out, "manifest.json")
    man = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    man["train"] = sorted(kept)
    man.setdefault("test", [])
    json.dump(man, open(manifest_path, "w"), indent=1)
    json.dump(weights, open(os.path.join(args.out, "sample_weights.json"), "w"))
    print(f"done: {len(kept)} training chains -> {manifest_path}  {stats}", flush=True)


if __name__ == "__main__":
    main()
