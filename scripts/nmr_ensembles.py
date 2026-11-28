"""Fetch every deposited NMR model for the NMR test chains (fixes 'first model only' scoring).

An NMR entry deposits an ensemble (typically 10-20 models). Its flexible regions differ between
models, so scoring against model 1 alone penalises predictions that match another, equally valid,
conformer. This writes data/nmr_ensembles/<ID>.npz with
  ca   [n_models, L, 3]  Cα coordinates aligned to the SEQRES (entity) sequence
  mask [n_models, L]     1 where the residue's backbone is present in that model

  python scripts/nmr_ensembles.py --manifest manifest_small.json
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import sys
import tempfile

import gemmi
import numpy as np
import requests

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def ensemble(path: str, entity_id: str, L: int):
    st = gemmi.read_structure(path)
    st.setup_entities()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    ent = next((e for e in st.entities if e.name == str(entity_id)), None)
    if ent is None:
        return None
    cas, masks = [], []
    for model in st:
        ca = np.zeros((L, 3), np.float32)
        mk = np.zeros(L, np.float32)
        for sub in model.subchains():
            if sub.subchain_id() not in ent.subchains:
                continue
            for res in sub:
                if res.label_seq is None or not (1 <= res.label_seq <= L):
                    continue
                atoms = {n: res.find_atom(n, "*") for n in ("N", "CA", "C")}
                if all(atoms.values()):
                    p = atoms["CA"].pos
                    ca[res.label_seq - 1] = (p.x, p.y, p.z)
                    mk[res.label_seq - 1] = 1.0
            break  # first instance of the entity only (single-chain entries)
        cas.append(ca)
        masks.append(mk)
    return np.stack(cas), np.stack(masks)


def fetch(entity: str, out_dir: str):
    out = os.path.join(out_dir, f"{entity}.npz")
    if os.path.exists(out):
        return entity, "cached"
    pdb_id, ent_id = entity.split("_")
    L = len(str(np.load(os.path.join(ROOT, "structures", f"{entity}.npz"))["sequence"]))
    try:
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", timeout=120)
        r.raise_for_status()
        with tempfile.NamedTemporaryFile(suffix=".cif", delete=False) as tmp:
            tmp.write(gzip.decompress(r.content))
            path = tmp.name
        try:
            res = ensemble(path, ent_id, L)
        finally:
            os.unlink(path)
        if res is None:
            return entity, "no_entity"
        np.savez_compressed(out, ca=res[0], mask=res[1])
        return entity, f"ok:{len(res[0])}"
    except Exception as exc:
        return entity, f"error:{type(exc).__name__}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest_small.json")
    args = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, args.manifest)))
    meth = man.get("method", {})
    ids = [e for e in man["test"] if meth.get(e, "").startswith("SOLUTION")]
    out_dir = os.path.join(ROOT, "nmr_ensembles")
    os.makedirs(out_dir, exist_ok=True)
    counts = []
    with cf.ThreadPoolExecutor(8) as pool:
        for e, status in pool.map(lambda x: fetch(x, out_dir), ids):
            if status.startswith("ok"):
                counts.append(int(status.split(":")[1]))
            elif status != "cached":
                print(" ", e, status)
    print(f"{len(ids)} NMR test chains; fetched {len(counts)} new ensembles "
          f"(models per entry: median {int(np.median(counts)) if counts else 0}, max {max(counts) if counts else 0})")


if __name__ == "__main__":
    main()
