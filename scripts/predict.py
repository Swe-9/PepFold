"""Predict a structure from a FASTA file (or --seq) and write PDB with pLDDT in B-factors.

  python scripts/predict.py --ckpt runs/tiny/best.pt --fasta my.fasta --out pred/
  python scripts/predict.py --ckpt runs/tiny/best.pt --seq MKTAYIAK... --msa colabfold
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minifold.data.features import collate, make_features, single_sequence_example  # noqa: E402
from minifold.data.msa import colabfold_msa_batch, encode_msa, parse_a3m  # noqa: E402
from minifold.io import load_model, pick_device, to_pdb  # noqa: E402
from minifold.model.minifold import MiniFold  # noqa: E402


def read_fasta(path):
    recs, name, buf = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if name:
                recs.append((name, "".join(buf)))
            name, buf = line[1:].split()[0], []
        elif line:
            buf.append(line)
    if name:
        recs.append((name, "".join(buf)))
    return recs


@torch.no_grad()
def predict(model: MiniFold, seq: str, msa: np.ndarray | None, device, n_recycle=3, max_msa=64,
            plm_feats: dict | None = None):
    """plm_feats: ESM-2 features from minifold.plm.embed; computed on the fly if the model needs them."""
    if model.cfg.plm_single_dim and plm_feats is None:
        from minifold import plm

        plm_feats = plm.embed(seq, "cpu", plm.variant_for_dim(model.cfg.plm_single_dim))
    ex = single_sequence_example(seq, msa, plm_feats if model.cfg.plm_single_dim else None)
    f = collate(make_features(ex, max_msa=max_msa, rng=None, masked_msa=False), device)
    out = model(f, n_recycle=n_recycle)
    atoms = {k: v[0].float().cpu().numpy() for k, v in out["atoms"].items()}
    plddt = MiniFold.plddt_from_logits(out["plddt_logits"])[0].cpu().numpy()
    return atoms, plddt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fasta")
    ap.add_argument("--seq")
    ap.add_argument("--msa", default="none", help="'none', 'colabfold', or path to .a3m")
    ap.add_argument("--recycle", type=int, default=3)
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    recs = read_fasta(args.fasta) if args.fasta else [("query", args.seq)]
    device = pick_device(args.device)
    model, ck = load_model(args.ckpt, device)
    os.makedirs(args.out, exist_ok=True)
    msas = {}
    if args.msa == "colabfold":
        a3ms = colabfold_msa_batch(dict(recs))
        msas = {k: encode_msa(parse_a3m(v), dict(recs)[k]) for k, v in a3ms.items()}
    elif args.msa not in ("none", ""):
        name, seq = recs[0]
        msas[name] = encode_msa(parse_a3m(open(args.msa).read()), seq)
    for name, seq in recs:
        atoms, plddt = predict(model, seq.upper(), msas.get(name), device, args.recycle)
        path = os.path.join(args.out, f"{name}.pdb")
        with open(path, "w") as fh:
            fh.write(to_pdb(seq.upper(), atoms, plddt))
        print(f"{name}: L={len(seq)} mean pLDDT={plddt.mean():.1f} -> {path}")


if __name__ == "__main__":
    main()
