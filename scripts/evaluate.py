"""Evaluate a checkpoint on the time-split test set (or the held-out train split).

Reports per-target lDDT-CA, CA-RMSD, TM-score (TM-align and sequence-dependent),
mean pLDDT and its correlation with lDDT. Optional baselines:
  --esmfold     ESMFold predictions via the public ESM Atlas API (cached)
  a 'random-coil' baseline (ideal extended chain) is always included.

  python scripts/evaluate.py --ckpt runs/tiny/best.pt --out reports/eval_tiny.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import requests
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minifold.data.features import load_example  # noqa: E402
from minifold.io import load_model, pick_device, to_pdb  # noqa: E402
from minifold.metrics import kabsch_rmsd, lddt_ca, tm_score, tm_score_seq  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from predict import predict  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def score(pred_ca, true_ca, mask, seq):
    m = mask.astype(bool)
    p, t = pred_ca[m], true_ca[m]
    s = "".join(c for c, k in zip(seq, m) if k)
    lddt = float(lddt_ca(torch.as_tensor(pred_ca)[None], torch.as_tensor(true_ca)[None],
                         torch.as_tensor(mask, dtype=torch.float32)[None]))
    return {"lddt_ca": lddt, "rmsd_ca": kabsch_rmsd(p, t), "tm_align": tm_score(p, t, s),
            "tm_seq": tm_score_seq(p, t)}


def score_ensemble(pred_ca, seq, ens_path):
    """Score against every deposited NMR model; return the best-matching model's scores (by TM-score)
    plus the ensemble mean. Residues absent from a model are masked in that model only."""
    d = np.load(ens_path)
    best, allr = None, []
    for ca, mk in zip(d["ca"], d["mask"]):
        if mk.sum() < 10:
            continue
        r = score(pred_ca, ca, mk, seq)
        allr.append(r)
        if best is None or r["tm_seq"] > best["tm_seq"]:
            best = r
    if best is None:
        return None
    return {**{f"best_{k}": v for k, v in best.items()},
            **{f"mean_{k}": float(np.mean([r[k] for r in allr])) for k in ("tm_seq", "lddt_ca", "rmsd_ca")},
            "n_models": len(allr)}


def esmfold_ca(seq, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{abs(hash(seq)) % 10**12}.pdb")
    if not os.path.exists(path):
        for _ in range(3):
            r = requests.post("https://api.esmatlas.com/foldSequence/v1/pdb/", data=seq, timeout=300)
            if r.status_code == 200 and "ATOM" in r.text:
                open(path, "w").write(r.text)
                break
            time.sleep(10)
        else:
            return None
    ca = {}
    for line in open(path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            ca[int(line[22:26])] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    if len(ca) != len(seq):
        return None
    return np.array([ca[i + 1] for i in range(len(seq))], dtype=np.float32)


def extended_chain(L):
    # Straight-ish zig-zag CA trace, 3.8 A spacing: a no-information baseline.
    x = np.arange(L) * 3.3
    y = np.where(np.arange(L) % 2 == 0, 0.0, 1.85)
    return np.stack([x, y, np.zeros(L)], -1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--recycle", type=int, default=3)
    ap.add_argument("--esmfold", action="store_true")
    ap.add_argument("--single-seq", action="store_true", help="ignore MSAs (ablation)")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "eval.json"))
    ap.add_argument("--pdb-dir", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--manifest", default="manifest.json", help="e.g. manifest_small.json for the 30-80 aa test set")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N targets")
    args = ap.parse_args()

    device = pick_device(args.device)
    model, ck = load_model(args.ckpt, device)
    plm_dir = None
    if model.cfg.plm_single_dim:
        from minifold import plm as _plm

        plm_dir = _plm.cache_dir(_plm.variant_for_dim(model.cfg.plm_single_dim))
    man = json.load(open(os.path.join(ROOT, "data", args.manifest)))
    ids = man[args.split] if args.split == "test" else man["train"][-40:]
    if args.limit:
        ids = ids[: args.limit]
    rows = []
    for e in ids:
        msa = os.path.join(ROOT, "data", "msa", f"{e}.npz")
        has_msa = os.path.exists(msa) and not args.single_seq
        ex = load_example(os.path.join(ROOT, "data", "structures", f"{e}.npz"), msa if has_msa else None)
        seq, true_ca, mask = ex["sequence"], ex["coords"][:, 1], ex["atom_mask"][:, 1]
        plm_feats = None
        plm_path = os.path.join(ROOT, "data", plm_dir, f"{e}.npz") if plm_dir else ""
        if model.cfg.plm_single_dim and os.path.exists(plm_path):
            p = np.load(plm_path)
            plm_feats = {"single": p["single"], "pair": p["pair"]}
        atoms, plddt = predict(model, seq, ex["msa"], device, n_recycle=args.recycle, plm_feats=plm_feats)
        row = {"id": e, "length": len(seq), "msa_depth": int(ex["msa"].shape[0]),
               "plddt": float(plddt[mask > 0].mean()), **score(atoms["CA"], true_ca, mask, seq)}
        row["baseline_extended"] = score(extended_chain(len(seq)), true_ca, mask, seq)
        ens = os.path.join(ROOT, "data", "nmr_ensembles", f"{e}.npz")
        if os.path.exists(ens):
            row["nmr_ensemble"] = score_ensemble(atoms["CA"], seq, ens)
        if args.esmfold:
            ca = esmfold_ca(seq, os.path.join(ROOT, "data", "esmfold_cache"))
            row["esmfold"] = score(ca, true_ca, mask, seq) if ca is not None else None
        if args.pdb_dir:
            os.makedirs(args.pdb_dir, exist_ok=True)
            with open(os.path.join(args.pdb_dir, f"{e}.pdb"), "w") as fh:
                fh.write(to_pdb(seq, atoms, plddt))
        rows.append(row)
        print(f"{e:8s} L={len(seq):3d} N={row['msa_depth']:3d} lDDT={row['lddt_ca']:.3f} "
              f"TM={row['tm_seq']:.3f} RMSD={row['rmsd_ca']:.1f} pLDDT={row['plddt']:.1f}"
              + (f" | ESMFold TM={row['esmfold']['tm_seq']:.3f}" if args.esmfold and row.get("esmfold") else ""),
              flush=True)

    def agg(key, sub=None):
        vals = [(r[sub][key] if sub else r[key]) for r in rows if (r.get(sub) if sub else True)]
        return {"mean": float(np.mean(vals)), "median": float(np.median(vals)), "n": len(vals)}

    summary = {"checkpoint": args.ckpt, "step": ck["step"], "split": args.split, "n": len(rows),
               "single_seq": args.single_seq, "recycle": args.recycle}
    for k in ("lddt_ca", "tm_seq", "tm_align", "rmsd_ca"):
        summary[f"minifold_{k}"] = agg(k)
        summary[f"extended_{k}"] = agg(k, "baseline_extended")
        if args.esmfold:
            summary[f"esmfold_{k}"] = agg(k, "esmfold")
    summary["frac_tm_gt_0.5"] = float(np.mean([r["tm_seq"] > 0.5 for r in rows]))
    # Ensemble-aware score: NMR targets use their best-matching deposited model, X-ray targets unchanged.
    def ens_tm(r):
        e = r.get("nmr_ensemble")
        return e["best_tm_seq"] if e else r["tm_seq"]
    n_ens = sum(1 for r in rows if r.get("nmr_ensemble"))
    if n_ens:
        summary["ensemble_scored_targets"] = n_ens
        summary["ensemble_tm_seq_mean"] = float(np.mean([ens_tm(r) for r in rows]))
        summary["ensemble_correct_fold"] = int(sum(ens_tm(r) >= 0.5 for r in rows))
        summary["first_model_correct_fold"] = int(sum(r["tm_seq"] >= 0.5 for r in rows))
    pl = np.array([r["plddt"] for r in rows])
    ld = np.array([r["lddt_ca"] for r in rows])
    summary["plddt_vs_lddt_pearson"] = float(np.corrcoef(pl, ld)[0, 1]) if len(rows) > 2 else None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"summary": summary, "per_target": rows}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
