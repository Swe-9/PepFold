"""Does 'several predictions, keep the most confident' help? (AlphaFold Server-style ranked models)

Model 0 = deterministic (eval mode). Models 1..N-1 = Monte-Carlo dropout samples (model.train()
under no_grad, fixed seeds). Each prediction is ranked by its own mean pLDDT; we report the
rank-0 (selected) model against model 0 alone and against the oracle best.

  python scripts/eval_best_of_n.py --ckpt runs/small/final_step35000.pt --n 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import score, score_ensemble  # noqa: E402
from minifold import plm as plm_mod  # noqa: E402
from minifold.data.features import collate, load_example, make_features, single_sequence_example  # noqa: E402
from minifold.io import load_model  # noqa: E402
from minifold.model.minifold import MiniFold  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


@torch.no_grad()
def samples(model, seq, plm_feats, n, recycles=3):
    ex = single_sequence_example(seq, None, plm_feats)
    f = collate(make_features(ex, max_msa=16, rng=None, masked_msa=False), "cpu")
    outs = []
    for k in range(n):
        if k == 0:
            model.eval()
        else:
            model.train()
            torch.manual_seed(1000 + k)
        o = model(f, n_recycle=recycles)
        ca = o["atoms"]["CA"][0].numpy()
        pl = MiniFold.plddt_from_logits(o["plddt_logits"])[0].numpy()
        outs.append((ca, pl))
    model.eval()
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--manifest", default="manifest_small.json")
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "eval_best_of_n.json"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    model, ck = load_model(args.ckpt, "cpu")
    pdir = plm_mod.cache_dir(plm_mod.variant_for_dim(model.cfg.plm_single_dim))
    man = json.load(open(os.path.join(ROOT, "data", args.manifest)))
    rows = []
    for i, e in enumerate(man["test"]):
        ex = load_example(os.path.join(ROOT, "data", "structures", f"{e}.npz"), None)
        p = np.load(os.path.join(ROOT, "data", pdir, f"{e}.npz"))
        seq, true_ca, mask = ex["sequence"], ex["coords"][:, 1], ex["atom_mask"][:, 1]
        ens = os.path.join(ROOT, "data", "nmr_ensembles", f"{e}.npz")
        res = []
        for ca, pl in samples(model, seq, {"single": p["single"], "pair": p["pair"]}, args.n):
            s = score(ca, true_ca, mask, seq)
            tm_e = score_ensemble(ca, seq, ens)["best_tm_seq"] if os.path.exists(ens) else s["tm_seq"]
            res.append({"plddt": float(pl[mask > 0].mean()), "tm": s["tm_seq"], "tm_ens": tm_e,
                        "lddt": s["lddt_ca"], "rmsd": s["rmsd_ca"]})
        sel = max(range(len(res)), key=lambda k: res[k]["plddt"])
        rows.append({"id": e, "length": len(seq), "model0": res[0], "selected": res[sel], "selected_index": sel,
                     "oracle_tm": max(r["tm"] for r in res), "all": res})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(man['test'])}", flush=True)

    def agg(key, sub):
        v = np.array([r[sub][key] for r in rows])
        return float(v.mean())

    summary = {
        "n_samples": args.n, "checkpoint": args.ckpt, "targets": len(rows),
        "model0": {"correct": sum(r["model0"]["tm"] >= 0.5 for r in rows),
                   "correct_ens": sum(r["model0"]["tm_ens"] >= 0.5 for r in rows),
                   "tm": agg("tm", "model0"), "lddt": agg("lddt", "model0")},
        "selected_by_plddt": {"correct": sum(r["selected"]["tm"] >= 0.5 for r in rows),
                              "correct_ens": sum(r["selected"]["tm_ens"] >= 0.5 for r in rows),
                              "tm": agg("tm", "selected"), "lddt": agg("lddt", "selected")},
        "oracle_best": {"correct": sum(r["oracle_tm"] >= 0.5 for r in rows),
                        "tm": float(np.mean([r["oracle_tm"] for r in rows]))},
        "selected_not_model0": sum(r["selected_index"] != 0 for r in rows),
    }
    json.dump({"summary": summary, "per_target": rows}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
