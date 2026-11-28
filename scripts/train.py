"""Train MiniFold.

Examples
  # sanity: memorise one protein
  python scripts/train.py --overfit 1 --steps 600 --out runs/overfit
  # main run on this machine
  python scripts/train.py --preset tiny --steps 20000 --out runs/tiny
  # resume
  python scripts/train.py --resume runs/tiny/last.pt --steps 40000 --out runs/tiny
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from minifold.data.features import collate, load_example, make_features  # noqa: E402
from minifold.io import pick_device, save_checkpoint  # noqa: E402
from minifold.loss import total_loss  # noqa: E402
from minifold.metrics import lddt_ca  # noqa: E402
from minifold.model.minifold import PRESETS, MiniFold, ModelConfig  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


PLM_DIR = "plm"  # set in main() from the model config (plm or plm650)


def load_split(entities, data_dir, use_plm=False):
    exs = []
    for e in entities:
        msa = os.path.join(data_dir, "msa", f"{e}.npz")
        plm_path = os.path.join(data_dir, PLM_DIR, f"{e}.npz")
        if use_plm and not os.path.exists(plm_path):
            continue  # PLM features not computed yet: skip this example
        ex = load_example(os.path.join(data_dir, "structures", f"{e}.npz"), msa if os.path.exists(msa) else None)
        ex["id"] = e
        ex["msa_path"] = msa
        ex["plm_path"] = plm_path if use_plm else None
        exs.append(ex)
    return exs


def with_plm(ex):
    """PLM features are large (L x L x 16); load them from disk per step instead of keeping them in RAM."""
    if not ex.get("plm_path"):
        return ex
    p = np.load(ex["plm_path"])
    return {**ex, "plm_single": p["single"], "plm_pair": p["pair"]}


def refresh_msa(ex):
    """Pick up MSAs that the background fetcher produced after training started."""
    if ex["msa"].shape[0] == 1 and os.path.exists(ex["msa_path"]):
        try:
            msa = np.load(ex["msa_path"])["msa"].astype(np.int64)
            if msa.shape[1] == len(ex["aatype"]):
                ex["msa"] = msa
        except Exception:
            pass


@torch.no_grad()
def validate(model, exs, device, max_msa, n_recycle):
    model.eval()
    scores = []
    for ex in exs:
        f = collate(make_features(with_plm(ex), max_msa=max_msa, rng=None, masked_msa=False), device)
        out = model(f, n_recycle=n_recycle)
        m = f["atom_mask"][..., 1]
        scores.append(float(lddt_ca(out["atoms"]["CA"], f["coords"][..., 1, :], m)))
    model.train()
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="tiny", choices=list(PRESETS))
    ap.add_argument("--manifest", default="manifest.json")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--max-msa", type=int, default=64)
    ap.add_argument("--max-recycle", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--unclamped-frac", type=float, default=0.1)
    ap.add_argument("--dgram-weight", type=float, default=0.3, help="AF2 uses 0.3")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--overfit", type=int, default=0, help="train on the first N examples only")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init", default=None,
                    help="fine-tune: load model weights only from this checkpoint (fresh optimizer, step 0)")
    ap.add_argument("--init-partial", action="store_true",
                    help="with --init: copy only tensors whose shapes match (e.g. switching ESM-2 150M -> 650M "
                         "re-initialises just the PLM input projections)")
    ap.add_argument("--preset-override", default=None,
                    help="with --init: use this preset's config instead of the checkpoint's (needs --init-partial)")
    ap.add_argument("--val-file", default=None, help="fixed validation id list to reuse (json)")
    ap.add_argument("--out", default="runs/tiny")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ck["config"])
    elif args.init:
        init_ck = torch.load(args.init, map_location="cpu", weights_only=False)
        cfg = PRESETS[args.preset_override] if args.preset_override else ModelConfig(**init_ck["config"])
    else:
        cfg = PRESETS[args.preset]
        if args.overfit:
            cfg = ModelConfig(**{**cfg.to_dict(), "drop_msa": 0.0, "drop_pair": 0.0, "drop_structure": 0.0})
    use_plm = bool(cfg.plm_single_dim)
    global PLM_DIR
    if use_plm:
        from minifold import plm as _plm

        PLM_DIR = _plm.cache_dir(_plm.variant_for_dim(cfg.plm_single_dim))
        print(f"PLM features from data/{PLM_DIR}/", flush=True)

    man = json.load(open(os.path.join(args.data, args.manifest)))
    train_ids = list(man["train"])
    # Cluster-balanced sampling (AF2-style): P(chain) ∝ weight, weight = 1 / cluster size.
    weights = man.get("sample_weights") or {}
    # Hold out a small train-distribution validation set (not the time-split test set).
    # Fixed choice: the first n_val entries that already have every required feature file,
    # recorded in the run dir so resumes and evaluations use the same split.
    split_path = os.path.join(args.out, "val_ids.json")
    if args.val_file:
        val_ids = json.load(open(args.val_file))
        json.dump(val_ids, open(split_path, "w"))
    elif os.path.exists(split_path):
        val_ids = json.load(open(split_path))
    else:
        ready = [e for e in train_ids if not use_plm or os.path.exists(os.path.join(args.data, PLM_DIR, f"{e}.npz"))]
        val_ids = ready[: args.n_val]
        json.dump(val_ids, open(split_path, "w"))
    val_set = set(val_ids)
    if args.val_file and man.get("train_clusters"):
        # drop every training member of a validation chain's cluster, so validation stays held out
        vcl = {man["train_clusters"][e] for e in val_ids if e in man["train_clusters"]}
        dropped = [e for e in train_ids if man["train_clusters"].get(e) in vcl and e not in val_set]
        val_set |= set(dropped)
        print(f"held out {len(dropped)} extra training entries sharing a cluster with validation chains", flush=True)
    train_ids = [e for e in train_ids if e not in val_set]
    if args.overfit:
        train_ids = train_ids[: args.overfit]
        val_ids = train_ids
    train = load_split(train_ids, args.data, use_plm)
    val = load_split(val_ids, args.data, use_plm)
    n_msa = sum(ex["msa"].shape[0] > 1 for ex in train)
    print(f"device={device}  train={len(train)} (with MSA {n_msa}, PLM={use_plm})  val={len(val)}", flush=True)
    known = {ex["id"] for ex in train}

    def sampling_probs():
        w = np.array([weights.get(ex["id"], 1.0) for ex in train], dtype=np.float64)
        return w / w.sum()

    probs = sampling_probs()
    if weights:
        print(f"cluster-balanced sampling: {len(train)} chains, effective clusters ≈ {1 / (probs ** 2).sum():.0f}",
              flush=True)

    model = MiniFold(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f} M  config: {cfg.to_dict()}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-6)
    step = 0
    if args.resume:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
    elif args.init:
        if args.init_partial:
            own = model.state_dict()
            src = init_ck["model"]
            keep = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
            model.load_state_dict(keep, strict=False)
            skipped = sorted(set(own) - set(keep))
            print(f"partial init: copied {len(keep)}/{len(own)} tensors; re-initialised: {skipped}", flush=True)
        else:
            model.load_state_dict(init_ck["model"])
        print(f"initialised from {args.init} (step {init_ck['step']}, "
              f"val lDDT {(init_ck.get('extra') or {}).get('val_lddt_ca')})", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    model.train()
    t0, best = time.time(), -1.0
    running = {}
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        terms = {}
        for _ in range(args.grad_accum):
            ex = train[int(rng.choice(len(train), p=probs))]
            refresh_msa(ex)
            f = collate(make_features(with_plm(ex), max_msa=args.max_msa, rng=rng, crop_size=args.crop), device)
            if f["atom_mask"][..., 1].sum() < 10:
                continue
            n_rec = int(rng.integers(0, args.max_recycle + 1))
            out = model(f, n_recycle=n_rec)
            loss, terms = total_loss(out, f, clamp_fape=rng.random() > args.unclamped_frac,
                                     weights={"distogram": args.dgram_weight})
            if not torch.isfinite(loss):
                print(f"step {step}: non-finite loss, skipping", flush=True)
                continue
            (loss / args.grad_accum).backward()
        if not terms:
            continue
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        step += 1
        for k, v in terms.items():
            running[k] = 0.98 * running.get(k, v) + 0.02 * v
        if step % 50 == 0:
            rec = {"step": step, "lr": lr_at(step), "gnorm": float(gn), "time": time.time() - t0,
                   **{k: round(v, 4) for k, v in running.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                  flush=True)
        if step % args.val_every == 0 or step == args.steps:
            for ex in val:
                refresh_msa(ex)
            # Pick up examples whose PLM features were computed after training started.
            if use_plm:
                new = [e for e in train_ids if e not in known and os.path.exists(os.path.join(args.data, PLM_DIR, f"{e}.npz"))]
                if new:
                    train += load_split(new, args.data, use_plm)
                    known.update(new)
                    probs = sampling_probs()
                    print(f"   + {len(new)} new training examples (total {len(train)})", flush=True)
            v = validate(model, val, device, args.max_msa, args.max_recycle)
            n_msa = sum(ex["msa"].shape[0] > 1 for ex in train)
            log.write(json.dumps({"step": step, "val_lddt_ca": v, "train_with_msa": n_msa}) + "\n")
            log.flush()
            print(f"== step {step} val lDDT-CA {v:.4f} (train examples with MSA: {n_msa})", flush=True)
            save_checkpoint(os.path.join(args.out, "last.pt"), model, opt, step, {"val_lddt_ca": v})
            if v > best:
                best = v
                save_checkpoint(os.path.join(args.out, "best.pt"), model, opt, step, {"val_lddt_ca": v})


if __name__ == "__main__":
    main()
