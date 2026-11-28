"""Multi-GPU MiniFold training (PyTorch DDP, bf16 autocast) on an OpenProteinSet-derived dataset.

Launch on one node with N GPUs:
  torchrun --standalone --nproc_per_node=8 scripts/cloud/train_ddp.py \
      --data /data/ops --preset af2 --out /data/runs/af2 --steps 80000

Design (follows AlphaFold 2 / OpenFold training where it matters):
  * one protein crop per GPU per step; effective batch = world_size * grad_accum (AF2: 128)
  * cluster-balanced sampling: P(chain) ∝ 1 / cluster_size (sample_weights.json)
  * crop 256 initial training, MSA <= 128 clustered rows sampled per step, recycles ~ U{0..3}
  * Adam lr 1e-3, 1k-step warmup, grad clip 0.1 per example (AF2), bf16 autocast, grad checkpointing
  * validation lDDT-Cα on --n-val held-out chains every --val-every steps (rank 0), checkpoints to --out
Resume: re-run with the same --out (last.pt is picked up automatically).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from minifold.data.features import collate, load_example, make_features  # noqa: E402
from minifold.io import save_checkpoint  # noqa: E402
from minifold.loss import total_loss  # noqa: E402
from minifold.metrics import lddt_ca  # noqa: E402
from minifold.model.minifold import PRESETS, MiniFold, ModelConfig  # noqa: E402


class LazyExample:
    """Load structure/MSA (and optional PLM) from disk on demand; keeps host RAM small for 500k chains."""

    def __init__(self, data, eid, use_plm):
        self.data, self.eid, self.use_plm = data, eid, use_plm

    plm_dir = "plm"
    single_seq_frac = 0.0  # training: drop the MSA for this fraction of examples (single-sequence inference)

    def load(self, rng=None):
        msa = os.path.join(self.data, "msa", f"{self.eid}.npz")
        plm = os.path.join(self.data, self.plm_dir, f"{self.eid}.npz") if self.use_plm else None
        use_msa = os.path.exists(msa)
        if self.single_seq_frac > 0:
            # validation (rng None) runs in the deployment setting: ESM features only, no MSA
            use_msa = use_msa and rng is not None and rng.random() >= self.single_seq_frac
        return load_example(os.path.join(self.data, "structures", f"{self.eid}.npz"),
                            msa if use_msa else None,
                            plm if plm and os.path.exists(plm) else None)

    def ready(self):
        return not self.use_plm or os.path.exists(os.path.join(self.data, self.plm_dir, f"{self.eid}.npz"))


def setup():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return rank, world, device


@torch.no_grad()
def validate(model, val, device, args, amp_dtype):
    model.eval()
    scores = []
    for ex in val:
        f = collate(make_features(ex.load(), max_msa=args.max_msa, rng=None, masked_msa=False,
                                  crop_size=None), device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = model(f, n_recycle=3)
        scores.append(float(lddt_ca(out["atoms"]["CA"].float(), f["coords"][..., 1, :], f["atom_mask"][..., 1])))
    model.train()
    return float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--preset", default="af2", choices=list(PRESETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=80000)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--max-msa", type=int, default=128)
    ap.add_argument("--max-recycle", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--clip", type=float, default=0.1)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--max-train-len", type=int, default=1000, help="skip chains longer than this")
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--max-hours", type=float, default=0,
                    help="stop cleanly (checkpoint saved) after this many hours; for 12 h Kaggle/Colab sessions")
    ap.add_argument("--init", default=None, help="checkpoint to resume from if --out has no last.pt yet")
    ap.add_argument("--init-partial", action="store_true",
                    help="with --init: load only tensors whose shapes match --preset (new, larger model)")
    ap.add_argument("--plm-dir", default="plm", help="ESM feature folder inside --data (plm650 for ESM-2 650M)")
    ap.add_argument("--single-seq-frac", type=float, default=0.0,
                    help="drop the MSA for this fraction of training examples; validation then uses no MSA")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rank, world, device = setup()
    is_main = rank == 0
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed + 1000 * rank)
    torch.manual_seed(args.seed + rank)

    last = os.path.join(args.out, "last.pt")
    src = last if os.path.exists(last) else (args.init if args.init and os.path.exists(args.init) else None)
    ck = torch.load(src, map_location="cpu", weights_only=False) if src else None
    if is_main and src:
        print(f"resuming from {src} (step {ck['step']})", flush=True)
    partial = bool(ck) and src != last and args.init_partial
    cfg = PRESETS[args.preset] if (not ck or partial) else ModelConfig(**ck["config"])
    if device.type == "cuda":
        cfg = ModelConfig(**{**cfg.to_dict(), "grad_checkpoint": True})
    use_plm = bool(cfg.plm_single_dim)

    man = json.load(open(os.path.join(args.data, "manifest.json")))
    weights_path = os.path.join(args.data, "sample_weights.json")
    weights = json.load(open(weights_path)) if os.path.exists(weights_path) else {}
    ids = sorted(man["train"])
    val_path = os.path.join(args.out, "val_ids.json")
    if os.path.exists(val_path):
        val_ids = json.load(open(val_path))
    else:
        val_ids = list(np.random.default_rng(12345).choice(ids, size=min(args.n_val, len(ids) // 20), replace=False))
        if is_main:
            json.dump(val_ids, open(val_path, "w"))
    vset = set(val_ids)
    train_ids = [e for e in ids if e not in vset]
    p = np.array([weights.get(e, 1.0) for e in train_ids], dtype=np.float64)
    p /= p.sum()
    LazyExample.plm_dir, LazyExample.single_seq_frac = args.plm_dir, args.single_seq_frac
    train = [LazyExample(args.data, e, use_plm) for e in train_ids]
    val = [LazyExample(args.data, e, use_plm) for e in val_ids]
    keep = [i for i, ex in enumerate(train) if ex.ready()]
    if len(keep) < len(train):  # chains whose ESM features are missing are skipped
        if is_main:
            print(f"PLM features present for {len(keep)}/{len(train)} training chains", flush=True)
        train = [train[i] for i in keep]
        p = p[keep] / p[keep].sum()
    val = [ex for ex in val if ex.ready()]

    model = MiniFold(cfg).to(device)
    if is_main:
        print(f"world={world} device={device} train={len(train)} val={len(val)} "
              f"params={sum(x.numel() for x in model.parameters()) / 1e6:.1f}M preset={args.preset}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-6)
    step = 0
    if ck and partial:
        own = model.state_dict()
        keep_t = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(keep_t, strict=False)
        if is_main:
            print(f"partial init from {src}: {len(keep_t)}/{len(own)} tensors", flush=True)
    elif ck:
        model.load_state_dict(ck["model"])
        if ck.get("opt"):
            opt.load_state_dict(ck["opt"])
        step = ck["step"]
        for d in ("val_ids.json",):  # keep the same validation split across sessions
            prev = os.path.join(os.path.dirname(src), d)
            if src != last and os.path.exists(prev) and is_main:
                import shutil

                shutil.copy(prev, os.path.join(args.out, d))
    ddp = DDP(model, device_ids=[device.index], find_unused_parameters=True) if world > 1 else model
    # bf16 on Ampere+ (A100/H100); T4/V100 lack fast bf16, so use fp32 there (fp16 is unstable for FAPE).
    bf16_ok = device.type == "cuda" and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if (args.bf16 and bf16_ok) else None
    if is_main:
        print(f"autocast: {amp_dtype}", flush=True)

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    log = open(os.path.join(args.out, "log.jsonl"), "a") if is_main else None
    best = (ck.get("extra") or {}).get("best_val", -1.0) if (ck and not partial) else -1.0
    t0, running = time.time(), {}
    stop = False
    while step < args.steps and not stop:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        terms = {}
        for _ in range(args.grad_accum):
            while True:
                ex = train[int(rng.choice(len(train), p=p))].load(rng)
                if len(ex["sequence"]) <= args.max_train_len and ex["atom_mask"][:, 1].sum() >= 10:
                    break
            f = collate(make_features(ex, max_msa=args.max_msa, rng=rng, crop_size=args.crop), device)
            # every rank must run the same number of recycles so DDP collectives line up
            n_rec = int(np.random.default_rng(args.seed + step).integers(0, args.max_recycle + 1))
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = ddp(f, n_recycle=n_rec)
            out = {k: (v.float() if torch.is_tensor(v) else v) for k, v in out.items()}
            loss, terms = total_loss(out, f, clamp_fape=rng.random() > 0.1)
            (loss / args.grad_accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip * math.sqrt(world * args.grad_accum))
        opt.step()
        step += 1
        for k, v in terms.items():
            running[k] = 0.98 * running.get(k, v) + 0.02 * v
        if is_main and step % 50 == 0:
            rec = {"step": step, "lr": lr_at(step), "gnorm": float(gn), "time": round(time.time() - t0, 1),
                   **{k: round(v, 4) for k, v in running.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if args.max_hours and step % 10 == 0:
            flag = torch.tensor([float(time.time() - t0 > args.max_hours * 3600)], device=device)
            if world > 1:  # all ranks must agree, or DDP collectives deadlock
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stop = bool(flag.item())
        if step % args.val_every == 0 or step == args.steps or stop:
            if is_main:
                v = validate(model, val, device, args, amp_dtype)
                best = max(best, v)
                log.write(json.dumps({"step": step, "val_lddt_ca": v}) + "\n")
                log.flush()
                print(f"== step {step} val lDDT-CA {v:.4f} (best {best:.4f})", flush=True)
                save_checkpoint(last, model, opt, step, {"val_lddt_ca": v, "best_val": best})
                if v >= best:
                    save_checkpoint(os.path.join(args.out, "best.pt"), model, None, step, {"val_lddt_ca": v})
            if world > 1:
                dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
