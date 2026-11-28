"""Training losses (AlphaFold2 sec. 1.9): backbone FAPE, distogram, masked MSA, pLDDT."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import residue_constants as rc
from .metrics import lddt_ca
from .rigid import Rigid, virtual_cb


def true_frames(batch) -> tuple[Rigid, torch.Tensor]:
    x = batch["coords"]
    frames = Rigid.from_3_points(x[..., 0, :], x[..., 1, :], x[..., 2, :])
    mask = batch["atom_mask"][..., 1] * batch["seq_mask"]
    return frames, mask


def fape(pred: Rigid, true: Rigid, pred_x, true_x, mask, clamp: float | None = 10.0,
         z: float = 10.0, eps: float = 1e-4):
    """Frame-aligned point error over all (frame i, point j) pairs. Alg. 28."""
    lp = pred.unsqueeze(-1).invert_apply(pred_x[..., None, :, :])  # [B,Li,Lj,3]
    lt = true.unsqueeze(-1).invert_apply(true_x[..., None, :, :])
    d = torch.sqrt(((lp - lt) ** 2).sum(-1) + eps)
    if clamp is not None:
        d = torch.clamp(d, max=clamp)
    pm = mask[..., :, None] * mask[..., None, :]
    return (d * pm).sum((-1, -2)) / (z * (pm.sum((-1, -2)) + 1e-8))


def distogram_loss(logits, batch):
    x = batch["coords"]
    cb = virtual_cb(x[..., 0, :], x[..., 1, :], x[..., 2, :])
    d = torch.cdist(cb, cb)
    bounds = torch.linspace(rc.DISTOGRAM_MIN, rc.DISTOGRAM_MAX, rc.DISTOGRAM_BINS - 1, device=d.device)
    target = torch.bucketize(d, bounds)
    m = batch["atom_mask"][..., 1] * batch["seq_mask"]
    pm = m[..., :, None] * m[..., None, :]
    ce = F.cross_entropy(logits.permute(0, 3, 1, 2), target, reduction="none")
    return (ce * pm).sum((-1, -2)) / (pm.sum((-1, -2)) + 1e-8)


def masked_msa_loss(logits, batch):
    ce = F.cross_entropy(logits.permute(0, 3, 1, 2), batch["true_msa"], reduction="none")
    m = batch["bert_mask"]
    return (ce * m).sum((-1, -2)) / (m.sum((-1, -2)) + 1e-8)


def plddt_loss(logits, pred_ca, batch):
    mask = batch["atom_mask"][..., 1] * batch["seq_mask"]
    with torch.no_grad():
        score = lddt_ca(pred_ca.detach(), batch["coords"][..., 1, :], mask, per_residue=True)
        n = logits.shape[-1]
        target = torch.clamp((score * n).long(), max=n - 1)
    ce = F.cross_entropy(logits.permute(0, 2, 1), target, reduction="none")
    return (ce * mask).sum(-1) / (mask.sum(-1) + 1e-8)


def total_loss(out, batch, clamp_fape: bool = True, weights=None):
    w = {"fape": 0.5, "fape_aux": 0.5, "distogram": 0.3, "masked_msa": 2.0, "plddt": 0.01}
    if weights:
        w.update(weights)
    tf, tmask = true_frames(batch)
    t_ca = batch["coords"][..., 1, :]
    clamp = 10.0 if clamp_fape else None
    aux = []
    for fr in out["frames_traj"]:
        aux.append(fape(fr, tf, fr.trans, t_ca, tmask, clamp=clamp))
    terms = {
        "fape": aux[-1],
        "fape_aux": torch.stack(aux).mean(0),
        "distogram": distogram_loss(out["distogram_logits"], batch),
        "masked_msa": masked_msa_loss(out["masked_msa_logits"], batch),
        "plddt": plddt_loss(out["plddt_logits"], out["atoms"]["CA"], batch),
    }
    terms = {k: v.mean() for k, v in terms.items()}
    loss = sum(w[k] * v for k, v in terms.items())
    return loss, {k: float(v.detach()) for k, v in terms.items()}
