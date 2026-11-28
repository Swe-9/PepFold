"""Structure accuracy metrics: lDDT-CA, Kabsch RMSD, TM-score (via tmtools / TM-align)."""

from __future__ import annotations

import numpy as np
import torch


def lddt_ca(pred, true, mask, cutoff: float = 15.0, per_residue: bool = False):
    """lDDT on CA atoms (Mariani et al. 2013), thresholds 0.5/1/2/4 A. Inputs [..., L, 3]."""
    dt = torch.cdist(true, true)
    dp = torch.cdist(pred, pred)
    L = true.shape[-2]
    eye = torch.eye(L, device=true.device, dtype=true.dtype)
    pm = mask[..., :, None] * mask[..., None, :] * (1 - eye)
    score_mask = (dt < cutoff).to(true.dtype) * pm
    diff = torch.abs(dt - dp)
    score = 0.25 * sum((diff < t).to(true.dtype) for t in (0.5, 1.0, 2.0, 4.0))
    if per_residue:
        return (score * score_mask).sum(-1) / (score_mask.sum(-1) + 1e-10)
    return (score * score_mask).sum((-1, -2)) / (score_mask.sum((-1, -2)) + 1e-10)


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p - p.mean(0)
    q = q - q.mean(0)
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return float(np.sqrt(((p @ r.T - q) ** 2).sum(-1).mean()))


def tm_score(pred_ca: np.ndarray, true_ca: np.ndarray, seq: str) -> float:
    """TM-score normalised by the reference length, residue correspondence from TM-align.

    Since predicted and native share the same sequence, we also report the
    sequence-dependent variant via `tm_score_seq` below.
    """
    from tmtools import tm_align

    res = tm_align(pred_ca.astype(np.float64), true_ca.astype(np.float64), seq, seq)
    return float(res.tm_norm_chain2)


def tm_score_seq(pred_ca: np.ndarray, true_ca: np.ndarray, n_iter: int = 20) -> float:
    """Sequence-dependent TM-score (fixed residue correspondence, as in TM-score program).

    Iterative superposition search over seed fragments, normalised by native length.
    """
    L = len(true_ca)
    d0 = 1.24 * max(L - 15, 1) ** (1 / 3) - 1.8 if L > 21 else 0.5
    d0 = max(d0, 0.5)

    def superpose(idx):
        p, q = pred_ca[idx], true_ca[idx]
        pc, qc = p.mean(0), q.mean(0)
        h = (p - pc).T @ (q - qc)
        u, _, vt = np.linalg.svd(h)
        d = np.sign(np.linalg.det(vt.T @ u.T))
        r = vt.T @ np.diag([1, 1, d]) @ u.T
        return (pred_ca - pc) @ r.T + qc

    def score(x):
        di = np.linalg.norm(x - true_ca, axis=-1)
        return (1 / (1 + (di / d0) ** 2)).sum() / L, di

    best = 0.0
    for frag in (L, L // 2, L // 4, max(4, L // 8)):
        for start in range(0, max(1, L - frag + 1), max(1, frag // 2)):
            idx = np.arange(start, start + frag)
            for _ in range(n_iter):
                x = superpose(idx)
                s, di = score(x)
                best = max(best, s)
                new = np.where(di < max(d0, 4.5))[0]
                if len(new) < 3 or np.array_equal(new, idx):
                    break
                idx = new
    return float(best)
