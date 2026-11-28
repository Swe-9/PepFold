"""Feature construction, cropping, MSA sampling and BERT-style MSA masking.

All features are torch tensors without a batch dimension; `collate` adds B=1.
"""

from __future__ import annotations

import numpy as np
import torch

from .. import residue_constants as rc


def load_example(struct_npz: str, msa_npz: str | None, plm_npz: str | None = None) -> dict:
    d = np.load(struct_npz)
    seq = str(d["sequence"])
    ex = {
        "sequence": seq,
        "aatype": rc.sequence_to_aatype(seq),
        "coords": d["coords"].astype(np.float32),  # [L,5,3] N CA C O CB
        "atom_mask": d["atom_mask"].astype(np.float32),
    }
    if msa_npz is not None:
        ex["msa"] = np.load(msa_npz)["msa"].astype(np.int64)
    else:
        ex["msa"] = ex["aatype"][None].copy()
    assert ex["msa"].shape[1] == len(seq), "MSA / sequence length mismatch"
    if plm_npz is not None:
        p = np.load(plm_npz)
        ex["plm_single"], ex["plm_pair"] = p["single"], p["pair"]
        assert ex["plm_single"].shape[0] == len(seq), "PLM / sequence length mismatch"
    return ex


def single_sequence_example(seq: str, msa: np.ndarray | None = None, plm_feats: dict | None = None) -> dict:
    aatype = rc.sequence_to_aatype(seq)
    L = len(seq)
    ex = {
        "sequence": seq,
        "aatype": aatype,
        "coords": np.zeros((L, 5, 3), np.float32),
        "atom_mask": np.zeros((L, 5), np.float32),
        "msa": aatype[None].copy() if msa is None else msa.astype(np.int64),
    }
    if plm_feats is not None:
        ex["plm_single"], ex["plm_pair"] = plm_feats["single"], plm_feats["pair"]
    return ex


def crop(ex: dict, crop_size: int, rng: np.random.Generator) -> dict:
    L = len(ex["aatype"])
    if L <= crop_size:
        start = 0
    else:
        # Bias crops toward resolved residues: retry a few times for >= 50 % resolved.
        for _ in range(10):
            start = int(rng.integers(0, L - crop_size + 1))
            if ex["atom_mask"][start:start + crop_size, 1].mean() > 0.5:
                break
    end = min(L, start + crop_size)
    out = dict(ex)
    out["sequence"] = ex["sequence"][start:end]
    for k in ("aatype", "coords", "atom_mask"):
        out[k] = ex[k][start:end]
    out["msa"] = ex["msa"][:, start:end]
    if "plm_single" in ex:
        out["plm_single"] = ex["plm_single"][start:end]
        out["plm_pair"] = ex["plm_pair"][start:end, start:end]
    out["residue_index"] = np.arange(start, end)
    return out


def sample_msa(msa: np.ndarray, max_seqs: int, rng: np.random.Generator | None) -> np.ndarray:
    """Keep the query row; randomly sample (or take first) the rest."""
    if msa.shape[0] <= max_seqs:
        return msa
    if rng is None:
        return msa[:max_seqs]
    idx = 1 + rng.choice(msa.shape[0] - 1, size=max_seqs - 1, replace=False)
    return np.concatenate([msa[:1], msa[np.sort(idx)]], axis=0)


def mask_msa(msa: np.ndarray, rng: np.random.Generator, p: float = 0.15):
    """BERT masking (AF2 1.2.7 simplified): 80 % mask token, 10 % random aa, 10 % unchanged."""
    target = msa.copy()
    sel = rng.random(msa.shape) < p
    sel &= msa != rc.MSA_GAP
    r = rng.random(msa.shape)
    out = msa.copy()
    out[sel & (r < 0.8)] = rc.MSA_MASK
    rand_aa = rng.integers(0, 20, size=msa.shape)
    swap = sel & (r >= 0.8) & (r < 0.9)
    out[swap] = rand_aa[swap]
    return out, target, sel.astype(np.float32)


def make_features(ex: dict, max_msa: int, rng: np.random.Generator | None,
                  crop_size: int | None = None, masked_msa: bool = True) -> dict:
    """Example dict -> torch feature dict (no batch dim)."""
    if crop_size is not None and rng is not None:
        ex = crop(ex, crop_size, rng)
    L = len(ex["aatype"])
    residue_index = ex.get("residue_index", np.arange(L))
    msa = sample_msa(ex["msa"], max_msa, rng)
    if masked_msa and rng is not None:
        msa_in, msa_true, bert_mask = mask_msa(msa, rng)
    else:
        msa_in, msa_true, bert_mask = msa, msa, np.zeros(msa.shape, np.float32)

    onehot = np.eye(rc.NUM_MSA_TOKENS, dtype=np.float32)[msa_in]  # [N,L,23]
    profile = np.eye(rc.NUM_MSA_TOKENS, dtype=np.float32)[msa].mean(0)  # [L,23]
    msa_feat = np.concatenate([onehot, np.broadcast_to(profile, onehot.shape)], -1)  # [N,L,46]
    target_feat = np.eye(rc.NUM_RESTYPES, dtype=np.float32)[ex["aatype"]]

    t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
    feats = {
        "aatype": t(ex["aatype"], torch.long),
        "residue_index": t(residue_index, torch.long),
        "target_feat": t(target_feat),
        "msa_feat": t(msa_feat),
        "msa_mask": torch.ones(msa.shape, dtype=torch.float32),
        "seq_mask": torch.ones(L, dtype=torch.float32),
        "true_msa": t(msa_true, torch.long),
        "bert_mask": t(bert_mask),
        "coords": t(ex["coords"]),
        "atom_mask": t(ex["atom_mask"]),
    }
    if "plm_single" in ex:
        feats["plm_single"] = t(ex["plm_single"].astype(np.float32))
        feats["plm_pair"] = t(ex["plm_pair"].astype(np.float32))
    return feats


def collate(feats: dict, device) -> dict:
    return {k: v.unsqueeze(0).to(device) for k, v in feats.items()}
