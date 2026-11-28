"""Protein language model features (ESM-2) for MiniFold.

ESM-2 (Lin et al. 2023, Meta AI; MIT licence) is a frozen pretrained encoder. We use it the way
ESMFold does, in place of an MSA:
  * single: per-residue embeddings, softmax-weighted over all layers  -> [L, n_layers+1, D]
            (we store the final-layer embedding plus a layer-mixed one is learned in-model
            from a compact cached stack: layers subsampled to save disk)
  * pair:   all attention maps (layers x heads), symmetrised + APC        -> [L, L, layers*heads]
            reduced to a compact cached projection through ESM's own contact regression weights
            and the top-|w| heads.

Two encoders are supported (select with set_model / $MINIFOLD_PLM):
  esm2_150m  esm2_t30_150M_UR50D  D=640   30 layers x 20 heads   cache dir data/plm/
  esm2_650m  esm2_t33_650M_UR50D  D=1280  33 layers x 20 heads   cache dir data/plm650/

Pair channels: ESM's contact probability + the N_PAIR-1 attention heads with the largest
|weight| in ESM's own contact-regression head (symmetrised, APC-corrected).

Caching: <cache dir>/<ID>.npz holds float16 'single' [L, D] and 'pair' [L, L, N_PAIR].
"""

from __future__ import annotations

import os
import threading

import numpy as np
import torch

VARIANTS = {
    "esm2_150m": {"name": "esm2_t30_150M_UR50D", "dim": 640, "cache": "plm"},
    "esm2_650m": {"name": "esm2_t33_650M_UR50D", "dim": 1280, "cache": "plm650"},
}
N_PAIR = 16  # 1 contact prob + 15 strongest-weight attention heads (symmetrised, APC)
MAX_TOKENS = 1022  # ESM-2 positional limit (excluding BOS/EOS)

_lock = threading.Lock()
_cache: dict = {}  # variant -> loaded model bundle
_current = os.environ.get("MINIFOLD_PLM", "esm2_150m")


def set_model(variant: str):
    global _current
    if variant not in VARIANTS:
        raise ValueError(f"unknown PLM variant {variant}; choose from {list(VARIANTS)}")
    _current = variant


def variant_for_dim(dim: int) -> str:
    """Pick the encoder that matches a checkpoint's plm_single_dim."""
    for k, v in VARIANTS.items():
        if v["dim"] == dim:
            return k
    raise ValueError(f"no PLM variant with embedding dim {dim}")


def embed_dim(variant: str | None = None) -> int:
    return VARIANTS[variant or _current]["dim"]


def load_esm(device="cpu", variant: str | None = None):
    variant = variant or _current
    with _lock:
        if variant not in _cache:
            import esm

            model, alphabet = getattr(esm.pretrained, VARIANTS[variant]["name"])()
            model.eval().to(device)
            w = model.contact_head.regression.weight.detach()[0].abs()
            _cache[variant] = dict(model=model, alphabet=alphabet, bc=alphabet.get_batch_converter(),
                                   heads=torch.argsort(w, descending=True)[: N_PAIR - 1].cpu(), device=device,
                                   dim=VARIANTS[variant]["dim"])
        return _cache[variant]


def _apc(x):
    a1 = x.sum(-1, keepdim=True)
    a2 = x.sum(-2, keepdim=True)
    a12 = x.sum((-1, -2), keepdim=True)
    return x - a1 * a2 / a12


@torch.no_grad()
def _embed_window(seq: str, c):
    model, bc = c["model"], c["bc"]
    _, _, tok = bc([("q", seq)])
    tok = tok.to(c["device"])
    out = model(tok, repr_layers=[model.num_layers], return_contacts=True)
    single = out["representations"][model.num_layers][0, 1:-1].float().cpu()  # [L, D]
    contacts = out["contacts"][0].float().cpu()  # [L, L]
    att = out["attentions"][0, :, :, 1:-1, 1:-1].float()  # [layers, heads, L, L]
    att = att.reshape(-1, att.shape[-2], att.shape[-1])
    att = att[c["heads"].to(att.device)]
    att = _apc(att + att.transpose(-1, -2)).cpu()
    pair = torch.cat([contacts[None], att], 0).permute(1, 2, 0)  # [L, L, N_PAIR]
    return single, pair


@torch.no_grad()
def embed(seq: str, device="cpu", variant: str | None = None) -> dict:
    """Returns float32 numpy {'single': [L, D], 'pair': [L, L, N_PAIR]}. Long sequences use
    overlapping 1022-residue windows averaged on overlaps."""
    c = load_esm(device, variant)
    L = len(seq)
    if L <= MAX_TOKENS:
        s, p = _embed_window(seq, c)
        return {"single": s.numpy(), "pair": p.numpy()}
    win, stride = MAX_TOKENS, MAX_TOKENS // 2
    single = torch.zeros(L, c["dim"])
    pair = torch.zeros(L, L, N_PAIR)
    ns = torch.zeros(L, 1)
    npair = torch.zeros(L, L, 1)
    starts = list(range(0, L - win + 1, stride))
    if starts[-1] != L - win:
        starts.append(L - win)
    for st in starts:
        s, p = _embed_window(seq[st:st + win], c)
        single[st:st + win] += s
        ns[st:st + win] += 1
        pair[st:st + win, st:st + win] += p
        npair[st:st + win, st:st + win] += 1
    return {"single": (single / ns).numpy(), "pair": (pair / npair.clamp(min=1)).numpy()}


def cache_dir(variant: str | None = None) -> str:
    return VARIANTS[variant or _current]["cache"]


def cache_path(root: str, entity: str, variant: str | None = None) -> str:
    return os.path.join(root, cache_dir(variant), f"{entity}.npz")


def save(path: str, feats: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, single=feats["single"].astype(np.float16), pair=feats["pair"].astype(np.float16))


def load(path: str) -> dict:
    d = np.load(path)
    return {"single": d["single"], "pair": d["pair"]}
