"""ProteinMPNN (Dauparas et al. 2022, MIT licence) wrapper for a single-chain backbone.

Two uses on the result page:

scan(pdb)      Mutation scan. For every position i, ProteinMPNN's conditional log-probability of each amino acid
               given the backbone and the rest of the native sequence. Score of mutation wt->aa at i is
               log p(aa | structure, seq_-i) - log p(wt | ...). Higher = more compatible with the fold. This is
               a structure-compatibility score, not a measured ΔΔG; it correlates only moderately with
               experimental stability (Spearman ~0.3-0.5 in published benchmarks).

design(pdb)    Fixed-backbone sequence redesign of the chain: sample new sequences for the given backbone at a
               chosen temperature, with optional fixed positions. Reports recovery vs the native sequence and the
               ProteinMPNN score (mean negative log-likelihood, lower = better).

Uses the vanilla v_48_020 weights (0.20 Å training noise) from third_party/ProteinMPNN.
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MPNN_DIR = os.path.join(ROOT, "third_party", "ProteinMPNN")
WEIGHTS = os.path.join(MPNN_DIR, "vanilla_model_weights", "v_48_020.pt")
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA20 = ALPHABET[:20]
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
         "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
         "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

_lock = threading.Lock()
_model = None


def _load():
    global _model
    with _lock:
        if _model is None:
            if MPNN_DIR not in sys.path:
                sys.path.insert(0, MPNN_DIR)
            from protein_mpnn_utils import ProteinMPNN

            ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
            m = ProteinMPNN(num_letters=21, node_features=128, edge_features=128, hidden_dim=128,
                            num_encoder_layers=3, num_decoder_layers=3, augment_eps=0.0, k_neighbors=ck["num_edges"])
            m.load_state_dict(ck["model_state_dict"])
            m.eval()
            _model = m
        return _model


def _features(pdb: str):
    """Backbone N, CA, C, O [1, L, 4, 3] and native sequence from PDB text (first model, first chain)."""
    res, order = {}, []
    chain = None
    for line in pdb.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        ch = line[21]
        chain = chain or ch
        if ch != chain:
            continue
        name, k = line[12:16].strip(), int(line[22:26])
        if k not in res:
            res[k] = {"aa": THREE.get(line[17:20].strip(), "X"), "xyz": {}}
            order.append(k)
        if name in ("N", "CA", "C", "O"):
            res[k]["xyz"][name] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    order = [k for k in order if all(a in res[k]["xyz"] for a in ("N", "CA", "C", "O"))]
    X = torch.tensor([[res[k]["xyz"][a] for a in ("N", "CA", "C", "O")] for k in order], dtype=torch.float32)[None]
    seq = "".join(res[k]["aa"] for k in order)
    L = len(order)
    S = torch.tensor([[ALPHABET.index(a) for a in seq]], dtype=torch.long)
    mask = torch.ones(1, L)
    residue_idx = torch.tensor([order], dtype=torch.long)
    chain_enc = torch.ones(1, L, dtype=torch.long)
    return X, S, mask, residue_idx, chain_enc, seq, order


@torch.no_grad()
def scan(pdb: str, seed: int = 0) -> dict:
    m = _load()
    X, S, mask, ridx, cenc, seq, nums = _features(pdb)
    L = len(seq)
    torch.manual_seed(seed)
    randn = torch.randn(1, L)
    chain_M = torch.ones(1, L)
    lp = m.conditional_probs(X, S, mask, chain_M, ridx, cenc, randn, backbone_only=False)[0, :, :20]  # [L, 20]
    lp = lp - torch.logsumexp(lp, -1, keepdim=True)  # renormalise without the X token
    wt_idx = torch.tensor([AA20.index(a) if a in AA20 else 0 for a in seq])
    wt_lp = lp[torch.arange(L), wt_idx]
    delta = (lp - wt_lp[:, None]).numpy()  # [L, 20]
    probs = lp.exp().numpy()
    entropy = -(probs * np.log(probs + 1e-9)).sum(-1)
    best = probs.argmax(-1)
    return {
        "alphabet": AA20,
        "sequence": seq,
        "resnums": nums,
        "delta": np.round(delta, 2).tolist(),  # [L][20]: log p(mut) - log p(wt)
        "wt_prob": np.round(probs[np.arange(L), wt_idx.numpy()], 3).tolist(),
        "preferred": "".join(AA20[i] for i in best),
        "entropy": np.round(entropy, 3).tolist(),  # nats; low = position tightly constrained by the fold
        "native_recovery_argmax": round(float((best == wt_idx.numpy()).mean()), 3),
        "method": "ProteinMPNN v_48_020 conditional probabilities (structure + rest of native sequence)",
    }


@torch.no_grad()
def design(pdb: str, n: int = 8, temperature: float = 0.1, fixed: list[int] | None = None, seed: int = 0,
           omit: str = "X") -> dict:
    m = _load()
    X, S, mask, ridx, cenc, seq, nums = _features(pdb)
    L = len(seq)
    fixed = set(fixed or [])
    chain_M = torch.tensor([[0.0 if r in fixed else 1.0 for r in nums]])
    chain_M_pos = torch.ones(1, L)
    omit_np = np.array([a in omit for a in ALPHABET], dtype=np.float32)
    bias_np = np.zeros(21, dtype=np.float32)
    bias_by_res = torch.zeros(1, L, 21)
    out = []
    from protein_mpnn_utils import _scores

    for k in range(n):
        torch.manual_seed(seed + k)
        randn = torch.randn(1, L)
        d = m.sample(X, randn, S, chain_M, cenc, ridx, mask=mask, temperature=temperature, omit_AAs_np=omit_np,
                     bias_AAs_np=bias_np, chain_M_pos=chain_M_pos, omit_AA_mask=None, pssm_coef=None, pssm_bias=None,
                     pssm_multi=0.0, pssm_log_odds_flag=False, pssm_log_odds_mask=None, pssm_bias_flag=False,
                     bias_by_res=bias_by_res)
        S_s = d["S"]
        lp = m(X, S_s, mask, chain_M * chain_M_pos, ridx, cenc, randn, use_input_decoding_order=True,
               decoding_order=d["decoding_order"])
        score = float(_scores(S_s, lp, mask * chain_M)[0])
        s = "".join(ALPHABET[i] for i in S_s[0].tolist())
        designable = [i for i in range(L) if nums[i] not in fixed]
        rec = sum(s[i] == seq[i] for i in designable) / max(1, len(designable))
        out.append({"sequence": s, "score": round(score, 3), "recovery": round(rec, 3),
                    "mutations": sum(a != b for a, b in zip(s, seq))})
    # native sequence score for reference
    torch.manual_seed(seed)
    randn = torch.randn(1, L)
    lp = m(X, S, mask, chain_M * chain_M_pos, ridx, cenc, randn)
    native = float(_scores(S, lp, mask * chain_M)[0])
    out.sort(key=lambda r: r["score"])
    return {"native": seq, "native_score": round(native, 3), "designs": out, "temperature": temperature,
            "fixed": sorted(fixed), "resnums": nums,
            "method": "ProteinMPNN v_48_020 fixed-backbone sampling; score = mean -log p over designed positions"}
