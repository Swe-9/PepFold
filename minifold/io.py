"""PDB output and checkpoint helpers."""

from __future__ import annotations

import numpy as np
import torch

from . import residue_constants as rc
from .model.minifold import MiniFold, ModelConfig


def backbone_o(n, ca, c, next_n=None):
    """Place carbonyl O in the peptide plane (anti to next N; uses CA-C-N geometry)."""
    o = np.zeros_like(c)
    L = len(c)
    for i in range(L):
        if next_n is not None and i < L - 1:
            # O is opposite the bisector of CA and N(i+1) as seen from C.
            u = (ca[i] - c[i]) / np.linalg.norm(ca[i] - c[i])
            v = (next_n[i] - c[i]) / np.linalg.norm(next_n[i] - c[i])
            b = -(u + v)
        else:
            b = c[i] - ca[i]
        o[i] = c[i] + rc.C_O_BOND * b / (np.linalg.norm(b) + 1e-8)
    return o


def to_pdb(sequence: str, atoms: dict, plddt: np.ndarray | None = None, chain: str = "A") -> str:
    """Write N, CA, C, O, CB records. pLDDT goes into the B-factor column."""
    n, ca, c = (np.asarray(atoms[k]) for k in ("N", "CA", "C"))
    cb = np.asarray(atoms["CB"])
    o = backbone_o(n, ca, c, next_n=np.roll(n, -1, axis=0))
    lines, serial = [], 1
    for i, aa in enumerate(sequence):
        res = rc.RESTYPE_1TO3.get(aa, "UNK")
        b = float(plddt[i]) if plddt is not None else 0.0
        names = [("N", n[i], "N"), ("CA", ca[i], "C"), ("C", c[i], "C"), ("O", o[i], "O")]
        if aa != "G":
            names.append(("CB", cb[i], "C"))
        for name, x, el in names:
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} {res:3s} {chain}{i + 1:4d}    "
                f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}{1.0:6.2f}{b:6.2f}          {el:>2s}"
            )
            serial += 1
    lines.append(f"TER   {serial:5d}      {rc.RESTYPE_1TO3.get(sequence[-1], 'UNK'):3s} {chain}{len(sequence):4d}")
    lines.append("END")
    return "\n".join(lines) + "\n"


def save_checkpoint(path, model, opt, step, extra=None):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict() if opt else None, "step": step,
                "config": model.cfg.to_dict(), "extra": extra or {}}, path)


def load_model(path, device="cpu") -> tuple[MiniFold, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MiniFold(ModelConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
