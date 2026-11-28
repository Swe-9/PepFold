"""Secondary-structure assignment (DSSP) and PDB HELIX/SHEET records.

Viewers such as Mol* (AlphaFold Server / AlphaFold DB) or 3Dmol draw helix ribbons and β-strand arrows
only when they know the secondary structure. Mol* computes DSSP itself; 3Dmol relies on HELIX/SHEET
records (or a weak geometric fallback). MiniFold writes bare backbone coordinates, so we assign DSSP
(Kabsch & Sander 1983 H-bond energy, via the `pydssp` implementation) on the server and embed the
records, for MiniFold *and* reference structures, so every model is drawn the same way.
"""

from __future__ import annotations

import numpy as np

_BB = ("N", "CA", "C", "O")


def _backbone(pdb: str):
    """-> (residue numbers, resnames, chain id, coords [L,4,3]) for residues with full N/CA/C/O."""
    res, order = {}, []
    chain = "A"
    for line in pdb.splitlines():
        if not line.startswith("ATOM"):
            if line.startswith("ENDMDL"):
                break
            continue
        name = line[12:16].strip()
        if name not in _BB or line[16] not in (" ", "A"):
            continue
        key = int(line[22:26])
        if key not in res:
            res[key] = {"resn": line[17:20].strip(), "atoms": {}}
            order.append(key)
            chain = line[21] if line[21].strip() else "A"
        res[key]["atoms"][name] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    keep = [k for k in order if all(a in res[k]["atoms"] for a in _BB)]
    X = np.array([[res[k]["atoms"][a] for a in _BB] for k in keep], dtype=np.float32)
    return keep, [res[k]["resn"] for k in keep], chain, X


def assign(pdb: str) -> dict:
    """DSSP 3-state string ('H' helix, 'E' strand, '-' coil) keyed to residue numbers."""
    import torch
    import pydssp

    nums, names, chain, X = _backbone(pdb)
    if len(nums) < 3:
        return {"nums": nums, "names": names, "chain": chain, "ss": "-" * len(nums)}
    ss = pydssp.assign(torch.tensor(X), out_type="c3")
    return {"nums": nums, "names": names, "chain": chain, "ss": "".join(ss)}


def _segments(ss: str, char: str, min_len: int):
    segs, i = [], 0
    while i < len(ss):
        if ss[i] == char:
            j = i
            while j + 1 < len(ss) and ss[j + 1] == char:
                j += 1
            if j - i + 1 >= min_len:
                segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs


def _place(fields: list[tuple[int, str]]) -> str:
    """Build a fixed-column record; fields are (1-based start column, text)."""
    line = [" "] * 80
    for col, text in fields:
        for k, c in enumerate(text):
            line[col - 1 + k] = c
    return "".join(line).rstrip()


def records(info: dict) -> list[str]:
    """PDB HELIX / SHEET records with exact PDB v3.3 column positions (so Mol*, 3Dmol, PyMOL parse them)."""
    nums, names, ch, ss = info["nums"], info["names"], info["chain"], info["ss"]
    out = []
    for n, (a, b) in enumerate(_segments(ss, "H", 3), 1):
        out.append(_place([(1, "HELIX"), (8, f"{n:3d}"), (12, f"{n:>3d}"), (16, f"{names[a]:>3s}"), (20, ch),
                           (22, f"{nums[a]:4d}"), (28, f"{names[b]:>3s}"), (32, ch), (34, f"{nums[b]:4d}"),
                           (39, f"{1:2d}"), (72, f"{b - a + 1:5d}")]))
    strands = _segments(ss, "E", 2)
    for n, (a, b) in enumerate(strands, 1):
        out.append(_place([(1, "SHEET"), (8, f"{n:3d}"), (12, "  S"), (15, f"{len(strands):2d}"),
                           (18, f"{names[a]:>3s}"), (22, ch), (23, f"{nums[a]:4d}"), (29, f"{names[b]:>3s}"),
                           (33, ch), (34, f"{nums[b]:4d}"), (39, f"{0:2d}")]))
    return out


def annotate(pdb: str) -> tuple[str, str]:
    """Return (pdb text with HELIX/SHEET records inserted before the first ATOM, 3-state ss string)."""
    try:
        info = assign(pdb)
    except Exception:
        return pdb, ""
    recs = records(info)
    lines = [l for l in pdb.splitlines() if not l.startswith(("HELIX ", "SHEET "))]
    first = next((i for i, l in enumerate(lines) if l.startswith(("ATOM", "MODEL"))), 0)
    return "\n".join(lines[:first] + recs + lines[first:]) + "\n", info["ss"]
