"""Structure analysis for the result page: comparison, validation and uncertainty.

All functions work on backbone coordinates parsed from PDB text and return JSON-serialisable dicts.

comparison(pred_pdb, ref_pdb)
    Kabsch superposition of MiniFold onto the reference (on Cα), TM-score (sequence-dependent), RMSD,
    GDT-TS / GDT-HA, per-residue Cα deviation after superposition, and the residue x residue
    distance-difference matrix |d_pred(i,j) - d_ref(i,j)| (superposition-free: shows *which* parts of the
    fold disagree). Also returns the superposed predicted PDB so the viewer can overlay both models.

validation(pdb)
    Backbone dihedrals phi/psi/omega, Ramachandran region per residue (favoured / allowed / outlier, using the
    MolProbity-style general-case regions approximated by polygons), peptide geometry (Cα-Cα 3.8 Å, cis
    peptides), steric clashes between backbone heavy atoms (< 3.0 Å for non-bonded pairs, i,i+>=3), radius of
    gyration against the empirical compact-protein expectation Rg ≈ 2.2·N^0.38 Å, and DSSP composition.

uncertainty(models)
    Per-residue spread across sampled models: after superposing every model on the top-ranked one, the
    RMSF (root-mean-square fluctuation, Å) of each residue's Cα; plus residues that are confidently predicted
    (pLDDT ≥ 70) yet move > 2 Å between samples ("overconfident").
"""

from __future__ import annotations

import math

import numpy as np

BB = ("N", "CA", "C", "O")


# ----------------------------------------------------------------- parsing / geometry
def parse_backbone(pdb: str):
    """-> dict with resnums [L], resnames [L], coords [L,4,3] (N, CA, C, O; NaN if missing), bfac [L]."""
    res, order = {}, []
    for line in pdb.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM"):
            continue
        name = line[12:16].strip()
        if name not in BB or line[16] not in (" ", "A"):
            continue
        k = int(line[22:26])
        if k not in res:
            res[k] = {"resn": line[17:20].strip(), "xyz": {}, "b": float(line[60:66] or 0)}
            order.append(k)
        res[k]["xyz"][name] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    X = np.full((len(order), 4, 3), np.nan, dtype=np.float64)
    for i, k in enumerate(order):
        for a, nm in enumerate(BB):
            if nm in res[k]["xyz"]:
                X[i, a] = res[k]["xyz"][nm]
    return {"resnums": order, "resnames": [res[k]["resn"] for k in order], "coords": X,
            "bfac": np.array([res[k]["b"] for k in order])}


def kabsch(P, Q):
    """Rotation R and translation t minimising |R P + t - Q| (rows are points)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - pc @ R.T


def tm_superpose(P, Q):
    """TM-score search (seed fragments + iterative refinement). Returns (tm, R, t)."""
    L = len(Q)
    d0 = max(0.5, 1.24 * max(L - 15, 1) ** (1 / 3) - 1.8) if L > 21 else 0.5
    best = (-1.0, np.eye(3), np.zeros(3))
    for frag in (L, max(4, L // 2), max(4, L // 4)):
        for st in range(0, max(1, L - frag + 1), max(1, frag // 2)):
            idx = np.arange(st, min(L, st + frag))
            for _ in range(20):
                R, t = kabsch(P[idx], Q[idx])
                di = np.linalg.norm(P @ R.T + t - Q, axis=1)
                tm = float((1 / (1 + (di / d0) ** 2)).sum() / L)
                if tm > best[0]:
                    best = (tm, R, t)
                new = np.where(di < max(d0, 4.5))[0]
                if len(new) < 3 or np.array_equal(new, idx):
                    break
                idx = new
    return best


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / (np.linalg.norm(b1) + 1e-9)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return math.degrees(math.atan2(y, x))


# ----------------------------------------------------------------- comparison
def comparison(pred_pdb: str, ref_pdb: str) -> dict:
    P, R_ = parse_backbone(pred_pdb), parse_backbone(ref_pdb)
    L = min(len(P["resnums"]), len(R_["resnums"]))
    pca, rca = P["coords"][:L, 1], R_["coords"][:L, 1]
    ok = ~(np.isnan(pca).any(1) | np.isnan(rca).any(1))
    pc, rc = pca[ok], rca[ok]
    tm, Rm, t = tm_superpose(pc, rc)
    moved = pca @ Rm.T + t
    dev = np.linalg.norm(moved - rca, axis=1)
    dev[~ok] = np.nan
    # RMSD on the TM superposition and on a plain least-squares superposition
    Rls, tls = kabsch(pc, rc)
    rmsd = float(np.sqrt(((pc @ Rls.T + tls - rc) ** 2).sum(1).mean()))
    gdt = lambda cuts: float(np.mean([(dev[ok] <= c).mean() for c in cuts]))
    dp = np.linalg.norm(pca[:, None] - pca[None], axis=-1)
    dr = np.linalg.norm(rca[:, None] - rca[None], axis=-1)
    ddm = np.abs(dp - dr)
    # superposed predicted PDB (all atoms transformed) for the overlay
    lines = []
    for line in pred_pdb.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            x = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]) @ Rm.T + t
            line = f"{line[:30]}{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}{line[54:]}"
        lines.append(line)
    return {
        "tm_score": round(tm, 3), "rmsd_ca": round(rmsd, 2),
        "gdt_ts": round(100 * gdt((1, 2, 4, 8)), 1), "gdt_ha": round(100 * gdt((0.5, 1, 2, 4)), 1),
        "per_residue_dev": [None if np.isnan(v) else round(float(v), 2) for v in dev],
        "frac_within_2A": round(float((dev[ok] <= 2).mean()), 3),
        "distance_difference": np.round(np.nan_to_num(ddm, nan=0.0), 1).tolist(),
        "superposed_pdb": "\n".join(lines) + "\n",
        "n_aligned": int(ok.sum()),
    }


# ----------------------------------------------------------------- validation
# Ramachandran regions (general case), approximated by axis-aligned boxes in (phi, psi) degrees.
# Favoured cores and broader allowed regions follow Lovell et al. 2003 / MolProbity contours closely enough for
# a qualitative report; glycine and pre-proline use relaxed rules.
_FAV = [(-160, -45, -70, -10), (-180, -45, 100, 180), (-180, -45, -180, -165), (45, 75, 15, 60)]
_ALW = [(-180, -25, -110, 30), (-180, -25, 60, 180), (-180, -25, -180, -150), (25, 110, -30, 100),
        (-180, -30, 30, 60)]


def _in(boxes, phi, psi):
    return any(a <= phi <= b and c <= psi <= d for a, b, c, d in boxes)


def rama_class(phi, psi, resname, next_resname=None):
    if resname == "GLY":
        return "favoured" if not (-20 < phi < 20) else "allowed"
    if _in(_FAV, phi, psi):
        return "favoured"
    if _in(_ALW, phi, psi) or (next_resname == "PRO" and -180 <= phi <= -40):
        return "allowed"
    return "outlier"


def validation(pdb: str, ss: str | None = None) -> dict:
    P = parse_backbone(pdb)
    X, names, nums = P["coords"], P["resnames"], P["resnums"]
    L = len(nums)
    rama, outliers, cis = [], [], []
    for i in range(L):
        phi = psi = omega = None
        if i > 0 and not np.isnan(X[i - 1, 2]).any() and not np.isnan(X[i, :3]).any():
            phi = dihedral(X[i - 1, 2], X[i, 0], X[i, 1], X[i, 2])
        if i < L - 1 and not np.isnan(X[i, :3]).any() and not np.isnan(X[i + 1, 0]).any():
            psi = dihedral(X[i, 0], X[i, 1], X[i, 2], X[i + 1, 0])
            omega = dihedral(X[i, 1], X[i, 2], X[i + 1, 0], X[i + 1, 1])
            if abs(omega) < 30:
                cis.append(nums[i])
        if phi is not None and psi is not None:
            cls = rama_class(phi, psi, names[i], names[i + 1] if i + 1 < L else None)
            rama.append({"resi": nums[i], "resn": names[i], "phi": round(phi, 1), "psi": round(psi, 1),
                         "class": cls, "gly": names[i] == "GLY"})
            if cls == "outlier":
                outliers.append(f"{names[i]}{nums[i]}")
    n_r = max(1, len(rama))
    fav = sum(r["class"] == "favoured" for r in rama) / n_r
    alw = sum(r["class"] == "allowed" for r in rama) / n_r
    ca = X[:, 1]
    okca = ~np.isnan(ca).any(1)
    cc = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    bad_cc = [f"{nums[i]}-{nums[i + 1]}" for i, d in enumerate(cc) if not np.isnan(d) and abs(d - 3.8) > 0.3]
    # Backbone heavy-atom clashes, MolProbity-style: van der Waals overlap > 0.4 Å between atoms of residues
    # |i-j| >= 3. Backbone N–O pairs are excluded because ~2.9 Å is a normal hydrogen bond, not a clash.
    vdw = {"N": 1.55, "CA": 1.70, "C": 1.70, "O": 1.52}
    atoms = X.reshape(-1, 3)
    owner = np.repeat(np.arange(L), 4)
    kind = np.tile(np.array(BB), L)
    good = ~np.isnan(atoms).any(1)
    A, O, K = atoms[good], owner[good], kind[good]
    rad = np.array([vdw[k] for k in K])
    D = np.linalg.norm(A[:, None] - A[None], axis=-1)
    sep = np.abs(O[:, None] - O[None])
    hbond = ((K[:, None] == "N") & (K[None] == "O")) | ((K[:, None] == "O") & (K[None] == "N"))
    overlap = rad[:, None] + rad[None] - D
    clash_pairs = np.argwhere((overlap > 0.4) & (sep >= 3) & ~hbond)
    clash_pairs = clash_pairs[clash_pairs[:, 0] < clash_pairs[:, 1]]
    clash_res = sorted({int(nums[O[a]]) for a, b in clash_pairs} | {int(nums[O[b]]) for a, b in clash_pairs})
    rg = float(np.sqrt(((ca[okca] - ca[okca].mean(0)) ** 2).sum(1).mean()))
    rg_exp = 2.2 * L ** 0.38
    comp = None
    if ss:
        comp = {"helix": round(ss.count("H") / max(1, len(ss)), 3), "strand": round(ss.count("E") / max(1, len(ss)), 3),
                "coil": round(1 - (ss.count("H") + ss.count("E")) / max(1, len(ss)), 3)}

    def grade(v, good, ok):
        return "good" if v >= good else "ok" if v >= ok else "poor"

    checks = [
        {"name": "Ramachandran favoured", "value": f"{100 * fav:.0f}%", "target": "≥ 90% (good), ≥ 80% (ok)",
         "status": grade(fav, 0.90, 0.80)},
        {"name": "Ramachandran outliers", "value": f"{len(outliers)} ({100 * len(outliers) / n_r:.1f}%)",
         "target": "< 1%", "status": "good" if len(outliers) / n_r < 0.01 else "ok" if len(outliers) / n_r < 0.05 else "poor"},
        {"name": "Backbone clashes", "value": str(len(clash_pairs)), "target": "0",
         "status": "good" if len(clash_pairs) == 0 else "ok" if len(clash_pairs) <= 3 else "poor"},
        {"name": "Cα–Cα distance", "value": f"{np.nanmean(cc):.2f} Å (±{np.nanstd(cc):.2f})",
         "target": "3.80 ± 0.05 Å", "status": "good" if not bad_cc else "ok" if len(bad_cc) <= 2 else "poor"},
        {"name": "cis peptides", "value": str(len(cis)), "target": "rare (usually before Pro)",
         "status": "good" if len(cis) == 0 else "ok"},
        {"name": "Radius of gyration", "value": f"{rg:.1f} Å", "target": f"≈ {rg_exp:.1f} Å for {L} aa (compact)",
         "status": "good" if rg < 1.3 * rg_exp else "ok" if rg < 1.6 * rg_exp else "poor"},
    ]
    return {"rama": rama, "rama_favoured": round(fav, 3), "rama_allowed": round(alw, 3),
            "rama_outliers": outliers, "cis_peptides": cis, "clashes": int(len(clash_pairs)),
            "clash_residues": clash_res, "ca_ca_mean": round(float(np.nanmean(cc)), 3), "ca_ca_bad": bad_cc,
            "rg": round(rg, 2), "rg_expected": round(rg_exp, 2), "ss_composition": comp, "checks": checks}


# ----------------------------------------------------------------- uncertainty
def uncertainty(model_pdbs: list[str], plddt_top: list[float]) -> dict | None:
    if len(model_pdbs) < 2:
        return None
    cas = [parse_backbone(p)["coords"][:, 1] for p in model_pdbs]
    L = min(len(c) for c in cas)
    ref = cas[0][:L]
    aligned = [ref]
    for c in cas[1:]:
        R, t = kabsch(c[:L], ref)
        aligned.append(c[:L] @ R.T + t)
    A = np.stack(aligned)
    mean = A.mean(0)
    rmsf = np.sqrt(((A - mean) ** 2).sum(-1).mean(0))
    pl = np.array(plddt_top[:L])
    over = [i + 1 for i in range(L) if pl[i] >= 70 and rmsf[i] > 2.0]
    pair = [float(np.sqrt(((A[i] - A[j]) ** 2).sum(-1).mean())) for i in range(len(A)) for j in range(i + 1, len(A))]
    return {"rmsf": [round(float(v), 2) for v in rmsf], "n_models": len(A),
            "mean_rmsf": round(float(rmsf.mean()), 2), "max_rmsf": round(float(rmsf.max()), 2),
            "mean_pairwise_rmsd": round(float(np.mean(pair)), 2),
            "corr_plddt_rmsf": round(float(np.corrcoef(pl, rmsf)[0, 1]), 2) if L > 2 and rmsf.std() > 0 else None,
            "overconfident": over}
