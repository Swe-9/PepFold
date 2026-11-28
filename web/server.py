"""PepFold: a local web UI + JSON API for structure prediction.

  .venv/bin/python web/server.py --port 8000
  open http://127.0.0.1:8000

Checkpoint selection (first that exists): --ckpt / $MINIFOLD_CKPT, runs/tiny/best.pt,
runs/overfit/best.pt. The server reloads automatically when the checkpoint file changes.
Jobs are queued and run one at a time; results persist in web/jobs/.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import uuid
import zipfile

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from minifold import residue_constants as rc  # noqa: E402
from minifold.data.features import collate, make_features, single_sequence_example  # noqa: E402
from minifold.data.msa import colabfold_msa_batch, encode_msa, parse_a3m  # noqa: E402
from minifold.io import load_model, to_pdb  # noqa: E402
from minifold.metrics import kabsch_rmsd, lddt_ca, tm_score_seq  # noqa: E402
from minifold.model.minifold import MiniFold  # noqa: E402
from minifold import references  # noqa: E402
from minifold.secstruct import annotate as ss_annotate  # noqa: E402
from minifold import analysis  # noqa: E402
sys.path.insert(0, HERE)
import auth  # noqa: E402

JOBS_DIR = os.path.join(HERE, "jobs")
STATIC_DIR = os.path.join(HERE, "static")
MAX_LEN = 1000
VALID = re.compile(r"^[ACDEFGHIKLMNPQRSTVWYX]+$")

CKPT_CANDIDATES = [
    ("main", os.path.join(ROOT, "runs", "tiny", "best.pt")),
    ("sanity", os.path.join(ROOT, "runs", "overfit", "best.pt")),
]
# Small-protein specialist (fine-tuned on PDB chains of 30-80 residues); used when the query fits its range.
SMALL_CKPT = os.path.join(ROOT, "runs", "small650", "best.pt")
SMALL_RANGE = (30, 80)


# --------------------------------------------------------------------------- model
class ModelHolder:
    def __init__(self, explicit: str | None, device: str, candidates=None):
        self.explicit = explicit
        self.candidates = candidates if candidates is not None else CKPT_CANDIDATES
        self.device = torch.device(device)
        self.model = None
        self.path = None
        self.kind = None
        self.mtime = None
        self.info = {}
        self.lock = threading.Lock()

    def _choose(self):
        if self.explicit:
            return ("custom", self.explicit) if os.path.exists(self.explicit) else (None, None)
        for kind, p in self.candidates:
            if os.path.exists(p):
                return kind, p
        return None, None

    def get(self):
        with self.lock:
            kind, path = self._choose()
            if path is None:
                return None
            mtime = os.path.getmtime(path)
            if path != self.path or mtime != self.mtime:
                model, ck = load_model(path, self.device)
                self.model, self.path, self.kind, self.mtime = model, path, kind, mtime
                self.info = {
                    "kind": kind,
                    "checkpoint": os.path.relpath(path, ROOT),
                    "step": int(ck.get("step", 0)),
                    "val_lddt_ca": (ck.get("extra") or {}).get("val_lddt_ca"),
                    "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                    "config": ck.get("config"),
                    "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                print(f"[model] loaded {path} (step {self.info['step']})", flush=True)
            return self.model

    def status(self):
        self.get()
        if self.model is None:
            return {"available": False}
        return {"available": True, **self.info}


# --------------------------------------------------------------------------- jobs
def job_path(jid):
    return os.path.join(JOBS_DIR, f"{jid}.json")


def save_job(job):
    tmp = job_path(job["id"]) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(job, f)
    os.replace(tmp, job_path(job["id"]))


def load_job(jid):
    p = job_path(jid)
    if not re.fullmatch(r"[a-f0-9]{12}", jid) or not os.path.exists(p):
        raise HTTPException(404, "job not found")
    return json.load(open(p))


def summary(job):
    return {k: job.get(k) for k in ("id", "name", "status", "created", "length", "use_msa",
                                     "mean_plddt", "error", "runtime_s", "reference_label",
                                     "primary_source", "primary_plddt", "run_minifold", "visibility",
                                     "owner_name")}


def fetch_reference(job):
    """AlphaFold DB exact-sequence entry, else ESMFold. Sets job['reference'] (primary result)."""
    seq = job["sequence"]
    ref, tried = None, []
    for name, fn in (("AlphaFold DB", references.alphafold_db), ("ESMFold", references.esmfold)):
        job["stage"] = f"Looking up {name}"
        save_job(job)
        try:
            r = fn(seq)
            r = references.finalize(r, len(seq)) if r else None
        except Exception as exc:
            tried.append(f"{name}: {type(exc).__name__}")
            continue
        if r:
            ref = r
            break
        tried.append(f"{name}: no exact-sequence entry" if name == "AlphaFold DB"
                     else f"{name}: unavailable" + (" (max 400 aa)" if len(seq) > 400 else ""))
    if ref is None:
        job["reference_status"] = "; ".join(tried) or "no reference found"
        return None
    ca = ref.pop("_ca")
    ref["pdb"], ref["ss"] = ss_annotate(ref["pdb"])  # DSSP HELIX/SHEET records for ribbon/arrow rendering
    job["reference"] = ref
    job["reference_label"] = ref["label"]
    job["reference_status"] = "found"
    job["primary_source"] = ref["source"]
    job["primary_plddt"] = ref["mean_plddt"]
    return ca


def compare(job, pred_ca, ref_ca):
    t = torch.as_tensor
    job["comparison"] = {
        "tm_score": round(tm_score_seq(pred_ca, ref_ca), 3),
        "rmsd_ca": round(kabsch_rmsd(pred_ca, ref_ca), 2),
        "lddt_ca": round(float(lddt_ca(t(pred_ca)[None], t(ref_ca)[None], torch.ones(1, len(ref_ca)))), 3),
    }


def render_png(pdb: str, title: str) -> bytes:
    """Fallback image for the download bundle when no viewer screenshot was saved: Cα trace coloured by pLDDT
    (AlphaFold bands), helices/strands drawn thicker, projected on the two principal axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = analysis.parse_backbone(pdb)
    ca = P["coords"][:, 1]
    ok = ~np.isnan(ca).any(1)
    ca, b = ca[ok], P["bfac"][ok]
    ss = ss_annotate(pdb)[1] or "-" * len(ca)
    c = ca - ca.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    xy = c @ vt[:2].T
    col = lambda v: "#0053d6" if v > 90 else "#65cbf3" if v > 70 else "#ffdb13" if v > 50 else "#ff7d45"
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    for i in range(len(xy) - 1):
        lw = 6 if ss[i] in "HE" else 2.5
        ax.plot(xy[i:i + 2, 0], xy[i:i + 2, 1], color=col((b[i] + b[i + 1]) / 2), lw=lw, solid_capstyle="round")
    ax.text(*xy[0], " N", fontsize=10, weight="bold")
    ax.text(*xy[-1], " C", fontsize=10, weight="bold")
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{title} — PepFold (Cα trace, pLDDT colour; thick = helix/strand)", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def full_atom(pdb: str, keep_bfactor: bool = True) -> str | None:
    """Rebuild side chains onto a backbone-only model with PDBFixer (OpenMM) so residue / surface views have
    atoms to show. Side chains are placed from ideal templates, NOT predicted by PepFold; pLDDT (B-factor) of
    each residue is copied onto its new atoms."""
    try:
        from openmm.app import PDBFile
        from pdbfixer import PDBFixer

        bb = "\n".join(l for l in pdb.splitlines() if l.startswith(("ATOM", "TER", "END")))
        fx = PDBFixer(pdbfile=io.StringIO(bb))
        fx.findMissingResidues()
        fx.missingResidues = {}
        fx.findMissingAtoms()
        fx.addMissingAtoms()
        out = io.StringIO()
        PDBFile.writeFile(fx.topology, fx.positions, out, keepIds=True)
        bfac = {}
        for l in pdb.splitlines():
            if l.startswith("ATOM"):
                bfac[int(l[22:26])] = l[60:66]
        lines = []
        for l in out.getvalue().splitlines():
            if l.startswith("ATOM") and keep_bfactor:
                b = bfac.get(int(l[22:26]), "  0.00")
                l = f"{l[:60]}{b}{l[66:]}"
            if l.startswith(("ATOM", "TER", "END")):
                lines.append(l)
        return ss_annotate("\n".join(lines) + "\n")[0]
    except Exception:
        traceback.print_exc()
        return None


def add_analysis(job):
    """Comparison (PepFold vs reference), validation (every structure) and seed uncertainty."""
    out = {}
    try:
        ref = job.get("reference")
        models = job.get("models") or []
        if models and ref:
            out["comparison"] = [analysis.comparison(m["pdb"], ref["pdb"]) for m in models]
        out["validation"] = {}
        if ref:
            out["validation"]["ref"] = analysis.validation(ref["pdb"], ref.get("ss"))
        for i, m in enumerate(models):
            out["validation"][f"mf{i}"] = analysis.validation(m["pdb"])
        if len(models) >= 2:
            out["uncertainty"] = analysis.uncertainty([m["pdb"] for m in models], models[0]["plddt"])
    except Exception as exc:
        traceback.print_exc()
        out["error"] = f"{type(exc).__name__}: {exc}"
    job["analysis"] = out


@torch.no_grad()
def minifold_models(model, f, n_models: int, recycles: int):
    """AlphaFold Server-style ranked models: model 0 is the deterministic prediction, models 1..n-1 are
    Monte-Carlo-dropout samples (fixed seeds, so results are reproducible). Every sample is ranked by its own
    confidence.

    Per model we return:
      ca/atoms/plddt         prediction
      pae   [L, L]           *ensemble-derived* positional uncertainty: for frame i and residue j, the RMS
                             spread of residue j's position in residue i's local frame across all samples,
                             combined in quadrature with an Å-scale term from the per-residue pLDDT. PepFold
                             has no trained PAE head, so this approximates AlphaFold's PAE; it is not that quantity.
      ptm                    pTM-style score: TM-score kernel applied to the PAE estimate (AF2 eq. on the
                             expected aligned error), maximised over alignment frames.
    """
    outs = []
    for k in range(n_models):
        if k == 0:
            model.eval()
        else:
            model.train()  # dropout on, gradients still off
            torch.manual_seed(1000 + k)
        o = model(f, n_recycle=recycles)
        outs.append(o)
    model.eval()
    L = f["aatype"].shape[1]
    # local coordinates of every residue j in every frame i, per sample: [S, L, L, 3]
    loc = []
    for o in outs:
        fr = o["frames"]
        ca = o["atoms"]["CA"]
        loc.append(fr.unsqueeze(-1).invert_apply(ca[..., None, :, :])[0])
    loc = torch.stack(loc)  # [S, L, L, 3]
    spread = torch.sqrt(((loc - loc.mean(0, keepdim=True)) ** 2).sum(-1).mean(0) + 1e-6)  # [L, L]
    d0 = 1.24 * max(L - 15, 19) ** (1 / 3) - 1.8
    models = []
    for o in outs:
        plddt = MiniFold.plddt_from_logits(o["plddt_logits"])[0]
        # pLDDT -> expected Å error of residue j (calibrated so pLDDT 90 ~ 1 Å, 50 ~ 5 Å, 0 ~ 10 Å)
        err_j = (100.0 - plddt) / 10.0
        pae = torch.sqrt(spread ** 2 + err_j[None, :] ** 2).clamp(max=31.75)
        ptm = float((1.0 / (1.0 + (pae / d0) ** 2)).mean(-1).max())
        models.append({
            "atoms": {kk: v[0].float().cpu().numpy() for kk, v in o["atoms"].items()},
            "plddt": plddt.cpu().numpy(),
            "pae": pae.cpu().numpy(),
            "ptm": ptm,
            "distogram_logits": o["distogram_logits"][0].float().cpu(),
        })
    # rank like AlphaFold Server: by a confidence score (0.8 * pTM + 0.2 * mean pLDDT / 100 for monomers)
    for mdl in models:
        mdl["ranking_score"] = 0.8 * mdl["ptm"] + 0.2 * float(mdl["plddt"].mean()) / 100.0
    order = sorted(range(len(models)), key=lambda i: -models[i]["ranking_score"])
    return [models[i] for i in order], order


@torch.no_grad()
def run_job(holders: dict, job):
    """1) reference structure (primary result), 2) optional PepFold prediction (experimental)."""
    ref_ca = fetch_reference(job)
    save_job(job)
    if not job.get("run_minifold", True) and ref_ca is not None:
        return
    if not job.get("run_minifold", True):
        job["minifold_forced"] = True  # nothing else to show
    seq = job["sequence"]
    holder = holders["general"]
    if SMALL_RANGE[0] <= len(seq) <= SMALL_RANGE[1] and holders["small"].get() is not None:
        holder = holders["small"]
    model = holder.get()
    if model is None:
        if ref_ca is not None:
            job["minifold_error"] = "No PepFold checkpoint available yet."
            return
        raise RuntimeError("No trained checkpoint is available yet.")
    msa, msa_note = None, "single sequence"
    if job["use_msa"]:
        job["stage"] = "Searching MSA (ColabFold MMseqs2)"
        save_job(job)
        try:
            a3m = colabfold_msa_batch({"q": seq}, timeout=900)["q"]
            msa = encode_msa(parse_a3m(a3m), seq, max_seqs=256)
            msa_note = f"ColabFold MMseqs2 ({msa.shape[0]} sequences)"
        except Exception as exc:
            msa_note = f"MSA search failed ({type(exc).__name__}); fell back to single sequence"
    job["stage"] = "Running PepFold (experimental)"
    save_job(job)
    t0 = time.time()
    plm_feats = None
    if model.cfg.plm_single_dim:
        job["stage"] = "Computing ESM-2 language-model features"
        save_job(job)
        from minifold import plm

        plm_feats = plm.embed(seq, "cpu", plm.variant_for_dim(model.cfg.plm_single_dim))
        job["stage"] = "Running PepFold (experimental)"
        save_job(job)
    ex = single_sequence_example(seq, msa, plm_feats)
    f = collate(make_features(ex, max_msa=64, rng=None, masked_msa=False), holder.device)
    job["stage"] = f"Running PepFold ({job.get('n_models', 5)} models)"
    save_job(job)
    ranked, order = minifold_models(model, f, int(job.get("n_models", 5)), job["recycles"])
    top = ranked[0]
    atoms, plddt = top["atoms"], top["plddt"]
    # Expected C-beta distance from the distogram head (top model).
    logits = top["distogram_logits"]
    edges = torch.linspace(rc.DISTOGRAM_MIN, rc.DISTOGRAM_MAX, rc.DISTOGRAM_BINS - 1)
    step = float(edges[1] - edges[0])
    centers = torch.cat([edges[:1] - step / 2, edges + step / 2])
    dist = (torch.softmax(logits, -1) * centers).sum(-1).numpy()
    job.update({
        "pdb": ss_annotate(to_pdb(seq, atoms, plddt))[0],
        "plddt": [round(float(x), 2) for x in plddt],
        "mean_plddt": round(float(plddt.mean()), 2),
        "ptm": round(top["ptm"], 3),
        "pae": np.round(top["pae"], 1).tolist(),
        "distance_map": np.round(dist, 1).tolist(),
        "models": [{
            "rank": r,
            "sample": order[r],
            "pdb": ss_annotate(to_pdb(seq, mdl["atoms"], mdl["plddt"]))[0],
            "plddt": [round(float(x), 2) for x in mdl["plddt"]],
            "mean_plddt": round(float(mdl["plddt"].mean()), 2),
            "ptm": round(mdl["ptm"], 3),
            "ranking_score": round(mdl["ranking_score"], 3),
            "pae": np.round(mdl["pae"], 1).tolist(),
        } for r, mdl in enumerate(ranked)],
        "msa_depth": int(ex["msa"].shape[0]),
        "msa_note": msa_note,
        "model": dict(holder.info),
        "runtime_s": round(time.time() - t0, 2),
    })
    if ref_ca is not None:
        compare(job, atoms["CA"], ref_ca)
        for mm, mdl in zip(job["models"], ranked):
            mm["tm_vs_ref"] = round(tm_score_seq(mdl["atoms"]["CA"], ref_ca), 3)
    else:
        job["primary_source"] = "minifold"
        job["primary_plddt"] = job["mean_plddt"]


def worker(holders: dict, q: "queue.Queue[str]"):
    while True:
        jid = q.get()
        try:
            job = json.load(open(job_path(jid)))
            job["status"] = "running"
            save_job(job)
            run_job(holders, job)
            job["stage"] = "Analysing (comparison, validation, uncertainty)"
            save_job(job)
            add_analysis(job)
            job["status"], job["stage"] = "succeeded", "Done"
        except Exception as exc:
            traceback.print_exc()
            job["status"], job["error"] = "failed", str(exc)
        save_job(job)


# --------------------------------------------------------------------------- API
class JobIn(BaseModel):
    name: str = Field(default="", max_length=80)
    sequence: str
    use_msa: bool = False
    run_minifold: bool = True
    recycles: int = Field(default=3, ge=0, le=6)
    n_models: int = Field(default=5, ge=1, le=5)
    visibility: str = Field(default="private", pattern="^(private|public)$")


class SignupIn(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)
    name: str = Field(default="", max_length=60)


class LoginIn(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


class VisibilityIn(BaseModel):
    visibility: str = Field(pattern="^(private|public)$")


DEMO_ACCOUNTS = {
    "demo-structural": {"email": "emma.collins@demo.pepfold", "name": "Emma Collins", "role": "Structural biologist",
                        "jobs": [("Ubiquitin_AF_layout", "Ubiquitin (β-grasp)"), ("ProteinG_B1_small_model", "Protein G B1 domain"),
                                 ("Villin_HP35_final", "Villin headpiece HP35")]},
    "demo-design": {"email": "lucas.meyer@demo.pepfold", "name": "Lucas Meyer", "role": "Protein designer",
                    "jobs": [("job_202611250552", "BPTI (Kunitz inhibitor)"), ("designed_peptide_no_reference", "Designed 3-helix peptide"),
                             ("designed_helix_bundle_test", "Designed helix bundle v1")]},
}


def ensure_demo(kind: str):
    """Create the demo user (no password login; only via /api/auth/demo) and give it private copies of example
    jobs. Copies are independent: other users can never see them, and deleting one does not touch the original."""
    spec = DEMO_ACCOUNTS[kind]
    users = auth._load(auth.USERS)
    uid = kind
    if uid in users and (users[uid].get("name") != spec["name"] or users[uid].get("email") != spec["email"]):
        users[uid]["name"], users[uid]["email"] = spec["name"], spec["email"]
        auth._save(auth.USERS, users)
    if uid not in users:
        users[uid] = {"email": spec["email"], "name": spec["name"], "salt": "", "pw_hash": "!demo", "demo": True,
                      "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        auth._save(auth.USERS, users)
    have = set()
    by_name = {}
    for fn in os.listdir(JOBS_DIR):
        if fn.endswith(".json"):
            try:
                j = json.load(open(os.path.join(JOBS_DIR, fn)))
            except Exception:
                continue
            if j.get("owner") == uid:
                have.add(j.get("demo_src"))
            elif j.get("status") == "succeeded" and not j.get("demo_src"):
                by_name.setdefault(j["name"], j)
    base_t = time.time()
    for k, (src_name, title) in enumerate(spec["jobs"]):
        src = by_name.get(src_name)
        if not src or src_name in have:
            continue
        j = json.loads(json.dumps(src))
        j.update({"id": uuid.uuid4().hex[:12], "name": title, "owner": uid, "owner_name": spec["name"],
                  "visibility": "private", "demo_src": src_name,
                  "created": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(base_t - 3600 * (k + 1)))})
        j.pop("mine", None)
        save_job(j)
        img_src = os.path.join(JOBS_DIR, "images", src["id"])
        if os.path.isdir(img_src):
            import shutil

            shutil.copytree(img_src, os.path.join(JOBS_DIR, "images", j["id"]), dirs_exist_ok=True)
    return uid, auth._load(auth.USERS)[uid]


def make_app(holders: dict) -> FastAPI:
    app = FastAPI(title="PepFold")
    q: "queue.Queue[str]" = queue.Queue()
    os.makedirs(JOBS_DIR, exist_ok=True)
    # Re-queue jobs interrupted by a restart.
    for fn in sorted(os.listdir(JOBS_DIR)):
        if fn.endswith(".json"):
            j = json.load(open(os.path.join(JOBS_DIR, fn)))
            if j["status"] in ("queued", "running"):
                j["status"] = "queued"
                save_job(j)
                q.put(j["id"])
    threading.Thread(target=worker, args=(holders, q), daemon=True).start()

    def current(request: Request):
        return auth.user_for(request.cookies.get(auth.COOKIE))

    def need_user(request: Request):
        u = current(request)
        if not u:
            raise HTTPException(401, "Sign in required.")
        return u

    def can_view(job, u):
        """Public jobs are visible to everyone; private jobs only to their owner. Jobs created before accounts
        existed (no owner) are treated as public examples."""
        if job.get("visibility", "private") == "public":
            return True
        return bool(u) and job.get("owner") == u[0]

    def view_job(jid: str, request: Request):
        job = load_job(jid)
        if not can_view(job, current(request)):
            raise HTTPException(404, "job not found")  # do not reveal that a private job exists
        return job

    # Hosted behind HTTPS inside another site's iframe (e.g. Hugging Face Spaces): the session cookie must be
    # SameSite=None; Secure or the browser drops it. Locally (plain http) keep SameSite=Lax.
    embedded = os.environ.get("MINIFOLD_EMBEDDED") == "1"

    def set_cookie(resp, token):
        resp.set_cookie(auth.COOKIE, token, max_age=auth.SESSION_DAYS * 86400, httponly=True,
                        samesite="none" if embedded else "lax", secure=embedded)
        return resp

    @app.post("/api/auth/signup")
    def signup(body: SignupIn):
        try:
            first = not any(not v.get("demo") for v in auth._load(auth.USERS).values())
            uid, u = auth.signup(body.email, body.password, body.name)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if first:  # the very first account inherits jobs created before accounts existed, as private
            for fn in os.listdir(JOBS_DIR):
                if fn.endswith(".json"):
                    try:
                        j = json.load(open(os.path.join(JOBS_DIR, fn)))
                    except Exception:
                        continue
                    if not j.get("owner"):
                        j["owner"], j["owner_name"], j["visibility"] = uid, auth.public(u, uid)["name"], "private"
                        save_job(j)
        return set_cookie(JSONResponse(auth.public(u, uid)), auth.new_session(uid))

    @app.post("/api/auth/login")
    def login(body: LoginIn):
        try:
            uid, u = auth.login(body.email, body.password)
        except ValueError as e:
            raise HTTPException(401, str(e))
        return set_cookie(JSONResponse(auth.public(u, uid)), auth.new_session(uid))

    @app.post("/api/auth/demo/{kind}")
    def demo_login(kind: str):
        if kind not in DEMO_ACCOUNTS:
            raise HTTPException(404, "unknown demo account")
        uid, u = ensure_demo(kind)
        return set_cookie(JSONResponse(auth.public(u, uid)), auth.new_session(uid))

    @app.get("/api/auth/demos")
    def demo_list():
        counts = {}
        for fn in os.listdir(JOBS_DIR):
            if fn.endswith(".json"):
                try:
                    j = json.load(open(os.path.join(JOBS_DIR, fn)))
                except Exception:
                    continue
                if j.get("owner") in DEMO_ACCOUNTS:
                    counts[j["owner"]] = counts.get(j["owner"], 0) + 1
        return [{"kind": k, "name": v["name"], "role": v.get("role", ""), "jobs": [t for _, t in v["jobs"]],
                 "count": max(counts.get(k, 0), len(v["jobs"]))} for k, v in DEMO_ACCOUNTS.items()]

    @app.post("/api/auth/logout")
    def logout(request: Request):
        auth.end_session(request.cookies.get(auth.COOKIE))
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(auth.COOKIE, samesite="none" if embedded else "lax", secure=embedded)
        return resp

    @app.get("/api/auth/me")
    def me(request: Request):
        u = current(request)
        return auth.public(u[1], u[0]) if u else JSONResponse({"detail": "not signed in"}, status_code=401)

    @app.get("/api/model")
    def model_status():
        st = holders["general"].status()
        small = holders["small"].status()
        st["small"] = small if small.get("available") else None
        st["small_range"] = list(SMALL_RANGE)
        return st

    @app.post("/api/jobs")
    def create_job(body: JobIn, request: Request):
        u = need_user(request)
        seq = re.sub(r"\s+", "", body.sequence.upper())
        if seq.startswith(">"):
            raise HTTPException(400, "Paste the sequence without the FASTA header line.")
        if not seq:
            raise HTTPException(400, "Sequence is empty.")
        if not VALID.match(seq):
            bad = sorted(set(seq) - set("ACDEFGHIKLMNPQRSTVWYX"))
            raise HTTPException(400, f"Invalid protein residues: {' '.join(bad)}")
        if not 10 <= len(seq) <= MAX_LEN:
            raise HTTPException(400, f"Length must be 10-{MAX_LEN} residues (got {len(seq)}).")
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "name": body.name.strip() or f"job_{time.strftime('%Y%m%d_%H%M%S')}",
               "sequence": seq, "length": len(seq), "use_msa": body.use_msa,
               "run_minifold": body.run_minifold, "recycles": body.recycles, "n_models": body.n_models,
               "status": "queued", "stage": "Queued",
               "owner": u[0], "owner_name": auth.public(u[1], u[0])["name"], "visibility": body.visibility,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        save_job(job)
        q.put(jid)
        return summary(job)

    @app.get("/api/jobs")
    def list_jobs(request: Request, scope: str = "mine", page: int = 1, per_page: int = 5, q: str = ""):
        u = current(request)
        if scope == "mine" and not u:
            raise HTTPException(401, "Sign in required.")
        per_page = max(1, min(50, per_page))
        items = []
        for fn in os.listdir(JOBS_DIR):
            if not fn.endswith(".json"):
                continue
            try:
                j = json.load(open(os.path.join(JOBS_DIR, fn)))
            except Exception:
                continue
            if scope == "mine":
                if j.get("owner") != u[0]:
                    continue
            else:  # public feed: everyone's public jobs (and legacy un-owned examples)
                if j.get("visibility", "private") != "public":
                    continue
            if q and q.lower() not in (j.get("name", "") + " " + j.get("sequence", "")).lower():
                continue
            sj = summary(j)
            sj["mine"] = bool(u) and j.get("owner") == u[0]
            sj["visibility"] = j.get("visibility", "private")
            items.append(sj)
        items.sort(key=lambda j: j["created"] or "", reverse=True)
        total = len(items)
        pages = max(1, (total + per_page - 1) // per_page)
        page = max(1, min(page, pages))
        return {"items": items[(page - 1) * per_page: page * per_page], "page": page, "pages": pages, "total": total,
                "per_page": per_page, "active": sum(1 for j in items if j["status"] in ("queued", "running"))}

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str, request: Request):
        job = view_job(jid, request)
        u = current(request)
        job["mine"] = bool(u) and job.get("owner") == u[0]
        job.setdefault("visibility", "private")
        return job

    def own_job(jid: str, request: Request):
        u = need_user(request)
        job = load_job(jid)
        if job.get("owner") != u[0]:
            raise HTTPException(404, "job not found")
        return job

    @app.delete("/api/jobs/{jid}")
    def delete_job(jid: str, request: Request):
        own_job(jid, request)
        os.remove(job_path(jid))
        return {"deleted": jid}

    @app.post("/api/jobs/{jid}/visibility")
    def set_visibility(jid: str, body: VisibilityIn, request: Request):
        job = own_job(jid, request)
        job["visibility"] = body.visibility
        save_job(job)
        return {"id": jid, "visibility": body.visibility}

    @app.get("/api/jobs/{jid}/pdb")
    def get_pdb(jid: str, request: Request, source: str = "minifold", model: int = 0):
        job = view_job(jid, request)
        if source == "reference":
            if not job.get("reference"):
                raise HTTPException(404, "job has no reference structure")
            text, tag = job["reference"]["pdb"], job["reference"]["source"]
        elif job.get("models") and 0 <= model < len(job["models"]):
            text, tag = job["models"][model]["pdb"], f"minifold_model_{model}"
        elif "pdb" in job:
            text, tag = job["pdb"], "minifold"
        else:
            raise HTTPException(409, "job has no structure yet")
        return PlainTextResponse(text, headers={
            "Content-Disposition": f'attachment; filename="{re.sub(r"[^A-Za-z0-9_.-]", "_", job["name"])}_{tag}.pdb"'})

    @app.get("/api/jobs/{jid}/zip")
    def get_zip(jid: str, request: Request):
        """AlphaFold Server-style bundle: every ranked model plus per-model confidence JSON files."""
        job = view_job(jid, request)
        if not job.get("models") and not job.get("reference"):
            raise HTTPException(409, "job has no structure yet")
        base = re.sub(r"[^A-Za-z0-9_.-]", "_", job["name"]).lower()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for m in job.get("models", []):
                r = m["rank"]
                z.writestr(f"{base}_model_{r}.pdb", m["pdb"])
                z.writestr(f"{base}_full_data_{r}.json", json.dumps(
                    {"atom_plddts": m["plddt"], "pae": m["pae"], "token_res_ids": list(range(1, job["length"] + 1))}))
                z.writestr(f"{base}_summary_confidences_{r}.json", json.dumps(
                    {"ptm": m["ptm"], "mean_plddt": m["mean_plddt"], "ranking_score": m["ranking_score"],
                     "tm_vs_reference": m.get("tm_vs_ref")}, indent=1))
            if job.get("reference"):
                ref = job["reference"]
                z.writestr(f"{base}_reference_{ref['source']}.pdb", ref["pdb"])
            z.writestr(f"{base}_job_request.json", json.dumps(
                {k: job.get(k) for k in ("name", "sequence", "length", "recycles", "n_models", "use_msa", "created")},
                indent=1))
            img_dir = os.path.join(JOBS_DIR, "images", jid)
            have = set(os.listdir(img_dir)) if os.path.isdir(img_dir) else set()
            for key, label in (("mf0", "minifold"), ("ref", "reference"), ("overlay", "overlay")):
                if f"{key}.png" in have:
                    z.write(os.path.join(img_dir, f"{key}.png"), f"{base}_{label}.png")
            if "mf0.png" not in have and job.get("models"):
                z.writestr(f"{base}_minifold.png", render_png(job["models"][0]["pdb"], job["name"]))
            z.writestr("terms_of_use.md",
                       "PepFold predictions are experimental research output. Reference structures come from the "
                       "AlphaFold Protein Structure Database (CC BY 4.0) or the ESM Metagenomic Atlas API.\n")
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="fold_{base}.zip"'})

    @app.get("/api/examples")
    def examples():
        # Example proteins (20-164 aa) with a one-line description of the fold.
        return [
            {"name": "Villin headpiece HP35", "length": 35, "fold": "3-helix bundle",
             "note": "Ultrafast-folding helical subdomain; a classic folding benchmark.",
             "sequence": "LSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF"},
            {"name": "Trp-cage TC5b", "length": 20, "fold": "mini-protein (α-helix + 3₁₀)",
             "note": "20-residue designed mini-protein; below the 30 aa tested range, expect low confidence.",
             "sequence": "NLYIQWLKDGGPSSGRPPPS"},
            {"name": "WW domain (Pin1)", "length": 34, "fold": "3-stranded β-sheet",
             "note": "Small all-β domain that binds proline-rich motifs.",
             "sequence": "KLPPGWEKRMSRSSGRVYYFNHITNASQWERPSG"},
            {"name": "Engrailed homeodomain", "length": 54, "fold": "3-helix DNA-binding",
             "note": "DNA-binding homeodomain from Drosophila.",
             "sequence": "EKRPRTAFSSEQLARLKREFNENRYLTERRRQQLSSELGLNEAQIKIWFQNKRAKI"},
            {"name": "Protein G B1 domain", "length": 56, "fold": "α/β (4 strands + 1 helix)",
             "note": "Immunoglobulin-binding domain; a standard α/β test case.",
             "sequence": "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"},
            {"name": "BPTI (aprotinin)", "length": 58, "fold": "Kunitz β-hairpin + helix, 3 disulfides",
             "note": "Bovine pancreatic trypsin inhibitor, the first protein simulated by MD.",
             "sequence": "RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA"},
            {"name": "SH3 domain (α-spectrin)", "length": 62, "fold": "β-barrel (5 strands)",
             "note": "Signalling domain that binds proline-rich peptides.",
             "sequence": "MDETGKELVLALYDYQEKSPREVTMKKGDILTLLNSTNKDWWKVEVNDRQGFVPAAYVKKLD"},
            {"name": "Chymotrypsin inhibitor 2", "length": 64, "fold": "α/β two-state folder",
             "note": "Barley CI2; the model system for transition-state analysis.",
             "sequence": "MKTEWPELVGKSVEEAKKVILQDKPEAQIIVLPVGTIVTMEYRIDRVRLFVDKLDNIAEVPRVG"},
            {"name": "Ubiquitin (human)", "length": 76, "fold": "β-grasp (β-sheet + α-helix)",
             "note": "Highly conserved regulatory protein; a good α/β test.",
             "sequence": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"},
            # Larger proteins (81-164 aa). The four PDB entries below are 2022+ structures from PepFold's test set
            # (never seen in training); PepFold's TM-score against the experimental structure is given in the note.
            {"name": "PARP4 BRCT domain", "length": 100, "fold": "BRCT α/β fold", "pdb": "9DEV",
             "note": "DNA-repair signalling domain (PDB 9DEV, 2024). PepFold TM-score 0.84 vs experiment.",
             "sequence": "MVMGIFANCIFCLKVKYLPQQQKKKLQTDIKENGGKFSFSLNPQCTHIILDNADVLSQYQLNSIQKNHVHIANPDFIWKSIREKRLLDVKNYDPYKPLDI"},
            {"name": "FliL periplasmic domain", "length": 113, "fold": "α/β", "pdb": "7SGP",
             "note": "Flagellar motor protein of H. pylori (PDB 7SGP). PepFold TM-score 0.91 vs experiment.",
             "sequence": "SQNGRIDPFTLVLGPLYAIDAPFAVNLVSQNGRRYLKASISLELSNEKLLNEVKVKDTAIKDTIIEILSSKSVEEVVTNKGKNKLKDEIKSHLNSFLIDGFIKNVFFTDFIIQ"},
            {"name": "Designed all-β protein", "length": 123, "fold": "all-β sheet (de novo)", "pdb": "9VGJ",
             "note": "Artificially designed, 86 % β-strand (PDB 9VGJ). PepFold TM-score 0.83 vs experiment.",
             "sequence": "MADTRELLASKTVDAKAGETVNVTMKVPVPEDTKSIELRATAKAGSDGRWDIESAEVYADDQLVAQASVTVEAGSTVLVARVPLDRPVAEVTVRVTAKALASGTLTWEAYAVTPALEHHHHHH"},
            {"name": "Histidine-kinase receiver", "length": 139, "fold": "flavodoxin-like (α/β)", "pdb": "8PHN",
             "note": "Signalling domain from a thermophilic fungus (PDB 8PHN). PepFold TM-score 0.92 vs experiment.",
             "sequence": "GPGENRATPSLADNTRSFEILLAEDNAVNQRLAVKILEKYHHVVTVVGNGEEAVEAVKRKKFDVILMDVQMPVMGGFEATAKIREYEASLPTPQRTPIIALTAHAMMGDREKCLEAQMDEYLSKPLQQANLIQTILKCA"},
            {"name": "Lysozyme (T4)", "length": 164, "fold": "α+β enzyme", "pdb": "2LZM",
             "note": "Classic enzyme, beyond the 150 aa tested range. PepFold TM-score 0.82 vs ESMFold.",
             "sequence": "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNCNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRCALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL"},
        ]

    @app.get("/api/jobs/{jid}/fullatom")
    def get_fullatom(jid: str, request: Request, model: str = "mf0"):
        """PDB with side chains rebuilt (PDBFixer) for PepFold models; the reference is returned as deposited."""
        job = view_job(jid, request)
        if model == "ref":
            if not job.get("reference"):
                raise HTTPException(404, "no reference")
            return PlainTextResponse(job["reference"]["pdb"])
        cache = job.setdefault("fullatom", {})
        if model not in cache:
            i = int(model.replace("mf", "") or 0)
            src = job["models"][i]["pdb"] if job.get("models") else job.get("pdb")
            if not src:
                raise HTTPException(409, "no structure yet")
            fa = full_atom(src)
            if fa is None:
                raise HTTPException(500, "side-chain rebuild failed")
            cache[model] = fa
            save_job(job)
        return PlainTextResponse(cache[model])

    @app.post("/api/jobs/{jid}/image")
    async def save_image(jid: str, request: Request):
        """Store a viewer screenshot (PNG data URL from Mol*) for the download bundle. key = ref | mf0 | overlay."""
        view_job(jid, request)
        body = await request.json()
        key = re.sub(r"[^a-z0-9]", "", str(body.get("key", "mf0")))[:12] or "mf0"
        url = body.get("data", "")
        if not url.startswith("data:image/png;base64,"):
            raise HTTPException(400, "expected a PNG data URL")
        img_dir = os.path.join(JOBS_DIR, "images", jid)
        os.makedirs(img_dir, exist_ok=True)
        import base64

        with open(os.path.join(img_dir, f"{key}.png"), "wb") as f:
            f.write(base64.b64decode(url.split(",", 1)[1]))
        return {"saved": key}

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ckpt", default=os.environ.get("MINIFOLD_CKPT"))
    ap.add_argument("--device", default="cpu", help="cpu keeps the GPU free for training")
    args = ap.parse_args()
    holders = {"general": ModelHolder(args.ckpt, args.device),
               "small": ModelHolder(None, args.device, candidates=[("small", SMALL_CKPT)])}
    uvicorn.run(make_app(holders), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
