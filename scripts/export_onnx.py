"""Export MiniFold and the ESM-2 150M feature extractor to ONNX for the in-browser (static) website.

  .venv/bin/python scripts/export_onnx.py --out site/models

Writes
  minifold_small.onnx   small-protein model (runs/small/final_step35000.pt, ESM-2 150M inputs)
  minifold_general.onnx general model      (runs/tiny/best.pt, ESM-2 150M inputs)
  esm2_150m.onnx        ESM-2 150M: tokens -> single [L, 640] + pair [L, L, 16] (MiniFold's PLM features)
  *.int8.onnx           dynamically quantised copies (weights int8) for smaller downloads
  meta.json             configs, ESM alphabet, recycle bins
and checks every export against PyTorch on a test sequence.

The MiniFold graph is ONE recycling iteration, single-sequence mode (no MSA):
  inputs  aatype [L] int64, plm_single [L, 640], plm_pair [L, L, 16],
          prev_m [L, c_m], prev_z [L, L, c_z], prev_cb [L, 3], has_prev [] float (0 on the first pass)
  outputs m0 [L, c_m], z [L, L, c_z], cb [L, 3], n/ca/c [L, 3], plddt [L], dist [L, L] (expected CB distance, Å)
The browser runs it n_recycle + 1 times, feeding m0/z/cb back in.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from minifold import plm, residue_constants as rc  # noqa: E402
from minifold.data.features import make_features, single_sequence_example  # noqa: E402
from minifold.io import load_model  # noqa: E402
from minifold.model.minifold import MiniFold  # noqa: E402
from minifold.rigid import virtual_cb  # noqa: E402


def backbone_atoms_from_frames(frames):
    """Same as minifold.rigid.backbone_atoms_from_frames, with explicit broadcasting (ONNX einsum
    cannot broadcast an ellipsis against a 0-d batch)."""
    def place(v):
        v = torch.as_tensor(v, dtype=frames.trans.dtype)
        return (frames.rots * v).sum(-1) + frames.trans  # R @ v  for each frame
    n, ca, c = place(rc.IDEAL_N), frames.trans, place(rc.IDEAL_C)
    return {"N": n, "CA": ca, "C": c, "CB": virtual_cb(n, ca, c)}


class OneIteration(nn.Module):
    def __init__(self, model: MiniFold):
        super().__init__()
        self.m = model
        edges = torch.linspace(rc.DISTOGRAM_MIN, rc.DISTOGRAM_MAX, rc.DISTOGRAM_BINS - 1)
        step = edges[1] - edges[0]
        self.register_buffer("centers", torch.cat([edges[:1] - step / 2, edges + step / 2]))
        n = model.cfg.plddt_bins
        self.register_buffer("pcenters", (torch.arange(n, dtype=torch.float32) + 0.5) / n * 100)
        self.register_buffer("rbins", torch.linspace(rc.RECYCLE_MIN, rc.RECYCLE_MAX, rc.RECYCLE_BINS - 1))

    def forward(self, aatype, plm_single, plm_pair, prev_m, prev_z, prev_cb, has_prev):
        mm = self.m
        L = aatype.shape[0]
        target_feat = nn.functional.one_hot(aatype, rc.NUM_RESTYPES).float()[None]
        msa_tok = torch.where(aatype < 20, aatype, torch.full_like(aatype, 20))  # X -> unknown token
        oh = nn.functional.one_hot(msa_tok, rc.NUM_MSA_TOKENS).float()
        msa_feat = torch.cat([oh, oh], -1)[None, None]  # one row: one-hot + identical profile
        ridx = torch.arange(L)[None]
        m, z = mm.embed(target_feat, msa_feat, ridx, plm_single[None], plm_pair[None])
        # recycling embedder (Alg. 32), written without cdist/bucketize for ONNX
        d = torch.sqrt(((prev_cb[:, None] - prev_cb[None]) ** 2).sum(-1) + 1e-10)
        idx = (d[..., None] > self.rbins).sum(-1)
        dist_oh = nn.functional.one_hot(idx, rc.RECYCLE_BINS).float()
        dm = mm.recycle.ln_m(prev_m)
        dz = mm.recycle.ln_z(prev_z) + mm.recycle.dist(dist_oh)
        m = m + has_prev * dm[None, None]
        z = z + has_prev * dz[None]
        seq_mask = torch.ones(1, L)
        msa_mask = torch.ones(1, 1, L)
        pair_mask = seq_mask[:, :, None] * seq_mask[:, None, :]
        m, z, s = mm.evoformer(m, z, msa_mask, pair_mask)
        sm = mm.structure(s, z, seq_mask)
        atoms = backbone_atoms_from_frames(sm["frames"])
        plddt = (torch.softmax(mm.plddt(sm["single"]), -1) * self.pcenters).sum(-1)
        zs = z + z.transpose(1, 2)
        dist = (torch.softmax(mm.distogram(zs), -1) * self.centers).sum(-1)
        return (m[0, 0], z[0], atoms["CB"][0], atoms["N"][0], atoms["CA"][0], atoms["C"][0], plddt[0], dist[0])


_SEED = {"t": None}


class OnnxDropout(nn.Module):
    """Inference-time dropout for ONNX: same shared-mask semantics as SharedDropout / nn.Dropout, but the mask
    comes from torch.rand_like (exported as RandomUniformLike), offset by the graph's seed input so each sample
    differs. Exact random streams differ from PyTorch; the sampling distribution is the same."""

    def __init__(self, p, shared_dim=None):
        super().__init__()
        self.p, self.dim = p, shared_dim

    def forward(self, x):
        if self.p == 0.0:
            return x
        ref = x if self.dim is None else x.narrow(self.dim, 0, 1)
        u = torch.rand_like(ref) + _SEED["t"] * 0.6180339887
        u = u - torch.floor(u)  # seed-shifted uniform in [0, 1)
        keep = (u >= self.p).to(x.dtype)
        return x * keep / (1 - self.p)


def enable_mc_dropout(model):
    from minifold.model.primitives import SharedDropout

    for _, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, SharedDropout):
                setattr(mod, cname, OnnxDropout(child.p, child.dim))
            elif isinstance(child, nn.Dropout):
                setattr(mod, cname, OnnxDropout(child.p))


class OneIterationMC(OneIteration):
    def forward(self, aatype, plm_single, plm_pair, prev_m, prev_z, prev_cb, has_prev, seed):
        _SEED["t"] = seed
        return super().forward(aatype, plm_single, plm_pair, prev_m, prev_z, prev_cb, has_prev)


def _dynamic_rotary(self, q, k):
    """esm RotaryEmbedding.forward without its Python-side cache: the cos/sin tables are rebuilt from the actual
    sequence length inside the graph (the cached version bakes the tracing length into the ONNX export)."""
    t = torch.arange(k.shape[-2], device=k.device).type_as(self.inv_freq)
    freqs = t[:, None] * self.inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None], emb.sin()[None]

    def rot(x):
        x1, x2 = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-x2, x1), dim=-1) * sin
    return rot(q), rot(k)


class ESMFeatures(nn.Module):
    """ESM-2 forward -> MiniFold PLM features (same maths as minifold/plm.py, single window)."""

    def __init__(self, esm_model, heads):
        super().__init__()
        self.esm = esm_model
        self.register_buffer("heads", heads)
        import types

        from esm.rotary_embedding import RotaryEmbedding

        for mod in esm_model.modules():
            if isinstance(mod, RotaryEmbedding):
                mod.forward = types.MethodType(_dynamic_rotary, mod)

    def forward(self, tokens):
        out = self.esm(tokens, repr_layers=[self.esm.num_layers], need_head_weights=True, return_contacts=True)
        single = out["representations"][self.esm.num_layers][0, 1:-1]
        contacts = out["contacts"][0]
        att = out["attentions"][0, :, :, 1:-1, 1:-1]
        att = att.reshape(-1, att.shape[-2], att.shape[-1])[self.heads]
        att = att + att.transpose(-1, -2)
        a1, a2 = att.sum(-1, keepdim=True), att.sum(-2, keepdim=True)
        att = att - a1 * a2 / att.sum((-1, -2), keepdim=True)
        pair = torch.cat([contacts[None], att], 0).permute(1, 2, 0)
        return single, pair


def run_torch(model, seq, feats, n_recycle=3):
    ex = single_sequence_example(seq, plm_feats=feats)
    f = {k: v[None] for k, v in make_features(ex, 1, None, masked_msa=False).items()}
    with torch.no_grad():
        o = model(f, n_recycle=n_recycle)
    return o["atoms"]["CA"][0].numpy(), MiniFold.plddt_from_logits(o["plddt_logits"])[0].numpy()


def run_onnx(sess, cfg, seq, feats, n_recycle=3, seed=None):
    L = len(seq)
    aat = rc.sequence_to_aatype(seq).astype(np.int64)
    pm, pz, pc, hp = (np.zeros((L, cfg["c_m"]), np.float32), np.zeros((L, L, cfg["c_z"]), np.float32),
                      np.zeros((L, 3), np.float32), np.float32(0))
    for r in range(n_recycle + 1):
        inp = {"aatype": aat, "plm_single": feats["single"].astype(np.float32),
               "plm_pair": feats["pair"].astype(np.float32), "prev_m": pm, "prev_z": pz,
               "prev_cb": pc, "has_prev": np.array(hp, np.float32)}
        if seed is not None:
            inp["seed"] = np.array(seed * 7.0 + r, np.float32)
        o = sess.run(None, inp)
        pm, pz, pc, hp = o[0], o[1], o[2], 1.0
    return o[4], o[6]


def kabsch_rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return float(np.sqrt(((a @ r.T - b) ** 2).sum(-1).mean()))


def quantize(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(src, dst, weight_type=QuantType.QInt8)


def export_minifold(ort, key, ck, seq, feats, out, meta, plm_dim):
    model, ckd = load_model(os.path.join(ROOT, ck))
    assert model.cfg.plm_single_dim == plm_dim, f"{ck}: PLM dim {model.cfg.plm_single_dim} != {plm_dim}"
    wrap = OneIteration(model).eval()
    L = len(seq)
    cfg = model.cfg.to_dict()
    dummy = (torch.as_tensor(rc.sequence_to_aatype(seq), dtype=torch.long), torch.as_tensor(feats["single"]),
             torch.as_tensor(feats["pair"]), torch.zeros(L, cfg["c_m"]), torch.zeros(L, L, cfg["c_z"]),
             torch.zeros(L, 3), torch.tensor(0.0))
    names_in = ["aatype", "plm_single", "plm_pair", "prev_m", "prev_z", "prev_cb", "has_prev"]
    names_out = ["m0", "z", "cb", "n", "ca", "c", "plddt", "dist"]
    dyn = {"aatype": {0: "L"}, "plm_single": {0: "L"}, "plm_pair": {0: "L", 1: "L"}, "prev_m": {0: "L"},
           "prev_z": {0: "L", 1: "L"}, "prev_cb": {0: "L"}}
    dyn.update({k: {0: "L"} for k in ("m0", "cb", "n", "ca", "c", "plddt")})
    dyn.update({"z": {0: "L", 1: "L"}, "dist": {0: "L", 1: "L"}})
    path = os.path.join(out, f"minifold_{key}.onnx")
    torch.onnx.export(wrap, dummy, path, input_names=names_in, output_names=names_out, dynamic_axes=dyn,
                      opset_version=17, dynamo=False)
    ref_ca, ref_p = run_torch(model, seq, feats)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    ca, pl = run_onnx(sess, cfg, seq, feats)
    print(f"{os.path.basename(path):28s} {os.path.getsize(path) / 1e6:6.1f} MB  CA-RMSD vs torch "
          f"{kabsch_rmsd(ca, ref_ca):.3f} A  |dpLDDT| {np.abs(pl - ref_p).mean():.2f}", flush=True)
    # Monte-Carlo-dropout variant (ranked models 1..n-1, uncertainty), seeded by the "seed" input.
    mc_path = path.replace(".onnx", "_mc.onnx")
    mc_model, _ = load_model(os.path.join(ROOT, ck))
    enable_mc_dropout(mc_model)
    torch.onnx.export(OneIterationMC(mc_model).eval(), dummy + (torch.tensor(0.0),), mc_path,
                      input_names=names_in + ["seed"], output_names=names_out, dynamic_axes=dyn, opset_version=17,
                      dynamo=False)
    sess = ort.InferenceSession(mc_path, providers=["CPUExecutionProvider"])
    samples = [run_onnx(sess, cfg, seq, feats, seed=float(1000 + k)) for k in range(3)]
    spread = np.mean([kabsch_rmsd(a, samples[0][0]) for a, _ in samples[1:]])
    print(f"{os.path.basename(mc_path):28s} {os.path.getsize(mc_path) / 1e6:6.1f} MB  sample spread "
          f"{spread:.2f} A  mean pLDDT {np.mean([p.mean() for _, p in samples]):.1f} (eval {ref_p.mean():.1f})",
          flush=True)
    meta["models"][key] = {"checkpoint": ck, "step": int(ckd.get("step", 0)), "plm_dim": plm_dim,
                           "val_lddt_ca": (ckd.get("extra") or {}).get("val_lddt_ca"), "config": cfg}
    return model


def export_esm(ort, variant, seq, feats, out, check_model, check_cfg, check_mf_path):
    c = plm.load_esm("cpu", variant)
    wrap = ESMFeatures(c["model"].eval(), c["heads"]).eval()
    _, _, tok = c["bc"]([("q", seq)])
    name = {"esm2_150m": "esm2_150m", "esm2_650m": "esm2_650m"}[variant]
    fp32 = os.path.join(out, "_tmp", f"{name}.onnx")  # fp32 export (650M > 2 GB: external data), not published
    os.makedirs(os.path.dirname(fp32), exist_ok=True)
    torch.onnx.export(wrap, (tok,), fp32, input_names=["tokens"], output_names=["single", "pair"],
                      dynamic_axes={"tokens": {1: "T"}, "single": {0: "L"}, "pair": {0: "L", 1: "L"}},
                      opset_version=17, dynamo=False)
    q8 = os.path.join(out, f"{name}.int8.onnx")
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(fp32, q8, weight_type=QuantType.QInt8, use_external_data_format=False)
    ref_ca, _ = run_torch(check_model, seq, feats)
    sess_mf = ort.InferenceSession(check_mf_path, providers=["CPUExecutionProvider"])
    for p in (fp32, q8):
        sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        s, pr = sess.run(None, {"tokens": tok.numpy()})
        del sess
        cs = np.corrcoef(s.ravel(), feats["single"].ravel())[0, 1]
        cp = np.corrcoef(pr.ravel(), feats["pair"].ravel())[0, 1]
        ca, _ = run_onnx(sess_mf, check_cfg, seq, {"single": s, "pair": pr})
        sz = sum(os.path.getsize(os.path.join(os.path.dirname(p), f)) for f in os.listdir(os.path.dirname(p))
                 if f.startswith(os.path.basename(p))) if p == fp32 else os.path.getsize(p)
        print(f"{os.path.basename(p):28s} {sz / 1e6:6.1f} MB  corr single {cs:.4f} pair {cp:.4f}  "
              f"end-to-end CA-RMSD {kabsch_rmsd(ca, ref_ca):.3f} A", flush=True)
    import shutil
    shutil.rmtree(os.path.dirname(fp32))
    return c


def main():
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site", "models"))
    ap.add_argument("--seq", default="MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG")
    # the site serves only the 650M model; "150m" re-exports the retired ESM-2 150M models (needs their checkpoints)
    ap.add_argument("--only", default="650m", choices=["all", "150m", "650m"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seq = args.seq
    mp = os.path.join(args.out, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else {"models": {}}
    meta.setdefault("esm", {})
    if args.only in ("all", "650m"):
        plm.set_model("esm2_650m")
        feats = plm.embed(seq)
        m = export_minifold(ort, "small650", "runs/small650/best.pt", seq, feats, args.out, meta, 1280)
        c = export_esm(ort, "esm2_650m", seq, feats, args.out, m, meta["models"]["small650"]["config"],
                       os.path.join(args.out, "minifold_small650.onnx"))
        meta["esm"]["esm2_650m"] = {"file": "esm2_650m.int8.onnx", "dim": 1280}
    if args.only in ("all", "150m"):
        plm.set_model("esm2_150m")
        feats = plm.embed(seq)
        m = export_minifold(ort, "small", "runs/small/final_step35000.pt", seq, feats, args.out, meta, 640)
        export_minifold(ort, "general", "runs/tiny/best.pt", seq, feats, args.out, meta, 640)
        c = export_esm(ort, "esm2_150m", seq, feats, args.out, m, meta["models"]["small"]["config"],
                       os.path.join(args.out, "minifold_small.onnx"))
        meta["esm"]["esm2_150m"] = {"file": "esm2_150m.int8.onnx", "dim": 640}
    al = c["alphabet"]
    meta["esm"].update({"tok_to_idx": al.tok_to_idx, "cls": al.cls_idx, "eos": al.eos_idx, "max_len": plm.MAX_TOKENS})
    meta["restypes"] = rc.RESTYPES
    meta["ideal"] = {"N": list(map(float, rc.IDEAL_N)), "C": list(map(float, rc.IDEAL_C)), "C_O": rc.C_O_BOND}
    json.dump(meta, open(mp, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
