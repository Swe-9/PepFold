"""Top-level MiniFold model: embedder, recycling, Evoformer, structure module, heads."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from .. import residue_constants as rc
from ..rigid import backbone_atoms_from_frames
from .evoformer import EvoformerStack
from .primitives import Linear
from .structure import StructureModule


@dataclass
class ModelConfig:
    c_m: int = 64
    c_z: int = 64
    c_s: int = 128
    n_evoformer: int = 4
    n_heads_msa: int = 4
    n_heads_pair: int = 4
    c_hidden_att: int = 16
    c_opm: int = 16
    c_tri_mul: int = 64
    n_structure_layers: int = 8
    ipa_heads: int = 8
    ipa_c_hidden: int = 16
    ipa_qk_points: int = 4
    ipa_v_points: int = 8
    relpos_k: int = 32
    plddt_bins: int = 50
    # Protein-language-model (ESM-2) inputs; 0 disables. See minifold/plm.py.
    plm_single_dim: int = 0
    plm_pair_dim: int = 0
    drop_msa: float = 0.15
    drop_pair: float = 0.25
    drop_structure: float = 0.1
    grad_checkpoint: bool = False

    def to_dict(self):
        return asdict(self)


PRESETS = {
    # ~1.5 M params: fast enough for an 8 GB Apple M2.
    "tiny": ModelConfig(),
    # tiny + frozen ESM-2 150M embeddings/attention maps (ESMFold-style). Default for this machine.
    "tiny_plm": ModelConfig(c_m=64, c_z=64, c_s=128, n_evoformer=4, plm_single_dim=640, plm_pair_dim=16,
                            drop_msa=0.1, drop_pair=0.1),
    # tiny_plm trunk + ESM-2 650M inputs (1280-d embeddings). Same trunk shapes as tiny_plm, so a tiny_plm
    # checkpoint initialises everything except the two PLM input projections (train.py --init-partial).
    "tiny_plm650": ModelConfig(c_m=64, c_z=64, c_s=128, n_evoformer=4, plm_single_dim=1280, plm_pair_dim=16,
                               drop_msa=0.1, drop_pair=0.1),
    # ~10 M params: a single 24-80 GB CUDA GPU.
    "base": ModelConfig(c_m=128, c_z=96, c_s=256, n_evoformer=12, n_heads_msa=8, n_heads_pair=4,
                        c_hidden_att=32, c_opm=32, c_tri_mul=96, ipa_heads=12, grad_checkpoint=True,
                        plm_single_dim=640, plm_pair_dim=16),
    # base trunk + ESM-2 650M inputs, single-sequence at inference (browser site). ~12 M params; Kaggle 2 x T4.
    "base_plm650": ModelConfig(c_m=128, c_z=96, c_s=256, n_evoformer=12, n_heads_msa=8, n_heads_pair=4,
                               c_hidden_att=32, c_opm=32, c_tri_mul=96, ipa_heads=12, grad_checkpoint=True,
                               plm_single_dim=1280, plm_pair_dim=16, drop_msa=0.1, drop_pair=0.1),
    # base without PLM inputs: for MSA-only datasets such as OpenProteinSet (Kaggle T4 / single GPU).
    "base_msa": ModelConfig(c_m=128, c_z=96, c_s=256, n_evoformer=12, n_heads_msa=8, n_heads_pair=4,
                            c_hidden_att=32, c_opm=32, c_tri_mul=96, ipa_heads=12, grad_checkpoint=True),
    # AlphaFold2 Evoformer widths (48 blocks); needs a multi-GPU node.
    "af2": ModelConfig(c_m=256, c_z=128, c_s=384, n_evoformer=48, n_heads_msa=8, n_heads_pair=4,
                       c_hidden_att=32, c_opm=32, c_tri_mul=128, ipa_heads=12, grad_checkpoint=True),
}


class InputEmbedder(nn.Module):  # Alg. 3-4
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        tf, mf = rc.NUM_RESTYPES, 2 * rc.NUM_MSA_TOKENS
        self.k = cfg.relpos_k
        self.tf_z_i, self.tf_z_j = Linear(tf, cfg.c_z), Linear(tf, cfg.c_z)
        self.tf_m, self.msa_m = Linear(tf, cfg.c_m), Linear(mf, cfg.c_m)
        self.relpos = Linear(2 * cfg.relpos_k + 1, cfg.c_z)
        self.plm_s = None
        self.plm_z = None
        if cfg.plm_single_dim:
            self.plm_s = nn.Sequential(nn.LayerNorm(cfg.plm_single_dim), Linear(cfg.plm_single_dim, cfg.c_m, init="relu"),
                                       nn.ReLU(), Linear(cfg.c_m, cfg.c_m))
        if cfg.plm_pair_dim:
            self.plm_z = nn.Sequential(nn.LayerNorm(cfg.plm_pair_dim), Linear(cfg.plm_pair_dim, cfg.c_z, init="relu"),
                                       nn.ReLU(), Linear(cfg.c_z, cfg.c_z))

    def forward(self, target_feat, msa_feat, residue_index, plm_single=None, plm_pair=None):
        d = residue_index[:, :, None] - residue_index[:, None, :]
        d = torch.clamp(d, -self.k, self.k) + self.k
        rel = nn.functional.one_hot(d, 2 * self.k + 1).to(target_feat.dtype)
        z = self.tf_z_i(target_feat)[:, :, None] + self.tf_z_j(target_feat)[:, None] + self.relpos(rel)
        m = self.msa_m(msa_feat) + self.tf_m(target_feat)[:, None]
        if self.plm_s is not None and plm_single is not None:
            m = m + self.plm_s(plm_single)[:, None]  # broadcast over MSA rows, like a profile
        if self.plm_z is not None and plm_pair is not None:
            z = z + self.plm_z(plm_pair)
        return m, z


class RecyclingEmbedder(nn.Module):  # Alg. 32
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln_m, self.ln_z = nn.LayerNorm(cfg.c_m), nn.LayerNorm(cfg.c_z)
        self.dist = Linear(rc.RECYCLE_BINS, cfg.c_z)
        self.register_buffer("bins", torch.linspace(rc.RECYCLE_MIN, rc.RECYCLE_MAX, rc.RECYCLE_BINS - 1),
                             persistent=False)

    def forward(self, m_prev, z_prev, cb_prev):
        d = torch.cdist(cb_prev, cb_prev)
        idx = torch.bucketize(d, self.bins)
        oh = nn.functional.one_hot(idx, rc.RECYCLE_BINS).to(z_prev.dtype)
        return self.ln_m(m_prev), self.ln_z(z_prev) + self.dist(oh)


class MiniFold(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = InputEmbedder(cfg)
        self.recycle = RecyclingEmbedder(cfg)
        self.evoformer = EvoformerStack(
            cfg.n_evoformer, cfg.c_m, cfg.c_z, cfg.c_s, grad_checkpoint=cfg.grad_checkpoint,
            n_heads_msa=cfg.n_heads_msa, n_heads_pair=cfg.n_heads_pair, c_hidden=cfg.c_hidden_att,
            c_opm=cfg.c_opm, c_tri_mul=cfg.c_tri_mul, drop_msa=cfg.drop_msa, drop_pair=cfg.drop_pair)
        self.structure = StructureModule(
            cfg.c_s, cfg.c_z, n_layers=cfg.n_structure_layers, dropout=cfg.drop_structure,
            c_hidden=cfg.ipa_c_hidden, n_heads=cfg.ipa_heads, n_qk_points=cfg.ipa_qk_points,
            n_v_points=cfg.ipa_v_points)
        self.distogram = Linear(cfg.c_z, rc.DISTOGRAM_BINS, init="final")
        self.masked_msa = Linear(cfg.c_m, rc.NUM_MSA_TOKENS, init="final")
        self.plddt = nn.Sequential(nn.LayerNorm(cfg.c_s), Linear(cfg.c_s, 128, init="relu"), nn.ReLU(),
                                   Linear(128, 128, init="relu"), nn.ReLU(),
                                   Linear(128, cfg.plddt_bins, init="final"))

    def iteration(self, f, prev):
        m, z = self.embed(f["target_feat"], f["msa_feat"], f["residue_index"],
                          f.get("plm_single"), f.get("plm_pair"))
        if prev is not None:
            dm, dz = self.recycle(*prev)
            m = torch.cat([m[:, :1] + dm[:, None], m[:, 1:]], dim=1)
            z = z + dz
        seq_mask, msa_mask = f["seq_mask"], f["msa_mask"]
        pair_mask = seq_mask[:, :, None] * seq_mask[:, None, :]
        m, z, s = self.evoformer(m, z, msa_mask, pair_mask)
        sm = self.structure(s, z, seq_mask)
        atoms = backbone_atoms_from_frames(sm["frames"])
        return m, z, s, sm, atoms

    def forward(self, f, n_recycle: int = 3):
        """Runs n_recycle + 1 passes; gradients flow only through the last."""
        prev = None
        for i in range(n_recycle + 1):
            last = i == n_recycle
            with torch.set_grad_enabled(last and torch.is_grad_enabled()):
                m, z, s, sm, atoms = self.iteration(f, prev)
            if not last:
                prev = (m[:, 0].detach(), z.detach(), atoms["CB"].detach())
        zs = z + z.transpose(1, 2)
        return {
            "frames": sm["frames"],
            "frames_traj": sm["frames_traj"],
            "atoms": atoms,
            "distogram_logits": self.distogram(zs),
            "masked_msa_logits": self.masked_msa(m),
            "plddt_logits": self.plddt(sm["single"]),
        }

    @staticmethod
    def plddt_from_logits(logits):
        n = logits.shape[-1]
        centers = (torch.arange(n, device=logits.device, dtype=logits.dtype) + 0.5) / n * 100
        return (torch.softmax(logits, -1) * centers).sum(-1)
