"""Evoformer stack (AlphaFold2 supplementary Algorithms 6-15)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .primitives import Attention, Linear, SharedDropout, Transition


class MSARowAttentionWithPairBias(nn.Module):  # Alg. 7
    def __init__(self, c_m, c_z, c_hidden, n_heads):
        super().__init__()
        self.ln_m, self.ln_z = nn.LayerNorm(c_m), nn.LayerNorm(c_z)
        self.bias = Linear(c_z, n_heads, bias=False)
        self.att = Attention(c_m, c_hidden, n_heads)

    def forward(self, m, z, msa_mask):
        b = self.bias(self.ln_z(z)).permute(0, 3, 1, 2).unsqueeze(1)  # [B,1,H,L,L]
        return self.att(self.ln_m(m), mask=msa_mask, bias=b)


class MSAColumnAttention(nn.Module):  # Alg. 8
    def __init__(self, c_m, c_hidden, n_heads):
        super().__init__()
        self.ln = nn.LayerNorm(c_m)
        self.att = Attention(c_m, c_hidden, n_heads)

    def forward(self, m, msa_mask):
        mt = m.transpose(-2, -3)  # [B,L,N,c]
        out = self.att(self.ln(mt), mask=msa_mask.transpose(-1, -2))
        return out.transpose(-2, -3)


class OuterProductMean(nn.Module):  # Alg. 10
    def __init__(self, c_m, c_z, c_hidden=32):
        super().__init__()
        self.ln = nn.LayerNorm(c_m)
        self.a, self.b = Linear(c_m, c_hidden), Linear(c_m, c_hidden)
        self.o = Linear(c_hidden * c_hidden, c_z, init="final")

    def forward(self, m, msa_mask):
        x = self.ln(m)
        mk = msa_mask[..., None]
        a, b = self.a(x) * mk, self.b(x) * mk  # [B,N,L,c]
        outer = torch.einsum("bnic,bnjd->bijcd", a, b)
        outer = outer.reshape(*outer.shape[:3], -1)
        norm = torch.einsum("bni,bnj->bij", msa_mask, msa_mask)[..., None]
        return self.o(outer) / (norm + 1e-3)


class TriangleMultiplication(nn.Module):  # Alg. 11 (outgoing) / 12 (incoming)
    def __init__(self, c_z, c_hidden, outgoing: bool):
        super().__init__()
        self.outgoing = outgoing
        self.ln_in, self.ln_out = nn.LayerNorm(c_z), nn.LayerNorm(c_hidden)
        self.a_p, self.a_g = Linear(c_z, c_hidden), Linear(c_z, c_hidden, init="gating")
        self.b_p, self.b_g = Linear(c_z, c_hidden), Linear(c_z, c_hidden, init="gating")
        self.g = Linear(c_z, c_z, init="gating")
        self.o = Linear(c_hidden, c_z, init="final")

    def forward(self, z, pair_mask):
        x = self.ln_in(z)
        pm = pair_mask[..., None]
        a = pm * self.a_p(x) * torch.sigmoid(self.a_g(x))
        b = pm * self.b_p(x) * torch.sigmoid(self.b_g(x))
        if self.outgoing:
            t = torch.einsum("bikc,bjkc->bijc", a, b)
        else:
            t = torch.einsum("bkic,bkjc->bijc", a, b)
        return torch.sigmoid(self.g(x)) * self.o(self.ln_out(t))


class TriangleAttention(nn.Module):  # Alg. 13 (starting node) / 14 (ending node)
    def __init__(self, c_z, c_hidden, n_heads, starting: bool):
        super().__init__()
        self.starting = starting
        self.ln = nn.LayerNorm(c_z)
        self.bias = Linear(c_z, n_heads, bias=False)
        self.att = Attention(c_z, c_hidden, n_heads)

    def forward(self, z, pair_mask):
        if not self.starting:
            z, pair_mask = z.transpose(-2, -3), pair_mask.transpose(-1, -2)
        x = self.ln(z)
        b = self.bias(x).permute(0, 3, 1, 2).unsqueeze(1)  # [B,1,H,L,L]
        out = self.att(x, mask=pair_mask, bias=b)
        if not self.starting:
            out = out.transpose(-2, -3)
        return out


class EvoformerBlock(nn.Module):  # Alg. 6
    def __init__(self, c_m, c_z, n_heads_msa, n_heads_pair, c_hidden=32, c_opm=32,
                 c_tri_mul=64, drop_msa=0.15, drop_pair=0.25):
        super().__init__()
        self.row = MSARowAttentionWithPairBias(c_m, c_z, c_hidden, n_heads_msa)
        self.col = MSAColumnAttention(c_m, c_hidden, n_heads_msa)
        self.msa_tr = Transition(c_m)
        self.opm = OuterProductMean(c_m, c_z, c_opm)
        self.tri_out = TriangleMultiplication(c_z, c_tri_mul, outgoing=True)
        self.tri_in = TriangleMultiplication(c_z, c_tri_mul, outgoing=False)
        self.tri_att_s = TriangleAttention(c_z, c_hidden, n_heads_pair, starting=True)
        self.tri_att_e = TriangleAttention(c_z, c_hidden, n_heads_pair, starting=False)
        self.pair_tr = Transition(c_z)
        self.drop_row = SharedDropout(drop_msa, shared_dim=-3)  # shared over MSA rows
        self.drop_pair_row = SharedDropout(drop_pair, shared_dim=-3)
        self.drop_pair_col = SharedDropout(drop_pair, shared_dim=-2)

    def forward(self, m, z, msa_mask, pair_mask):
        m = m + self.drop_row(self.row(m, z, msa_mask))
        m = m + self.col(m, msa_mask)
        m = m + self.msa_tr(m)
        z = z + self.opm(m, msa_mask)
        z = z + self.drop_pair_row(self.tri_out(z, pair_mask))
        z = z + self.drop_pair_row(self.tri_in(z, pair_mask))
        z = z + self.drop_pair_row(self.tri_att_s(z, pair_mask))
        z = z + self.drop_pair_col(self.tri_att_e(z, pair_mask))
        z = z + self.pair_tr(z)
        return m, z


class EvoformerStack(nn.Module):
    def __init__(self, n_blocks, c_m, c_z, c_s, grad_checkpoint=False, **kw):
        super().__init__()
        self.blocks = nn.ModuleList([EvoformerBlock(c_m, c_z, **kw) for _ in range(n_blocks)])
        self.single = Linear(c_m, c_s)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, m, z, msa_mask, pair_mask):
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                m, z = checkpoint(blk, m, z, msa_mask, pair_mask, use_reentrant=False)
            else:
                m, z = blk(m, z, msa_mask, pair_mask)
        s = self.single(m[:, 0])
        return m, z, s
