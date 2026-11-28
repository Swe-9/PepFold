"""Structure module with Invariant Point Attention (AlphaFold2 Algorithms 20-23).

Frames are kept in nanometres internally (AF2 position_scale = 10); outputs are
returned in Angstrom.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..rigid import Rigid, quat_to_rot
from .primitives import Linear

POSITION_SCALE = 10.0  # nm -> Angstrom


class InvariantPointAttention(nn.Module):  # Alg. 22
    def __init__(self, c_s, c_z, c_hidden=16, n_heads=12, n_qk_points=4, n_v_points=8):
        super().__init__()
        self.h, self.c, self.pqk, self.pv = n_heads, c_hidden, n_qk_points, n_v_points
        self.q = Linear(c_s, n_heads * c_hidden, bias=False)
        self.kv = Linear(c_s, 2 * n_heads * c_hidden, bias=False)
        self.q_pts = Linear(c_s, n_heads * n_qk_points * 3)
        self.kv_pts = Linear(c_s, n_heads * (n_qk_points + n_v_points) * 3)
        self.b = Linear(c_z, n_heads, bias=False)
        # softplus^-1(1) so the initial head weight gamma_h = 1
        self.head_weights = nn.Parameter(torch.full((n_heads,), math.log(math.e - 1)))
        c_out = n_heads * (c_z + c_hidden + n_v_points * 4)
        self.o = Linear(c_out, c_s, init="final")

    def forward(self, s, z, frames: Rigid, mask):
        B, L, _ = s.shape
        H, C, Pq, Pv = self.h, self.c, self.pqk, self.pv
        q = self.q(s).view(B, L, H, C)
        k, v = self.kv(s).view(B, L, H, 2 * C).split(C, dim=-1)

        def to_global(pts):  # [B,L,H*P*3] -> [B,L,H*P,3] in global frame
            pts = pts.view(B, L, -1, 3)
            return torch.einsum("blij,blpj->blpi", frames.rots, pts) + frames.trans[:, :, None]

        q_pts = to_global(self.q_pts(s)).view(B, L, H, Pq, 3)
        kv_pts = to_global(self.kv_pts(s)).view(B, L, H, Pq + Pv, 3)
        k_pts, v_pts = kv_pts.split([Pq, Pv], dim=-2)

        w_l = math.sqrt(1.0 / 3)
        w_c = math.sqrt(2.0 / (9 * Pq))
        gamma = F.softplus(self.head_weights).view(1, 1, 1, H)

        a = torch.einsum("bihc,bjhc->bijh", q, k) / math.sqrt(C)
        a = a + self.b(z)
        d2 = ((q_pts[:, :, None] - k_pts[:, None]) ** 2).sum(-1).sum(-1)  # [B,L,L,H]
        a = a - 0.5 * gamma * w_c * d2
        a = w_l * a
        pair_mask = mask[:, :, None] * mask[:, None, :]
        a = a + 1e5 * (pair_mask[..., None] - 1.0)
        a = torch.softmax(a, dim=2)  # over j

        o = torch.einsum("bijh,bjhc->bihc", a, v).reshape(B, L, H * C)
        o_pt = torch.einsum("bijh,bjhpx->bihpx", a, v_pts)  # global
        o_pt = o_pt.reshape(B, L, H * Pv, 3)
        o_pt = torch.einsum("blji,blpj->blpi", frames.rots, o_pt - frames.trans[:, :, None])  # local
        o_pt_norm = torch.sqrt((o_pt ** 2).sum(-1) + 1e-8)
        o_pair = torch.einsum("bijh,bijc->bihc", a, z).reshape(B, L, -1)
        feats = torch.cat([o, o_pt.reshape(B, L, -1), o_pt_norm, o_pair], dim=-1)
        return self.o(feats)


class BackboneUpdate(nn.Module):  # Alg. 23
    def __init__(self, c_s):
        super().__init__()
        self.lin = Linear(c_s, 6, init="final")

    def forward(self, s) -> Rigid:
        u = self.lin(s)
        bcd, t = u[..., :3], u[..., 3:]
        quat = torch.cat([torch.ones_like(bcd[..., :1]), bcd], dim=-1)
        return Rigid(quat_to_rot(quat), t)


class StructureModuleTransition(nn.Module):
    def __init__(self, c_s, n_layers=3, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(n_layers):
            self.layers.append(Linear(c_s, c_s, init="final" if i == n_layers - 1 else "relu"))
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(c_s)

    def forward(self, s):
        x = s
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return self.ln(self.drop(s + x))


class StructureModule(nn.Module):  # Alg. 20 (backbone only, shared weights)
    def __init__(self, c_s, c_z, n_layers=8, dropout=0.1, **ipa_kw):
        super().__init__()
        self.n_layers = n_layers
        self.ln_s, self.ln_z = nn.LayerNorm(c_s), nn.LayerNorm(c_z)
        self.lin_in = Linear(c_s, c_s)
        self.ipa = InvariantPointAttention(c_s, c_z, **ipa_kw)
        self.drop = nn.Dropout(dropout)
        self.ln_ipa = nn.LayerNorm(c_s)
        self.transition = StructureModuleTransition(c_s, dropout=dropout)
        self.bb_update = BackboneUpdate(c_s)

    def forward(self, s, z, mask):
        B, L, _ = s.shape
        s = self.lin_in(self.ln_s(s))
        z = self.ln_z(z)
        frames = Rigid.identity((B, L), device=s.device, dtype=s.dtype)
        traj = []
        for i in range(self.n_layers):
            s = s + self.ipa(s, z, frames, mask)
            s = self.ln_ipa(self.drop(s))
            s = self.transition(s)
            frames = frames.compose(self.bb_update(s))
            traj.append(frames.scale_translation(POSITION_SCALE))
            if i < self.n_layers - 1:
                frames = frames.stop_rot_gradient()
        return {
            "frames_traj": traj,  # list of Rigid [B,L] in Angstrom
            "frames": traj[-1],
            "single": s,
        }
