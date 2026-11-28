"""Rigid-body frame utilities (rotation matrix + translation), torch based.

A frame T = (R, t) maps local coordinates x to global coordinates R @ x + t.
Shapes: R [..., 3, 3], t [..., 3].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import residue_constants as rc


@dataclass
class Rigid:
    rots: torch.Tensor  # [..., 3, 3]
    trans: torch.Tensor  # [..., 3]

    # ---- construction -------------------------------------------------
    @staticmethod
    def identity(shape, device=None, dtype=torch.float32) -> "Rigid":
        rots = torch.eye(3, device=device, dtype=dtype).expand(*shape, 3, 3).clone()
        trans = torch.zeros(*shape, 3, device=device, dtype=dtype)
        return Rigid(rots, trans)

    @staticmethod
    def from_3_points(x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor, eps: float = 1e-8) -> "Rigid":
        """Gram-Schmidt frame from (N, CA, C): origin x2, e1 along x3-x2, x1 in e1-e2 plane."""
        v1 = x3 - x2
        v2 = x1 - x2
        e1 = v1 / torch.sqrt((v1 ** 2).sum(-1, keepdim=True) + eps)
        u2 = v2 - e1 * (e1 * v2).sum(-1, keepdim=True)
        e2 = u2 / torch.sqrt((u2 ** 2).sum(-1, keepdim=True) + eps)
        e3 = torch.cross(e1, e2, dim=-1)
        rots = torch.stack([e1, e2, e3], dim=-1)  # columns
        return Rigid(rots, x2)

    # ---- algebra ------------------------------------------------------
    def apply(self, pts: torch.Tensor) -> torch.Tensor:
        """Local -> global. pts [..., 3] broadcastable to frame batch shape."""
        return torch.einsum("...ij,...j->...i", self.rots, pts) + self.trans

    def invert_apply(self, pts: torch.Tensor) -> torch.Tensor:
        """Global -> local."""
        return torch.einsum("...ji,...j->...i", self.rots, pts - self.trans)

    def compose(self, other: "Rigid") -> "Rigid":
        """self ∘ other (apply other first, then self)."""
        rots = self.rots @ other.rots
        trans = torch.einsum("...ij,...j->...i", self.rots, other.trans) + self.trans
        return Rigid(rots, trans)

    def invert(self) -> "Rigid":
        rinv = self.rots.transpose(-1, -2)
        return Rigid(rinv, -torch.einsum("...ij,...j->...i", rinv, self.trans))

    def unsqueeze(self, dim: int) -> "Rigid":
        """Insert a batch axis (dim indexes the frame batch shape, not coordinate axes)."""
        if dim >= 0:
            return Rigid(self.rots.unsqueeze(dim), self.trans.unsqueeze(dim))
        return Rigid(self.rots.unsqueeze(dim - 2), self.trans.unsqueeze(dim - 1))

    def stop_rot_gradient(self) -> "Rigid":
        return Rigid(self.rots.detach(), self.trans)

    def scale_translation(self, s: float) -> "Rigid":
        return Rigid(self.rots, self.trans * s)

    def detach(self) -> "Rigid":
        return Rigid(self.rots.detach(), self.trans.detach())


def quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion (a, b, c, d) [..., 4] -> rotation matrix [..., 3, 3]."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    a, b, c, d = q.unbind(-1)
    r = torch.stack(
        [
            a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c),
            2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b),
            2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d,
        ],
        dim=-1,
    )
    return r.reshape(*q.shape[:-1], 3, 3)


def backbone_atoms_from_frames(frames: Rigid) -> dict[str, torch.Tensor]:
    """Place ideal N, CA, C (and virtual CB) for each residue frame. Returns [..., 3] tensors."""
    dev, dt = frames.trans.device, frames.trans.dtype
    n = frames.apply(torch.as_tensor(rc.IDEAL_N, device=dev, dtype=dt))
    ca = frames.trans
    c = frames.apply(torch.as_tensor(rc.IDEAL_C, device=dev, dtype=dt))
    return {"N": n, "CA": ca, "C": c, "CB": virtual_cb(n, ca, c)}


def virtual_cb(n: torch.Tensor, ca: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Ideal C-beta position from backbone atoms (works for torch tensors)."""
    b = ca - n
    cc = c - ca
    a = torch.cross(b, cc, dim=-1)
    return -0.58273431 * a + 0.56802827 * b - 0.54067466 * cc + ca


def random_rotation(shape=(), device=None, generator=None) -> torch.Tensor:
    q = torch.randn(*shape, 4, device=device, generator=generator)
    return quat_to_rot(q)
