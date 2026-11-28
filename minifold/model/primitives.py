"""Linear layers with AlphaFold2 initialisation schemes, generic gated attention, dropout."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class Linear(nn.Linear):
    """init: 'default' (LeCun), 'relu' (He), 'glorot', 'final' (zeros), 'gating' (w=0, b=1)."""

    def __init__(self, d_in: int, d_out: int, bias: bool = True, init: str = "default"):
        super().__init__(d_in, d_out, bias=bias)
        with torch.no_grad():
            if init == "default":
                std = math.sqrt(1.0 / d_in) / 0.87962566  # truncated-normal correction
                nn.init.trunc_normal_(self.weight, std=std, a=-2 * std, b=2 * std)
            elif init == "relu":
                nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
            elif init == "glorot":
                nn.init.xavier_uniform_(self.weight)
            elif init in ("final", "gating"):
                self.weight.zero_()
            else:
                raise ValueError(init)
            if bias:
                self.bias.fill_(1.0 if init == "gating" else 0.0)


class Attention(nn.Module):
    """Multi-head gated self-attention over the second-to-last axis.

    x [*, Q, c_in]; bias broadcastable to [*, H, Q, Q]; mask [*, Q] (1 = valid key).
    """

    def __init__(self, c_in: int, c_hidden: int, n_heads: int, gating: bool = True):
        super().__init__()
        self.h, self.c = n_heads, c_hidden
        self.q = Linear(c_in, c_hidden * n_heads, bias=False, init="glorot")
        self.k = Linear(c_in, c_hidden * n_heads, bias=False, init="glorot")
        self.v = Linear(c_in, c_hidden * n_heads, bias=False, init="glorot")
        self.g = Linear(c_in, c_hidden * n_heads, init="gating") if gating else None
        self.o = Linear(c_hidden * n_heads, c_in, init="final")

    # Rows processed per chunk at inference (no grad); bounds memory for long sequences.
    inference_chunk = 32

    def forward(self, x, mask=None, bias=None):
        if (not torch.is_grad_enabled() and x.dim() >= 4 and x.shape[-3] > self.inference_chunk
                and (bias is None or bias.shape[-4] == 1)):
            outs = []
            for i in range(0, x.shape[-3], self.inference_chunk):
                sl = slice(i, i + self.inference_chunk)
                outs.append(self._forward(x[..., sl, :, :], None if mask is None else mask[..., sl, :], bias))
            return torch.cat(outs, dim=-3)
        return self._forward(x, mask, bias)

    def _forward(self, x, mask=None, bias=None):
        *batch, Q, _ = x.shape
        split = lambda t: t.view(*batch, Q, self.h, self.c).transpose(-2, -3)  # [*, H, Q, c]
        q, k, v = split(self.q(x)) / math.sqrt(self.c), split(self.k(x)), split(self.v(x))
        logits = q @ k.transpose(-1, -2)  # [*, H, Q, K]
        if bias is not None:
            logits = logits + bias
        if mask is not None:
            logits = logits + (1e9 * (mask[..., None, None, :] - 1.0))
        a = torch.softmax(logits, dim=-1)
        o = (a @ v).transpose(-2, -3).reshape(*batch, Q, self.h * self.c)
        if self.g is not None:
            o = o * torch.sigmoid(self.g(x))
        return self.o(o)


class SharedDropout(nn.Module):
    """Dropout with the mask shared along one axis (AF2 row-/column-wise dropout)."""

    def __init__(self, p: float, shared_dim: int):
        super().__init__()
        self.p, self.dim = p, shared_dim

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        shape = list(x.shape)
        shape[self.dim] = 1
        keep = torch.bernoulli(torch.full(shape, 1 - self.p, device=x.device, dtype=x.dtype))
        return x * keep / (1 - self.p)


class Transition(nn.Module):
    def __init__(self, c: int, n: int = 4):
        super().__init__()
        self.ln = nn.LayerNorm(c)
        self.l1 = Linear(c, n * c, init="relu")
        self.l2 = Linear(n * c, c, init="final")

    def forward(self, x, mask=None):
        out = self.l2(torch.relu(self.l1(self.ln(x))))
        return out if mask is None else out * mask[..., None]
