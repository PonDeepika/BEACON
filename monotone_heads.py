"""
monotone_heads.py
=================
Monotone / bounded readout heads for the 7-partition ATVNC decoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from grud_node_model import BoundedMoCAReadout


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class PosLinear(nn.Module):
    """Linear with softplus-non-negative weights."""
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 weight_shift: float = -1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        with torch.no_grad():
            self.weight.add_(weight_shift)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, F.softplus(self.weight), self.bias)


class MonotonicMLP(nn.Module):
    """Vector MLP monotone non-decreasing in every input.

    Optional `dropout` (applied on the tanh hidden activations) turns the head
    into a stochastic decoder for MC-dropout uncertainty. Monotonicity is
    preserved: dropout only zeros / rescales non-negative hidden units while the
    PosLinear weights stay positive, so every surviving path is still monotone
    non-decreasing in the input.
    """
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 32,
                 signs: torch.Tensor | None = None, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            PosLinear(in_dim, hidden, bias=False, weight_shift=-2.5), nn.Tanh(),
            nn.Dropout(dropout),
            PosLinear(hidden, hidden, bias=False, weight_shift=-2.5), nn.Tanh(),
            nn.Dropout(dropout),
            PosLinear(hidden, out_dim, bias=False, weight_shift=-2.5),
        )
        if signs is None:
            signs = torch.ones(out_dim)
        self.register_buffer('signs', signs.float())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z) * self.signs


# ─────────────────────────────────────────────────────────────────────────────
# 7-partition readout
# ─────────────────────────────────────────────────────────────────────────────

class AugPartitionedReadout(nn.Module):

    def __init__(
        self,
        d:                  int,
        input_dim:          int,
        n_volumes:          int,
        hippo_vol_position: int,
        csf_vol_position:   int,
        lv_vol_position:    int,
        mtl_vol_position:   int,
        moca_head_dropout:  float = 0.2,
        moca_mean:          float | None = None,
        moca_std:           float | None = None,
        head_hidden:        int = 32,
        biomarker_head_dropout: float = 0.0,
    ):
        super().__init__()
        self.d                  = d
        self.input_dim          = input_dim
        self.n_volumes          = n_volumes
        self.hippo_vol_position = hippo_vol_position
        self.csf_vol_position   = csf_vol_position
        self.lv_vol_position    = lv_vol_position
        self.mtl_vol_position   = mtl_vol_position

        # Standard biomarker heads (z_A, z_T, z_V, z_C)
        self.moca_readout  = BoundedMoCAReadout(d, 1, moca_head_dropout,
                                                moca_mean=moca_mean, moca_std=moca_std)
        self.amyloid_head  = MonotonicMLP(d, 1, hidden=head_hidden, dropout=biomarker_head_dropout)
        self.ptau_head     = MonotonicMLP(d, 1, hidden=head_hidden, dropout=biomarker_head_dropout)
        self.wmh_head      = MonotonicMLP(d, 1, hidden=head_hidden, dropout=biomarker_head_dropout)


        self.hippo_head = MonotonicMLP(d, 1, hidden=head_hidden, dropout=biomarker_head_dropout)

        self.csf_head = MonotonicMLP(d, 1, hidden=head_hidden, dropout=biomarker_head_dropout)

        self.mtl_head = MonotonicMLP(d, 1, hidden=head_hidden, dropout=biomarker_head_dropout)

    def forward(self, z_traj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_traj: [..., 7*d] augmented latent state

        Returns:
            [..., input_dim] decoded observations
        """
        d = self.d

        zA    = z_traj[..., :d]
        zT    = z_traj[..., d:2*d]
        zV    = z_traj[..., 2*d:3*d]
        zHippo = z_traj[..., 3*d:4*d]
        zCSF  = z_traj[..., 4*d:5*d]
        zMTL  = z_traj[..., 5*d:6*d]
        zC    = z_traj[..., 6*d:]

        moca  = self.moca_readout(zC)      # [..., 1]
        amy   = self.amyloid_head(zA)      # [..., 1]
        ptau  = self.ptau_head(zT)         # [..., 1]
        wmh   = self.wmh_head(zV)          # [..., 1]
        hippo = self.hippo_head(zHippo)    # [..., 1]
        csf   = self.csf_head(zCSF)        # [..., 1]  single common head
        lv    = csf                        # LV shares the same decoded signal
        mtl   = self.mtl_head(zMTL)        # [..., 1]

        # Assemble output: 4 biomarkers + volume block (zeros for non-decoded)
        shape   = z_traj.shape[:-1]
        out_bio = torch.cat([moca, amy, ptau, wmh], dim=-1)   
        out_vol = z_traj.new_zeros(*shape, self.n_volumes)

        hippo_idx = z_traj.new_tensor([self.hippo_vol_position], dtype=torch.long)
        csf_idx   = z_traj.new_tensor([self.csf_vol_position],   dtype=torch.long)
        lv_idx    = z_traj.new_tensor([self.lv_vol_position],    dtype=torch.long)
        mtl_idx   = z_traj.new_tensor([self.mtl_vol_position],   dtype=torch.long)

        out_vol = out_vol.index_copy(-1, hippo_idx, hippo)
        out_vol = out_vol.index_copy(-1, csf_idx,   csf)
        out_vol = out_vol.index_copy(-1, lv_idx,    lv)
        out_vol = out_vol.index_copy(-1, mtl_idx,   mtl)

        return torch.cat([out_bio, out_vol], dim=-1)   
