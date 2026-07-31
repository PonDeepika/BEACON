"""
auxillary_heads.py
=====================================
Auxiliary partition heads for the 7-partition ATVNC latent ODE.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AugPartitionAuxHeads(nn.Module):
    """
    Auxiliary supervision for all 7 latent partitions (in-window).
        zA     → Centiloid
        zT     → PTAU
        zV     → WMH
        zHippo → Hippocampus_volume
        zCSF   → combined CSF+LV (single scalar, physical-space sum normalised)
        zMTL   → Middle_Temporal_Volume
        zC     → MoCA in-window
    """
    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.centiloid_head = nn.Linear(d, 1)
        self.ptau_head      = nn.Linear(d, 1)
        self.wmh_head       = nn.Linear(d, 1)
        self.hippo_head     = nn.Linear(d, 1)
        self.csf_lv_head    = nn.Linear(d, 1)   # combined normalised CSF+LV
        self.mtl_head       = nn.Linear(d, 1)   # Middle_Temporal_Volume
        self.moca_enc_head  = nn.Linear(d, 1)

    def forward(self, z0: torch.Tensor) -> dict:
        d = self.d
        zA    = z0[..., :d]
        zT    = z0[..., d:2*d]
        zV    = z0[..., 2*d:3*d]
        zHippo = z0[..., 3*d:4*d]
        zCSF  = z0[..., 4*d:5*d]
        zMTL  = z0[..., 5*d:6*d]
        zC    = z0[..., 6*d:]
        return {
            'centiloid': self.centiloid_head(zA),
            'ptau':      self.ptau_head(zT),
            'wmh':       self.wmh_head(zV),
            'hippo':     self.hippo_head(zHippo),
            'csf_lv':    self.csf_lv_head(zCSF),
            'mtl':       self.mtl_head(zMTL),
            'moca_enc':  self.moca_enc_head(zC),
        }
