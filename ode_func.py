"""
ode_func.py
================================
7-partition causal ODE: AT V (Hippo CSF MTL) C cascade.

ODE dynamics:
    dz_A/dt    = softplus(A_base(z_A))                                  
    dz_T/dt    = softplus(T_base + T_drive(g_AT·z_A))                   
    dz_V/dt    = softplus(V_base + V_drive(g_AV·z_A, g_TV·z_T))         
    dz_Hippo/dt = -softplus(H_base + H_drive(g_AH·z_A, g_TH·z_T, g_VH·z_V)) 
    dz_CSF/dt   = +softplus(S_base + S_drive(g_AS·z_A, g_TS·z_T, g_VS·z_V)) 
    dz_MTL/dt   = -softplus(M_base + M_drive(g_AM·z_A, g_TM·z_T, g_VM·z_V))
    dz_C/dt    = -softplus(C_base + C_amy(g_AC·z_A) + C_tau(g_TC·z_T)
                           + C_wmh(g_VC·z_V) + C_hippo(g_HC·z_Hippo)
                           + C_csf(g_SC·z_CSF) + C_mtl(g_MC·z_MTL))   
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden // 2), nn.Tanh(),
        nn.Linear(hidden // 2, out_dim), nn.Tanh(),
    )


class AugCausalODEFunc(nn.Module):
    """
    Args:
        aug_latent_dim: total state dim,
        hidden_dim:     hidden width of ODE MLPs.
        static_proj_dim: per-channel static context dim (5 channels;
                         z_Hippo, z_CSF, z_MTL all reuse the sN slot).
    """

    def __init__(self, aug_latent_dim: int, hidden_dim: int = 128,
                 static_proj_dim: int = 0, causal_dropout: float = 0.1):
        super().__init__()
        assert aug_latent_dim % 7 == 0, (
            f"aug_latent_dim must be divisible by 7 for 7-partition ODE, "
            f"got {aug_latent_dim}"
        )
        self.d               = aug_latent_dim // 7
        self.aug_latent_dim  = aug_latent_dim
        self.static_proj_dim = static_proj_dim
        self._static_context: torch.Tensor | None = None


        self.causal_dropout: float = causal_dropout

        self.detach_causal_parents: bool = False

        d = self.d
        s = static_proj_dim

        # ── z_A: NODE base term ───────────────────────────────────────────────
        self.f_A_base = _mlp(d + s, d, min(hidden_dim, 128))

        # ── z_T: base + amyloid driver ────────────────────────────────────────
        self.f_T_base    = _mlp(d + s, d, min(hidden_dim, 128))
        self.f_T_driver  = _mlp(d, d, hidden_dim)
        self.T_drive_scale = nn.Parameter(torch.ones(1) * 2.0)

        # ── z_V: base + A/T driver ────────────────────────────────────────────
        self.f_V_base    = _mlp(d + s, d, min(hidden_dim, 128))
        self.f_V_driver  = _mlp(2 * d, d, hidden_dim)
        self.V_drive_scale = nn.Parameter(torch.ones(1) * 2.0)

        # ── z_Hippo: base + A/T/V driver ─────────────────────────────────────
        self.f_H_base    = _mlp(d + s, d, min(hidden_dim, 128))
        self.f_H_driver  = _mlp(3 * d, d, hidden_dim)
        self.H_drive_scale = nn.Parameter(torch.ones(1) * 2.0)
        self.gate_A_to_Hippo = nn.Parameter(torch.ones(1))
        self.gate_T_to_Hippo = nn.Parameter(torch.ones(1))
        self.gate_V_to_Hippo = nn.Parameter(torch.ones(1))

        # ── z_CSF: base + A/T/V drivers (ex-vacuo expansion) ─────────────────
        self.f_S_base    = _mlp(d + s, d, min(hidden_dim, 128))
        self.f_S_driver  = _mlp(3 * d, d, hidden_dim)
        self.S_drive_scale = nn.Parameter(torch.ones(1) * 2.0)
        self.gate_A_to_CSF = nn.Parameter(torch.ones(1))
        self.gate_T_to_CSF = nn.Parameter(torch.ones(1))
        self.gate_V_to_CSF = nn.Parameter(torch.ones(1))

        # ── z_MTL: base + A/T/V drivers (temporal lobe atrophy) ──────────────
        self.f_M_base    = _mlp(d + s, d, min(hidden_dim, 128))
        self.f_M_driver  = _mlp(3 * d, d, hidden_dim)
        self.M_drive_scale = nn.Parameter(torch.ones(1) * 2.0)
        self.gate_A_to_MTL = nn.Parameter(torch.ones(1))
        self.gate_T_to_MTL = nn.Parameter(torch.ones(1))
        self.gate_V_to_MTL = nn.Parameter(torch.ones(1))

        # ── z_C: base + A/T/V/Hippo/CSF/MTL drivers ──────────────────────────
        self.f_C_base    = _mlp(d + s, d, hidden_dim)
        self.f_C_amy     = _mlp(d, d, hidden_dim)
        self.f_C_tau     = _mlp(d, d, hidden_dim)
        self.f_C_wmh     = _mlp(d, d, hidden_dim)
        self.f_C_hippo   = _mlp(d, d, hidden_dim)
        self.f_C_csf     = _mlp(d, d, hidden_dim)
        self.f_C_mtl     = _mlp(d, d, hidden_dim)
        self.C_amy_scale   = nn.Parameter(torch.ones(1) * 2.0)
        self.C_tau_scale   = nn.Parameter(torch.ones(1) * 2.0)
        self.C_wmh_scale   = nn.Parameter(torch.ones(1) * 2.0)
        self.C_hippo_scale = nn.Parameter(torch.ones(1) * 2.0)
        self.C_csf_scale   = nn.Parameter(torch.ones(1) * 2.0)
        self.C_mtl_scale   = nn.Parameter(torch.ones(1) * 2.0)

        # Pathway gates (18 total)
        self.gate_A_to_T   = nn.Parameter(torch.ones(1))
        self.gate_A_to_V   = nn.Parameter(torch.ones(1))
        self.gate_T_to_V   = nn.Parameter(torch.ones(1))
        self.gate_A_to_C   = nn.Parameter(torch.ones(1))
        self.gate_T_to_C   = nn.Parameter(torch.ones(1))
        self.gate_V_to_C   = nn.Parameter(torch.ones(1))
        self.gate_Hippo_to_C = nn.Parameter(torch.ones(1))
        self.gate_CSF_to_C   = nn.Parameter(torch.ones(1))
        self.gate_MTL_to_C   = nn.Parameter(torch.ones(1))

    def set_static_context(self, context: torch.Tensor) -> None:
        self._static_context = context

    def _cat(self, *tensors) -> torch.Tensor:
        return torch.cat([x for x in tensors if x is not None], dim=-1)

    def _maybe_detach(self, x: torch.Tensor) -> torch.Tensor:
        return x.detach() if self.detach_causal_parents else x

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        squeezed = z.dim() == 1
        if squeezed:
            z = z.unsqueeze(0)

        batch = z.shape[0]
        d     = self.d

        zA    = z[..., :d]
        zT    = z[..., d:2*d]
        zV    = z[..., 2*d:3*d]
        zHippo = z[..., 3*d:4*d]
        zCSF  = z[..., 4*d:5*d]
        zMTL  = z[..., 5*d:6*d]
        zC    = z[..., 6*d:]

        # ── Static context (5 channels, sN reused for Hippo, CSF, MTL) ────────
        s = self._static_context
        if s is not None:
            if s.dim() == 1:
                s = s.unsqueeze(0).expand(batch, -1)
            elif s.shape[0] != batch:
                s = s.expand(batch, -1)
            sdim = self.static_proj_dim
            sA = s[..., 0:sdim]
            sT = s[..., sdim:2*sdim]
            sV = s[..., 2*sdim:3*sdim]
            sN = s[..., 3*sdim:4*sdim]   # reused for Hippo, CSF, MTL
            sC = s[..., 4*sdim:]
        else:
            sA = sT = sV = sN = sC = None

        # ── Gates (18 total) ──────────────────────────────────────────────────
        g_AT  = torch.sigmoid(self.gate_A_to_T)
        g_AV  = torch.sigmoid(self.gate_A_to_V)
        g_TV  = torch.sigmoid(self.gate_T_to_V)
        g_AH  = torch.sigmoid(self.gate_A_to_Hippo)
        g_TH  = torch.sigmoid(self.gate_T_to_Hippo)
        g_VH  = torch.sigmoid(self.gate_V_to_Hippo)
        g_AS  = torch.sigmoid(self.gate_A_to_CSF)
        g_TS  = torch.sigmoid(self.gate_T_to_CSF)
        g_VS  = torch.sigmoid(self.gate_V_to_CSF)
        g_AM  = torch.sigmoid(self.gate_A_to_MTL)
        g_TM  = torch.sigmoid(self.gate_T_to_MTL)
        g_VM  = torch.sigmoid(self.gate_V_to_MTL)
        g_AC  = torch.sigmoid(self.gate_A_to_C)
        g_TC  = torch.sigmoid(self.gate_T_to_C)
        g_VC  = torch.sigmoid(self.gate_V_to_C)
        g_HC  = torch.sigmoid(self.gate_Hippo_to_C)
        g_SC  = torch.sigmoid(self.gate_CSF_to_C)
        g_MC  = torch.sigmoid(self.gate_MTL_to_C)

        # ── Causal dropout (training) ─────────────────────────────────────────
        if self.training and self.causal_dropout > 0:
            p = self.causal_dropout
            zT_in = F.dropout(zT, p=p)
            zV_in = F.dropout(zV, p=p)
            zH_in = F.dropout(zHippo, p=p)
            zS_in = F.dropout(zCSF, p=p)
            zM_in = F.dropout(zMTL, p=p)
            zC_in = F.dropout(zC, p=p)
        else:
            zT_in = zT; zV_in = zV; zH_in = zHippo
            zS_in = zCSF; zM_in = zMTL; zC_in = zC

        # ── z_A: NODE base term (no upstream driver; amyloid is root cause) ───
        A_base = self.f_A_base(self._cat(zA, sA))
        dA     = F.softplus(A_base)

        # ── z_T: base + A driver ──────────────────────────────────────────────
        T_base  = self.f_T_base(self._cat(zT_in, sT))
        t_scale = F.softplus(self.T_drive_scale)
        T_drive = self.f_T_driver(g_AT * self._maybe_detach(zA)) * t_scale
        dT = F.softplus(T_base + T_drive)

        # ── z_V: base + A/T driver ────────────────────────────────────────────
        V_base  = self.f_V_base(self._cat(zV_in, sV))
        v_scale = F.softplus(self.V_drive_scale)
        V_drive = self.f_V_driver(
            self._cat(g_AV * self._maybe_detach(zA),
                      g_TV * self._maybe_detach(zT_in))) * v_scale
        dV = F.softplus(V_base + V_drive)

        # ── z_Hippo: base + A/T/V driver ─────────────────────────────────────
        H_base  = self.f_H_base(self._cat(zH_in, sN))
        h_scale = F.softplus(self.H_drive_scale)
        H_drive = self.f_H_driver(
            self._cat(g_AH * self._maybe_detach(zA),
                      g_TH * self._maybe_detach(zT_in),
                      g_VH * self._maybe_detach(zV_in))) * h_scale
        dHippo = -F.softplus(H_base + H_drive)

        # ── z_CSF: base + A/T/V drivers ──────────────────────────────────────
        S_base  = self.f_S_base(self._cat(zS_in, sN))
        s_scale = F.softplus(self.S_drive_scale)
        S_drive = self.f_S_driver(
            self._cat(g_AS * self._maybe_detach(zA),
                      g_TS * self._maybe_detach(zT_in),
                      g_VS * self._maybe_detach(zV_in))) * s_scale
        dCSF = F.softplus(S_base + S_drive)   # +softplus: increasing

        # ── z_MTL: base + A/T/V drivers (temporal lobe atrophy) ──────────────
        M_base  = self.f_M_base(self._cat(zM_in, sN))
        m_scale = F.softplus(self.M_drive_scale)
        M_drive = self.f_M_driver(
            self._cat(g_AM * self._maybe_detach(zA),
                      g_TM * self._maybe_detach(zT_in),
                      g_VM * self._maybe_detach(zV_in))) * m_scale
        dMTL = -F.softplus(M_base + M_drive)   # -softplus: decreasing (atrophy)

        # ── z_C: base + A/T/V/Hippo/CSF/MTL ─────────────────────────────────
        C_base  = self.f_C_base(self._cat(zC_in, sC))
        ca_s    = F.softplus(self.C_amy_scale)
        ct_s    = F.softplus(self.C_tau_scale)
        cw_s    = F.softplus(self.C_wmh_scale)
        ch_s    = F.softplus(self.C_hippo_scale)
        cs_s    = F.softplus(self.C_csf_scale)
        cm_s    = F.softplus(self.C_mtl_scale)
        C_amy   = self.f_C_amy(g_AC  * self._maybe_detach(zA))      * ca_s
        C_tau   = self.f_C_tau(g_TC  * self._maybe_detach(zT_in))   * ct_s
        C_wmh   = self.f_C_wmh(g_VC  * self._maybe_detach(zV_in))   * cw_s
        C_hippo = self.f_C_hippo(g_HC * self._maybe_detach(zHippo)) * ch_s
        C_csf   = self.f_C_csf(g_SC  * self._maybe_detach(zCSF))    * cs_s
        C_mtl   = self.f_C_mtl(g_MC  * self._maybe_detach(zMTL))    * cm_s
        dC      = -F.softplus(C_base + C_amy + C_tau + C_wmh + C_hippo + C_csf + C_mtl)

        out = torch.cat([dA, dT, dV, dHippo, dCSF, dMTL, dC], dim=-1)
        return out.squeeze(0) if squeezed else out

    def get_pathway_gates(self) -> dict:
        return {
            'A→T':     torch.sigmoid(self.gate_A_to_T).item(),
            'A→V':     torch.sigmoid(self.gate_A_to_V).item(),
            'A→Hippo': torch.sigmoid(self.gate_A_to_Hippo).item(),
            'A→CSF':   torch.sigmoid(self.gate_A_to_CSF).item(),
            'A→MTL':   torch.sigmoid(self.gate_A_to_MTL).item(),
            'A→C':     torch.sigmoid(self.gate_A_to_C).item(),
            'T→V':     torch.sigmoid(self.gate_T_to_V).item(),
            'T→Hippo': torch.sigmoid(self.gate_T_to_Hippo).item(),
            'T→CSF':   torch.sigmoid(self.gate_T_to_CSF).item(),
            'T→MTL':   torch.sigmoid(self.gate_T_to_MTL).item(),
            'T→C':     torch.sigmoid(self.gate_T_to_C).item(),
            'V→Hippo': torch.sigmoid(self.gate_V_to_Hippo).item(),
            'V→CSF':   torch.sigmoid(self.gate_V_to_CSF).item(),
            'V→MTL':   torch.sigmoid(self.gate_V_to_MTL).item(),
            'V→C':     torch.sigmoid(self.gate_V_to_C).item(),
            'Hippo→C': torch.sigmoid(self.gate_Hippo_to_C).item(),
            'CSF→C':   torch.sigmoid(self.gate_CSF_to_C).item(),
            'MTL→C':   torch.sigmoid(self.gate_MTL_to_C).item(),
        }