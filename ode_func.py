"""
ode_func.py
===========
ATVNC dynamics. Seven latent streams, each z_X in R^d:

    z = [ z_A | z_T | z_V | z_H | z_M | z_F | z_C ]
          amyloid, tau, vascular, hippocampus, middle temporal gyrus, CSF compartment, cognition

ODE dynamics (sp = softplus, every scale k = softplus(raw) > 0):

    dz_A/dt = + sp(k_A f_A^base(z_A, ctx_A))
    dz_T/dt = + [ sp(k_T f_T^base(z_T, ctx_T)) + sp(k_TA f_TA^drive(z_A)) ]
    dz_V/dt = + [ sp(k_V f_V^base(z_V, ctx_V)) + sp(k_VA f_VA^drive(z_A)) + sp(k_VT f_VT^drive(z_T)) ]
    dz_H/dt = - [ sp(k_H f_H^base(z_H, ctx_N)) + sp(k_HA f_HA^drive(z_A)) + sp(k_HT f_HT^drive(z_T)) + sp(k_HV f_HV^drive(z_V)) ]
    dz_M/dt = - [ sp(k_M f_M^base(z_M, ctx_N)) + sp(k_MA f_MA^drive(z_A)) + sp(k_MT f_MT^drive(z_T)) + sp(k_MV f_MV^drive(z_V)) ]
    dz_F/dt = + [ sp(k_F f_F^base(z_F, ctx_N)) + sp(k_FA f_FA^drive(z_A)) + sp(k_FT f_FT^drive(z_T)) + sp(k_FV f_FV^drive(z_V)) ]
    dz_C/dt =   k_C f_C^base(z_C, ctx_C)
              - [ sp(k_CA f_CA^drive(z_A)) + sp(k_CT f_CT^drive(z_T)) + sp(k_CV f_CV^drive(z_V))
                + sp(k_CH f_CH^drive(-z_H)) + sp(k_CM f_CM^drive(-z_M)) + sp(k_CF f_CF^drive(z_F)) ]
              - sp(k_CI f_CI^drive(z_A, z_T, z_V, -z_H, -z_M, z_F))
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Direction of each biomarker stream: accumulation (+1) or decline (-1).
NU = {'A': +1.0, 'T': +1.0, 'V': +1.0, 'H': -1.0, 'M': -1.0, 'F': +1.0}


class PosLinear(nn.Module):
    """Linear layer with non-negative weights softplus(raw)."""

    def __init__(self, n_in, n_out, bias=True, weight_shift=0.0):
        super().__init__()
        self.raw_weight = nn.Parameter(torch.empty(n_out, n_in))
        nn.init.xavier_uniform_(self.raw_weight)
        with torch.no_grad():
            self.raw_weight.add_(weight_shift)
        self.bias = nn.Parameter(torch.zeros(n_out)) if bias else None

    def forward(self, x):
        return F.linear(x, F.softplus(self.raw_weight), self.bias)


def _self_mlp(n_in, d, hidden):
    """f_X^base: two-layer tanh MLP."""
    return nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, d), nn.Tanh())


def _drive_mlp(n_in, d, hidden, weight_shift):
    """f_XY^drive: two-layer tanh MLP with non-negative weights."""
    return nn.Sequential(PosLinear(n_in, hidden, weight_shift=weight_shift), nn.Tanh(),
                         PosLinear(hidden, d, weight_shift=weight_shift), nn.Tanh())


class ATVNCDynamics(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        d, s, hid = cfg.latent_dim, cfg.ctx_dim, cfg.ode_mlp_hidden
        self.d = d
        self.p_drop = cfg.parent_dropout
        self.momentum, self.std_floor = cfg.parent_std_momentum, cfg.parent_std_floor
        scale = lambda: nn.Parameter(torch.tensor([cfg.scale_init]))
        drive = lambda n_parents: _drive_mlp(n_parents * d, d, hid, cfg.driver_weight_shift)

        # ── z_A: self-dynamics only (amyloid has no parent) ───────────────────────────────────────
        self.base_A, self.k_A = _self_mlp(d + s, d, hid), scale()

        # ── z_T: self + amyloid drive ─────────────────────────────────────────────────────────────
        self.base_T, self.k_T = _self_mlp(d + s, d, hid), scale()
        self.drive_TA, self.k_TA = drive(1), scale()

        # ── z_V: self + amyloid, tau drives ───────────────────────────────────────────────────────
        self.base_V, self.k_V = _self_mlp(d + s, d, hid), scale()
        self.drive_VA, self.k_VA = drive(1), scale()
        self.drive_VT, self.k_VT = drive(1), scale()

        # ── z_H (hippocampus, decreasing): self + A, T, V drives ─────────────────────────────────
        self.base_H, self.k_H = _self_mlp(d + s, d, hid), scale()
        self.drive_HA, self.k_HA = drive(1), scale()
        self.drive_HT, self.k_HT = drive(1), scale()
        self.drive_HV, self.k_HV = drive(1), scale()

        # ── z_M (middle temporal gyrus, decreasing): self + A, T, V drives ───────────────────────
        self.base_M, self.k_M = _self_mlp(d + s, d, hid), scale()
        self.drive_MA, self.k_MA = drive(1), scale()
        self.drive_MT, self.k_MT = drive(1), scale()
        self.drive_MV, self.k_MV = drive(1), scale()

        # ── z_F (CSF compartment, increasing): self + A, T, V drives ─────────────────────────────
        self.base_F, self.k_F = _self_mlp(d + s, d, hid), scale()
        self.drive_FA, self.k_FA = drive(1), scale()
        self.drive_FT, self.k_FT = drive(1), scale()
        self.drive_FV, self.k_FV = drive(1), scale()

        # ── z_C (cognition): free-signed self term, six drives and their joint term ──────────────
        self.base_C, self.k_C = _self_mlp(d + s, d, hid), scale()
        self.drive_CA, self.k_CA = drive(1), scale()
        self.drive_CT, self.k_CT = drive(1), scale()
        self.drive_CV, self.k_CV = drive(1), scale()
        self.drive_CH, self.k_CH = drive(1), scale()
        self.drive_CM, self.k_CM = drive(1), scale()
        self.drive_CF, self.k_CF = drive(1), scale()
        self.drive_CI, self.k_CI = drive(6), scale()

        # Running mean / SD of z(0), used to standardise the parent inputs of the drive terms.
        self.register_buffer('z_mean', torch.zeros(7 * d))
        self.register_buffer('z_std', torch.ones(7 * d))
        self.register_buffer('n_updates', torch.zeros(()))
        self.ctx = None          # static contexts {'A', 'T', 'V', 'N', 'C'} of the current solve
        self.masks = None        # parent dropout masks of the current solve

    @torch.no_grad()
    def update_parent_stats(self, z0):
        """Update the running mean / SD of z(0) with a training batch."""
        if z0.shape[0] < 2:
            return
        m, s = z0.mean(0), z0.std(0).clamp_min(self.std_floor)
        if self.n_updates == 0:
            self.z_mean.copy_(m)
            self.z_std.copy_(s)
        else:
            self.z_mean.lerp_(m, self.momentum)
            self.z_std.lerp_(s, self.momentum)
        self.n_updates += 1

    def start_solve(self, ctx, batch_size, device):
        """Set the static context and, in training, draw one dropout mask per parent stream for this solve."""
        self.ctx = ctx
        self.masks = None
        if self.training and self.p_drop > 0:
            keep = 1.0 - self.p_drop
            self.masks = [torch.bernoulli(torch.full((batch_size, self.d), keep, device=device)) / keep
                          for _ in range(6)]

    def end_solve(self):
        self.ctx = self.masks = None

    def parents(self, z):
        """Standardised parent states pA, pT, pV, pH, pM, pF (with dropout during training)."""
        p = ((z - self.z_mean) / self.z_std).split(self.d, dim=-1)[:6]
        if self.masks is not None:
            p = [x * m for x, m in zip(p, self.masks)]
        return p

    def forward(self, t, z):
        sp = F.softplus
        zA, zT, zV, zH, zM, zF, zC = z.split(self.d, dim=-1)
        pA, pT, pV, pH, pM, pF = self.parents(z)
        c = self.ctx

        def term(net, k, x):                 # sp(k * f(x))
            return sp(sp(k) * net(x))

        dA = term(self.base_A, self.k_A, torch.cat([zA, c['A']], -1))

        dT = (term(self.base_T, self.k_T, torch.cat([zT, c['T']], -1))
              + term(self.drive_TA, self.k_TA, pA))

        dV = (term(self.base_V, self.k_V, torch.cat([zV, c['V']], -1))
              + term(self.drive_VA, self.k_VA, pA)
              + term(self.drive_VT, self.k_VT, pT))

        dH = -(term(self.base_H, self.k_H, torch.cat([zH, c['N']], -1))
               + term(self.drive_HA, self.k_HA, pA)
               + term(self.drive_HT, self.k_HT, pT)
               + term(self.drive_HV, self.k_HV, pV))

        dM = -(term(self.base_M, self.k_M, torch.cat([zM, c['N']], -1))
               + term(self.drive_MA, self.k_MA, pA)
               + term(self.drive_MT, self.k_MT, pT)
               + term(self.drive_MV, self.k_MV, pV))

        dF = (term(self.base_F, self.k_F, torch.cat([zF, c['N']], -1))
              + term(self.drive_FA, self.k_FA, pA)
              + term(self.drive_FT, self.k_FT, pT)
              + term(self.drive_FV, self.k_FV, pV))

        dC = (sp(self.k_C) * self.base_C(torch.cat([zC, c['C']], -1))
              - term(self.drive_CA, self.k_CA, pA)
              - term(self.drive_CT, self.k_CT, pT)
              - term(self.drive_CV, self.k_CV, pV)
              - term(self.drive_CH, self.k_CH, -pH)
              - term(self.drive_CM, self.k_CM, -pM)
              - term(self.drive_CF, self.k_CF, pF)
              - term(self.drive_CI, self.k_CI, torch.cat([pA, pT, pV, -pH, -pM, pF], -1)))

        return torch.cat([dA, dT, dV, dH, dM, dF, dC], -1)

    def scale_parameters(self):
        """The raw scales k_X, k_XY."""
        return [p for n, p in self.named_parameters() if n.startswith('k_')]

    def parameters_of(self, stream):
        """Number of parameters of one stream's equation (base, drive terms and their scales)."""
        return sum(p.numel() for n, p in self.named_parameters() if n.split('.')[0].split('_')[1][0] == stream)
