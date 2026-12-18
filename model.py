"""BEACON model.

    GRU-D encoder E          h_Tobs = E(X)
    static context           ctx_X = ReLU(W_X s_X + b_X)
    routers R_X              z_X(0) = R_X(h_Tobs, ctx_X)
    auxiliary heads          mu^_X = w_X^T z_X(0) + b_X
    ATVNC dynamics           dz/dt (ode_func.py), integrated with dopri5
    readouts D_X, D_C        biomarker trajectories and MoCA C^(t)

Stream order everywhere: A, T, V, H, M, F, C (data.STREAMS). The teacher is the same model with a
bidirectional GRU-D over the full sequence (privileged=True).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

from data import STATIC_INDEX, STREAMS, BIOMARKERS
from ode_func import ATVNCDynamics, PosLinear

# Static context used by each stream (N = {H, M, F} share ctx_N).
CONTEXT_OF = {'A': 'A', 'T': 'T', 'V': 'V', 'H': 'N', 'M': 'N', 'F': 'N', 'C': 'C'}


def _inv_softplus(x):
    return math.log(math.expm1(x))


# ── Encoder ──────────────────────────────────────────────────────────────────────────────────────

def time_since_observed(times, mask):
    """delta[b, t, d] = months since feature d was last observed before visit t (0 at the first visit)."""
    B, L, D = mask.shape
    delta = torch.zeros_like(mask, dtype=times.dtype)
    last = times[:, :1].expand(B, D).clone()
    for t in range(L):
        now = times[:, t:t + 1].expand(B, D)
        if t > 0:
            delta[:, t] = now - last
        last = torch.where(mask[:, t] > 0, now, last)
    return delta


class GRUD(nn.Module):
    """GRU-D (Che et al., 2018). A missing input decays from its last observed value toward the
    training-set mean (0 in z-score units) with rate gamma_x = exp(-max(0, w_x * delta + b_x)); the hidden
    state decays with gamma_h, driven by the mean elapsed time across features."""

    def __init__(self, n_in, hidden, decay_init=0.1):
        super().__init__()
        self.hidden = hidden
        self.w_gamma_x = nn.Parameter(torch.empty(n_in).uniform_(0.0, decay_init))
        self.b_gamma_x = nn.Parameter(torch.zeros(n_in))
        self.w_gamma_h = nn.Parameter(torch.empty(hidden).uniform_(0.0, decay_init))
        self.b_gamma_h = nn.Parameter(torch.zeros(hidden))
        n_gru = 2 * n_in + hidden                       # [x_hat, h, m]
        self.W_z = nn.Linear(n_gru, hidden)
        self.W_r = nn.Linear(n_gru, hidden)
        self.W_h = nn.Linear(n_gru, hidden)

    def forward(self, x, m, delta):
        """x: [B, L, D] z-scores (0 where missing), m: [B, L, D] mask, delta: [B, L, D] months."""
        B, L, D = x.shape
        h = x.new_zeros(B, self.hidden)
        x_last = x.new_zeros(B, D)
        out = []
        for t in range(L):
            x_t, m_t, d_t = x[:, t], m[:, t], delta[:, t]
            gamma_x = torch.exp(-torch.relu(self.w_gamma_x * d_t + self.b_gamma_x))
            gamma_h = torch.exp(-torch.relu(self.w_gamma_h * d_t.mean(-1, keepdim=True) + self.b_gamma_h))
            x_hat = m_t * x_t + (1 - m_t) * gamma_x * x_last
            x_last = torch.where(m_t > 0, x_t, x_last)
            h = gamma_h * h
            z = torch.sigmoid(self.W_z(torch.cat([x_hat, h, m_t], -1)))
            r = torch.sigmoid(self.W_r(torch.cat([x_hat, h, m_t], -1)))
            h_tilde = torch.tanh(self.W_h(torch.cat([x_hat, r * h, m_t], -1)))
            h = (1 - z) * h + z * h_tilde
            out.append(h)
        return torch.stack(out, 1)


class BiGRUD(nn.Module):
    """Bidirectional GRU-D of the teacher: forward and backward GRU-D (hidden / 2 each) over each
    participant's full sequence, concatenated at every visit."""

    def __init__(self, n_in, hidden, decay_init=0.1):
        super().__init__()
        assert hidden % 2 == 0
        self.hidden = hidden
        self.fwd = GRUD(n_in, hidden // 2, decay_init)
        self.bwd = GRUD(n_in, hidden // 2, decay_init)

    def forward(self, x, m, times, lengths):
        h_fwd = self.fwd(x, m, time_since_observed(times, m))
        # Reverse every participant within its own length (padding stays at the end).
        B, L = times.shape
        n = lengths.view(B, 1)
        ar = torch.arange(L, device=times.device).view(1, L)
        idx = torch.where(ar < n, n - 1 - ar, ar)
        gx = idx.unsqueeze(-1).expand(-1, -1, x.size(-1))
        x_rev, m_rev = x.gather(1, gx), m.gather(1, gx)
        t_last = times.gather(1, n - 1)
        t_rev = torch.where(ar < n, t_last - times.gather(1, idx), t_last - times[:, :1])
        h_bwd = self.bwd(x_rev, m_rev, time_since_observed(t_rev, m_rev))
        h_bwd = h_bwd.gather(1, idx.unsqueeze(-1).expand(-1, -1, h_bwd.size(-1)))
        return torch.cat([h_fwd, h_bwd], -1)


# ── Static context and initial state ─────────────────────────────────────────────────────────────

class StaticContext(nn.Module):
    """ctx_X = ReLU(W_X s_X + b_X) in R^16 for X in {A, T, V, N, C}."""

    def __init__(self, ctx_dim):
        super().__init__()
        self.proj = nn.ModuleDict({k: nn.Linear(len(idx), ctx_dim) for k, idx in STATIC_INDEX.items()})
        for k, idx in STATIC_INDEX.items():
            self.register_buffer(f'idx_{k}', torch.tensor(idx), persistent=False)

    def forward(self, s):
        return {k: torch.relu(lin(s[:, getattr(self, f'idx_{k}')])) for k, lin in self.proj.items()}


class AuxiliaryHeads(nn.Module):
    """mu^_X = w_X^T z_X(0) + b_X: each stream's mean observed value in the encoding window.
    The weights are non-negative, so a larger z_X means more of biomarker X."""

    def __init__(self, d, weight_shift):
        super().__init__()
        self.heads = nn.ModuleDict({X: PosLinear(d, 1, weight_shift=weight_shift) for X in STREAMS})

    def forward(self, z0, d):
        return torch.cat([self.heads[X](z0[:, i * d:(i + 1) * d]) for i, X in enumerate(STREAMS)], -1)


# ── Readouts ─────────────────────────────────────────────────────────────────────────────────────

class MonotoneReadout(nn.Module):
    """D_X: three-layer MLP with non-negative weights and tanh activations, non-decreasing in z_X(t)."""

    def __init__(self, d, hidden, weight_shift):
        super().__init__()
        self.net = nn.Sequential(PosLinear(d, hidden, bias=False, weight_shift=weight_shift), nn.Tanh(),
                                 PosLinear(hidden, hidden, bias=False, weight_shift=weight_shift), nn.Tanh(),
                                 PosLinear(hidden, 1, bias=False, weight_shift=weight_shift))

    def forward(self, z):
        return self.net(z)


class MoCAReadout(nn.Module):
    """Bounded MoCA readout: C^(t) = 30 sigma(s g_C(z_C(t)) + beta),
    g_C(z) = w2^T GELU(W1 z + b1) + b2, s = softplus(raw) > 0. Dropout on z_C during training."""

    def __init__(self, d, hidden, dropout, scale_init_raw):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.W1 = nn.Linear(d, hidden)
        self.w2 = nn.Linear(hidden, 1)
        self.raw_s = nn.Parameter(torch.tensor(scale_init_raw))
        self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, z):
        g = self.w2(F.gelu(self.W1(self.drop(z))))
        return 30.0 * torch.sigmoid(F.softplus(self.raw_s) * g + self.beta)


# ── Full model ──────────────────────────────────────────────────────────────────────────────────────

class BEACON(nn.Module):
    def __init__(self, cfg, n_inputs, moca_mean, moca_std, privileged=False):
        super().__init__()
        self.cfg, self.privileged = cfg, privileged
        d, h = cfg.latent_dim, cfg.hidden_dim
        self.d = d
        self.encoder = (BiGRUD if privileged else GRUD)(n_inputs, h, cfg.grud_decay_init)
        self.static_context = StaticContext(cfg.ctx_dim)
        self.routers = nn.ModuleDict({X: nn.Sequential(nn.Linear(h + cfg.ctx_dim, cfg.router_hidden), nn.ReLU(),
                                                       nn.Linear(cfg.router_hidden, d)) for X in STREAMS})
        self.aux_heads = AuxiliaryHeads(d, cfg.aux_weight_shift)
        self.dynamics = ATVNCDynamics(cfg)
        self.readouts = nn.ModuleDict({X: MonotoneReadout(d, cfg.readout_hidden, cfg.readout_weight_shift)
                                       for X in BIOMARKERS})
        self.moca_readout = MoCAReadout(d, cfg.readout_hidden, cfg.moca_dropout, _inv_softplus(1.0))
        self.register_buffer('moca_mean', torch.tensor(float(moca_mean)))
        self.register_buffer('moca_std', torch.tensor(float(moca_std)))
        self.C = STREAMS.index('C')

    # -- pieces ------------------------------------------------------------------------------------
    def encode(self, batch):
        """h_Tobs: encoder state at the last visit of the encoding window. The student sees only the window;
        the teacher (privileged) sees the full sequence."""
        x, times, lengths, enc_end = batch['x'], batch['times'], batch['lengths'], batch['enc_end']
        B, L, _ = x.shape
        m = ~torch.isnan(x)
        if not self.privileged:
            m = m & (torch.arange(L, device=x.device).view(1, L, 1) < enc_end.view(B, 1, 1))
        x0 = torch.where(m, x, torch.zeros_like(x))
        m = m.float()
        if self.privileged:
            h_seq = self.encoder(x0, m, times, lengths)
        else:
            h_seq = self.encoder(x0, m, time_since_observed(times, m))
        return h_seq[torch.arange(B, device=x.device), enc_end - 1]

    def initial_state(self, h_obs, ctx):
        """z(0) = [R_X(h_Tobs, ctx_X)]_X."""
        return torch.cat([self.routers[X](torch.cat([h_obs, ctx[CONTEXT_OF[X]]], -1)) for X in STREAMS], -1)

    def decode(self, z):
        """Readouts of z(t) [..., 7d] -> [..., 7] in z-score units (MoCA via its bounded readout, then standardised)."""
        d = self.d
        out = [self.readouts[X](z[..., i * d:(i + 1) * d]) for i, X in enumerate(BIOMARKERS)]
        moca = self.moca_readout(z[..., self.C * d:(self.C + 1) * d])
        out.append((moca - self.moca_mean) / self.moca_std)
        return torch.cat(out, -1)

    def solve(self, z0, ctx, t):
        """z(t) for t (ODE units, increasing, t[0] = 0) with dopri5: [len(t), B, 7d]."""
        self.dynamics.start_solve(ctx, z0.shape[0], z0.device)
        try:
            return odeint(self.dynamics, z0, t, method=self.cfg.ode_method, rtol=self.cfg.rtol, atol=self.cfg.atol)
        finally:
            self.dynamics.end_solve()

    def anchor(self, raw, y, window, aux):
        """Place each decoded trajectory at the participant's own level: shift stream X by the mean residual
        (y - raw) over its observations in the encoding window, or, with no observation there, by the
        auxiliary estimate mu^_X minus the mean window prediction. MoCA is then kept inside [0, 30]."""
        w = window.unsqueeze(-1).to(raw.dtype)
        obs = (~torch.isnan(y)) & window.unsqueeze(-1)
        n_obs = obs.sum(1)
        resid = ((torch.nan_to_num(y) - raw) * obs).sum(1) / n_obs.clamp_min(1)
        raw_mean = (raw * w).sum(1) / w.sum(1)
        shift = torch.where(n_obs > 0, resid, aux.detach() - raw_mean)
        pred = raw + shift.unsqueeze(1)
        lo, hi = (0.0 - self.moca_mean) / self.moca_std, (30.0 - self.moca_mean) / self.moca_std
        return torch.cat([pred[..., :self.C], pred[..., self.C:].clamp(lo, hi)], -1)

    # -- forward -----------------------------------------------------------------------------------
    def forward(self, batch, monthly=False):
        """Returns pred [B, L, 7] (anchored forecasts at every visit, z-score units), raw (before anchoring),
        aux [B, 7], h_obs [B, H] and, with monthly=True, `monthly` [B, G, 7]: raw readouts at months
        0, 1, ..., G-1 after the first visit (for L_con and the trajectory checks)."""
        times, lengths, enc_end = batch['times'], batch['lengths'], batch['enc_end']
        B, L = times.shape
        dev = times.device
        valid = torch.arange(L, device=dev).view(1, L) < lengths.view(B, 1)
        window = torch.arange(L, device=dev).view(1, L) < enc_end.view(B, 1)

        h_obs = self.encode(batch)
        ctx = self.static_context(batch['static'])
        z0 = self.initial_state(h_obs, ctx)
        aux = self.aux_heads(z0, self.d)
        if self.training:
            self.dynamics.update_parent_stats(z0.detach())

        # The ODE clock starts at each participant's first visit; z is evaluated at the visit times.
        t_rel = torch.where(valid, times - times[:, :1], torch.zeros_like(times))
        query = [t_rel.reshape(-1)]
        if monthly:
            n_months = int(torch.floor((times.gather(1, (lengths - 1).view(B, 1)) - times[:, :1]).max()).item()) + 1
            query.append(torch.arange(n_months, device=dev, dtype=times.dtype))
        t_all, inv = torch.unique(torch.cat(query), sorted=True, return_inverse=True)
        z_all = self.solve(z0, ctx, t_all / self.cfg.time_scale)                # [G, B, 7d]
        out_all = self.decode(z_all)                                            # [G, B, 7]
        b_idx = torch.arange(B, device=dev).view(B, 1)
        raw = out_all[inv[:B * L].view(B, L), b_idx]                            # [B, L, 7]
        pred = self.anchor(raw, batch['y'], window, aux)
        res = {'pred': pred, 'raw': raw, 'aux': aux, 'h_obs': h_obs, 'z0': z0}
        if monthly:
            res['monthly'] = out_all[inv[B * L:]].transpose(0, 1)               # [B, G, 7]
        return res

    # -- training utilities ------------------------------------------------------------------------
    def scale_parameters(self):
        """Raw (pre-softplus) scales k_X, k_XY, k_CI and s; kept >= scale_raw_min, no weight decay."""
        return self.dynamics.scale_parameters() + [self.moca_readout.raw_s]

    def readout_weight_parameters(self):
        """Raw weights of the monotone biomarker readouts; kept in readout_raw_range, no weight decay."""
        return [p for r in self.readouts.values() for n, p in r.named_parameters() if n.endswith('raw_weight')]

    @torch.no_grad()
    def project_constraints(self):
        for p in self.scale_parameters():
            p.clamp_(min=self.cfg.scale_raw_min)
        lo, hi = self.cfg.readout_raw_range
        for p in self.readout_weight_parameters():
            p.clamp_(lo, hi)

    def enable_mc_dropout(self):
        """Monte Carlo dropout: eval mode with the MoCA-readout and ODE parent dropout left on."""
        self.eval()
        self.moca_readout.drop.train()
        self.dynamics.train()

    def parameter_summary(self):
        n = lambda mod: sum(p.numel() for p in mod.parameters())
        per_stream = {f'  ODE {X}': self.dynamics.parameters_of(X) for X in STREAMS}
        out = {'encoder': n(self.encoder), 'static context': n(self.static_context), 'routers': n(self.routers),
               'auxiliary heads': n(self.aux_heads), 'ODE': n(self.dynamics), **per_stream,
               'biomarker readouts': n(self.readouts), 'MoCA readout': n(self.moca_readout), 'total': n(self)}
        assert sum(per_stream.values()) == out['ODE']
        return out
