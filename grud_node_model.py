"""
grud_node_model.py
==================
GRU-D + Causal Neural ODE Pipeline — FINAL ARCHITECTURE.

Stage 1: GRU-D encodes the irregular multimodal time series up to the encoding cutoff.
         GRU-D sees ALL modalities — dense morphometry compensates for sparse
         Centiloid (amyloid) and pTau observations.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint


# ─────────────────────────────────────────────────────────────────────────────
# Delta Computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_delta(times: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """
    Compute time elapsed since last observation for each feature.

    Args:
        times: [Batch, SeqLen]
        masks: [Batch, SeqLen, Features]

    Returns:
        delta: [Batch, SeqLen, Features]
    """
    B, T, D = masks.size()
    delta = torch.zeros(B, T, D, device=masks.device)
    last_obs_time = times[:, 0].unsqueeze(1).expand(-1, D).clone()

    for t in range(T):
        curr_time = times[:, t].unsqueeze(1).expand(-1, D)
        if t > 0:
            delta[:, t, :] = curr_time - last_obs_time
        mask_t = masks[:, t, :]
        last_obs_time = torch.where(mask_t > 0, curr_time, last_obs_time)

    return delta


# ─────────────────────────────────────────────────────────────────────────────
# GRU-D Encoder
# ─────────────────────────────────────────────────────────────────────────────

class GRUD(nn.Module):
    """
    GRU-D encoder: handles irregular, multimodal observations via exponential decay.

    The encoder sees ALL modalities at every step, including dense morphometry
    when Centiloid or PTAU is missing. This is correct — the encoder does
    POSTERIOR INFERENCE; the causal structure lives only in the ODE.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim

        self.W_gamma_x = nn.Parameter(torch.zeros(input_dim))
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))
        self.W_gamma_h = nn.Parameter(torch.zeros(hidden_dim))
        self.b_gamma_h = nn.Parameter(torch.zeros(hidden_dim))

        gru_input_dim = input_dim + hidden_dim + input_dim
        self.W_z = nn.Linear(gru_input_dim, hidden_dim)
        self.W_r = nn.Linear(gru_input_dim, hidden_dim)
        self.W_h = nn.Linear(gru_input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, m: torch.Tensor,
                delta: torch.Tensor) -> torch.Tensor:
        B, T, D = x.size()
        h = torch.zeros(B, self.hidden_dim, device=x.device)
        x_last = torch.zeros(B, D, device=x.device)
        h_seq = []

        for t in range(T):
            x_t = x[:, t, :]
            m_t = m[:, t, :]
            d_t = delta[:, t, :]

            gamma_x = torch.exp(-torch.relu(self.W_gamma_x * d_t + self.b_gamma_x))
            gamma_h = torch.exp(-torch.relu(
                self.W_gamma_h * d_t.mean(dim=-1, keepdim=True) + self.b_gamma_h))

            x_c    = m_t * x_t + (1 - m_t) * (gamma_x * x_last)
            x_last = torch.where(m_t > 0, x_t, x_last)
            h_c    = gamma_h * h

            gru_in  = torch.cat([x_c, h_c, m_t], dim=-1)
            z       = torch.sigmoid(self.W_z(gru_in))
            r       = torch.sigmoid(self.W_r(gru_in))

            h_in    = torch.cat([x_c, r * h_c, m_t], dim=-1)
            h_tilde = torch.tanh(self.W_h(h_in))
            h       = (1 - z) * h_c + z * h_tilde
            h_seq.append(h)

        return torch.stack(h_seq, dim=1)  # [B, T, hidden_dim]


# ─────────────────────────────────────────────────────────────────────────────
# Bidirectional GRU-D Teacher Encoder
# ─────────────────────────────────────────────────────────────────────────────

class BiGRUD(nn.Module):
    """
    Bidirectional GRU-D encoder for the teacher (enc2).

    Runs GRU-D forward and backward over the full irregular sequence and
    concatenates the hidden states at every step:

        h_BiGRUD(t) = [ h_fwd(t) ‖ h_bwd(t) ]

    Each direction uses hidden_dim // 2 so the output is [B, T, hidden_dim],
    identical in shape to the unidirectional GRUD.  All downstream routing
    layers and the L1 latent-alignment loss are therefore unchanged.

    Backward delta:
        times_rev[t] = times[T-1] - times[T-1-t]
        Converts the reversed timestamp sequence to an increasing coordinate
        so compute_delta works identically to the forward direction.

    Args:
        input_dim:  number of observed features
        hidden_dim: total hidden state size (= latent_dim); must be even
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        assert hidden_dim % 2 == 0, "BiGRUD hidden_dim must be even"
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        h = hidden_dim // 2
        self.fwd_grud = GRUD(input_dim, h)
        self.bwd_grud = GRUD(input_dim, h)

    def forward(self, x: torch.Tensor, m: torch.Tensor,
                delta: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:     [B, T, input_dim]  (NaN-filled values)
            m:     [B, T, input_dim]  (observation mask, 0/1)
            delta: [B, T, input_dim]  forward delta (time since last obs)
            times: [B, T]             absolute timestamps (increasing)

        Returns:
            [B, T, hidden_dim]
        """
        # Forward pass
        h_fwd = self.fwd_grud(x, m, delta)           # [B, T, h]

        # Backward pass: reverse sequence in time
        x_rev = x.flip(1)
        m_rev = m.flip(1)
        # Convert reversed timestamps to an increasing coordinate starting at 0
        times_rev = times[:, -1:] - times.flip(1)    # [B, T]
        delta_rev = compute_delta(times_rev, m_rev)   # [B, T, input_dim]
        h_bwd = self.bwd_grud(x_rev, m_rev, delta_rev).flip(1)  # [B, T, h]

        return torch.cat([h_fwd, h_bwd], dim=-1)     # [B, T, hidden_dim]


# ─────────────────────────────────────────────────────────────────────────────
# Static Feature Processor — Final Architecture
# ─────────────────────────────────────────────────────────────────────────────

class StaticFeatureProcessor(nn.Module):
    """
    Processes the 17-dim static feature vector into per-channel routing context.
    Args:
        static_dim:      total static input dimension (default 17)
        static_proj_dim: dimension of each ODE context vector (default 16)
    """

    def __init__(self, static_dim: int = 17, static_proj_dim: int = 16):
        super().__init__()
        self.static_dim      = static_dim
        self.static_proj_dim = static_proj_dim

        # ─ ODE Context Projections (raw scalars → R^16) ──────────────────────
        self.ode_ctx_A = nn.Sequential(nn.Linear(4, static_proj_dim), nn.ReLU())

        self.ode_ctx_T = nn.Sequential(nn.Linear(2, static_proj_dim), nn.ReLU())

        self.ode_ctx_V = nn.Sequential(nn.Linear(9, static_proj_dim), nn.ReLU())

        self.ode_ctx_N = nn.Sequential(nn.Linear(3, static_proj_dim), nn.ReLU())

        self.ode_ctx_C = nn.Sequential(nn.Linear(5, static_proj_dim), nn.ReLU())

    def forward(self, static: torch.Tensor) -> dict:
        """
        Args:
            static: [batch, 17] static feature vector

        Returns:
            dict with per-channel ODE contexts
        """
        age       = static[:, 0:1]
        apoe      = static[:, 1:2]
        dti       = static[:, 2:6]    # AD, RD, FA, MD (4-dim, z-scored, 0 when absent)
        cmb_lobar = static[:, 6:7]    # raw lobar CMB count
        cmb_deep  = static[:, 7:8]    # raw deep CMB count
        cmb_total = static[:, 8:9]    # raw total CMB count

        dti_obs   = static[:, 9:10]
        cmb_obs   = static[:, 10:11]
        # static[:, 11]  = centiloid_obs_month (not used in any ctx)
        # static[:, 12]  = ptau_obs_month (not used in any ctx)
        wmh_obs   = static[:, 13:14]
        morph_obs = static[:, 14:15]
        moca_obs  = static[:, 15:16]
        icv       = static[:, 16:17]

        ctx_A = self.ode_ctx_A(torch.cat([age, apoe, cmb_lobar, cmb_obs], dim=-1))

        ctx_T = self.ode_ctx_T(torch.cat([age, apoe], dim=-1))

        ctx_V = self.ode_ctx_V(torch.cat([age, cmb_deep, dti, wmh_obs, cmb_obs, dti_obs], dim=-1))

        ctx_N = self.ode_ctx_N(torch.cat([age, icv, morph_obs], dim=-1))

        ctx_C = self.ode_ctx_C(torch.cat([age, apoe, cmb_total, cmb_obs, moca_obs], dim=-1))

        ode_context = torch.cat([ctx_A, ctx_T, ctx_V, ctx_N, ctx_C], dim=-1)

        return {
            'age_raw':        age,
            'apoe_raw':       apoe,
            'ode_context':    ode_context,
            'ctx_A':          ctx_A,
            'ctx_T':          ctx_T,
            'ctx_N':          ctx_N,
            'ctx_V':          ctx_V,
            'ctx_C':          ctx_C,
            'intracranial_vol': icv,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Stream-wise Initial-State Routing  (clean, no 5-way latent split)
# ─────────────────────────────────────────────────────────────────────────────

class StreamInitRouting(nn.Module):
    r"""
    Clean per-stream initial-state routing for the 7-partition ATVNC model.

        z_X[0] = MLP_X( [ h_{T_obs} ‖ ctx_X ] )     for  X ∈ {A,T,V,Hippo,CSF,MTL,C}

    where h_{T_obs} is the FULL GRU-D output at the last observed step and ctx_X
    is the stream-specific static context from StaticFeatureProcessor. 

    forward() returns the ordered 7·d state  [zA|zT|zV|zHippo|zCSF|zMTL|zC].
    """

    # (stream name, key into the StaticFeatureProcessor embs dict for ctx_X)
    STREAMS = (
        ('A',     'ctx_A'),
        ('T',     'ctx_T'),
        ('V',     'ctx_V'),
        ('Hippo', 'ctx_N'),
        ('CSF',   'ctx_N'),
        ('MTL',   'ctx_N'),
        ('C',     'ctx_C'),
    )

    def __init__(self, h_dim: int, d: int, ctx_dim: int, hidden: int | None = None,
                 dropout: float = 0.0):
        super().__init__()
        self.d = d
        hidden = hidden if hidden is not None else 2 * d
        # Dropout after the hidden ReLU makes each z_X[0] a stochastic function of
        # (h_Tobs, ctx_X). One mask per forward pass → one coherent trajectory
        # sample for every channel under MC-dropout (epistemic uncertainty), since
        # the whole ODE evolution flows from z0.
        self.mlps = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(h_dim + ctx_dim, hidden), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, d))
            for name, _ in self.STREAMS
        })

    def forward(self, h_T: torch.Tensor, embs: dict) -> torch.Tensor:
        """
        Args:
            h_T:  [batch, h_dim] encoder hidden state at the last observed step
            embs: dict from StaticFeatureProcessor.forward()

        Returns:
            z0: [batch, 7*d] = [zA|zT|zV|zHippo|zCSF|zMTL|zC]
        """
        B = h_T.shape[0]

        def _expand(x):
            return x.expand(B, -1) if x.shape[0] != B else x

        parts = []
        for name, ctx_key in self.STREAMS:
            ctx = _expand(embs[ctx_key])
            parts.append(self.mlps[name](torch.cat([h_T, ctx], dim=-1)))
        return torch.cat(parts, dim=-1)   # [batch, 7*d]


# ─────────────────────────────────────────────────────────────────────────────
# Bounded MoCA Readout
# ─────────────────────────────────────────────────────────────────────────────

class BoundedMoCAReadout(nn.Module):
    """
    Applies a scaled sigmoid strictly to the MoCA feature (index 0) to prevent
    impossible extrapolation values, while leaving other features linear.
            - Always constructs MoCA in original units within [0, 30] via a bounded sigmoid.
            - If denormalize=False (typical training), returns standardized MoCA
                corresponding to the original [0, 30] bounds.
            - If denormalize=True (optional inference), returns MoCA in original units
                within [0, 30].
    
    Args:
        d: latent dimension
        input_dim: output feature dimension
        dropout: dropout probability
        moca_mean: MoCA mean from scaler (used for denormalization at inference)
        moca_std: MoCA std from scaler (used for denormalization at inference)
    """
    def __init__(self, d: int, input_dim: int, dropout: float = 0.2,
                 moca_mean: float = None, moca_std: float = None):
        super().__init__()
        hidden = max(2 * d, 32)
        self.linear_net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, input_dim),
        )
        self.moca_mean = moca_mean
        self.moca_std = moca_std

        self._moca_logit_scale_raw = nn.Parameter(torch.tensor(0.5413248546))  
        self.moca_logit_bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, z: torch.Tensor, denormalize: bool = False) -> torch.Tensor:
        """
        Args:
            z: [batch, T, d] or [T, d] latent cognition state
            denormalize: if True, convert MoCA to original scale [0, 30] and clamp
        
        Returns:
            predictions: [batch, T, input_dim] or [T, input_dim]
                        - If denormalize=False: MoCA in standardized space (bounded to map to
                            original [0, 30] when moca_mean/moca_std are provided)
                        - If denormalize=True: MoCA ∈ [0, 30] (original scale, clamped)
        """
        raw = self.linear_net(z)

        # --- MoCA head (feature index 0) ---
        moca_scale = F.softplus(self._moca_logit_scale_raw) + 1e-4
        moca_logit = raw[..., 0:1] * moca_scale + self.moca_logit_bias
        moca_orig = 30.0 * torch.sigmoid(moca_logit)  # ∈ (0, 30)

        if denormalize:
            moca_pred = torch.clamp(moca_orig, 0.0, 30.0)
        else:
            if self.moca_mean is not None and self.moca_std is not None:
                moca_pred = (moca_orig - self.moca_mean) / (self.moca_std + 1e-8)
            else:
                moca_pred = 8.0 * torch.sigmoid(raw[..., 0:1]) - 5.0
        
        if raw.shape[-1] > 1:
            return torch.cat([moca_pred, raw[..., 1:]], dim=-1)
        return moca_pred
