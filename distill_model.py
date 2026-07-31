"""
distill_model.py
==============================================================================
Model for offline privileged distillation (Distillation experiment).

"""

from __future__ import annotations

import torch
from torchdiffeq import odeint

from single_encoder_model import SingleEncoderNODE


class DistillNODE(SingleEncoderNODE):
    """SingleEncoderNODE + dopri5 integration + h_Tobs / dense-prediction hooks."""

    # ── Integrator: adaptive Dormand--Prince (as specified in the methods) ────
    ODE_METHOD    = 'dopri5'
    ODE_RTOL      = 1e-7
    ODE_ATOL      = 1e-9
    ODE_STEP_SIZE = 0.05         # only used if ODE_METHOD is switched to 'rk4'
    # Default sampling period (normalised time) used both to size the solve grid
    # and to place the dense monthly distillation targets. 0.01 == 1 month
    # (time is stored as months / 100 in this dataset).
    MONTHLY_STEP = 0.01

    # ─────────────────────────────────────────────────────────────────────────
    # ODE integration — adaptive dopri5 on a monthly-resolved grid
    # ─────────────────────────────────────────────────────────────────────────
    def _run_ode_batched(self, z0_batch, ctx_batch, t_norm_list):
        B      = z0_batch.size(0)
        device = z0_batch.device

        t_max = max(t.max().item() for t in t_norm_list)
        t_max = max(t_max, 1e-6)
        max_L = max(t.size(0) for t in t_norm_list)

        # Grid dense enough to (a) gather sparse observations accurately and
        # (b) resolve 1-month steps for the dense trajectory-consistency loss.
        n_month = int(round(t_max / self.MONTHLY_STEP)) + 2
        N_grid  = max(max_L * 4, n_month, 64)
        t_grid  = torch.linspace(0.0, t_max, N_grid, device=device)

        self.ode_func.set_static_context(ctx_batch)
        if self.ODE_METHOD == 'rk4':
            z_all = odeint(self.ode_func, z0_batch, t_grid,
                           method='rk4', options={'step_size': self.ODE_STEP_SIZE})
        else:
            z_all = odeint(self.ode_func, z0_batch, t_grid,
                           method=self.ODE_METHOD, rtol=self.ODE_RTOL, atol=self.ODE_ATOL)
        # z_all : [N_grid, B, aug_latent_dim]

        z_flat    = z_all.reshape(N_grid * B, self.aug_latent_dim)
        pred_flat = self.decoder(z_flat)
        pred_grid = pred_flat.view(N_grid, B, self.input_dim)
        return pred_grid, t_grid

    # ─────────────────────────────────────────────────────────────────────────
    # Dense monthly predictions over [T_obs, T_max]  (distillation targets)
    # ─────────────────────────────────────────────────────────────────────────
    def _compute_dense_predictions(self, pred_grid, t_grid, pred_list_anchored,
                                   enc_ends, times, lengths, monthly_step, device):
        """Sample the solved ODE grid at 1-month intervals in each patient's
        extrapolation window, anchored consistently with the sparse prediction.

        Returns list[B] of [n_monthly_b, D] tensors (empty tensor if the window
        is shorter than one month). Because the monthly grid is built purely from
        (enc_end, length, times, t_max, monthly_step) — all identical between the
        student and the frozen teacher — the two dense tensors align index-by-
        index and can be compared directly for the consistency loss L_con.
        """
        D          = pred_grid.size(-1)
        dense_list = []

        for b in range(len(enc_ends)):
            L        = int(lengths[b].item())
            enc_end  = enc_ends[b]
            t_pat    = times[b, :L]
            t_norm_b = t_pat - t_pat[0]

            # Per-channel anchoring shift: anchored - unanchored at the last
            # encoding-window step (reproduces _anchor_to_encwin's constant offset).
            ref_k     = enc_end - 1
            ref_t     = t_norm_b[ref_k]
            ref_g_idx = (t_grid - ref_t).abs().argmin()
            shift     = pred_list_anchored[b][ref_k] - pred_grid[ref_g_idx, b, :]  # [D]

            t_enc = t_norm_b[enc_end - 1].item()
            t_end = t_norm_b[L - 1].item()
            start = t_enc + monthly_step
            stop  = t_end + monthly_step * 0.5
            if start > stop:
                dense_list.append(torch.zeros(0, D, device=device))
                continue

            t_monthly = torch.arange(start, stop, monthly_step, device=device)
            if t_monthly.numel() == 0:
                dense_list.append(torch.zeros(0, D, device=device))
                continue
            t_monthly = t_monthly.clamp(max=t_grid[-1].item())

            g_idxs  = (t_grid.unsqueeze(0) - t_monthly.unsqueeze(1)).abs().argmin(dim=1)
            dense_b = pred_grid[g_idxs, b, :] + shift.unsqueeze(0)   # [n_monthly, D]
            dense_list.append(dense_b)

        return dense_list

    # ─────────────────────────────────────────────────────────────────────────
    # Forward — base behaviour + optional h_Tobs / dense returns
    # ─────────────────────────────────────────────────────────────────────────
    def forward(self, times, values, masks, lengths, statics=None, training=True,
                return_h_tobs=False, return_dense=False, monthly_step=None):
        """Same computation as SingleEncoderNODE.forward, but also captures the
        encoder hidden state at T_obs (h_Tobs) and optionally the dense monthly
        predictions.

        Return convention (extras appended in a fixed order so the default call
        is byte-for-byte compatible with the base 3-tuple):
            base                      -> (pred, enc_ends, aux_outputs)
            +return_h_tobs            -> (..., h_tobs)
            +return_dense             -> (..., dense_preds)
            +both                     -> (pred, enc_ends, aux_outputs, h_tobs, dense_preds)
        h_tobs : [B, latent_dim]
        dense_preds : list[B] of [n_monthly_b, D]
        """
        if monthly_step is None:
            monthly_step = self.MONTHLY_STEP

        B, max_len, D = values.size()
        device = values.device
        if statics is None:
            statics = torch.zeros(B, self.static_dim, device=device)

        values_clean = torch.where(torch.isnan(values), torch.zeros_like(values), values)

        enc_ends = []
        for b in range(B):
            L = lengths[b].item()
            e = self._get_encoding_end_idx(values[b, :L], times[b, :L])
            enc_ends.append(min(e, L))

        h_traj = self._encode(times, values_clean, masks, enc_ends)

        z_list, ctx_list, t_norm_list, aux_list, h_tobs_list = [], [], [], [], []
        for b in range(B):
            L       = lengths[b].item()
            enc_end = enc_ends[b]
            t_pat   = times[b, :L]
            embs, ode_ctx = self._get_embs_and_ctx(statics, b)
            h_enc = h_traj[b, enc_end - 1, :]              # [latent_dim] = h_Tobs
            h_tobs_list.append(h_enc)
            z0    = self._build_z0(h_enc.unsqueeze(0), embs)
            mu    = z0.unsqueeze(0)
            aux_list.append(self.aux_heads(mu))
            z_list.append(z0)
            ctx_list.append(ode_ctx)
            t_norm_list.append(t_pat - t_pat[0])

        z0_batch  = torch.stack(z_list)
        ctx_batch = torch.stack(ctx_list)
        d = self.d
        self.latent_center_loss = (z0_batch[:, 4 * d:5 * d] ** 2).mean()

        pred_grid, t_grid = self._run_ode_batched(z0_batch, ctx_batch, t_norm_list)

        pred_list = []
        for b in range(B):
            L        = lengths[b].item()
            enc_end  = enc_ends[b]
            t_pat    = times[b, :L]
            t_norm_b = t_pat - t_pat[0]
            fp = self._gather_patient_pred(pred_grid[:, b, :], t_grid, t_norm_b,
                                           L, max_len, D, device)
            fp = self._anchor_to_encwin(fp, values_clean[b], masks[b], enc_end, aux_list[b])
            pred_list.append(fp)

        pred        = torch.stack(pred_list)
        aux_outputs = {k: torch.cat([a[k] for a in aux_list], dim=0) for k in aux_list[0]}

        outputs = [pred, enc_ends, aux_outputs]
        if return_h_tobs:
            outputs.append(torch.stack(h_tobs_list))                     # [B, latent_dim]
        if return_dense:
            dense_preds = self._compute_dense_predictions(
                pred_grid, t_grid, pred_list, enc_ends, times, lengths,
                monthly_step, device)
            outputs.append(dense_preds)
        return tuple(outputs)
