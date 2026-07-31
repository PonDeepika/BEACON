"""
single_encoder_model.py
==============================================================================
Single-encoder version of the 7-partition ATVNC latent ODE, for offline
distillation. 

    encoder_type='causal'     -> GRU-D, future zeroed out before encoding.
                                 z0 built from h[enc_end-1] uses only the past.
                                 This is the deployable STUDENT.

    encoder_type='privileged' -> BiGRU-D over the FULL sequence. Because it is
                                 bidirectional, h[enc_end-1] already incorporates
                                 future observations -> future-informed z0.
                                 This is the TEACHER (training-time target only).

Everything downstream (routing, ODE, decoder, aux heads, anchoring) is shared;
only the encoder and the number of parameters differ. Teacher and student are
SEPARATE instances and share no weights.

State: [z_A | z_T | z_V | z_Hippo | z_CSF | z_MTL | z_C]   aug_dim = 7*d
forward() returns (pred, enc_ends, aux_outputs).   
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

from ode_func import AugCausalODEFunc
from grud_node_model import (GRUD, BiGRUD, StaticFeatureProcessor,
                             StreamInitRouting, compute_delta)
from monotone_heads import AugPartitionedReadout
from auxillary_heads import AugPartitionAuxHeads


class SingleEncoderNODE(nn.Module):
    def __init__(
        self,
        input_dim:           int,
        encoder_type:        str   = 'causal',      # 'causal' | 'privileged'
        latent_dim:          int   = 40,             # GRU-D encoder hidden size (h_dim)
        ode_dim:             int | None = None,      # per-partition latent dim d (decoupled)
        ode_hidden_dim:      int   = 64,
        static_dim:          int   = 17,
        static_proj_dim:     int   = 16,
        moca_head_dropout:      float = 0.15,        # prediction head — MoCA readout
        routing_dropout:        float = 0.1,         # stream-specific routing networks
        biomarker_head_dropout: float = 0.15,        # prediction heads — monotone biomarkers
        causal_dropout:         float = 0.0,         # no dropout in the ODE field
        n_volumes:           int   = 10,
        hippo_vol_position:  int   = 1,
        csf_vol_position:    int   = 7,
        lv_vol_position:     int   = 3,
        mtl_vol_position:    int   = 0,
        moca_mean:           float | None = None,
        moca_std:            float | None = None,
        head_hidden:         int   = 32,
        combined_csf_mean:   float = 0.0,
        combined_csf_std:    float = 1.0,
        csf_mean:            float = 0.0,
        csf_std:             float = 1.0,
        lv_mean:             float = 0.0,
        lv_std:              float = 1.0,
    ):
        super().__init__()
        assert encoder_type in ('causal', 'privileged')
        if ode_dim is None:
            assert latent_dim % 5 == 0, (
                "ode_dim not given; falling back to latent_dim // 5 requires "
                "latent_dim divisible by 5")
            ode_dim = latent_dim // 5

        self.encoder_type       = encoder_type
        self.input_dim          = input_dim
        self.latent_dim         = latent_dim       # GRU-D hidden size (h_dim)
        self.d                  = ode_dim          # per-partition latent dim
        self.aug_latent_dim     = 7 * self.d
        self.static_dim         = static_dim
        self.static_proj_dim    = static_proj_dim
        self.n_volumes          = n_volumes
        self.hippo_vol_position = hippo_vol_position
        self.csf_vol_position   = csf_vol_position
        self.lv_vol_position    = lv_vol_position
        self.mtl_vol_position   = mtl_vol_position

        # Scaler stats for combined CSF+LV loss
        self.register_buffer('combined_csf_mean', torch.tensor(combined_csf_mean))
        self.register_buffer('combined_csf_std',  torch.tensor(combined_csf_std).clamp_min(1e-8))
        self.register_buffer('csf_mean', torch.tensor(csf_mean))
        self.register_buffer('csf_std',  torch.tensor(csf_std).clamp_min(1e-8))
        self.register_buffer('lv_mean',  torch.tensor(lv_mean))
        self.register_buffer('lv_std',   torch.tensor(lv_std).clamp_min(1e-8))

        d = self.d

        # ── The single encoder ─────────────────────────────────────────────────
        if encoder_type == 'causal':
            self.encoder = GRUD(input_dim, latent_dim)
        else:
            self.encoder = BiGRUD(input_dim, latent_dim)
        # Alias kept for checkpoint / analysis-script compatibility.
        self.enc1 = self.encoder

        self.static_proc = StaticFeatureProcessor(static_dim, static_proj_dim)

        # ── Stream-wise initial-state routing (one dedicated MLP per stream) ─────
        self.routing = StreamInitRouting(latent_dim, d, static_proj_dim,
                                         dropout=routing_dropout)
        self.csf_init_scale = 0.3

        # ── Shared 7-partition Causal ODE ────────────────────────────────────────
        self.ode_func = AugCausalODEFunc(self.aug_latent_dim, ode_hidden_dim, static_proj_dim,
                                         causal_dropout=causal_dropout)
        self.ode_func.detach_causal_parents = False

        # ── Decoder ───────────────────────────────────────────────────────────────
        self.decoder = AugPartitionedReadout(
            d=d, input_dim=input_dim, n_volumes=n_volumes,
            hippo_vol_position=hippo_vol_position, csf_vol_position=csf_vol_position,
            lv_vol_position=lv_vol_position, mtl_vol_position=mtl_vol_position,
            moca_head_dropout=moca_head_dropout, moca_mean=moca_mean, moca_std=moca_std,
            head_hidden=head_hidden, biomarker_head_dropout=biomarker_head_dropout)
        self.readout = self.decoder.moca_readout

        # ── Decode mask ─────────────────────────────────────────────────────────
        decode_mask = torch.zeros(input_dim)
        decode_mask[:4] = 1.0
        decode_mask[4 + hippo_vol_position] = 1.0
        decode_mask[4 + csf_vol_position]   = 1.0
        decode_mask[4 + lv_vol_position]    = 1.0
        decode_mask[4 + mtl_vol_position]   = 1.0
        self.register_buffer('decode_mask', decode_mask)

        self.aux_heads = AugPartitionAuxHeads(d)
        self.latent_center_loss = torch.tensor(0.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _get_encoding_end_idx(self, values, times_pat, moca_idx=0, time_cutoff=0.24):
        L = values.size(0)
        within = torch.where(times_pat <= time_cutoff)[0]
        if within.numel() > 0:
            enc_end = within[-1].item() + 1
            if (~torch.isnan(values[:enc_end, moca_idx])).any():
                return enc_end
        valid = torch.where(~torch.isnan(values[:, moca_idx]))[0]
        if valid.numel() > 0:
            return valid[0].item() + 1
        return L

    def _build_z0(self, h_T, embs):
        """Build the 7*d initial condition via per-stream MLPs."""
        d = self.d
        z = self.routing(h_T, embs).squeeze(0)   
        csf0 = self.csf_init_scale * torch.tanh(z[..., 4 * d:5 * d])
        return torch.cat([z[..., :4 * d], csf0, z[..., 5 * d:]], dim=-1)

    def _run_ode_batched(self, z0_batch, ctx_batch, t_norm_list):
        B      = z0_batch.size(0)
        device = z0_batch.device
        t_max  = max(t.max().item() for t in t_norm_list)
        t_max  = max(t_max, 1e-6)
        max_L  = max(t.size(0) for t in t_norm_list)
        N_grid = max(max_L * 4, 64)
        t_grid = torch.linspace(0.0, t_max, N_grid, device=device)

        self.ode_func.set_static_context(ctx_batch)
        z_all = odeint(self.ode_func, z0_batch, t_grid,
                       method='rk4', options={'step_size': 0.05})
        z_flat    = z_all.reshape(N_grid * B, self.aug_latent_dim)
        pred_flat = self.decoder(z_flat)
        pred_grid = pred_flat.view(N_grid, B, self.input_dim)
        return pred_grid, t_grid

    def _gather_patient_pred(self, pred_grid_b, t_grid, t_norm_b, L, max_len, D, device):
        full_pred = torch.full((max_len, D), float('nan'), device=device)
        idxs = (t_grid.unsqueeze(0) - t_norm_b[:L].unsqueeze(1)).abs().argmin(dim=1)
        full_pred[:L] = pred_grid_b[idxs]
        return full_pred

    def _get_embs_and_ctx(self, statics, b):
        embs    = self.static_proc(statics[b:b + 1])
        ode_ctx = embs['ode_context'].squeeze(0)
        return embs, ode_ctx

    def _anchor_to_encwin(self, full_pred, values_b, masks_b, enc_end, aux_b=None):
        D = full_pred.size(-1)
        aux_map = {1: 'centiloid', 2: 'ptau', 3: 'wmh',
                   4 + self.hippo_vol_position: 'hippo',
                   4 + self.mtl_vol_position:   'mtl'}

        csf_j, lv_j = 4 + self.csf_vol_position, 4 + self.lv_vol_position
        csflv_target_z = {}
        if aux_b is not None:
            aux_sum = (aux_b['csf_lv'].reshape(()).detach()
                       * self.combined_csf_std + self.combined_csf_mean)  # physical sum

            def _obs_phys_mean(col, mean, std):
                o = masks_b[:enc_end, col] > 0
                return (values_b[:enc_end, col][o] * std + mean).mean() if o.any() else None

            lv_obs_phys  = _obs_phys_mean(lv_j,  self.lv_mean,  self.lv_std)
            csf_obs_phys = _obs_phys_mean(csf_j, self.csf_mean, self.csf_std)
            csf_phys = ((aux_sum - lv_obs_phys) if lv_obs_phys is not None
                        else aux_sum * (self.csf_mean / self.combined_csf_mean))
            lv_phys  = ((aux_sum - csf_obs_phys) if csf_obs_phys is not None
                        else aux_sum * (self.lv_mean / self.combined_csf_mean))
            csflv_target_z[csf_j] = (csf_phys - self.csf_mean) / self.csf_std
            csflv_target_z[lv_j]  = (lv_phys  - self.lv_mean)  / self.lv_std

        shifts = []
        for j in range(D):
            if self.decode_mask[j] > 0 and j != 0:
                obs = masks_b[:enc_end, j] > 0
                if obs.any():
                    shifts.append((values_b[:enc_end, j][obs]
                                   - full_pred[:enc_end, j][obs]).mean())
                elif j in csflv_target_z:
                    shifts.append(csflv_target_z[j] - full_pred[:enc_end, j].mean())
                elif aux_b is not None and j in aux_map:
                    anchor = aux_b[aux_map[j]].reshape(()).detach()
                    shifts.append(anchor - full_pred[:enc_end, j].mean())
                else:
                    shifts.append(-full_pred[:enc_end, j].mean())
                continue
            shifts.append(full_pred.new_zeros(()))
        return full_pred + torch.stack(shifts)

    def _encode(self, times, values_clean, masks, enc_ends):
        """Run the single encoder. Causal -> zero the future first; privileged
        -> bidirectional over the full sequence."""
        B = values_clean.size(0)
        if self.encoder_type == 'causal':
            masks_e  = masks.clone()
            values_e = values_clean.clone()
            for b in range(B):
                masks_e[b, enc_ends[b]:]  = 0
                values_e[b, enc_ends[b]:] = 0
            delta = compute_delta(times, masks_e)
            return self.encoder(values_e, masks_e, delta)
        else:  # privileged, bidirectional, full sequence
            delta = compute_delta(times, masks)
            return self.encoder(values_clean, masks, delta, times)

    # ─────────────────────────────────────────────────────────────────────────
    # Auxiliary Partition Loss
    # ─────────────────────────────────────────────────────────────────────────

    def compute_aux_partition_loss(self, aux_outputs, values, masks, enc_ends,
                                   lengths, feature_idx, lambdas):
        B      = values.size(0)
        device = values.device
        losses = {}
        v_start = feature_idx.get('volume_start', 4)

        def _enc_mean(b, feat_idx):
            enc_end = enc_ends[b]
            if feat_idx < 0 or feat_idx >= values.shape[2]:
                return None, False
            mask_b = masks[b, :enc_end, feat_idx]
            vals_b = values[b, :enc_end, feat_idx]
            valid  = mask_b > 0
            if not valid.any():
                return None, False
            return vals_b[valid].mean(), True

        def _scalar_aux(key, feat_col):
            preds  = aux_outputs[key].squeeze(-1)
            tgts, valids = [], []
            for b in range(B):
                t, v = _enc_mean(b, feat_col)
                tgts.append(t if t is not None else torch.tensor(0.0, device=device))
                valids.append(float(v))
            tgts    = torch.stack(tgts)
            valid_t = torch.tensor(valids, device=device)
            if valid_t.sum() > 0:
                return ((valid_t * F.mse_loss(preds, tgts, reduction='none')).sum()
                        / (valid_t.sum() + 1e-8))
            return torch.tensor(0.0, device=device)

        losses['aux_A']     = _scalar_aux('centiloid', feature_idx.get('centiloid', 1))
        losses['aux_T']     = _scalar_aux('ptau',      feature_idx.get('ptau', 2))
        losses['aux_V']     = _scalar_aux('wmh',       feature_idx.get('wmh', 3))
        losses['aux_C']     = _scalar_aux('moca_enc',  feature_idx.get('moca', 0))
        losses['aux_Hippo'] = _scalar_aux('hippo',     v_start + self.hippo_vol_position)
        losses['aux_MTL']   = _scalar_aux('mtl',       v_start + self.mtl_vol_position)

        csf_feat_col = v_start + self.csf_vol_position
        lv_feat_col  = v_start + self.lv_vol_position
        csf_preds    = aux_outputs['csf_lv'].squeeze(-1)
        combined_tgts, combined_valids = [], []
        for b in range(B):
            enc_end = enc_ends[b]
            csf_m = masks[b, :enc_end, csf_feat_col] > 0
            lv_m  = masks[b, :enc_end, lv_feat_col]  > 0
            both  = csf_m & lv_m
            if not both.any():
                combined_tgts.append(torch.tensor(0.0, device=device))
                combined_valids.append(0.0)
            else:
                csf_phys = (values[b, :enc_end, csf_feat_col][both] * self.csf_std + self.csf_mean)
                lv_phys  = (values[b, :enc_end, lv_feat_col][both]  * self.lv_std  + self.lv_mean)
                combined_mean_t = ((csf_phys + lv_phys - self.combined_csf_mean)
                                   / self.combined_csf_std).mean()
                combined_tgts.append(combined_mean_t)
                combined_valids.append(1.0)

        combined_tgts    = torch.stack(combined_tgts)
        combined_valid_t = torch.tensor(combined_valids, device=device)
        if combined_valid_t.sum() > 0:
            losses['aux_CSF'] = ((combined_valid_t
                                  * F.mse_loss(csf_preds, combined_tgts, reduction='none')).sum()
                                 / (combined_valid_t.sum() + 1e-8))
        else:
            losses['aux_CSF'] = torch.tensor(0.0, device=device)

        total = (lambdas.get('A', 0.1) * losses['aux_A']
                 + lambdas.get('T', 0.1) * losses['aux_T']
                 + lambdas.get('V', 0.1) * losses['aux_V']
                 + lambdas.get('Hippo', 1.0) * losses['aux_Hippo']
                 + lambdas.get('CSF', 1.0) * losses['aux_CSF']
                 + lambdas.get('MTL', 1.0) * losses['aux_MTL']
                 + lambdas.get('C', 0.1) * losses['aux_C'])
        return total, {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}

    # ─────────────────────────────────────────────────────────────────────────
    # Forward / inference
    # ─────────────────────────────────────────────────────────────────────────

    def forward(self, times, values, masks, lengths, statics=None, training=True):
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

        z_list, ctx_list, t_norm_list, aux_list = [], [], [], []
        for b in range(B):
            L       = lengths[b].item()
            enc_end = enc_ends[b]
            t_pat   = times[b, :L]
            embs, ode_ctx = self._get_embs_and_ctx(statics, b)
            h_enc = h_traj[b, enc_end - 1, :].unsqueeze(0)
            z0    = self._build_z0(h_enc, embs)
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
            L       = lengths[b].item()
            enc_end = enc_ends[b]
            t_pat   = times[b, :L]
            t_norm_b = t_pat - t_pat[0]
            fp = self._gather_patient_pred(pred_grid[:, b, :], t_grid, t_norm_b, L, max_len, D, device)
            fp = self._anchor_to_encwin(fp, values_clean[b], masks[b], enc_end, aux_list[b])
            pred_list.append(fp)

        pred        = torch.stack(pred_list)
        aux_outputs = {k: torch.cat([a[k] for a in aux_list], dim=0) for k in aux_list[0]}
        return pred, enc_ends, aux_outputs

    def inference(self, times, values, masks, lengths, statics=None):
        pred, enc_ends, _ = self.forward(times, values, masks, lengths, statics, training=False)
        return pred, enc_ends

    def _enable_mc_dropout(self):
        """Keep the model in eval() but re-activate every nn.Dropout module, so a
        forward pass draws a fresh dropout mask (MC-dropout). Everything else
        (encoder recurrence, ODE integration, anchoring) stays deterministic."""
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    @torch.no_grad()
    def predict_mc_dropout(self, times, values, masks, lengths, statics=None,
                           n_samples: int = 20):
        """Model-uncertainty via MC-dropout.

        Runs `n_samples` stochastic forward passes with dropout active on the
        z0-routing MLPs and the monotone decoder heads. Each pass draws one
        coherent trajectory (one z0 mask → one full ODE solution per patient).

        Returns
        -------
        mean : [B, max_len, D]  predictive mean over samples
        var  : [B, max_len, D]  predictive variance (epistemic uncertainty)
        enc_ends : list[int]
        """
        self._enable_mc_dropout()
        preds = []
        enc_ends = None
        for _ in range(n_samples):
            p, enc_ends, _ = self.forward(times, values, masks, lengths, statics,
                                          training=False)
            preds.append(p)
        stack = torch.stack(preds, dim=0)          # [n_samples, B, max_len, D]
        return stack.mean(0), stack.var(0), enc_ends

    @torch.no_grad()
    def get_pathway_gates(self):
        return self.ode_func.get_pathway_gates()
