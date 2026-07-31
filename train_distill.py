"""
train_distill.py
==============================================================================
Offline privileged distillation.

Two phases; student and teacher share the IDENTICAL 7-partition ATVNC latent-ODE
architecture (SingleEncoderNODE); the only structural difference is the encoder:

  Phase 1 — TEACHER  (encoder = BiGRU-D, `privileged`)
      The BiGRU-D encodes ALL observations (full irregular sequence, read
      bidirectionally), so h_Tobs is future-informed.
  Phase 2 — STUDENT  (encoder = GRU-D, `causal`)  + offline distillation
"""

import sys, os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

from dataset import load_data, set_seed
from metric_dual import (
    compute_metrics,
    compute_metrics_extrapolation,
    compute_metrics_interpolation,
    compute_binned_extrapolation_analysis,
)
from distill_model import DistillNODE


# ─────────────────────────────────────────────────────────────────────────────
# Loss helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_channel_weights(decode_mask, moca_idx, moca_w, bio_w, device):
    """Per-channel weight vector [D]: moca_w on the cognition channel, bio_w on
    every other decoded biomarker channel, 0 elsewhere."""
    w = torch.zeros_like(decode_mask, dtype=torch.float32)
    w[decode_mask > 0] = bio_w
    w[moca_idx]        = moca_w
    return w.to(device)


def split_masks(decode_mask, masks, enc_ends, lengths):
    """Observed decode-channel masks for the encoding window, the extrapolation
    window, and their union (all observations). All [B, T, D] bool."""
    mask_bool = masks.bool()
    B = masks.size(0)
    m_enc = torch.zeros_like(mask_bool)
    m_ext = torch.zeros_like(mask_bool)
    for i in range(B):
        ee = enc_ends[i]
        L  = lengths[i].item()
        m_enc[i, :ee]   = mask_bool[i, :ee]
        m_ext[i, ee:L]  = mask_bool[i, ee:L]
    dm = decode_mask.bool().view(1, 1, -1)
    m_enc = m_enc & dm
    m_ext = m_ext & dm
    return m_enc, m_ext, (m_enc | m_ext)


def weighted_window_mse(p, v, window_mask, ch_w):
    """Per-channel-weighted MSE over the observed points in `window_mask`.

    Faithful to L_ext / L_rec: sum_{observed (t,ch)} w_ch (p-v)^2, averaged over
    the number of observed decode points (a constant re-scaling that AdamW
    absorbs). MoCA contributes w=3 per point, other biomarkers w=lambda_B.
    """
    if not window_mask.any():
        return torch.zeros((), device=p.device)
    w   = ch_w.view(1, 1, -1)
    se  = (p - v) ** 2 * w
    num = (se * window_mask).sum()
    den = window_mask.sum().clamp_min(1)
    return num / den


def _post_step_clamp(model):
    """Constraint projection applied after every optimizer step, keeping the
    monotone-head and scale parameters within their valid ranges."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'scale' in name:
                param.clamp_(min=0.5)
            elif 'w1_raw' in name or 'w2_raw' in name:
                param.clamp_(min=-2.0)
            elif '.net.' in name and name.endswith('.weight'):
                param.clamp_(min=-3.0, max=1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Teacher epoch  (privileged BiGRU-D; recon MSE + aux only)
# ─────────────────────────────────────────────────────────────────────────────

def train_teacher_epoch(model, dataloader, optimizer, device, epoch, config,
                        feature_idx, ch_w_teacher, aux_lambdas):
    model.train()
    total = {k: 0.0 for k in ['loss', 'recon', 'aux', 'extrap_mae']}
    n_batches = 0
    la_w = config['lambda_aux']

    pbar = tqdm(dataloader, desc=f"Teacher {epoch:03d}", unit="batch", leave=False,
                dynamic_ncols=True, file=sys.__stdout__,
                disable=not config.get('batch_progress', True))

    for batch in pbar:
        times, values, masks, lengths, statics = batch
        times   = times.to(device).contiguous()
        values  = values.to(device).contiguous()
        masks   = masks.to(device)
        lengths = lengths.to(device)
        statics = statics.to(device)

        optimizer.zero_grad()

        # BiGRU-D encodes the full sequence -> future-informed reconstruction.
        pred, enc_ends, aux_outputs = model(times, values, masks, lengths, statics,
                                            training=True)

        p = torch.where(torch.isnan(pred),   torch.zeros_like(pred),   pred)
        v = torch.where(torch.isnan(values), torch.zeros_like(values), values)

        _, _, m_all = split_masks(model.decode_mask, masks, enc_ends, lengths)

        # Reconstruction MSE over ALL observed biomarkers (MoCA x3, others x1).
        recon = weighted_window_mse(p, v, m_all, ch_w_teacher)

        # Auxiliary latent-initialisation loss (uniform per stream), weight 2.
        aux_loss, _ = model.compute_aux_partition_loss(
            aux_outputs, values, masks, enc_ends, lengths, feature_idx, aux_lambdas)

        loss = recon + la_w * aux_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        _post_step_clamp(model)

        total['loss']  += loss.item()
        total['recon'] += recon.item()
        total['aux']   += aux_loss.item()
        _, mae, _ = compute_metrics_extrapolation(p, v, masks, enc_ends, lengths)
        total['extrap_mae'] += mae
        n_batches += 1

        pbar.set_postfix({'loss': f'{loss.item():.4f}',
                          'rec':  f'{recon.item():.4f}',
                          'aux':  f'{aux_loss.item():.4f}',
                          'mae':  f'{mae:.3f}'})

    if n_batches == 0:
        return {k: 0.0 for k in total}
    return {k: val / n_batches for k, val in total.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Student epoch  (causal GRU-D; full composite objective)
# ─────────────────────────────────────────────────────────────────────────────

def train_student_epoch(model, teacher, dataloader, optimizer, device, epoch,
                        config, feature_idx, ch_w_student, aux_lambdas):
    model.train()
    teacher.eval()

    total = {k: 0.0 for k in ['loss', 'ext', 'rec', 'aux', 'distill',
                              'con', 'ali', 'extrap_mae']}
    n_batches = 0

    lam_e = config['lambda_ext']       
    lam_i = config['lambda_rec']      
    lam_a = config['lambda_aux']      
    lam_d = config['lambda_distill']  
    w_con = config['w_con']           
    w_ali = config['w_ali']          

    dm_bool = model.decode_mask.bool()

    pbar = tqdm(dataloader, desc=f"Student {epoch:03d}", unit="batch", leave=False,
                dynamic_ncols=True, file=sys.__stdout__,
                disable=not config.get('batch_progress', True))

    for batch in pbar:
        times, values, masks, lengths, statics = batch
        times   = times.to(device).contiguous()
        values  = values.to(device).contiguous()
        masks   = masks.to(device)
        lengths = lengths.to(device)
        statics = statics.to(device)
        B = values.size(0)

        optimizer.zero_grad()

        # Student: causal GRU-D. Return h_Tobs (for L_ali) and dense monthly
        # predictions (for L_con).
        pred, enc_ends, aux_outputs, h_s, dense_s = model(
            times, values, masks, lengths, statics, training=True,
            return_h_tobs=True, return_dense=True)

        # Teacher: frozen privileged BiGRU-D. Dense monthly targets + h_Tobs,
        # obtained offline (no grad, deterministic in eval mode).
        with torch.no_grad():
            _, _, _, h_t, dense_t = teacher(
                times, values, masks, lengths, statics, training=True,
                return_h_tobs=True, return_dense=True)

        p = torch.where(torch.isnan(pred),   torch.zeros_like(pred),   pred)
        v = torch.where(torch.isnan(values), torch.zeros_like(values), values)

        m_enc, m_ext, _ = split_masks(model.decode_mask, masks, enc_ends, lengths)
        L_ext = weighted_window_mse(p, v, m_ext, ch_w_student)
        L_rec = weighted_window_mse(p, v, m_enc, ch_w_student)
        L_aux, _ = model.compute_aux_partition_loss(
            aux_outputs, values, masks, enc_ends, lengths, feature_idx, aux_lambdas)
        L_ali = F.l1_loss(h_s, h_t.detach())

        con_sum = torch.zeros((), device=device)
        con_cnt = 0
        for b in range(B):
            ds = dense_s[b]
            if ds.size(0) == 0:
                continue
            dt = dense_t[b].detach()
            diff = (ds[:, dm_bool] - dt[:, dm_bool]) ** 2
            con_sum = con_sum + diff.sum()
            con_cnt += diff.numel()
        L_con = con_sum / max(con_cnt, 1)

        L_distill = w_con * L_con + w_ali * L_ali

        loss = (lam_e * L_ext
                + lam_i * L_rec
                + lam_a * L_aux
                + lam_d * L_distill)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        _post_step_clamp(model)

        total['loss']    += loss.item()
        total['ext']     += L_ext.item()
        total['rec']     += L_rec.item()
        total['aux']     += L_aux.item()
        total['distill'] += L_distill.item()
        total['con']     += L_con.item()
        total['ali']     += L_ali.item()
        _, mae, _ = compute_metrics_extrapolation(p, v, masks, enc_ends, lengths)
        total['extrap_mae'] += mae
        n_batches += 1

        pbar.set_postfix({'loss': f'{loss.item():.4f}',
                          'ext':  f'{L_ext.item():.4f}',
                          'rec':  f'{L_rec.item():.4f}',
                          'con':  f'{L_con.item():.4f}',
                          'ali':  f'{L_ali.item():.4f}',
                          'mae':  f'{mae:.3f}'})

    if n_batches == 0:
        return {k: 0.0 for k in total}
    return {k: val / n_batches for k, val in total.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation (deterministic inference; MoCA-only extrap/interp MAE)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, dataloader, device, scaler=None):
    model.eval()
    total_mse = total_mae = 0
    total_ext_mse = total_ext_mae = 0
    total_int_mse = total_int_mae = 0
    n_ext = n_int = n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            times, values, masks, lengths, statics = batch
            times, values, masks = times.to(device), values.to(device), masks.to(device)
            lengths, statics     = lengths.to(device), statics.to(device)

            preds, enc_ends = model.inference(times, values, masks, lengths, statics)
            masks = masks * model.decode_mask.to(masks.dtype)

            pc = torch.where(torch.isnan(preds),  torch.zeros_like(preds),  preds)
            vc = torch.where(torch.isnan(values), torch.zeros_like(values), values)

            if scaler is not None:
                pc_np = pc.cpu().numpy()
                vc_np = vc.cpu().numpy()
                pc = torch.tensor(
                    np.array([scaler.inverse_transform(pc_np[j]) for j in range(pc_np.shape[0])]),
                    device=device, dtype=torch.float32)
                vc = torch.tensor(
                    np.array([scaler.inverse_transform(vc_np[j]) for j in range(vc_np.shape[0])]),
                    device=device, dtype=torch.float32)

            mse, mae = compute_metrics(pc, vc, masks)
            total_mse += mse
            total_mae += mae

            e_mse, e_mae, ne = compute_metrics_extrapolation(pc, vc, masks, enc_ends, lengths)
            i_mse, i_mae, ni = compute_metrics_interpolation(pc, vc, masks, enc_ends)
            total_ext_mse += e_mse * ne
            total_ext_mae += e_mae * ne
            n_ext         += ne
            total_int_mse += i_mse * ni
            total_int_mae += i_mae * ni
            n_int         += ni
            n_batches     += 1

    if n_batches == 0:
        return {k: 0.0 for k in ['mse', 'mae', 'extrap_mse', 'extrap_mae',
                                 'interp_mse', 'interp_mae']}
    return {
        'mse':             total_mse / n_batches,
        'mae':             total_mae / n_batches,
        'extrap_mse':      total_ext_mse / max(n_ext, 1),
        'extrap_mae':      total_ext_mae / max(n_ext, 1),
        'interp_mse':      total_int_mse / max(n_int, 1),
        'interp_mae':      total_int_mae / max(n_int, 1),
        'n_extrap_points': n_ext,
        'n_interp_points': n_int,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    top_brain_volumes = [
        'Middle_Temporal_Volume',    
        'Hippocampus_volume',       
        'Lateral-Ventricle_volume', 
        'CSF_volume',               
        'VentralDC_volume',         
        'Precuneus_Volume',         
        'Cerebellum-Cortex_volume',  
        'Entorhinal_Volume',         
        'Inferior_Temporal_Volume', 
        'Amygdala_volume',          
    ]
    mtl_vol_position   = 0
    hippo_vol_position = 1
    lv_vol_position    = 3
    csf_vol_position   = 7

    n_volumes         = len(top_brain_volumes)
    selected_features = ['MOCA', 'CENTILOIDS', 'PTAU', 'TOTAL_WMH'] + top_brain_volumes

    config = {
        'train_csv': 'train.csv',
        'val_csv':   'val.csv',
        'test_csv':  'test.csv',
        'batch_size':   32,

        # Architecture (identical for teacher and student; encoder differs only)
        'latent_dim':      40,
        'ode_dim':         8,    
        'ode_hidden_dim':  64,
        'static_dim':      17,
        'static_proj_dim': 16,
        'moca_head_dropout':      0.15,  
        'routing_dropout':        0.1,   
        'biomarker_head_dropout': 0.15, 
        'causal_dropout':  0.0,
        'n_volumes':       n_volumes,

        # Optimisation / schedule
        'learning_rate':  3e-4,
        'weight_decay':   1e-3,
        'num_epochs':     200,
        'teacher_patience': 30,
        'student_patience': 30,
        'sched_patience':   10,   
        'sched_factor':     0.5,

        # ── Composite-objective weights ────────────────────────────────────────
        'teacher_moca_w': 3.0,
        'teacher_bio_w':  1.0,
        'student_moca_w': 3.0,
        'student_bio_w':  0.5,
        'lambda_ext':     1.0,
        'lambda_rec':     1.0,
        'lambda_aux':     2.0,
        'lambda_distill': 1.0,
        'w_con':          0.5,   
        'w_ali':          0.5,  

        # Data selection
        'enforce_train_extrap_balance': True,
        'min_extrap_ratio':             0.5,
        'min_extrap_moca_points':       1,
        'enc_time_cutoff':              0.24,

        # Reuse an existing best_teacher.pth (skip Phase 1) if present.
        'reuse_teacher': True,
        'checkpoint_dir': 'checkpoints',
        'batch_progress': True,
    }

    if os.environ.get('DISTILL_EPOCHS'):
        config['num_epochs'] = int(os.environ['DISTILL_EPOCHS'])
    if os.environ.get('DISTILL_REUSE_TEACHER') is not None:
        config['reuse_teacher'] = os.environ['DISTILL_REUSE_TEACHER'] not in ('0', 'false', 'False')

    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    teacher_ckpt = os.path.join(config['checkpoint_dir'], 'best_teacher.pth')
    student_ckpt = os.path.join(config['checkpoint_dir'], 'best_student.pth')

    print("\n" + "=" * 74)
    print("OFFLINE PRIVILEGED DISTILLATION — 7-partition ATVNC latent ODE (dopri5)")
    print("  Phase 1: BiGRU-D teacher — recon MSE (MoCA x3, bio x1) + 2*aux")
    print("  Phase 2: GRU-D student   — L_ext + L_rec + 2*L_aux + (0.5 L_con + 0.5 L_ali)")
    print("=" * 74)

    (train_loader, val_loader, test_loader,
     feature_cols, scaler, static_dim,
     feature_idx, static_idx) = load_data(
        config['train_csv'],
        config['val_csv'],
        config['test_csv'],
        batch_size=config['batch_size'],
        selected_features=selected_features,
        enforce_train_extrap_balance=config['enforce_train_extrap_balance'],
        min_extrap_ratio=config['min_extrap_ratio'],
        min_extrap_moca_points=config['min_extrap_moca_points'],
        enc_time_cutoff=config['enc_time_cutoff'],
    )

    config['static_dim'] = static_dim
    input_dim = len(feature_cols)

    v_start        = feature_idx.get('volume_start', 4)
    hippo_feat_col = v_start + hippo_vol_position
    lv_feat_col    = v_start + lv_vol_position
    csf_feat_col   = v_start + csf_vol_position
    mtl_feat_col   = v_start + mtl_vol_position

    moca_idx  = feature_idx['moca']
    moca_mean = float(scaler.mean_[moca_idx])
    moca_std  = float(scaler.scale_[moca_idx])

    csf_scaler_mean = float(scaler.mean_[csf_feat_col])
    csf_scaler_std  = float(scaler.scale_[csf_feat_col])
    lv_scaler_mean  = float(scaler.mean_[lv_feat_col])
    lv_scaler_std   = float(scaler.scale_[lv_feat_col])
    combined_mean   = csf_scaler_mean + lv_scaler_mean
    combined_std    = float(np.sqrt(csf_scaler_std ** 2 + lv_scaler_std ** 2))

    print(f"\nInput dim: {input_dim} | Static dim: {static_dim} | "
          f"h_Tobs = {config['latent_dim']} | d/part = {config['ode_dim']} | "
          f"ODE state = 7*d = {7 * config['ode_dim']}")
    print(f"MoCA mean={moca_mean:.4f} std={moca_std:.4f} | "
          f"MoCA (cognition) index = {moca_idx}")

    # ── Model factory (teacher and student share every module type; only the
    #    encoder differs) ────────────────────────────────────────────────────────
    def build_model(encoder_type):
        return DistillNODE(
            input_dim          = input_dim,
            encoder_type       = encoder_type,        # 'privileged' | 'causal'
            latent_dim         = config['latent_dim'],
            ode_dim            = config['ode_dim'],
            ode_hidden_dim     = config['ode_hidden_dim'],
            static_dim         = config['static_dim'],
            static_proj_dim    = config['static_proj_dim'],
            moca_head_dropout      = config['moca_head_dropout'],
            routing_dropout        = config['routing_dropout'],
            biomarker_head_dropout = config['biomarker_head_dropout'],
            causal_dropout         = config['causal_dropout'],
            n_volumes          = config['n_volumes'],
            hippo_vol_position = hippo_vol_position,
            csf_vol_position   = csf_vol_position,
            lv_vol_position    = lv_vol_position,
            mtl_vol_position   = mtl_vol_position,
            moca_mean          = moca_mean,
            moca_std           = moca_std,
            head_hidden        = 32,
            combined_csf_mean  = combined_mean,
            combined_csf_std   = combined_std,
            csf_mean           = csf_scaler_mean,
            csf_std            = csf_scaler_std,
            lv_mean            = lv_scaler_mean,
            lv_std             = lv_scaler_std,
        ).to(device)

    def _param_report(model, name):
        total    = sum(p.numel() for p in model.parameters() if p.requires_grad)
        enc      = sum(p.numel() for p in model.encoder.parameters())
        enc_type = type(model.encoder).__name__
        n_cells  = sum(1 for m in model.modules() if type(m).__name__ == 'GRUD')
        note     = (f"{n_cells} GRU-D cells, bidirectional" if enc_type == 'BiGRUD'
                    else f"{n_cells} GRU-D cell")
        print(f"  {name}: {total:,} trainable params | encoder={enc_type} "
              f"({enc:,} params, {note})")
        return total

    def _no_decay(n):
        pos_linear_weight = '.net.' in n and n.endswith('.weight')
        return ('scale' in n or 'w1_raw' in n or 'w2_raw' in n or 'amp_raw' in n
                or pos_linear_weight)

    def make_optimizer(model):
        nodecay = [p for n, p in model.named_parameters() if _no_decay(n)]
        decay   = [p for n, p in model.named_parameters() if not _no_decay(n)]
        return torch.optim.AdamW([
            {'params': decay,   'weight_decay': config['weight_decay']},
            {'params': nodecay, 'weight_decay': 0.0},
        ], lr=config['learning_rate'])

    def _maybe_set_epoch(epoch):
        if (hasattr(train_loader, 'batch_sampler') and
                hasattr(train_loader.batch_sampler, 'set_epoch')):
            train_loader.batch_sampler.set_epoch(epoch)

    # Per-stream channel-weight vectors and uniform aux lambdas.
    ref_model = build_model('causal')     # only to read decode_mask (rebuilt below)
    decode_mask = ref_model.decode_mask.detach().clone()
    del ref_model
    ch_w_teacher = make_channel_weights(decode_mask, moca_idx,
                                        config['teacher_moca_w'], config['teacher_bio_w'], device)
    ch_w_student = make_channel_weights(decode_mask, moca_idx,
                                        config['student_moca_w'], config['student_bio_w'], device)
    aux_lambdas  = {'A': 1.0, 'T': 1.0, 'V': 1.0,
                    'Hippo': 1.0, 'CSF': 1.0, 'MTL': 1.0, 'C': 1.0}

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 1 — TEACHER (privileged BiGRU-D; recon MSE + aux)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "#" * 74)
    print(f"# PHASE 1 — TRAIN BiGRU-D TEACHER   patience={config['teacher_patience']}")
    print("#" * 74)

    set_seed(42)
    teacher = build_model('privileged')
    _param_report(teacher, "Teacher (privileged BiGRU-D)")

    best_teacher_mae = float('inf')
    trained_teacher  = False

    if config['reuse_teacher'] and os.path.exists(teacher_ckpt):
        try:
            ck = torch.load(teacher_ckpt, map_location=device)
            teacher.load_state_dict(ck['model_state_dict'])
            best_teacher_mae = ck.get('val_extrap_mae', float('inf'))
            print(f"\n✓ Reusing existing teacher checkpoint "
                  f"(epoch {ck.get('epoch')}, Val Ext MAE {best_teacher_mae:.4f}) — "
                  f"skipping Phase 1")
            trained_teacher = True
        except Exception as e:
            print(f"[warn] could not load teacher checkpoint ({e}); training from scratch")

    if not trained_teacher:
        opt_t   = make_optimizer(teacher)
        sched_t = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt_t, mode='min', factor=config['sched_factor'], patience=config['sched_patience'])
        no_improve = 0
        for epoch in range(1, config['num_epochs'] + 1):
            _maybe_set_epoch(epoch)
            tr = train_teacher_epoch(teacher, train_loader, opt_t, device, epoch,
                                     config, feature_idx, ch_w_teacher, aux_lambdas)
            vm = evaluate(teacher, val_loader, device, scaler)
            sched_t.step(vm['extrap_mae'])

            print(f"[T] Epoch {epoch:03d} | Loss {tr['loss']:.4f} | "
                  f"Recon {tr['recon']:.4f} | Aux {tr['aux']:.4f} | "
                  f"TrainMAE {tr['extrap_mae']:.4f} | "
                  f"Val Ext MAE {vm['extrap_mae']:.4f} | Val Int MAE {vm['interp_mae']:.4f}")

            if vm['extrap_mae'] < best_teacher_mae:
                best_teacher_mae = vm['extrap_mae']
                no_improve = 0
                torch.save({'model_state_dict': teacher.state_dict(),
                            'epoch': epoch, 'config': config,
                            'feature_cols': feature_cols, 'feature_idx': feature_idx,
                            'val_extrap_mae': best_teacher_mae}, teacher_ckpt)
                print(f"  ✓ Saved best teacher (Val Ext MAE: {best_teacher_mae:.4f})")
            else:
                no_improve += 1
            if no_improve >= config['teacher_patience']:
                print("Teacher early stopping triggered.")
                break

        if os.path.exists(teacher_ckpt):
            ck = torch.load(teacher_ckpt, map_location=device)
            teacher.load_state_dict(ck['model_state_dict'])

    teacher.eval()
    for pth in teacher.parameters():
        pth.requires_grad_(False)
    print(f"\n✓ Teacher frozen (best Val Ext MAE {best_teacher_mae:.4f})")

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 2 — STUDENT (causal GRU-D; distillation)
    # ══════════════════════════════════════════════════════════════════════════
    print("\n" + "#" * 74)
    print(f"# PHASE 2 — DISTILL TO CAUSAL STUDENT   patience={config['student_patience']}")
    print(f"#   L = {config['lambda_ext']} L_ext + {config['lambda_rec']} L_rec + "
          f"{config['lambda_aux']} L_aux + {config['lambda_distill']} "
          f"({config['w_con']} L_con + {config['w_ali']} L_ali)")
    print("#" * 74)

    set_seed(42)   # fresh, reproducible student init
    student = build_model('causal')
    _param_report(student, "Student (causal GRU-D)")
    opt_s   = make_optimizer(student)
    sched_s = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt_s, mode='min', factor=config['sched_factor'], patience=config['sched_patience'])

    best_student_mae = float('inf')
    no_improve = 0
    for epoch in range(1, config['num_epochs'] + 1):
        _maybe_set_epoch(epoch)
        tr = train_student_epoch(student, teacher, train_loader, opt_s, device, epoch,
                                 config, feature_idx, ch_w_student, aux_lambdas)
        vm = evaluate(student, val_loader, device, scaler)
        sched_s.step(vm['extrap_mae'])

        print(f"[S] Epoch {epoch:03d} | Loss {tr['loss']:.4f} | "
              f"Ext {tr['ext']:.4f} | Rec {tr['rec']:.4f} | Aux {tr['aux']:.4f} | "
              f"Distill {tr['distill']:.4f} (con={tr['con']:.4f} ali={tr['ali']:.4f}) | "
              f"TrainMAE {tr['extrap_mae']:.4f} | "
              f"Val Ext MAE {vm['extrap_mae']:.4f} | Val Int MAE {vm['interp_mae']:.4f}")

        if vm['extrap_mae'] < best_student_mae:
            best_student_mae = vm['extrap_mae']
            no_improve = 0
            torch.save({'model_state_dict': student.state_dict(),
                        'epoch': epoch, 'config': config,
                        'feature_cols': feature_cols, 'feature_idx': feature_idx,
                        'val_extrap_mae': best_student_mae,
                        'teacher_val_extrap_mae': best_teacher_mae}, student_ckpt)
            print(f"  ✓ Saved best student (Val Ext MAE: {best_student_mae:.4f})")
        else:
            no_improve += 1
        if no_improve >= config['student_patience']:
            print("Student early stopping triggered.")
            break

    # ── Final evaluation (deployed student) ─────────────────────────────
    ck = torch.load(student_ckpt, map_location=device)
    student.load_state_dict(ck['model_state_dict'])
    print(f"\n✓ Loaded best student checkpoint (epoch {ck.get('epoch')})")

    print("\nRunning final evaluation on test set (student, deterministic)...")
    binned = compute_binned_extrapolation_analysis(student, test_loader, device, scaler)
    total_abs = sum(s['mae'] * s['count'] for s in binned.values())
    total_n   = sum(s['count'] for s in binned.values())
    overall_mae = total_abs / total_n if total_n else 0.0

    print("\n" + "=" * 60)
    print("STUDENT TEST — MoCA EXTRAPOLATION MAE (original scale, 0-30)")
    print("=" * 60)
    print(f"  Overall extrapolation MAE: {overall_mae:.4f}   (N = {total_n})")
    print("\n  By horizon (months since encoding window):")
    print(f"  {'Time range':<14} | {'MAE':>8} | {'N':>6}")
    print("  " + "-" * 34)
    for label, s in binned.items():
        print(f"  {label:<14} | {s['mae']:>8.4f} | {s['count']:>6d}")

    print("\n✓ Offline distillation complete.")
    print(f"  Teacher checkpoint: {teacher_ckpt}")
    print(f"  Student checkpoint: {student_ckpt}")
