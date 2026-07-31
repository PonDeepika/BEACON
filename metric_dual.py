"""
metric_dual.py
==============
Metric computation utilities for GRU-D + Causal NODE pipeline.
Functions:
    compute_metrics                    — overall MSE/MAE on observed points
    compute_metrics_extrapolation      — MSE/MAE on extrapolation region only
    compute_metrics_interpolation      — MSE/MAE on encoding window only
    compute_binned_extrapolation_analysis — MAE per time bin (0-12, 12-24, ... months)
"""

import torch
import numpy as np
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Core Metric Functions
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(preds, targets, masks, moca_only=True):
    """MSE and MAE on all observed points."""
    mask_bool = masks.bool()
    if moca_only:
        m = mask_bool.clone()
        m[:, :, 1:] = False
    else:
        m = mask_bool

    p = preds[m]
    t = targets[m]
    if p.numel() == 0:
        return 0.0, 0.0

    mse = torch.mean((p - t) ** 2).item()
    mae = torch.mean(torch.abs(p - t)).item()
    return mse, mae


def compute_metrics_extrapolation(preds, targets, masks, enc_ends, lengths,
                                   moca_only=True):
    """MSE and MAE on extrapolation region only (after encoding window)."""
    B         = preds.size(0)
    mask_bool = masks.bool()
    mask_ext  = torch.zeros_like(mask_bool)

    for i in range(B):
        enc_end = enc_ends[i].item() if torch.is_tensor(enc_ends[i]) else enc_ends[i]
        length  = lengths[i].item()  if torch.is_tensor(lengths[i])  else lengths[i]
        mask_ext[i, enc_end:length] = mask_bool[i, enc_end:length]

    if moca_only:
        mask_ext[:, :, 1:] = False

    p = preds[mask_ext]
    t = targets[mask_ext]
    if p.numel() == 0:
        return 0.0, 0.0, 0

    return (torch.mean((p - t) ** 2).item(),
            torch.mean(torch.abs(p - t)).item(),
            p.numel())


def compute_metrics_interpolation(preds, targets, masks, enc_ends, moca_only=True):
    """MSE and MAE on interpolation region only (encoding window)."""
    B         = preds.size(0)
    mask_bool = masks.bool()
    mask_int  = torch.zeros_like(mask_bool)

    for i in range(B):
        enc_end = enc_ends[i].item() if torch.is_tensor(enc_ends[i]) else enc_ends[i]
        mask_int[i, :enc_end] = mask_bool[i, :enc_end]

    if moca_only:
        mask_int[:, :, 1:] = False

    p = preds[mask_int]
    t = targets[mask_int]
    if p.numel() == 0:
        return 0.0, 0.0, 0

    return (torch.mean((p - t) ** 2).item(),
            torch.mean(torch.abs(p - t)).item(),
            p.numel())


# ─────────────────────────────────────────────────────────────────────────────
# Binned Extrapolation Analysis
# ─────────────────────────────────────────────────────────────────────────────

def compute_binned_extrapolation_analysis(model, dataloader, device, scaler):
    """
    MAE and MSE for MOCA binned by time elapsed since encoding window ended.

    Bins: 0-12, 12-24, 24-36, 36-48, 48-60, 60+ months.
    All values converted to original MoCA scale (0-30) using StandardScaler inverse.
    """
    model.eval()
    bins      = {}
    moca_idx  = 0
    moca_mean = scaler.mean_[moca_idx]
    moca_std  = scaler.scale_[moca_idx]

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Binned Analysis"):
            times, values, masks, lengths, statics = batch
            times, values, masks = times.to(device), values.to(device), masks.to(device)
            lengths, statics     = lengths.to(device), statics.to(device)

            preds, enc_ends = model.inference(times, values, masks, lengths, statics)

            for i in range(times.size(0)):
                L       = lengths[i].item()
                enc_end = enc_ends[i]
                t_ref   = times[i, enc_end - 1].item() * 100.0

                for t_idx in range(enc_end, L):
                    if masks[i, t_idx, moca_idx] > 0:
                        t_cur = times[i, t_idx].item() * 100.0
                        td    = round(t_cur - t_ref, 4)
                        if td < 0:
                            continue

                        if   td <= 12:  label, sk = "0-12 months",   0
                        elif td <= 24:  label, sk = "12-24 months",  1
                        elif td <= 36:  label, sk = "24-36 months",  2
                        elif td <= 48:  label, sk = "36-48 months",  3
                        elif td <= 60:  label, sk = "48-60 months",  4
                        else:           label, sk = "60+ months",    5

                        p_std = preds[i, t_idx, moca_idx].item()
                        v_std = values[i, t_idx, moca_idx].item()
                        
                        # Denormalize to original scale [0, 30]
                        p_orig = p_std * moca_std + moca_mean
                        v_orig = v_std * moca_std + moca_mean
                        
                        # Clamp to clinical bounds
                        p_orig = max(0.0, min(30.0, p_orig))
                        v_orig = max(0.0, min(30.0, v_orig))

                        if label not in bins:
                            bins[label] = {'abs': [], 'sq': [], 'sort_key': sk}
                        bins[label]['abs'].append(abs(p_orig - v_orig))
                        bins[label]['sq'].append((p_orig - v_orig) ** 2)

    report = {}
    for label in sorted(bins, key=lambda x: bins[x]['sort_key']):
        report[label] = {
            'mae':   np.mean(bins[label]['abs']),
            'mse':   np.mean(bins[label]['sq']),
            'count': len(bins[label]['abs']),
        }
    return report