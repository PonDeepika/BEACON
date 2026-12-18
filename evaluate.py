"""Evaluate a BEACON checkpoint.

Reports the MoCA MAE over all visits after the encoding window, overall and by months after T_obs
(0-18, 18-36, 36-54, 54-72, >72) with participant-level bootstrap standard errors, the trajectory
violation rate and the parameter count; writes per-visit predictions to a CSV.

    python evaluate.py --ckpt runs/beacon/student.pth
    python evaluate.py --ckpt runs/beacon/student.pth --mc_samples 20     # Monte Carlo dropout
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import BIOMARKERS, STREAMS, collate, load_data, set_seed
from ode_func import NU
from train import load_model, to_device

BIN_EDGES = (18, 36, 54, 72)
BIN_NAMES = ('0-18', '18-36', '36-54', '54-72', '>72')


@torch.no_grad()
def predict(model, loader, data, device, mc_samples=0):
    """MoCA forecast (points) at every post-window visit with an observed MoCA. With mc_samples > 0 the
    forecast is the mean of that many Monte Carlo dropout passes and its SD is returned as well."""
    C = STREAMS.index('C')
    rows = []
    for batch in loader:
        batch = to_device(batch, device)
        if mc_samples > 0:
            model.enable_mc_dropout()
            runs = torch.stack([model(batch)['pred'][..., C] for _ in range(mc_samples)])
            pred, sd = runs.mean(0), runs.std(0)
        else:
            model.eval()
            pred = model(batch)['pred'][..., C]
            sd = torch.full_like(pred, float('nan'))
        y = batch['y'][..., C]
        B, L = y.shape
        ar = torch.arange(L, device=y.device).view(1, L)
        future = (ar >= batch['enc_end'].view(B, 1)) & (ar < batch['lengths'].view(B, 1)) & ~torch.isnan(y)
        to_pts = lambda z: (z * data['moca_std'] + data['moca_mean']).cpu().numpy()
        for b, t in future.nonzero().tolist():
            rows.append({'RID': batch['rid'][b], 'Months': float(batch['times'][b, t]),
                         'MoCA': float(to_pts(y[b, t])), 'pred': float(to_pts(pred[b, t])),
                         'pred_sd': float(sd[b, t] * data['moca_std'])})
    df = pd.DataFrame(rows)
    df['abs_err'] = (df['pred'] - df['MoCA']).abs()
    return df


def bootstrap_se(df, n_boot=500, seed=0):
    """SE of the MAE over participant-level resamples (each participant with all its visits)."""
    rng = np.random.RandomState(seed)
    groups = [g['abs_err'].values for _, g in df.groupby('RID')]
    maes = []
    for _ in range(n_boot):
        pick = rng.randint(len(groups), size=len(groups))
        maes.append(np.concatenate([groups[i] for i in pick]).mean())
    return float(np.std(maes))


@torch.no_grad()
def violation_rate(model, loader, cfg, device, threshold=0.02):
    """Share of participants whose decoded trajectory of any of the six biomarkers moves against its
    prescribed direction by more than `threshold` training-set SDs, on the monthly grid from
    T_obs to the participant's last visit."""
    model.eval()
    n, n_viol = 0, 0
    per_stream = {X: 0 for X in BIOMARKERS}
    for batch in loader:
        batch = to_device(batch, device)
        traj = model(batch, monthly=True)['monthly']
        for b in range(traj.shape[0]):
            t0 = float(batch['times'][b, 0])
            last = int(float(batch['times'][b, int(batch['lengths'][b]) - 1]) - t0)
            ref = int(round(cfg.t_obs_months - t0))
            if last <= ref:
                continue
            n += 1
            bad = False
            for i, X in enumerate(BIOMARKERS):
                x = NU[X] * traj[b, ref:last + 1, i]                  # should be non-decreasing
                if (torch.cummax(x, 0).values - x).max() > threshold:
                    per_stream[X] += 1
                    bad = True
            n_viol += bad
    return 100.0 * n_viol / max(n, 1), {X: 100.0 * v / max(n, 1) for X, v in per_stream.items()}, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--mc_samples', type=int, default=0)
    ap.add_argument('--n_boot', type=int, default=500)
    ap.add_argument('--out_dir', default=None, help='default: folder of the checkpoint')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    device = torch.device(args.device)
    t_obs = torch.load(args.ckpt, map_location='cpu', weights_only=False)['config']['t_obs_months']
    data = load_data(args.data_dir, t_obs, verbose=False)
    model, ck = load_model(args.ckpt, data, device)
    set_seed(ck['config']['seed'])
    loader = DataLoader(data[args.split], batch_size=ck['config']['batch_size'], shuffle=False, collate_fn=collate)

    df = predict(model, loader, data, device, args.mc_samples)
    df['months_after_window'] = df['Months'] - data['t_obs']
    df['bin'] = [BIN_NAMES[sum(a > e for e in BIN_EDGES)] for a in df['months_after_window']]
    summary = {'checkpoint': args.ckpt, 'epoch': ck['epoch'], 'privileged': ck['privileged'], 'split': args.split,
               'mc_samples': args.mc_samples, 'participants': int(df['RID'].nunique()), 'visits': len(df),
               'mae': float(df['abs_err'].mean()), 'mae_se': bootstrap_se(df, args.n_boot), 'bins': {}}
    for name in BIN_NAMES:
        g = df[df['bin'] == name]
        summary['bins'][name] = {'visits': len(g), 'mae': float(g['abs_err'].mean()),
                                 'se': bootstrap_se(g, args.n_boot)}
    rate, per_stream, n_traj = violation_rate(model, loader, model.cfg, device)
    summary.update(violation_rate_pct=rate, violation_rate_by_stream_pct=per_stream,
                   violation_participants=n_traj, parameters=model.parameter_summary())

    who = 'teacher (privileged, sees the full follow-up)' if ck['privileged'] else 'student'
    print(f"BEACON {who}, epoch {ck['epoch']} | {args.split}: {summary['participants']} participants, "
          f"{summary['visits']} MoCA visits after the {data['t_obs']:g}-month window")
    print(f"  MoCA MAE {summary['mae']:.4f} ({summary['mae_se']:.4f})")
    for name, b in summary['bins'].items():
        print(f"    {name:>6} months  n={b['visits']:4d}  MAE {b['mae']:.4f} ({b['se']:.4f})")
    print(f"  Trajectory violation rate {rate:.1f}% of {n_traj} participants; by stream "
          + ', '.join(f'{X} {v:.1f}%' for X, v in per_stream.items()))
    print(f"  Parameters: {summary['parameters']}")

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.ckpt))
    tag = f"{os.path.splitext(os.path.basename(args.ckpt))[0]}_{args.split}" + (f'_mc{args.mc_samples}' if args.mc_samples else '')
    df.to_csv(os.path.join(out_dir, f'predictions_{tag}.csv'), index=False)
    with open(os.path.join(out_dir, f'summary_{tag}.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    print(f"  Wrote predictions_{tag}.csv and summary_{tag}.json to {out_dir}")


if __name__ == '__main__':
    main()
