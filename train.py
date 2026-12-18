"""Train BEACON.

Phase 1: the teacher (BiGRU-D over each participant's full sequence) is trained.
Phase 2: the student (GRU-D over the 6-month encoding window) is trained with the composite objective,
         distilled from the frozen teacher. Only the student is used at inference.
Both phases: AdamW, early stopping on validation MoCA MAE; the best-validation checkpoint is kept.

    python train.py --data_dir data --out_dir output_path
    python train.py --data_dir data --out_dir out_path --teacher teacher.pth   
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader

from config import Config
from data import INPUT_COLUMNS, STREAMS, BalancedBatchSampler, collate, load_data, set_seed
from losses import student_objective, teacher_objective
from model import BEACON


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def build_model(cfg, data, privileged):
    return BEACON(cfg, len(INPUT_COLUMNS), data['moca_mean'], data['moca_std'], privileged=privileged)


def load_model(path, data, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**{**ck['config'], 'readout_raw_range': tuple(ck['config']['readout_raw_range'])})
    model = build_model(cfg, data, ck['privileged']).to(device)
    model.load_state_dict(ck['model'])
    return model, ck


@torch.no_grad()
def moca_errors(model, loader, data, device):
    """Absolute MoCA errors (points) at every visit after the encoding window with an observed MoCA."""
    model.eval()
    C = STREAMS.index('C')
    err = []
    for batch in loader:
        batch = to_device(batch, device)
        pred, y = model(batch)['pred'][..., C], batch['y'][..., C]
        B, L = y.shape
        ar = torch.arange(L, device=y.device).view(1, L)
        future = (ar >= batch['enc_end'].view(B, 1)) & (ar < batch['lengths'].view(B, 1)) & ~torch.isnan(y)
        err.append(((pred - y).abs() * data['moca_std'])[future].cpu())
    return torch.cat(err)


def make_optimizer(model, cfg):
    special = {id(p) for p in model.scale_parameters() + model.readout_weight_parameters()}
    decay = [p for p in model.parameters() if id(p) not in special and p.requires_grad]
    no_decay = [p for p in model.parameters() if id(p) in special]
    return torch.optim.AdamW([{'params': decay, 'weight_decay': cfg.weight_decay},
                              {'params': no_decay, 'weight_decay': 0.0}], lr=cfg.lr)


def fit(model, data, cfg, device, ckpt_path, log, teacher=None, max_batches=None):
    """Train `model` (teacher objective, or the student objective when a frozen `teacher` is given); keep the epoch with
    the lowest validation MoCA MAE; stop after cfg.patience epochs without improvement."""
    name = 'student' if teacher is not None else 'teacher'
    sampler = BalancedBatchSampler(data['train'], cfg.batch_size, cfg.balanced_fraction, seed=cfg.seed)
    train_loader = DataLoader(data['train'], batch_sampler=sampler, collate_fn=collate)
    val_loader = DataLoader(data['val'], batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)
    opt = make_optimizer(model, cfg)
    best, stall = float('inf'), 0
    for epoch in range(1, cfg.max_epochs + 1):
        t_start = time.time()
        sampler.set_epoch(epoch)
        model.train()
        sums, n = {}, 0
        for i, batch in enumerate(train_loader):
            if max_batches is not None and i >= max_batches:
                break
            batch = to_device(batch, device)
            out = model(batch, monthly=teacher is not None)
            if teacher is None:
                loss, terms = teacher_objective(out, batch, cfg)
            else:
                with torch.no_grad():
                    out_t = teacher(batch, monthly=True)
                loss, terms = student_objective(out, out_t, batch, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            model.project_constraints()
            for k, v in {'loss': loss, **terms}.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1
        val_mae = moca_errors(model, val_loader, data, device).mean().item()
        msg = ' '.join(f'{k} {v / n:.4f}' for k, v in sums.items())
        log(f'[{name}] epoch {epoch:03d} | {msg} | val MoCA MAE {val_mae:.4f} | {time.time() - t_start:.0f}s')
        if val_mae < best:
            best, stall = val_mae, 0
            torch.save({'model': model.state_dict(), 'config': model.cfg.to_dict(), 'privileged': model.privileged,
                        'epoch': epoch, 'val_mae': val_mae}, ckpt_path)
            log(f'  saved {os.path.basename(ckpt_path)} (epoch {epoch}, val MoCA MAE {val_mae:.4f})')
        else:
            stall += 1
            if stall >= cfg.patience:
                log(f'[{name}] early stopping after epoch {epoch}')
                break
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)['model'])
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--out_dir', default='runs/beacon')
    ap.add_argument('--teacher', default=None, help='existing teacher checkpoint (skips phase 1)')
    ap.add_argument('--seed', type=int, default=Config.seed)
    ap.add_argument('--max_epochs', type=int, default=Config.max_epochs)
    ap.add_argument('--max_batches', type=int, default=None, help='batches per epoch (quick checks only)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    cfg = Config(seed=args.seed, max_epochs=args.max_epochs)
    os.makedirs(args.out_dir, exist_ok=True)
    log_file = open(os.path.join(args.out_dir, 'train.log'), 'a', buffering=1)

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + '\n')

    device = torch.device(args.device)
    log(f'BEACON training | {time.strftime("%Y-%m-%d %H:%M")} | device {device} | config {cfg.to_dict()}')
    data = load_data(args.data_dir, cfg.t_obs_months)

    # Phase 1: teacher
    set_seed(cfg.seed)
    teacher = build_model(cfg, data, privileged=True).to(device)
    if args.teacher:
        teacher, ck = load_model(args.teacher, data, device)
        assert ck['privileged'], 'not a teacher checkpoint'
        log(f'Loaded teacher {args.teacher} (epoch {ck["epoch"]}, val MoCA MAE {ck["val_mae"]:.4f})')
    else:
        log(f'Teacher parameters: {teacher.parameter_summary()}')
        teacher = fit(teacher, data, cfg, device, os.path.join(args.out_dir, 'teacher.pth'), log,
                      max_batches=args.max_batches)
    teacher.eval()
    teacher.requires_grad_(False)

    # Phase 2: student
    set_seed(cfg.seed)
    student = build_model(cfg, data, privileged=False).to(device)
    log(f'Student parameters: {student.parameter_summary()}')
    student = fit(student, data, cfg, device, os.path.join(args.out_dir, 'student.pth'), log, teacher=teacher,
                  max_batches=args.max_batches)

    test_loader = DataLoader(data['test'], batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)
    err = moca_errors(student, test_loader, data, device)
    log(f'Student test MoCA MAE {err.mean().item():.4f} on {len(err)} visits. '
        f'Full evaluation: python evaluate.py --data_dir {args.data_dir} --ckpt {os.path.join(args.out_dir, "student.pth")}')


if __name__ == '__main__':
    main()
