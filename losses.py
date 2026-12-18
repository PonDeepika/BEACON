"""BEACON training objective. All terms use only observed values
(NaN in y = not observed); predictions and targets are in training z-score units, stream order A,T,V,H,M,F,C.

    L = lambda_e L_ext + lambda_i L_rec + lambda_a L_aux + lambda_c L_chg + lambda_d L_distill
    L_distill = w_con L_con + w_ali L_ali
"""
import torch

from data import STREAMS


def _visit_masks(batch):
    B, L = batch['times'].shape
    ar = torch.arange(L, device=batch['times'].device).view(1, L)
    window = ar < batch['enc_end'].view(B, 1)
    valid = ar < batch['lengths'].view(B, 1)
    return window, valid & ~window


def forecast_loss(pred, y, visits, cfg):
    """(1/|T|) sum_{t in T} ( lambda_C ||y^_C(t) - y_C(t)||^2 + sum_{X != C} lambda_B ||y^_X(t) - y_X(t)||^2 )
    over the visits T selected by `visits` [B, L] (pooled over the mini-batch)."""
    obs = ~torch.isnan(y) & visits.unsqueeze(-1)
    w = torch.tensor([cfg.lambda_C if X == 'C' else cfg.lambda_B for X in STREAMS], device=y.device)
    se = (pred - torch.nan_to_num(y)) ** 2 * obs * w          # nan_to_num: no NaN in the backward pass
    n_visits = obs.any(-1).sum()
    return se.sum() / n_visits.clamp_min(1)


def auxiliary_loss(aux, y, window):
    """L_aux = sum_X (mu^_X - mu_X)^2, mu_X = mean observed value of stream X in the encoding window;
    averaged over the participants with such an observation."""
    obs = ~torch.isnan(y) & window.unsqueeze(-1)
    n = obs.sum(1)
    mu = (torch.nan_to_num(y) * obs).sum(1) / n.clamp_min(1)
    has = (n > 0).to(aux.dtype)
    return (((aux - mu) ** 2 * has).sum(0) / has.sum(0).clamp_min(1)).sum()


def change_loss(pred, y, valid):
    """L_chg: biomarker change since the first observation. For each biomarker stream X (A, T, V, H, M, F) and
    participant i, Delta_X,i(t) = y_X,i(t) - y_X,i(t_first) at every later observed visit (encoding window and
    follow-up), predicted vs observed; pooled relative squared error
    sum_i sum_t (Delta^_X,i(t) - Delta_X,i(t))^2 / sum_i sum_t Delta_X,i(t)^2, averaged over the streams."""
    n_bio = len(STREAMS) - 1
    yb, pb = y[..., :n_bio], pred[..., :n_bio]
    obs = ~torch.isnan(yb) & valid.unsqueeze(-1)
    first = obs.float().argmax(1, keepdim=True)                                    # first observed visit
    later = obs & (torch.arange(y.shape[1], device=y.device).view(1, -1, 1) > first)
    y0 = torch.nan_to_num(yb)
    d_obs = y0 - y0.gather(1, first)
    d_pred = pb - pb.gather(1, first)
    m = later.to(pred.dtype)
    num = ((d_pred - d_obs) ** 2 * m).sum((0, 1))
    den = (d_obs ** 2 * m).sum((0, 1)) + 1e-6
    has = later.any(1).any(0)
    return (num / den)[has].mean() if has.any() else pred.new_zeros(())


def alignment_loss(h_student, h_teacher):
    """L_ali = || h^stu_Tobs - h^tea_Tobs ||_1, averaged over participants."""
    return (h_student - h_teacher).abs().sum(-1).mean()


def consistency_loss(monthly_student, monthly_teacher, batch, cfg):
    """L_con: changes Delta(t) = y^(t) - y^(t_ref) of each stream on the monthly grid
    T_uni,i (months after the encoding window up to the participant's last visit), relative to the last
    month inside the window, t_ref = T_obs. Pooled relative squared error per stream, averaged over the
    seven streams; the teacher is detached."""
    times, lengths = batch['times'], batch['lengths']
    B, G, _ = monthly_student.shape
    t0 = times[:, 0]
    t_last = times.gather(1, (lengths - 1).view(B, 1)).squeeze(1)
    ref = torch.round(cfg.t_obs_months - t0).long().clamp(0, G - 1)                 # grid index of t_ref
    grid = torch.arange(G, device=times.device).view(1, G)
    in_grid = (grid > ref.view(B, 1)) & (grid <= (t_last - t0).view(B, 1))         # T_uni,i
    b = torch.arange(B, device=times.device)
    d_s = monthly_student - monthly_student[b, ref].unsqueeze(1)
    d_t = (monthly_teacher - monthly_teacher[b, ref].unsqueeze(1)).detach()
    m = in_grid.unsqueeze(-1).to(d_s.dtype)
    num = ((d_s - d_t) ** 2 * m).sum((0, 1))
    den = (d_t ** 2 * m).sum((0, 1)) + cfg.con_eps
    return (num / den).mean()


def teacher_objective(out, batch, cfg):
    """The teacher is trained with L_ext, L_rec, L_aux and L_chg."""
    window, extrap = _visit_masks(batch)
    terms = {'ext': forecast_loss(out['pred'], batch['y'], extrap, cfg),
             'rec': forecast_loss(out['pred'], batch['y'], window, cfg),
             'aux': auxiliary_loss(out['aux'], batch['y'], window),
             'chg': change_loss(out['pred'], batch['y'], window | extrap)}
    total = (cfg.lambda_e * terms['ext'] + cfg.lambda_i * terms['rec'] + cfg.lambda_a * terms['aux']
             + cfg.lambda_c * terms['chg'])
    return total, terms


def student_objective(out, out_teacher, batch, cfg):
    """Composite objective of the student."""
    total, terms = teacher_objective(out, batch, cfg)
    terms['con'] = consistency_loss(out['monthly'], out_teacher['monthly'], batch, cfg)
    terms['ali'] = alignment_loss(out['h_obs'], out_teacher['h_obs'].detach())
    distill = cfg.w_con * terms['con'] + cfg.w_ali * terms['ali']
    return total + cfg.lambda_d * distill, terms
