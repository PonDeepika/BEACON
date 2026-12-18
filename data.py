"""Data for BEACON: inputs, targets and static context from three pre-split long-format CSVs.
The expected columns are listed in README.md (Data preparation).
"""
import math
import os
import random

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

# ── Streams and columns ─────────────────────────────────────────────────────────────────────────────
# Seven ATVNC streams: amyloid, tau, vascular, hippocampus, middle temporal gyrus,
# CSF compartment, cognition.
STREAMS = ('A', 'T', 'V', 'H', 'M', 'F', 'C')
BIOMARKERS = STREAMS[:-1]

# Ten most stable FreeSurfer volumes of the bootstrap-LASSO ranking. They replace
# M, H and F in the encoder input x~_t.
REGIONAL_VOLUMES = [
    'Middle_Temporal_Volume', 'Hippocampus_volume', 'VentralDC_volume', 'Lateral-Ventricle_volume',
    'Precuneus_Volume', 'Cerebellum-Cortex_volume', 'Entorhinal_Volume', 'CSF_volume',
    'Inferior_Temporal_Volume', 'Amygdala_volume',
]
# Encoder input x~_t (D = 14).
INPUT_COLUMNS = ['CENTILOIDS', 'PTAU', 'TOTAL_WMH'] + REGIONAL_VOLUMES + ['MOCA']
# Forecast targets y_t, one per stream. F = CSF + ventricles (merged CSF compartment).
F_COLUMN = 'CSF_compartment'
TARGET_COLUMNS = {'A': 'CENTILOIDS', 'T': 'PTAU', 'V': 'TOTAL_WMH', 'H': 'Hippocampus_volume',
                  'M': 'Middle_Temporal_Volume', 'F': F_COLUMN, 'C': 'MOCA'}

# Static vector s. tau_* = month of the last measurement inside the encoding window.
STATIC_FEATURES = ['age', 'apoe', 'dti_ad', 'dti_rd', 'dti_fa', 'dti_md', 'cmb_lobar', 'cmb_deep',
                   'cmb_total', 'tau_dti', 'tau_cmb', 'tau_A', 'tau_T', 'tau_V', 'tau_mri', 'tau_moca', 'icv']
# Stream-specific static features s_X. N = {H, M, F} share s_N.
STATIC_CONTEXT = {
    'A': ['age', 'apoe', 'cmb_lobar', 'tau_cmb', 'tau_A'],
    'T': ['age', 'apoe', 'tau_T'],
    'V': ['age', 'cmb_deep', 'dti_ad', 'dti_rd', 'dti_fa', 'dti_md', 'tau_V', 'tau_cmb', 'tau_dti'],
    'N': ['age', 'icv', 'tau_mri'],
    'C': ['age', 'apoe', 'cmb_total', 'tau_cmb', 'tau_moca'],
}
STATIC_INDEX = {k: [STATIC_FEATURES.index(f) for f in v] for k, v in STATIC_CONTEXT.items()}

DTI_COLUMNS = ['AD_FULLWM', 'RD_FULLWM', 'FA_FULLWM', 'MD_FULLWM']
CMB_COLUMNS = ['cmb_lobar', 'cmb_deep', 'cmb_total']
STATIC_COLUMNS = ['entry_age', 'APOE4_count', 'IntraCranialVol']
TAU_MISSING = -3.0      # tau of a variable not measured in the window (z-score units)
TAU_CLIP = 1.5          # observed tau z-scores are clipped to [-1.5, 1.5]
TAU_STD_FLOOR = 3.0     # months


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Static vector s ─────────────────────────────────────────────────────────────────────────────────

def _last_month(df, cols, t_obs):
    """RID -> month of the last visit in [0, T_obs] with any of `cols` observed (-1 if none)."""
    win = df[df['Months'] <= t_obs]
    obs = win[win[cols].notna().any(axis=1)]
    last = obs.groupby('RID')['Months'].max()
    return {rid: float(last.get(rid, -1.0)) for rid in df['RID'].unique()}


def _last_in_window(df, cols, t_obs):
    """RID -> (values of `cols`, month) at the last visit in [0, T_obs] with any of `cols` observed."""
    win = df[(df['Months'] <= t_obs) & df[cols].notna().any(axis=1)]
    feats, last = {}, {}
    for rid, g in win.sort_values('Months', ascending=False).groupby('RID', sort=False):
        feats[rid] = g.iloc[0][cols].values.astype(np.float32)
        last[rid] = float(g.iloc[0]['Months'])
    return feats, last


def _static_vectors(df, train, t_obs):
    """Static vector s (17 values, order STATIC_FEATURES), z-scored with training statistics. DTI and CMB are
    the last values measured in the encoding window; tau_X is the month of that measurement."""
    base = df.drop_duplicates('RID').set_index('RID')[STATIC_COLUMNS].copy()
    tr = base[base.index.isin(train)]
    for col in base.columns:
        m, s = tr[col].mean(), tr[col].std()
        base[col] = (base[col].fillna(m) - m) / (s + 1e-8)

    def moments(rows, dim):
        if not rows:
            return np.zeros(dim), np.ones(dim)
        a = np.array(rows)
        m, s = np.nanmean(a, axis=0), np.nanstd(a, axis=0)
        return m, np.where(s > 0, s, 1.0)

    dti, tau_dti = _last_in_window(df, DTI_COLUMNS, t_obs)
    dti_m, dti_s = moments([dti[r] for r in train if r in dti], len(DTI_COLUMNS))
    cmb, tau_cmb = _last_in_window(df, CMB_COLUMNS, t_obs)
    cmb = {r: np.log1p(np.nan_to_num(v)) for r, v in cmb.items()}
    cmb_m, cmb_s = moments([cmb[r] for r in train if r in cmb], len(CMB_COLUMNS))

    taus = [tau_dti, tau_cmb, _last_month(df, ['CENTILOIDS'], t_obs), _last_month(df, ['PTAU'], t_obs),
            _last_month(df, ['TOTAL_WMH'], t_obs), _last_month(df, REGIONAL_VOLUMES, t_obs),
            _last_month(df, ['MOCA'], t_obs)]
    tau_m, tau_s = np.zeros(len(taus)), np.ones(len(taus))
    for i, d in enumerate(taus):
        v = np.array([d.get(r, -1.0) for r in train])
        v = v[v >= 0]
        tau_m[i], tau_s[i] = (v.mean(), max(v.std(), TAU_STD_FLOOR)) if v.size else (12.0, 6.0)

    static = {}
    for rid in base.index:
        d = dti.get(rid)
        d = np.zeros(4) if d is None else np.nan_to_num((d - dti_m) / (dti_s + 1e-8))
        c = cmb.get(rid)
        c = np.zeros(3) if c is None else (c - cmb_m) / (cmb_s + 1e-8)
        raw = np.array([t.get(rid, -1.0) for t in taus])
        tau = np.where(raw >= 0, np.clip((raw - tau_m) / (tau_s + 1e-8), -TAU_CLIP, TAU_CLIP), TAU_MISSING)
        a = base.loc[rid]
        static[rid] = np.concatenate([[a['entry_age'], a['APOE4_count']], d, c, tau,
                                      [a['IntraCranialVol']]]).astype(np.float32)
    return static


# ── Dataset ─────────────────────────────────────────────────────────────────────────────────────────

class ADNIParticipants(Dataset):
    """One item per participant: visit months, encoder inputs x~ (z-scores, NaN = missing), targets y
    (z-scores, NaN = missing), static vector s, and the number of visits in the encoding window."""

    def __init__(self, df, rids, static, t_obs):
        self.rids = list(rids)
        self.items = []
        groups = df[df['RID'].isin(self.rids)].sort_values(['RID', 'Months']).groupby('RID')
        for rid in self.rids:
            g = groups.get_group(rid)
            months = g['Months'].values.astype(np.float32)
            n_win = int((months <= t_obs).sum())
            assert n_win >= 1, f'RID {rid} has no visit in the encoding window'
            self.items.append({
                'rid': rid,
                'times': torch.tensor(months),
                'x': torch.tensor(g[[c + '_z' for c in INPUT_COLUMNS]].values, dtype=torch.float32),
                'y': torch.tensor(g[[TARGET_COLUMNS[s] + '_z' for s in STREAMS]].values, dtype=torch.float32),
                'static': torch.tensor(static[rid]),
                'enc_end': n_win,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def has_future_moca(self, i):
        it = self.items[i]
        return bool((~torch.isnan(it['y'][it['enc_end']:, STREAMS.index('C')])).any())


def collate(items):
    return {
        'rid': [it['rid'] for it in items],
        'times': pad_sequence([it['times'] for it in items], batch_first=True, padding_value=0.0),
        'x': pad_sequence([it['x'] for it in items], batch_first=True, padding_value=float('nan')),
        'y': pad_sequence([it['y'] for it in items], batch_first=True, padding_value=float('nan')),
        'static': torch.stack([it['static'] for it in items]),
        'lengths': torch.tensor([len(it['times']) for it in items]),
        'enc_end': torch.tensor([it['enc_end'] for it in items]),
    }


class BalancedBatchSampler(Sampler):
    """Training batches in which `fraction` of the participants have >= 1 MoCA after the encoding window
    (so every batch carries a MoCA forecast target). ceil(N / batch_size) batches per epoch."""

    def __init__(self, dataset, batch_size, fraction=0.5, seed=0):
        self.pos = [i for i in range(len(dataset)) if dataset.has_future_moca(i)]
        self.neg = [i for i in range(len(dataset)) if not dataset.has_future_moca(i)]
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        self.n_pos = min(int(math.ceil(batch_size * fraction)), batch_size) if self.pos else 0
        self.n_batches = math.ceil(len(dataset) / batch_size)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        draw = lambda pool, n: (rng.sample(pool, n) if len(pool) >= n else [rng.choice(pool) for _ in range(n)]) \
            if n > 0 and pool else []
        for _ in range(self.n_batches):
            batch = draw(self.pos, self.n_pos) + draw(self.neg, self.batch_size - self.n_pos)
            if len(batch) < self.batch_size:
                batch += draw(self.pos or self.neg, self.batch_size - len(batch))
            rng.shuffle(batch)
            yield batch


# ── Entry point ─────────────────────────────────────────────────────────────────────────────────────

def load_data(data_dir, t_obs=6.0, verbose=True):
    """Read train.csv, val.csv and test.csv from `data_dir`; returns the three datasets and the normalisation
    statistics (fit on the training split only)."""
    frames, ids = [], {}
    for name in ('train', 'val', 'test'):
        f = pd.read_csv(os.path.join(data_dir, f'{name}.csv'))
        missing = [c for c in ['RID', 'Months'] + INPUT_COLUMNS + STATIC_COLUMNS[:2] if c not in f.columns]
        if missing:
            raise ValueError(f'{name}.csv lacks columns {missing}')
        ids[name] = list(f['RID'].unique())
        frames.append(f)
    if set(ids['train']) & set(ids['val']) or set(ids['train']) & set(ids['test']) or set(ids['val']) & set(ids['test']):
        raise ValueError('train / val / test must not share participants (RID)')
    df = pd.concat(frames, ignore_index=True).dropna(subset=['Months'])
    df = df.drop_duplicates(subset=['RID', 'Months'], keep='first')
    for col in STATIC_COLUMNS + DTI_COLUMNS + CMB_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df[REGIONAL_VOLUMES] = df[REGIONAL_VOLUMES].replace(0, np.nan)          # a volume of 0 = not measured
    df[F_COLUMN] = df['CSF_volume'] + df['Lateral-Ventricle_volume']       # observed when both are observed
    static = _static_vectors(df, ids['train'], t_obs)

    # z-scores with training-set statistics computed over observed entries.
    tr = df[df['RID'].isin(ids['train'])]
    norm = {}
    for col in dict.fromkeys(INPUT_COLUMNS + list(TARGET_COLUMNS.values())):
        m, s = float(tr[col].mean()), float(tr[col].std(ddof=0))
        norm[col] = (m, s if s > 0 else 1.0)
        df[col + '_z'] = (df[col] - m) / norm[col][1]

    sets = {name: ADNIParticipants(df, ids[name], static, t_obs) for name in ('train', 'val', 'test')}
    if verbose:
        dx = (df.sort_values('Months').groupby('RID')['DIAGNOSIS'].first().to_dict()
              if 'DIAGNOSIS' in df.columns else {})
        for name, ds in sets.items():
            c = pd.Series([dx.get(r, np.nan) for r in ds.rids]).value_counts()
            print(f"  {name:5s} {len(ds):4d} participants"
                  + (f" (baseline CN/MCI/AD {int(c.get(1.0, 0))}/{int(c.get(2.0, 0))}/{int(c.get(3.0, 0))})"
                     if dx else ''))
    return {'train': sets['train'], 'val': sets['val'], 'test': sets['test'], 'norm': norm,
            'moca_mean': norm['MOCA'][0], 'moca_std': norm['MOCA'][1], 't_obs': t_obs}
