"""
dataset.py
==========
ADNI data loading and preprocessing pipeline.

Reads three pre-split, analysis-ready long-format CSVs (train/val/test) and
builds the model dataloaders. All normalization statistics are fit on the
TRAIN split only and applied to val/test.

Feature summary:
  - Temporal features: MOCA (index 0), CENTILOIDS (1), PTAU (2), TOTAL_WMH (3),
    then brain-volume features (index 4..end)
  - DTI features: 4-dim white matter integrity (AD, RD, FA, MD), encoding-window filtered
  - CMB features: structured 3-dim encoding from cmb_lobar/cmb_deep/cmb_total columns
  - Observation-month flags for ALL modalities injected into the static vector
  - Static dim = 2 (age, APOE4) + 4 (DTI) + 3 (CMB) + 7 (obs months) + 1 (IntraCranialVol) = 17
  - Z-score normalization computed from the TRAIN set
"""

import random
import math
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.nn.utils.rnn import pad_sequence
from sklearn.preprocessing import StandardScaler

CMB_FEATURE_DIM = 3

# ── Static dimension breakdown ────────────────────────────────────────────────
STATIC_AGE_APOE_DIM   = 2
STATIC_DTI_DIM        = 4                       # AD, RD, FA, MD
STATIC_CMB_DIM        = CMB_FEATURE_DIM         # 3 (lobar, deep, total)
STATIC_OBS_MONTH_DIM  = 7                       # dti, cmb, centiloid, ptau, wmh, morphometry, moca
# Additional scalar static: IntraCranialVol (z-scored on TRAIN)
STATIC_INTRACRANIAL_DIM = 1
STATIC_DIM_TOTAL      = (STATIC_AGE_APOE_DIM + STATIC_DTI_DIM
                          + STATIC_CMB_DIM + STATIC_OBS_MONTH_DIM
                          + STATIC_INTRACRANIAL_DIM)  # = 17

# Slices into the static vector — used by model to route features
STATIC_IDX = {
    'age':                  0,
    'apoe4':                1,
    'dti':                  slice(2, 6),
    'cmb':                  slice(6, 9),
    'dti_obs_month':        9,
    'cmb_obs_month':        10,
    'centiloid_obs_month':  11,
    'ptau_obs_month':       12,
    'wmh_obs_month':        13,
    'morphometry_obs_month':14,
    'moca_obs_month':       15,
    'intracranial_vol':     16,
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_centiloid_obs_month(df: pd.DataFrame, enc_time_cutoff_months: float = 24.0) -> dict:
    """
    For each RID, compute the latest month at which Centiloid was observed
    within the encoding window.

    Returns: dict RID -> float (-1.0 if not observed, else month 0-24)
    """
    result = {}
    for rid, grp in df.groupby('RID'):
        within = grp[grp['Months'] <= enc_time_cutoff_months]
        centiloid_rows = within[within['CENTILOIDS'].notna()] if 'CENTILOIDS' in within.columns else pd.DataFrame()
        if len(centiloid_rows) > 0:
            result[rid] = float(centiloid_rows['Months'].max())
        else:
            result[rid] = -1.0
    return result


def compute_temporal_obs_months(df: pd.DataFrame, feature_col_or_cols,
                                 enc_time_cutoff_months: float = 24.0) -> dict:
    """
    For each RID, find the last month within encoding window where the
    given feature(s) is/are observed (not NaN).

    Args:
        df: DataFrame with RID, Months, and feature columns
        feature_col_or_cols: str or list of str. If list, returns month where ANY is observed.
        enc_time_cutoff_months: encoding window cutoff

    Returns:
        dict: RID → float (-1.0 if not observed, else month 0-24)
    """
    if isinstance(feature_col_or_cols, str):
        cols = [feature_col_or_cols]
    else:
        cols = list(feature_col_or_cols)

    # Filter valid columns
    cols = [c for c in cols if c in df.columns]

    result = {}
    if not cols:
        for rid in df['RID'].unique():
            result[rid] = -1.0
        return result

    df_enc = df[df['Months'] <= enc_time_cutoff_months]

    for rid, grp in df_enc.groupby('RID'):
        has_obs = grp[cols].notna().any(axis=1)
        obs_rows = grp[has_obs]
        if len(obs_rows) > 0:
            result[rid] = float(obs_rows['Months'].max())
        else:
            result[rid] = -1.0

    # Ensure all RIDs in full df are covered
    for rid in df['RID'].unique():
        if rid not in result:
            result[rid] = -1.0

    return result


def build_dti_feature_dict_with_encoding_window(
    df: pd.DataFrame,
    dti_cols: list,
    enc_time_cutoff_months: float = 24.0
) -> tuple:
    """
    Build a dict mapping RID -> np.ndarray([4]) of DTI features.
    Only taking the LAST (most recent) DTI observation within the encoding window.

    Returns:
        tuple: (dti_dict, dti_obs_month_dict)
            dti_dict:           RID -> np.ndarray([4], dtype=float32) with DTI values or NaN
            dti_obs_month_dict: RID -> float (-1.0 if not available, else month 0-24)
    """
    dti_dict = {}
    dti_obs_month_dict = {}
    df_dti = df[['RID', 'Months'] + dti_cols].copy()

    # Filter to encoding window
    df_dti = df_dti[df_dti['Months'] <= enc_time_cutoff_months]

    # For each RID, take LAST (most recent) non-null DTI observation in encoding window
    for rid in df['RID'].unique():
        rid_data = df_dti[df_dti['RID'] == rid]
        found = False
        if len(rid_data) > 0:
            rid_data_sorted = rid_data.sort_values('Months', ascending=False)
            for idx, row in rid_data_sorted.iterrows():
                dti_vals = row[dti_cols]
                if dti_vals.notna().any():
                    dti_dict[rid] = dti_vals.values.astype(np.float32)
                    dti_obs_month_dict[rid] = float(row['Months'])
                    found = True
                    break
        if not found:
            dti_dict[rid] = np.full(len(dti_cols), np.nan, dtype=np.float32)  #made nan - so that it does not influence mean/std of train set (z-score), and model can learn to interpret it as "absent"
            dti_obs_month_dict[rid] = -1.0

    return dti_dict, dti_obs_month_dict


class ADNIPatientDataset(Dataset):
    def __init__(self, df, rids, feature_cols, static_features=None,
                 static_dim=STATIC_DIM_TOTAL):
        self.df = df[df['RID'].isin(rids)].sort_values(['RID', 'Months'])
        self.rids = rids
        self.feature_cols = feature_cols
        self.grouped = self.df.groupby('RID')
        self.static_features = static_features
        self.static_dim = static_dim

    def __len__(self):
        return len(self.rids)

    def __getitem__(self, idx):
        rid = self.rids[idx]
        patient_data = self.grouped.get_group(rid)
        times  = torch.tensor(patient_data['Months'].values, dtype=torch.float32)
        values = torch.tensor(patient_data[self.feature_cols].values, dtype=torch.float32)
        mask   = ~torch.isnan(values)

        if self.static_features is not None:
            static = torch.tensor(self.static_features[rid], dtype=torch.float32)
        else:
            static = torch.zeros(self.static_dim, dtype=torch.float32)

        return times, values, mask.float(), static


class BalancedExtrapolationBatchSampler(Sampler):
    """
    Ensures at least `min_extrap_ratio` of each batch comes from patients
    that have >= `min_extrap_moca_points` valid MOCA values after the encoding cutoff.
    """

    def __init__(self, dataset, batch_size, min_extrap_ratio=0.5,
                 min_extrap_moca_points=1, enc_time_cutoff=0.24,
                 drop_last=False, seed=42):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.min_extrap_ratio = float(min_extrap_ratio)
        self.min_extrap_moca_points = int(min_extrap_moca_points)
        self.enc_time_cutoff = float(enc_time_cutoff)
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        self.pos_indices, self.neg_indices = self._split_indices_by_extrapolation()

        n = len(dataset)
        self.n_batches = (n // self.batch_size if drop_last
                          else math.ceil(n / self.batch_size))

        desired_pos = int(math.ceil(self.batch_size * self.min_extrap_ratio))
        self.pos_per_batch = min(desired_pos, self.batch_size) if self.pos_indices else 0
        self.neg_per_batch = self.batch_size - self.pos_per_batch

        if self.pos_indices and len(self.pos_indices) < self.pos_per_batch:
            print(f"[Sampler Warning] Only {len(self.pos_indices)} "
                  f"extrapolation-capable patients.")

    def _get_enc_end(self, times, values, moca_idx=0):
        within = torch.where(times <= self.enc_time_cutoff)[0]
        if within.numel() > 0:
            enc_end = within[-1].item() + 1
            if (~torch.isnan(values[:enc_end, moca_idx])).any():
                return enc_end
        valid = torch.where(~torch.isnan(values[:, moca_idx]))[0]
        return valid[0].item() + 1 if valid.numel() > 0 else values.size(0)

    def _has_extrapolation_moca(self, rid):
        pdata   = self.dataset.grouped.get_group(rid)
        times   = torch.tensor(pdata['Months'].values, dtype=torch.float32)
        values  = torch.tensor(pdata[self.dataset.feature_cols].values,
                               dtype=torch.float32)
        L       = values.size(0)
        enc_end = min(self._get_enc_end(times[:L], values[:L]), L)
        if enc_end >= L:
            return False
        future = values[enc_end:L, 0]
        return int((~torch.isnan(future)).sum()) >= self.min_extrap_moca_points

    def _split_indices_by_extrapolation(self):
        pos, neg = [], []
        for idx, rid in enumerate(self.dataset.rids):
            (pos if self._has_extrapolation_moca(rid) else neg).append(idx)
        print(f"Train sampler: extrap-capable={len(pos)}, interp-only={len(neg)}")
        return pos, neg

    def __len__(self):
        return self.n_batches

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _draw(self, pool, n, rng):
        if n <= 0 or not pool:
            return []
        return (rng.sample(pool, n) if len(pool) >= n
                else [rng.choice(pool) for _ in range(n)])

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        for _ in range(self.n_batches):
            batch = self._draw(self.pos_indices, self.pos_per_batch, rng)
            batch += self._draw(self.neg_indices, self.neg_per_batch, rng)
            if len(batch) < self.batch_size:
                pool = self.pos_indices or self.neg_indices
                batch += self._draw(pool, self.batch_size - len(batch), rng)
            rng.shuffle(batch)
            if self.drop_last and len(batch) < self.batch_size:
                continue
            yield batch


def collate_fn(batch):
    times, values, masks, statics = zip(*batch)
    lengths        = torch.tensor([len(t) for t in times])
    times_padded   = pad_sequence(times,  batch_first=True, padding_value=0)
    values_padded  = pad_sequence(values, batch_first=True, padding_value=np.nan)
    mask_padded    = pad_sequence(masks,  batch_first=True, padding_value=0)
    statics_stacked = torch.stack(statics, dim=0)
    return times_padded, values_padded, mask_padded, lengths, statics_stacked


def load_data(
    train_csv,
    val_csv,
    test_csv,
    batch_size=16,
    selected_features=None,
    enforce_train_extrap_balance=True,
    min_extrap_ratio=0.5,
    min_extrap_moca_points=1,
    enc_time_cutoff=0.24,
    return_obs_month_stats=False,
):
    """
    Load pre-split, analysis-ready ADNI CSVs and build the model dataloaders.

    Each CSV is long-format (one row per patient-visit) and the three files must
    share the same columns:
        RID              patient identifier
        Months           visit time in months from baseline (numeric)
        MOCA, CENTILOIDS, PTAU, TOTAL_WMH, <brain-volume columns>
                         temporal features (0 or NaN encodes "not measured")
        entry_age        baseline age (repeated per row)
        APOE4_count      APOE4 allele count / ordinal risk (repeated per row)
        IntraCranialVol  intracranial volume (repeated per row; optional)
        AD_FULLWM, RD_FULLWM, FA_FULLWM, MD_FULLWM   DTI (optional)
        cmb_lobar, cmb_deep, cmb_total               CMB counts (optional)

    All normalization statistics (temporal scaler, static z-scores, and
    observation-month z-scores) are fit on the TRAIN split only.

    Args:
        train_csv, val_csv, test_csv: paths to the three split CSVs
        batch_size:        DataLoader batch size
        selected_features: temporal feature columns to use. Their order defines
                           the model input layout (MOCA, CENTILOIDS, PTAU,
                           TOTAL_WMH first, then brain-volume columns).
        enforce_train_extrap_balance: use BalancedExtrapolationBatchSampler
        min_extrap_ratio:  min fraction of each batch with future MOCA
        min_extrap_moca_points: min future MOCA points to count as extrap-capable
        enc_time_cutoff:   encoding window cutoff in months/100 units (0.24 = 24mo)

    Returns:
        train_loader, val_loader, test_loader,
        feature_cols, scaler, static_dim, feature_idx, STATIC_IDX
    """
    set_seed(42)

    # ── Load pre-split long-format CSVs ───────────────────────────────────────
    split_paths = {'train': train_csv, 'val': val_csv, 'test': test_csv}
    frames, split_rids = [], {}
    for split_name, path in split_paths.items():
        split_df = pd.read_csv(path)
        split_df['__split'] = split_name
        frames.append(split_df)
        split_rids[split_name] = split_df['RID'].unique().tolist()
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=['Months'])
    df = df.drop_duplicates(subset=['RID', 'Months'], keep='first')

    train_ids = list(split_rids['train'])
    val_ids   = list(split_rids['val'])
    test_ids  = list(split_rids['test'])

    # Splits must be disjoint at the patient level.
    overlap = ((set(train_ids) & set(val_ids))
               | (set(train_ids) & set(test_ids))
               | (set(val_ids) & set(test_ids)))
    if overlap:
        raise ValueError(f"Train/val/test splits share {len(overlap)} RID(s), "
                         f"e.g. {sorted(overlap)[:10]}")

    print(f"Splits — Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")

    # ── Feature selection ─────────────────────────────────────────────────────
    if selected_features is not None:
        feature_cols = [c for c in selected_features if c in df.columns]
    else:
        feature_cols = [c for c in ['MOCA', 'CENTILOIDS', 'PTAU', 'TOTAL_WMH']
                        if c in df.columns]
    # Brain-volume 0s encode "not measured" -> treat as missing so they do not
    # pollute the per-patient anchor, the aux/shape losses, or the MSE.
    _core_feats = {'MOCA', 'CENTILOIDS', 'PTAU', 'TOTAL_WMH'}
    _vol_sel = [c for c in feature_cols if c not in _core_feats]
    if _vol_sel:
        df[_vol_sel] = df[_vol_sel].replace(0, np.nan)
    feature_cols = [c for c in feature_cols
                    if c in df.columns
                    and pd.api.types.is_numeric_dtype(df[c])
                    and not df[c].isna().all()]

    # ── Static features ───────────────────────────────────────────────────────
    base_static_cols = ['entry_age', 'APOE4_count']
    if 'IntraCranialVol' in df.columns:
        base_static_cols.append('IntraCranialVol')
    static_df = (df.drop_duplicates('RID')
                   .set_index('RID')[base_static_cols].copy())

    train_static = static_df[static_df.index.isin(train_ids)]
    age_mean   = train_static['entry_age'].mean()
    apoe4_mean = train_static['APOE4_count'].mean()
    age_std    = train_static['entry_age'].std()
    apoe4_std  = train_static['APOE4_count'].std()
    # IntraCranialVol statistics (if present)
    if 'IntraCranialVol' in static_df.columns:
        intracranial_mean = float(train_static['IntraCranialVol'].mean())
        intracranial_std = float(train_static['IntraCranialVol'].std())
        if intracranial_std == 0 or np.isnan(intracranial_std):
            intracranial_std = 1.0
    else:
        intracranial_mean = 0.0
        intracranial_std = 1.0

    static_df['entry_age']   = static_df['entry_age'].fillna(age_mean)
    static_df['APOE4_count'] = static_df['APOE4_count'].fillna(apoe4_mean)
    static_df['age_norm']    = ((static_df['entry_age'] - age_mean)
                                 / (age_std + 1e-8))
    static_df['apoe4_norm']  = ((static_df['APOE4_count'] - apoe4_mean)
                                 / (apoe4_std + 1e-8))
    if 'IntraCranialVol' in static_df.columns:
        static_df['IntraCranialVol'] = static_df['IntraCranialVol'].fillna(intracranial_mean)
        static_df['intracranial_norm'] = ((static_df['IntraCranialVol'] - intracranial_mean)
                                          / (intracranial_std + 1e-8))
    else:
        static_df['intracranial_norm'] = 0.0

    # ── Encoding window cutoff ────────────────────────────────────────────────
    enc_cutoff_months = enc_time_cutoff * 100.0

    # ── CMB features (3-dim) + obs_month ──────────────────────────────────────
    cmb_cols = [c for c in ['cmb_lobar', 'cmb_deep', 'cmb_total'] if c in df.columns]
    cmb_dict = {}
    cmb_obs_month_dict = {}
    if len(cmb_cols) == CMB_FEATURE_DIM:
        for rid, grp in df.groupby('RID'):
            vals = grp[cmb_cols].to_numpy(dtype=np.float32)
            if np.isnan(vals).all():
                continue
            counts = np.nan_to_num(np.nanmax(vals, axis=0), nan=0.0)
            cmb_dict[rid] = np.log1p(counts).astype(np.float32)
        cmb_obs_month_dict = compute_temporal_obs_months(df, cmb_cols, enc_cutoff_months)
        print(f"CMB data loaded: {len(cmb_dict)} RIDs")
    else:
        print("CMB columns (cmb_lobar/cmb_deep/cmb_total) not found — using zero vectors")

    # ── DTI features (4-dim) + obs_month ──────────────────────────────────────
    dti_cols = ['AD_FULLWM', 'RD_FULLWM', 'FA_FULLWM', 'MD_FULLWM']
    dti_cols = [col for col in dti_cols if col in df.columns]
    if dti_cols:
        dti_dict, dti_obs_month_dict = build_dti_feature_dict_with_encoding_window(
            df, dti_cols, enc_time_cutoff_months=enc_cutoff_months)
        print(f"DTI data loaded with encoding window filtering: {len(dti_dict)} RIDs")
    else:
        dti_dict = {}
        dti_obs_month_dict = {}
        dti_cols = []
        print("DTI columns not found in dataframe")

    # ── Temporal obs_months (centiloid, ptau, wmh, morphometry, moca) ─────────
    centiloid_obs_month_dict = compute_centiloid_obs_month(df, enc_cutoff_months)
    ptau_obs_month_dict = compute_temporal_obs_months(df, 'PTAU', enc_cutoff_months)
    wmh_obs_month_dict = compute_temporal_obs_months(df, 'TOTAL_WMH', enc_cutoff_months)

    # Morphometry: any brain volume feature observed
    core_feats_set = {'MOCA', 'CENTILOIDS', 'PTAU', 'TOTAL_WMH'}
    vol_cols_for_obs = [c for c in feature_cols if c not in core_feats_set]
    morphometry_obs_month_dict = compute_temporal_obs_months(df, vol_cols_for_obs, enc_cutoff_months)

    moca_obs_month_dict = compute_temporal_obs_months(df, 'MOCA', enc_cutoff_months)

    # ── Z-score statistics: CMB (3-dim) on TRAIN set ─────────────────────────
    train_cmb_feats = [cmb_dict[rid] for rid in train_ids if rid in cmb_dict]
    if train_cmb_feats:
        train_cmb_array = np.array(train_cmb_feats)  # [N_train, 3]
        cmb_mean = train_cmb_array.mean(axis=0)       # [3]
        cmb_std = train_cmb_array.std(axis=0)          # [3]
        cmb_std[cmb_std == 0] = 1.0
    else:
        cmb_mean = np.zeros(CMB_FEATURE_DIM, dtype=np.float32)
        cmb_std = np.ones(CMB_FEATURE_DIM, dtype=np.float32)

    # ── Z-score statistics: DTI (4-dim) on TRAIN set ─────────────────────────
    # Collect only non-NaN DTI features from train set
    train_dti_feats = []
    for rid in train_ids:
        if rid in dti_dict:
            feat = dti_dict[rid]
            if np.any(~np.isnan(feat)):
                train_dti_feats.append(feat)

    if train_dti_feats:
        train_dti_array = np.array(train_dti_feats)  # [N_train, 4]
        dti_mean = np.nanmean(train_dti_array, axis=0)
        dti_std = np.nanstd(train_dti_array, axis=0)
        dti_std[dti_std == 0] = 1.0
    else:
        dti_mean = np.zeros(len(dti_cols) if dti_cols else 4, dtype=np.float32)
        dti_std = np.ones(len(dti_cols) if dti_cols else 4, dtype=np.float32)

 
    obs_month_names = ['dti_obs', 'cmb_obs', 'centiloid_obs', 'ptau_obs',
                       'wmh_obs', 'morphometry_obs', 'moca_obs']
    obs_month_dicts = [dti_obs_month_dict, cmb_obs_month_dict,
                       centiloid_obs_month_dict, ptau_obs_month_dict,
                       wmh_obs_month_dict, morphometry_obs_month_dict,
                       moca_obs_month_dict]

    MISSING_OBS_SENTINEL = -1.0
    MISSING_Z = -3.0       
    OBS_STD_FLOOR = 3.0    
    OBS_Z_CLIP = 1.5      

    obs_month_means = np.zeros(7, dtype=np.float32)
    obs_month_stds = np.ones(7, dtype=np.float32)

    for i, d in enumerate(obs_month_dicts):
        train_vals = np.array([d.get(rid, MISSING_OBS_SENTINEL)
                               for rid in train_ids], dtype=np.float32)
        observed = train_vals[train_vals >= 0.0]

        if observed.size > 0:
            obs_month_means[i] = float(np.mean(observed))
            obs_month_stds[i] = float(max(np.std(observed), OBS_STD_FLOOR))
        else:
            # Fully missing channel: keep neutral observed normalization,
            # while missing values are represented by MISSING_Z token below.
            obs_month_means[i] = 12.0
            obs_month_stds[i] = 6.0

    print(f"CMB normalization (TRAIN): mean={cmb_mean}, std={cmb_std}")
    print(f"DTI normalization (TRAIN): mean={dti_mean}, std={dti_std}")
    print(f"Obs month normalization (TRAIN): means={obs_month_means}, stds={obs_month_stds}")

    # ── Print statistics ──────────────────────────────────────────────────────
    print_adni_stats(df, train_ids, val_ids, test_ids,
                     cmb_dict=cmb_dict, dti_dict=dti_dict,
                     enc_time_cutoff=enc_cutoff_months)

    # ── Assemble full static vector per patient [16-dim] ──────────────────────
    static_features = {}
    for rid in static_df.index:
        age_apoe = np.array([static_df.loc[rid, 'age_norm'],
                              static_df.loc[rid, 'apoe4_norm']], dtype=np.float32)

        # ── DTI features (4-dim): z-score, absent → 0 in z-space ─────────────
        dti_feat = dti_dict.get(rid, np.full(4, np.nan, dtype=np.float32))
        dti_is_present = np.any(~np.isnan(dti_feat))

        if dti_is_present:
            # Z-score non-NaN values; replace remaining NaN with 0 in z-space
            dti_feat_norm = np.where(
                np.isnan(dti_feat),
                0.0,
                (dti_feat - dti_mean) / (dti_std + 1e-8)
            ).astype(np.float32)
        else:
            # Absent: zero in z-score space (= population mean)
            dti_feat_norm = np.zeros(4, dtype=np.float32)

        # ── CMB features (3-dim): z-score, absent → 0 in z-space ─────────────
        if rid in cmb_dict:
            cmb_feat = cmb_dict[rid]
            cmb_feat_norm = ((cmb_feat - cmb_mean) / (cmb_std + 1e-8)).astype(np.float32)
        else:
            # Absent: zero in z-score space (= population mean)
            cmb_feat_norm = np.zeros(CMB_FEATURE_DIM, dtype=np.float32)

        # ── Observation months (7-dim): raw → z-scored with explicit missing token ─
        raw_obs_months = np.array([
            dti_obs_month_dict.get(rid, MISSING_OBS_SENTINEL),
            cmb_obs_month_dict.get(rid, MISSING_OBS_SENTINEL),
            centiloid_obs_month_dict.get(rid, MISSING_OBS_SENTINEL),
            ptau_obs_month_dict.get(rid, MISSING_OBS_SENTINEL),
            wmh_obs_month_dict.get(rid, MISSING_OBS_SENTINEL),
            morphometry_obs_month_dict.get(rid, MISSING_OBS_SENTINEL),
            moca_obs_month_dict.get(rid, MISSING_OBS_SENTINEL),
        ], dtype=np.float32)

        obs_months_norm = np.full_like(raw_obs_months, MISSING_Z, dtype=np.float32)
        observed_mask = raw_obs_months >= 0.0
        if observed_mask.any():
            z_obs = ((raw_obs_months[observed_mask] - obs_month_means[observed_mask])
                     / (obs_month_stds[observed_mask] + 1e-8))
            obs_months_norm[observed_mask] = np.clip(z_obs, -OBS_Z_CLIP, OBS_Z_CLIP)

        # intracranial scalar (z-scored) appended at the end (index 16)
        intracranial_val = static_df.loc[rid, 'intracranial_norm'] if 'intracranial_norm' in static_df.columns else 0.0

        static_features[rid] = np.concatenate([
            age_apoe,         # [0:2]
            dti_feat_norm,    # [2:6] (z-scored, zeros when absent)
            cmb_feat_norm,    # [6:9] (z-scored, zeros when absent)
            obs_months_norm,  # [9:16] (all z-scored)
            np.array([intracranial_val], dtype=np.float32),  # [16]
        ])

    static_dim = STATIC_DIM_TOTAL
    print(f"\nStatic features: {static_dim}-dim per patient")
    print(f"  [0]     age (mu={age_mean:.1f}, sigma={age_std:.1f})")
    print(f"  [1]     APOE4 ordinal (mu={apoe4_mean:.3f}, sigma={apoe4_std:.3f})")
    print(f"  [2:6]   DTI (4-dim: AD, RD, FA, MD → z-scored, 0 when absent)")
    print(f"  [6:9]   CMB (3-dim: lobar, deep, total → z-scored, 0 when absent)")
    print(f"  [9]     dti_obs_month (z-scored to [-10, +1.5], raw -1 if not observed)")
    print(f"  [10]    cmb_obs_month (z-scored to [-10, +1.5], raw -1 if not observed)")
    print(f"  [11]    centiloid_obs_month (z-scored to [-10, +1.5], raw -1 if not observed)")
    print(f"  [12]    ptau_obs_month (z-scored to [-10, +1.5], raw -1 if not observed)")
    print(f"  [13]    wmh_obs_month (z-scored to [-10, +1.5], raw -1 if not observed)")
    print(f"  [14]    morphometry_obs_month (z-scored to [-10, +1.5], raw -1 if not observed)")
    print(f"  [15]    moca_obs_month (z-scored to [-10, +1.5], raw -1 if not observed)")
    if 'IntraCranialVol' in static_df.columns:
        print(f"  [16]    IntraCranialVol (z-scored on TRAIN: mu={intracranial_mean:.3f}, sigma={intracranial_std:.3f})")
    else:
        print(f"  [16]    IntraCranialVol (NOT PRESENT in dataframe — filled with 0)")

    # ── Scale temporal features ───────────────────────────────────────────────
    train_df      = df[df['RID'].isin(train_ids)]
    scaler        = StandardScaler()
    numeric_train = train_df[feature_cols].apply(pd.to_numeric, errors='coerce')
    scaler.fit(numeric_train.fillna(numeric_train.mean()))

    df_scaled               = df.copy()
    df_scaled[feature_cols]  = scaler.transform(df[feature_cols])
    df_scaled['Months']      = df_scaled['Months'] / 100.0

    # ── Feature index map for auxiliary partition losses ──────────────────────
    moca_idx      = feature_cols.index('MOCA')       if 'MOCA'        in feature_cols else 0
    centiloid_idx = feature_cols.index('CENTILOIDS')  if 'CENTILOIDS'  in feature_cols else 1
    ptau_idx      = feature_cols.index('PTAU')        if 'PTAU'        in feature_cols else -1
    wmh_idx       = feature_cols.index('TOTAL_WMH')   if 'TOTAL_WMH'   in feature_cols else -1

    core_feats   = {'MOCA', 'CENTILOIDS', 'PTAU', 'TOTAL_WMH'}
    vol_cols     = [c for c in feature_cols if c not in core_feats]
    volume_start = len(feature_cols) - len(vol_cols)
    volume_end   = len(feature_cols)

    feature_idx = {
        'moca':         moca_idx,
        'centiloid':    centiloid_idx,
        'ptau':         ptau_idx,
        'wmh':          wmh_idx,
        'volume_start': volume_start,
        'volume_end':   volume_end,
    }

    g = torch.Generator()
    g.manual_seed(42)

    train_dataset = ADNIPatientDataset(
        df_scaled, train_ids, feature_cols,
        static_features=static_features, static_dim=static_dim
    )

    if enforce_train_extrap_balance:
        sampler = BalancedExtrapolationBatchSampler(
            train_dataset, batch_size=batch_size,
            min_extrap_ratio=min_extrap_ratio,
            min_extrap_moca_points=min_extrap_moca_points,
            enc_time_cutoff=enc_time_cutoff,
            drop_last=False, seed=42,
        )
        train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=4,
            pin_memory=True,
            persistent_workers=True,
            collate_fn=collate_fn,
            multiprocessing_context="spawn"
        )

    else:
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=4,
            collate_fn=collate_fn, generator=g)

    def make_loader(ids):
        return DataLoader(
            ADNIPatientDataset(df_scaled, ids, feature_cols,
                               static_features=static_features,
                               static_dim=static_dim),
            batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    base_return = (train_loader, make_loader(val_ids), make_loader(test_ids),
                   feature_cols, scaler, static_dim, feature_idx, STATIC_IDX)
    if return_obs_month_stats:
        obs_stats = {
            'means':     obs_month_means,   # float32 [7]: dti,cmb,centiloid,ptau,wmh,morph,moca
            'stds':      obs_month_stds,    # float32 [7]
            'missing_z': MISSING_Z,         # scalar sentinel in z-space for absent features
        }
        return base_return + (obs_stats,)
    return base_return


def print_cmb_stats_in_encoding_window(cmb_dict, ids, set_name, enc_time_cutoff=0.24):
    """Print CMB statistics for a set of RIDs."""
    has_cmb = sum(1 for rid in ids if rid in cmb_dict)
    if has_cmb == 0:
        print(f"  {set_name}: CMB data: NO PATIENTS IN COHORT")
        return
    print(f"  {set_name}: cmb_observed={has_cmb}")


def print_dti_stats_in_encoding_window(dti_dict, ids, set_name, enc_time_cutoff=24.0):
    """Print DTI statistics for a set of RIDs."""
    has_dti = sum(1 for rid in ids if rid in dti_dict and np.any(~np.isnan(dti_dict[rid])))
    if has_dti == 0:
        print(f"  {set_name}: dti_observed=0")
        return
    print(f"  {set_name}: dti_observed={has_dti}")


def print_adni_stats(df, train_ids, val_ids, test_ids, cmb_dict=None, dti_dict=None, enc_time_cutoff=0.24):
    has_diag = 'DIAGNOSIS' in df.columns
    latest_diag = (df.sort_values('Months').groupby('RID')['DIAGNOSIS'].first()
                   if has_diag else None)
    moca_counts = df.groupby("RID")["MOCA"].count()

    # Encoding window stats
    enc_cutoff_months = enc_time_cutoff * 100.0 if enc_time_cutoff < 1 else enc_time_cutoff
    df_enc = df[df['Months'] <= enc_cutoff_months]
    moca_enc_counts = df_enc.groupby('RID')['MOCA'].count()
    centiloid_enc_counts = df_enc.groupby('RID')['CENTILOIDS'].count()

    def summarize(ids, name):
        sub_moca = moca_counts[moca_counts.index.isin(ids)]
        le3 = (sub_moca <= 3).sum()
        gt3 = (sub_moca > 3).sum()
        gt7 = (sub_moca > 7).sum()
        if has_diag:
            sub_diag = latest_diag[latest_diag.index.isin(ids)]
            h   = (sub_diag == 1.0).sum()
            mci = (sub_diag == 2.0).sum()
            ad  = (sub_diag == 3.0).sum()
            print(f"\n{name} Set: Healthy={h}, MCI={mci}, AD={ad}")
        else:
            print(f"\n{name} Set: n={len(ids)}")
        print(f"  MOCA visits (all): <=3={le3}, >3={gt3}, >7={gt7}")

        # Encoding window stats
        sub_moca_enc = moca_enc_counts[moca_enc_counts.index.isin(ids)]
        sub_cent_enc = centiloid_enc_counts[centiloid_enc_counts.index.isin(ids)]

        moca_1 = (sub_moca_enc == 1).sum()
        moca_2 = (sub_moca_enc == 2).sum()
        moca_ge3 = (sub_moca_enc >= 3).sum()
        moca_0 = len(ids) - len(sub_moca_enc)

        cent_0 = (sub_cent_enc == 0).sum()
        cent_1 = (sub_cent_enc == 1).sum()
        cent_ge2 = (sub_cent_enc >= 2).sum()

        print(f"  MOCA in enc.win [0-{enc_cutoff_months:.0f}mo]: 0={moca_0}, 1={moca_1}, 2={moca_2}, >=3={moca_ge3}")
        print(f"  CENTILOID in enc.win: 0={cent_0}, 1={cent_1}, >=2={cent_ge2}")

    print("\nADNI Dataset Split Statistics")
    for ids, name in [(train_ids, "TRAIN"), (val_ids, "VAL"), (test_ids, "TEST")]:
        summarize(ids, name)

    # Print CMB statistics in encoding window if available
    if cmb_dict:
        print("\nCMB Statistics in Encoding Window:")
        for ids, name in [(train_ids, "TRAIN"), (val_ids, "VAL"), (test_ids, "TEST")]:
            print_cmb_stats_in_encoding_window(cmb_dict, ids, name, enc_time_cutoff)

    # Print DTI statistics in encoding window if available
    if dti_dict:
        print("\nDTI Statistics in Encoding Window:")
        for ids, name in [(train_ids, "TRAIN"), (val_ids, "VAL"), (test_ids, "TEST")]:
            print_dti_stats_in_encoding_window(dti_dict, ids, name, enc_time_cutoff)
    print()


if __name__ == "__main__":
    set_seed(42)

    top_volumes = [
        'Middle_Temporal_Volume', 'Hippocampus_volume', 'VentralDC_volume',
        'Lateral-Ventricle_volume', 'Precuneus_Volume',
        'Cerebellum-Cortex_volume', 'Entorhinal_Volume',
        'CSF_volume', 'Inferior_Temporal_Volume', 'Amygdala_volume'
    ]
    selected = ['MOCA', 'CENTILOIDS', 'PTAU', 'TOTAL_WMH'] + top_volumes

    (train_loader, val_loader, test_loader,
     feature_cols, scaler, static_dim,
     feature_idx, static_idx) = load_data(
        'train.csv', 'val.csv', 'test.csv',
        batch_size=16,
        selected_features=selected,
    )

    print(f"\nInput dim: {len(feature_cols)} | Static dim: {static_dim}")
    print(f"Feature cols: {feature_cols}")
    print(f"Feature idx: {feature_idx}")
    batch = next(iter(train_loader))
    times, values, masks, lengths, statics = batch
    print(f"Times: {times.shape}, Values: {values.shape}, "
          f"Masks: {masks.shape}, Statics: {statics.shape}")