# BEACON: A Biologically Constrained Continuous-Time Framework for Long-Horizon Cognition Forecasting in Alzheimer's Disease

BEACON is a biologically constrained continuous-time framework for forecasting long-term cognitive decline and multimodal biomarker trajectories in Alzheimer's disease from short, sparse, and irregular longitudinal observations. It encodes an early observation window (default: the first 24 months) into a latent representation and evolves it using hierarchical stream-specific Neural ODEs that model the amyloid–tau–vascular–neurodegeneration–cognition (**ATVNC**) cascade. Biological monotonicity and causal hierarchy constraints ensure physiologically plausible disease progression, while an offline teacher–student distillation strategy transfers future-aware supervision from a bidirectional teacher to a deployable causal model.

Training uses **offline privileged distillation**: a bidirectional BiGRU-D *teacher*, which sees the full sequence, supervises a causal GRU-D *student*, which sees only the encoding window. The deployable student therefore inherits future-aware latent dynamics while strictly restricted to the observation window at inference.


## Requirements

- Python ≥ 3.9
- PyTorch, torchdiffeq, NumPy, pandas, scikit-learn, tqdm

```bash
pip install torch torchdiffeq numpy pandas scikit-learn tqdm
```

Reference environment: `torch 2.2.0`, `torchdiffeq 0.2.5`, `numpy 1.26.4`,
`pandas 2.2.3`, `scikit-learn 1.3.2`, `tqdm 4.66.4` (Python 3.12).

## Data preparation

BEACON expects **three pre-split, analysis-ready CSV files** — `train.csv`,
`val.csv`, `test.csv` — in **long format** (one row per patient-visit). The
three files must share the same columns and be disjoint at the patient (`RID`)
level.

| Column | Description |
|--------|-------------|
| `RID` | Patient identifier |
| `Months` | Visit time in months from baseline (numeric) |
| `MOCA` | Montreal Cognitive Assessment score (cognition target) |
| `CENTILOIDS` | Amyloid PET (Centiloid) |
| `PTAU` | Phosphorylated tau |
| `TOTAL_WMH` | Total white-matter-hyperintensity volume |
| brain-volume columns | e.g. `Hippocampus_volume`, `Lateral-Ventricle_volume`, `CSF_volume`, … |
| `entry_age` | Baseline age (repeated per row) |
| `APOE4_count` | APOE4 allele count / ordinal risk (repeated per row) |
| `IntraCranialVol` | Intracranial volume (repeated per row) |
| `AD_FULLWM`, `RD_FULLWM`, `FA_FULLWM`, `MD_FULLWM` | DTI white-matter integrity (optional) |
| `cmb_lobar`, `cmb_deep`, `cmb_total` | Cerebral-microbleed counts (optional) |

Notes:

- Missing measurements should be `NaN`; 
- `Lateral-Ventricle_volume` should already combine the lateral-ventricle and ventricle volumes.
- All normalization (temporal scaler, static z-scores, observation-month z-scores) is fit on `train.csv` **only** and applied to val/test.
- For CMB, populate the `cmb_*` columns on the visit row(s) where the scan was acquired so that the observation-month feature reflects the true scan timing.


## Usage

### Train (teacher → student distillation)

```bash
python train_distill.py
```

This trains the BiGRU-D teacher (Phase 1), then distills the causal GRU-D student (Phase 2), and writes `best_teacher.pth` and `best_student.pth` to the `checkpoints/` directory.

- `best_teacher.pth` — best BiGRU-D teacher checkpoint (Phase 1).
- `best_student.pth` — best GRU-D student checkpoint (Phase 2; the final deployable model).