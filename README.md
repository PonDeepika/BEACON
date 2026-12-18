# BEACON: A Biologically Constrained Continuous-Time Framework for Long-Horizon Cognition Forecasting in Alzheimer's Disease

BEACON is a biologically constrained continuous-time framework for forecasting long-term cognitive decline (MoCA) and multimodal biomarker trajectories in Alzheimer's disease from short, sparse and irregular longitudinal observations. It encodes an early observation window (the first 6 months) into a latent representation and evolves it with hierarchically coupled, stream-specific Neural ODEs that model the amyloid–tau–vascular–neurodegeneration–cognition (**ATVNC**) cascade. A directed coupling graph fixes the pathway topology, direction-aware monotonicity keeps each biomarker stream physiologically plausible, and a bounded readout keeps MoCA in [0, 30].

Training uses **offline privileged distillation**: a bidirectional BiGRU-D *teacher*, which sees each participant's full sequence, supervises a causal GRU-D *student*, which sees only the encoding window. Only the student is used at inference.


## Requirements

- Python ≥ 3.10
- PyTorch, torchdiffeq, NumPy, pandas, scikit-learn

```bash
pip install -r requirements.txt
```

Reference environment: `torch 2.11.0`, `torchdiffeq 0.2.5`, `numpy 2.4.6`, `pandas 3.1.1`, `scikit-learn 1.9.1` (Python 3.11).

## Data preparation

BEACON expects **three pre-split, analysis-ready CSV files** — `train.csv`, `val.csv`, `test.csv` — in **long format** (one row per participant visit), in one folder (`--data_dir`, default `data/`). The three files must share the same columns and be disjoint at the participant (`RID`) level.

| Column | Description |
|--------|-------------|
| `RID` | Participant identifier |
| `Months` | Visit time in months from baseline (numeric) |
| `MOCA` | Montreal Cognitive Assessment score (cognition target) |
| `CENTILOIDS` | Amyloid PET (Centiloid) |
| `PTAU` | CSF phosphorylated tau (pTau181) |
| `TOTAL_WMH` | Total white-matter-hyperintensity volume |
| brain-volume columns | `Middle_Temporal_Volume`, `Hippocampus_volume`, `VentralDC_volume`, `Lateral-Ventricle_volume`, `Precuneus_Volume`, `Cerebellum-Cortex_volume`, `Entorhinal_Volume`, `CSF_volume`, `Inferior_Temporal_Volume`, `Amygdala_volume` |
| `entry_age` | Baseline age (repeated per row) |
| `APOE4_count` | APOE genotype as ordinal risk, e2/e2 = 1 … e4/e4 = 6 (repeated per row) |
| `IntraCranialVol` | Intracranial volume (repeated per row; optional) |
| `AD_FULLWM`, `RD_FULLWM`, `FA_FULLWM`, `MD_FULLWM` | DTI white-matter integrity (optional) |
| `cmb_lobar`, `cmb_deep`, `cmb_total` | Cerebral-microbleed counts (optional) |
| `DIAGNOSIS` | Diagnosis, 1 = CN, 2 = MCI, 3 = AD (optional; only used for the printed split summary) |

Notes:

- Missing measurements should be `NaN`; 
- `Lateral-Ventricle_volume` should already combine the lateral-ventricle and ventricle volumes.
- The encoding window is every visit with `Months` ≤ 6; MoCA is forecast at the later visits.



## Usage

### Train (teacher → student distillation)

```bash
python train.py --data_dir data_path --out_dir output_path
```

This trains the BiGRU-D teacher (Phase 1), then distills the causal GRU-D student (Phase 2), and writes to `--out_dir`:


### Evaluate

```bash
python evaluate.py --data_dir data_path --ckpt ckpt_path
```

Reports the test MoCA MAE over all visits after the encoding window, overall and by months after the window (0–18, 18–36, 36–54, 54–72, >72) with participant-level bootstrap standard errors.