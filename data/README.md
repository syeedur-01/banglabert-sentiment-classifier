# data/README.md
# How to obtain the SentNoB dataset

This directory holds the raw and processed versions of the **SentNoB** dataset.
The raw files are **gitignored** — they must be downloaded locally before running any pipeline step.

---

## Dataset Information

| Property | Value |
|---|---|
| Name | SentNoB — Sentiment Analysis of Noisy Bangla Text |
| Source | [Kaggle: crypticwizard/sentnob](https://www.kaggle.com/datasets/crypticwizard/sentnob) |
| Splits | Train.csv / Val.csv / Test.csv |
| Text column | `Data` |
| Label column | `Label` (integer) |
| Label mapping | 0 = Neutral · 1 = Positive · 2 = Negative |

| Split | Rows | Neutral | Positive | Negative |
|---|---|---|---|---|
| Train | 12,575 | 2,894 (23.0%) | 5,133 (40.8%) | 4,548 (36.2%) |
| Val   |  1,567 |   354 (22.6%) |   623 (39.8%) |   590 (37.7%) |
| Test  |  1,586 |   361 (22.8%) |   654 (41.2%) |   571 (36.0%) |
| **Total** | **15,728** | | | |

---

## How to (Re-)Download

### Step 1 — Set up Kaggle credentials

1. Go to [https://www.kaggle.com/settings](https://www.kaggle.com/settings)
2. Scroll to **API** and click **"Create New Token"**
3. Save the downloaded `kaggle.json` to:
   - **Windows**: `C:\Users\<your-username>\.kaggle\kaggle.json`
   - **Linux/Mac**: `~/.kaggle/kaggle.json`

### Step 2 — Run the download script

```bash
# Activate the project environment first
conda activate banglasent

# Download (skips automatically if files already exist)
python src/data/download.py

# Force re-download even if files exist
python src/data/download.py --force
```

The script will:
- Download the dataset ZIP from Kaggle
- Extract `Train.csv`, `Val.csv`, `Test.csv` into `data/raw/`
- Remove the downloaded ZIP
- Validate that all expected files are present

---

## Important Rules

- **Never edit files in `data/raw/`** — they are the untouched originals.
  All cleaning/normalization happens in `src/preprocessing/clean.py` and writes to `data/processed/`.
- **Never commit these files to git** — they are covered by `.gitignore`.
