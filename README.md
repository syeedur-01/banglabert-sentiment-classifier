# SentNoB BanglaBERT — Sentiment Analysis of Noisy Bangla Social Media Text

Fine-tuning [BanglaBERT](https://huggingface.co/csebuetnlp/banglabert) (`csebuetnlp/banglabert`) for 3-class sentiment classification on the [SentNoB](https://www.kaggle.com/datasets/crypticwizard/sentnob) dataset — noisy, informal Bangla social media text collected from Facebook and YouTube comments.

**Labels:** `0 = Neutral` · `1 = Positive` · `2 = Negative`

---

## Results

Evaluated on the held-out **test set (1,586 samples)** — never seen during training.

| Metric | Score |
|---|---|
| Accuracy | 75.16% |
| **Macro F1** (primary) | **72.20%** |
| Weighted F1 | 75.02% |

**Per-class breakdown:**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Neutral | 0.5565 | 0.5319 | 0.5439 | 361 |
| Positive | 0.8280 | 0.7951 | 0.8112 | 654 |
| Negative | 0.7830 | 0.8406 | 0.8108 | 571 |

**Training summary:**

| Setting | Value |
|---|---|
| Base model | `csebuetnlp/banglabert` (ELECTRA, 110M params) |
| Epochs | 5 |
| Batch size | 16 |
| Learning rate | 2e-5 (linear warmup 10%) |
| Max seq length | 128 tokens |
| fp16 | Enabled (RTX 4060) |
| Training time | ~8.9 minutes |
| Val macro-F1 | 74.17% |

**Error analysis (Phase 9):**
- Neutral is the hardest class (recall 53.2%); errors split ~50/50 toward Positive and Negative — the model struggles with the *absence* of polarity, not a directional bias
- 86% of all errors fall in the "other/ambiguous" category — genuine boundary cases a human annotator might also disagree on

---

## Project Structure

```
sentnob-banglabert/
├── data/
│   ├── raw/                  ← SentNoB CSVs (gitignored — see data/README.md)
│   ├── processed/            ← Cleaned outputs from preprocessing
│   └── README.md             ← Download instructions & dataset statistics
├── src/
│   ├── data/
│   │   ├── download.py       ← Kaggle download + integrity check
│   │   └── loader.py         ← load_split(), load_all_splits(), LABEL_MAP
│   ├── eda/
│   │   └── analysis.py       ← Full EDA suite (class dist, length, noise, samples)
│   ├── preprocessing/
│   │   └── clean.py          ← clean_text(), preprocess_all() → data/processed/
│   ├── tokenization/
│   │   └── tokenizer.py      ← load_tokenizer(), tokenize_dataset() → DatasetDict
│   ├── model/
│   │   ├── build.py          ← load_model(), load_model_from_checkpoint()
│   │   └── train.py          ← Fine-tuning loop (HF Trainer + early stopping)
│   ├── evaluation/
│   │   ├── evaluate.py       ← Test-set metrics, confusion matrix, classification report
│   │   └── error_analysis.py ← Misclassification analysis, Neutral skew report
│   ├── inference/            ← predict.py (Phase 10)
│   └── utils/
│       └── common.py         ← Logging, config loading, set_seed(), get_device()
├── notebooks/
│   └── 01_eda.ipynb          ← Interactive EDA (calls src/eda/analysis.py)
├── models/
│   └── best_model/           ← Fine-tuned checkpoint (gitignored)
├── results/
│   ├── eda_class_distribution.png
│   ├── eda_length_distribution.png
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   ├── test_metrics.json
│   ├── misclassifications.csv
│   ├── error_analysis_neutral.txt
│   └── training_log.json
├── tests/                    ← Automated tests (Phase 11)
├── configs/
│   └── config.yaml           ← Paths, label mapping, hyperparameters
├── plan.md                   ← Master 12-phase implementation blueprint
└── README.md                 ← This file
```

---

## Setup

### 1. Prerequisites

- [Anaconda](https://www.anaconda.com/) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- NVIDIA GPU strongly recommended (tested on RTX 4060 Laptop, CUDA 12.4); CPU fallback works but training is slow

### 2. Create and activate the environment

```bash
conda create -n banglasent python=3.10 -y
conda activate banglasent
```

### 3. Install dependencies

You can install all requirements at once using the `requirements.txt` file:

```bash
# Install PyTorch with CUDA 12.4 support (recommended for GPUs)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install the rest of the dependencies
pip install -r requirements.txt

# Register the kernel for Jupyter notebooks
python -m ipykernel install --user --name banglasent --display-name "Python (banglasent)"
```

> **Note:** The `normalizer` package on PyPI is unrelated to `csebuetnlp/normalizer`. The `requirements.txt` correctly installs it directly from the GitHub repository.

### 4. Download the dataset

```bash
# Configure Kaggle credentials first — see data/README.md for instructions
python src/data/download.py
```

---

## Usage

### Verify environment

```bash
python src/utils/common.py
```

### Run EDA

```bash
python src/eda/analysis.py
# Plots saved to results/
```

### Run preprocessing

```bash
python src/preprocessing/clean.py
# Outputs saved to data/processed/
```

### Train

```bash
python src/model/train.py
# Default: 5 epochs, batch=16, lr=2e-5, fp16
# Best checkpoint saved to models/best_model/

# With custom hyperparameters:
python src/model/train.py --epochs 3 --batch-size 8 --lr 3e-5
```

### Evaluate on test set

```bash
python src/evaluation/evaluate.py
# Outputs: results/test_metrics.json, confusion_matrix.png, classification_report.txt
```

### Error analysis

```bash
python src/evaluation/error_analysis.py
# Outputs: results/misclassifications.csv, error_analysis_neutral.txt
```

### Open the EDA notebook

```bash
jupyter lab notebooks/01_eda.ipynb
```

### Run inference (Phase 10)

You can run sentiment prediction on single sentences, launch an interactive REPL, or process files in batch mode:

```bash
# Single sentence prediction
python src/inference/predict.py "আমি আজকে অনেক ভালো আছি!"

# Interactive REPL mode
python src/inference/predict.py --interactive

# Batch prediction from file (one sentence per line)
python src/inference/predict.py --file inputs.txt --output-json results.json
```

### Run automated tests (Phase 11)

```bash
# Run fast tests only (excluding model load)
pytest tests/ -v

# Run full test suite (including model and tokenizer tests)
pytest tests/ -v --run-slow
```

---

## Label Mapping

This mapping is fixed throughout the entire project — in preprocessing, training, evaluation, and inference. It is never inferred or reassigned.

| Integer | Sentiment |
|---|---|
| 0 | Neutral |
| 1 | Positive |
| 2 | Negative |

The single source of truth is `src/data/loader.py → LABEL_MAP`.

---

## Preprocessing Pipeline

Applied to every text sample before tokenization (in order):

1. **URL replacement** → `[URL]` placeholder
2. **@mention stripping** → removed entirely
3. **Hashtag `#` stripping** → `#word` becomes `word`
4. **Repeated-character collapsing** → `আহহহহহ` → `আহহ` (3+ → 2)
5. **Whitespace normalisation** → collapse multiple spaces, trim edges
6. **[`csebuetnlp/normalizer`](https://github.com/csebuetnlp/normalizer)** → Unicode normalisation (applied last, as required by BanglaBERT)

Not applied: stopword removal, lowercasing, emoji removal.

---

## Dataset

| Split | Rows | Neutral | Positive | Negative |
|---|---|---|---|---|
| Train | 12,575 | 2,894 (23.0%) | 5,133 (40.8%) | 4,548 (36.2%) |
| Val | 1,567 | 354 (22.6%) | 623 (39.8%) | 590 (37.7%) |
| Test | 1,586 | 361 (22.8%) | 654 (41.2%) | 571 (36.0%) |
| **Total** | **15,728** | | | |

Source: [SentNoB on Kaggle](https://www.kaggle.com/datasets/crypticwizard/sentnob)

---

## Implementation Plan

See [`plan.md`](plan.md) for the full 12-phase implementation blueprint.

| Phase | Description | Status |
|---|---|---|
| 1 | Environment Setup | ✅ Done |
| 2 | Dataset Acquisition | ✅ Done |
| 3 | Dataset Exploration (EDA) | ✅ Done |
| 4 | Data Preprocessing | ✅ Done |
| 5 | Tokenization | ✅ Done |
| 6 | Model Preparation | ✅ Done |
| 7 | Model Training | ✅ Done |
| 8 | Model Evaluation | ✅ Done |
| 9 | Error Analysis | ✅ Done |
| 10 | Inference Pipeline | ✅ Done |
| 11 | Testing | ✅ Done |
| 12 | GitHub Preparation | ⏳ Pending |
