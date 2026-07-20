# plan.md

# Sentiment Analysis of Noisy Bangla Social Media Text using BanglaBERT
### Master Implementation Blueprint

> **Status:** Planning document only. No code, notebooks, configs, or other files exist yet.
> This document is the single source of truth for building this project, phase by phase.

---

## 1. Project Overview

### 1.1 Project Objective
Build a modular, reproducible, GitHub-ready NLP application that fine-tunes the pretrained **BanglaBERT** language model (`csebuetnlp/banglabert`) to classify the sentiment of informal, noisy Bangla social media text into three classes: **Positive, Negative, Neutral**, using the **SentNoB** dataset.

### 1.2 Problem Statement
Most sentiment analysis tools are built and tested on clean, formal text. Real social media comments in Bangla are messy: mixed dialects, spelling variation, code-mixing with English, emojis, and grammatical looseness. The SentNoB dataset was specifically built to capture this noise. This project fine-tunes a Bangla-native pretrained transformer (BanglaBERT) to handle that noise and correctly classify sentiment, rather than relying on a model trained only on clean text.

### 1.3 Project Scope
**In scope:**
- Downloading and organizing the SentNoB dataset locally
- Exploratory data analysis of the dataset's noisy characteristics
- Preprocessing decisions appropriate for a pretrained transformer (not classic ML)
- Fine-tuning `csebuetnlp/banglabert` for 3-class sequence classification
- Evaluating with standard classification metrics
- Building a simple, reusable inference pipeline (text in → sentiment out)
- Packaging the whole thing as a clean, documented, testable GitHub repository

**Out of scope (for the baseline project):**
- Building a full web application or hosted API (listed only as a future improvement)
- Comparing multiple pretrained models (future improvement)
- Large-scale hyperparameter search
- Data collection beyond the provided SentNoB dataset

### 1.4 Expected Final Outcome
A GitHub repository containing:
- A clean, modular Python codebase (data loading → preprocessing → training → evaluation → inference)
- A fine-tuned BanglaBERT model checkpoint (stored outside version control, referenced via download instructions)
- Documented, reproducible results (metrics, confusion matrix, sample predictions)
- A simple script or function that takes raw Bangla text and returns a predicted sentiment with a confidence score

### 1.5 Success Criteria
- [ ] Project runs end-to-end on a fresh machine by following the README alone
- [ ] Fine-tuned model achieves a macro-F1 score competitive with published SentNoB benchmarks (used as a sanity check, not a hard requirement, since exact reproduction depends on hardware/hyperparameters)
- [ ] Code is modular: each pipeline stage lives in its own file/function, not one giant script
- [ ] A new developer (or AI agent) could pick up any single phase of this plan and implement it without needing extra clarification
- [ ] Repository has no dataset files or large model binaries committed directly to git

---

## 2. High-Level NLP Pipeline

```
Raw Dataset (SentNoB, downloaded from Kaggle)
        ↓
Data Understanding  (what's in the files, what do labels mean, what format)
        ↓
Exploratory Data Analysis  (class balance, text length, noise patterns)
        ↓
Preprocessing  (normalization decisions, cleaning decisions — documented, not silently applied)
        ↓
Tokenization  (converting Bangla text into the numeric format BanglaBERT expects)
        ↓
Fine-tuning BanglaBERT  (adapting the pretrained model to this specific 3-class task)
        ↓
Evaluation  (measuring how well the fine-tuned model performs on unseen data)
        ↓
Inference  (using the finished model to predict sentiment on new, arbitrary text)
        ↓
GitHub-ready Project  (clean structure, docs, tests, reproducibility)
```

**How each stage connects to the next:**
- *Data Understanding* tells you what EDA questions are worth asking.
- *EDA* findings (e.g., class imbalance, typical text length, how noisy the text really is) directly inform *Preprocessing* decisions — you don't preprocess blindly, you preprocess based on what you observed.
- *Preprocessing* produces clean, normalized text that is then fed into *Tokenization*, which is a mechanical step but must match exactly how BanglaBERT itself was pretrained (same normalizer, same tokenizer).
- *Tokenization* output (numeric tensors) is what the model in *Fine-tuning* actually consumes.
- *Fine-tuning* produces a trained checkpoint, which *Evaluation* then scores against held-out data using it exactly as it will be used in the real world.
- *Evaluation* results feed into *Error Analysis* (a sub-step) which may loop back and suggest revisiting *Preprocessing* choices.
- Once a model is trained and evaluated satisfactorily, *Inference* wraps it into a reusable, simple interface.
- Everything is finally wrapped into a *GitHub-ready Project* — organized, documented, and testable.

---

## 3. Repository Structure (Planning Only)

```
sentnob-banglabert/
│
├── data/
│   ├── raw/                # Untouched, exactly-as-downloaded SentNoB files. Never edited directly.
│   ├── processed/          # Cleaned/normalized versions produced by the preprocessing phase.
│   └── README.md           # Explains how to (re)download the dataset — the data itself is gitignored.
│
├── src/                    # All source code, organized by pipeline stage.
│   ├── data/
│   │   ├── download.py     # Purpose: scripted, repeatable dataset download via Kaggle API.
│   │   └── loader.py       # Purpose: load raw files into a consistent in-memory format (e.g., DataFrame).
│   ├── eda/
│   │   └── analysis.py     # Purpose: reusable functions for the class-balance/length/noise analysis in Section 6.
│   ├── preprocessing/
│   │   └── clean.py        # Purpose: implements the preprocessing decisions from Section 7.
│   ├── tokenization/
│   │   └── tokenize.py     # Purpose: wraps the BanglaBERT tokenizer with project-specific settings (max length, etc.).
│   ├── model/
│   │   ├── build.py        # Purpose: loads BanglaBERT and attaches the 3-class classification head.
│   │   └── train.py        # Purpose: the fine-tuning loop / Trainer configuration.
│   ├── evaluation/
│   │   └── evaluate.py     # Purpose: computes metrics (Section 11) on a trained checkpoint.
│   ├── inference/
│   │   └── predict.py      # Purpose: the reusable "text in → sentiment out" function described in Section 13.
│   └── utils/
│       └── common.py       # Purpose: shared helpers (seed-setting, logging config, path management).
│
├── notebooks/               # Purpose: exploratory/scratch notebooks only — not where final logic lives.
│   └── 01_eda.ipynb          # Interactive version of the EDA in Section 6, for visual exploration.
│
├── models/                  # Purpose: stores fine-tuned checkpoints locally. Gitignored (too large for git).
│
├── results/                 # Purpose: stores output artifacts — metrics tables, confusion matrix images, logs.
│
├── tests/                   # Purpose: automated tests per Section 14 (one test file roughly per src/ module).
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_tokenization.py
│   └── test_inference.py
│
├── configs/                  # Purpose: centralizes tunable settings (paths, hyperparameters, label mapping)
│   └── config.yaml            # so they aren't hardcoded/scattered across scripts.
│
├── .gitignore                # Purpose: excludes data/, models/, and environment files from version control.
├── requirements.txt          # Purpose: pinned dependency list for reproducibility. (planned, not generated now)
├── LICENSE                   # Purpose: optional open-source license.
└── README.md                 # Purpose: entry point — what the project is, how to set it up, how to run it.
```

**Why this structure exists:** it separates *data* (never committed), *code* (the only thing that should be reviewed/versioned in detail), *artifacts* (models/results — regenerable but not code), and *documentation* — a standard convention that makes the repo easy for any developer or AI agent to navigate without guessing where something belongs.

---

## 4. Development Roadmap

| Phase | Name | Independent? |
|---|---|---|
| 1 | Environment Setup | ✅ |
| 2 | Dataset Acquisition | ✅ (depends only on Phase 1) |
| 3 | Dataset Exploration (EDA) | Depends on Phase 2 |
| 4 | Data Preprocessing | Depends on Phase 3 findings |
| 5 | Tokenization | Depends on Phase 4 |
| 6 | BanglaBERT Model Preparation | Depends on Phase 1 (can run in parallel with 3–5) |
| 7 | Training Pipeline | Depends on Phases 5 and 6 |
| 8 | Model Evaluation | Depends on Phase 7 |
| 9 | Error Analysis | Depends on Phase 8 |
| 10 | Inference Pipeline | Depends on Phase 7 (a trained checkpoint) |
| 11 | Project Testing | Depends on all prior phases having at least a first implementation |
| 12 | GitHub Preparation | Final phase, depends on everything |

Each phase below is written so it can be picked up and implemented on its own, given its stated dependencies are already done.

---

## 5. Detailed Phase Planning

### Phase 1 — Environment Setup

**Objective:** Prepare an isolated, reproducible Python environment with every tool this project needs, before touching any data or code.

**Why It Is Necessary:** NLP/ML projects depend on specific versions of libraries (PyTorch, Transformers, etc.). Without isolation, this project could conflict with other Python projects on the same machine, or silently break due to version mismatches.

**Concepts to Learn:**
- *Virtual environments* — what they are and why ML projects always use one (isolates dependencies per project).
- *Package manager (conda/pip)* — tool used to install libraries.
- *GPU vs CPU execution* — why training is faster on a GPU, and that this project must work on CPU too (just slower).

**Tasks:**
- Create an isolated environment dedicated to this project.
- Install: Python, PyTorch, Hugging Face `transformers`, `datasets`, `tokenizers`, `accelerate`, `evaluate`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, the `kaggle` CLI, and the official BanglaBERT text normalizer package.
- Verify the environment by confirming each core library imports without error and that PyTorch correctly detects GPU (if present) or falls back cleanly to CPU.

**Expected Outputs:** A working, named environment; a (future) `requirements.txt` capturing exact installed versions.

**Dependencies:** None — this is the starting phase.

**Validation Checklist:**
- [ ] Environment activates without error
- [ ] All core libraries import successfully
- [ ] PyTorch reports correct device (CPU/GPU) availability

**Common Pitfalls:**
- Installing packages into the base/global Python environment instead of the isolated one (causes conflicts across unrelated projects).
- Mismatched PyTorch/CUDA versions if a GPU is present (must match the installed CUDA driver version).
- Forgetting to install the BanglaBERT-specific normalizer package — a common oversight since it's not part of the standard `transformers` install, but the model card explicitly requires it for correct results.

---

### Phase 2 — Dataset Acquisition

**Objective:** Reliably and repeatably obtain the SentNoB dataset and place it in the correct project location.

**Why It Is Necessary:** The dataset is the foundation of the entire project; it must be sourced consistently (e.g., via a scripted download) so anyone re-running the project gets identical data.

**Concepts to Learn:**
- *What a dataset "split" is* (train/validation/test) and why they exist — training data teaches the model, validation data tunes decisions during development, test data gives an honest final score.
- *Kaggle API basics* — authenticating and downloading datasets from the command line instead of manually clicking through a browser.

**Tasks:**
- Set up Kaggle API credentials.
- Script the download of the SentNoB dataset from its Kaggle page.
- Extract and place the raw files under `data/raw/`, untouched.
- Confirm the presence and format of train/validation/test files (or determine the split ratio if the dataset ships as a single file).

**Expected Outputs:** Raw dataset files present under `data/raw/`; a documented, scripted way to reproduce this download.

**Dependencies:** Phase 1 complete (Kaggle CLI installed and authenticated).

**Validation Checklist:**
- [ ] Dataset downloads without manual intervention (aside from one-time credential setup)
- [ ] File formats and row counts match what's documented publicly for SentNoB
- [ ] Raw files are never modified in place

**Common Pitfalls:**
- Manually editing raw files "just to fix something quick" — breaks reproducibility; all fixes belong in the preprocessing phase, not the raw data.
- Committing the dataset itself to git (large, and often against dataset license terms) — it should be `.gitignore`d, with download instructions instead.

---

### Phase 3 — Dataset Exploration (EDA)

**Objective:** Understand the actual structure, quality, and characteristics of the SentNoB data before making any preprocessing decisions.

**Why It Is Necessary:** SentNoB was specifically built to contain noisy, informal text. Preprocessing decisions made without first observing real examples risk either destroying meaningful signal or leaving harmful noise untouched.

**Concepts to Learn:**
- *Class distribution / class imbalance* — what it means for one label to be far more common than another, and why that matters for both training and evaluation.
- *Descriptive statistics on text* — sentence length in words/characters, and why this matters for choosing tokenization settings later.
- *Qualitative data inspection* — reading actual raw samples, not just looking at summary numbers.

**Tasks:** See Section 6 (Dataset Analysis Plan) for the full list of analyses to perform.

**Expected Outputs:** A set of findings (numbers, plots) that will directly justify decisions made in Phase 4; no model-ready data is produced yet.

**Dependencies:** Phase 2 complete.

**Validation Checklist:**
- [ ] Class distribution is quantified and visualized
- [ ] Text length distribution is quantified (informs max token length choice later)
- [ ] A sample of raw, real examples per class has been manually read
- [ ] Duplicate and null/empty entries are identified and counted

**Common Pitfalls:**
- Skipping manual reading of real examples and relying only on summary statistics — noisy text datasets especially need a human read-through to catch issues plots won't reveal.
- Drawing conclusions from the training set alone without checking whether validation/test sets have similar characteristics.

---

### Phase 4 — Data Preprocessing

**Objective:** Turn raw, noisy text into a clean, consistent input format appropriate for BanglaBERT, based on Phase 3 findings.

**Why It Is Necessary:** BanglaBERT was pretrained using a specific text normalization pipeline. Feeding it text in a different format than what it saw during pretraining measurably degrades performance.

**Concepts to Learn:**
- *Text normalization* — standardizing different ways of writing/encoding the same characters (especially important for Bangla Unicode).
- *Why lowercasing/stopword removal (common in classic NLP) is usually NOT done for transformer models* — transformers use subword tokenization and contextual embeddings that rely on original casing/structure; stripping this can lose information rather than help.
- *Label encoding* — converting text labels (Positive/Negative/Neutral) into the integer format models require.

**Tasks:** See Section 7 (Data Preprocessing Plan) for the specific decisions to evaluate and document.

**Expected Outputs:** A documented preprocessing procedure and (once implemented) a `data/processed/` version of the dataset, plus a clear, written label-to-integer mapping.

**Dependencies:** Phase 3 findings available.

**Validation Checklist:**
- [ ] Every preprocessing decision (Section 7) has an explicit "apply / don't apply" decision with a documented reason
- [ ] The official BanglaBERT normalizer is applied to all text
- [ ] Label mapping is defined once, in a single shared location (not hardcoded in multiple files)
- [ ] Processed data is saved separately from raw data, never overwriting it

**Common Pitfalls:**
- Applying classic NLP preprocessing (aggressive stopword removal, lowercasing) by habit, without checking whether it actually helps a transformer-based model — it often doesn't and can hurt.
- Inconsistent label encoding between training and evaluation code (a frequent, hard-to-debug bug).

---

### Phase 5 — Tokenization

**Objective:** Convert clean text into the exact numeric format BanglaBERT expects as input.

**Why It Is Necessary:** Neural networks operate on numbers, not raw text. Tokenization is the bridge between human-readable Bangla text and model-readable tensors — and it must match BanglaBERT's own pretraining exactly, or the model will misinterpret the input.

**Concepts to Learn:** See Section 8 (Tokenization Plan) — covers the BanglaBERT tokenizer, WordPiece-style subword tokenization, special tokens, input IDs, attention masks, truncation, and padding, all explained from scratch.

**Tasks:**
- Load BanglaBERT's own tokenizer (not a generic one).
- Decide and document a maximum sequence length, informed by the text-length statistics from Phase 3.
- Apply tokenization consistently across train/validation/test splits.
- Package tokenized data into a format ready for the training framework.

**Expected Outputs:** Tokenized datasets ready to feed directly into model training.

**Dependencies:** Phase 4 complete (clean text available).

**Validation Checklist:**
- [ ] The tokenizer used is BanglaBERT's own, loaded from the same model identifier
- [ ] Chosen max length is justified by the Phase 3 text-length analysis, not guessed arbitrarily
- [ ] Attention masks and input IDs are correctly generated and inspected on a few samples manually

**Common Pitfalls:**
- Using a generic or mismatched tokenizer instead of BanglaBERT's own — this silently produces garbage input to the model.
- Choosing a max length far larger than needed, wasting compute, or far smaller than needed, truncating meaningful content.

---

### Phase 6 — BanglaBERT Model Preparation

**Objective:** Load the pretrained BanglaBERT model and adapt it structurally for 3-class sentiment classification.

**Why It Is Necessary:** BanglaBERT, as pretrained, is a general-purpose language model. It needs a classification "head" attached and configured for exactly 3 output classes before it can be fine-tuned for this task.

**Concepts to Learn:** See Section 9 (BanglaBERT Integration Plan).

**Tasks:**
- Load BanglaBERT from Hugging Face using its model identifier.
- Attach and configure a classification head sized for 3 labels.
- Define and centralize the label mapping (must match Phase 4's encoding exactly).
- Establish how/where checkpoints will be saved and later reloaded.

**Expected Outputs:** A model object ready for training, plus a documented plan for checkpoint saving/loading.

**Dependencies:** Phase 1 complete. Can be developed in parallel with Phases 3–5.

**Validation Checklist:**
- [ ] Model loads without errors and reports the correct number of output classes
- [ ] Label mapping matches exactly between preprocessing and model configuration
- [ ] A basic "forward pass" sanity check (model produces output of the expected shape) is confirmed before full training begins

**Common Pitfalls:**
- Mismatched label counts or ordering between the dataset and the model configuration — causes silently wrong training.
- Confusing the base BanglaBERT checkpoint with other variants (e.g., small/large) — always double-check the exact model identifier being used matches what's intended.

---

### Phase 7 — Training Pipeline

**Objective:** Fine-tune BanglaBERT on the tokenized SentNoB training data.

**Why It Is Necessary:** This is where the pretrained model actually learns the specific task of Bangla sentiment classification, adjusting its weights based on labeled examples.

**Concepts to Learn:**
- *Fine-tuning* — continuing to train an already-pretrained model on a new, smaller, task-specific dataset, rather than training from scratch.
- *Epochs, batch size, learning rate* — core training hyperparameters and what each controls.
- *Overfitting* — when a model memorizes training data instead of learning generalizable patterns, and how validation performance reveals it.

**Tasks:** See Section 10 (Training Strategy) for full planning detail.

**Expected Outputs:** Trained model checkpoint(s) saved to `models/`; training logs/loss curves saved to `results/`.

**Dependencies:** Phases 5 and 6 complete.

**Validation Checklist:**
- [ ] Training runs to completion without crashing
- [ ] Loss decreases over training steps (sanity check that learning is happening at all)
- [ ] Validation metrics are logged after each epoch, not just at the end
- [ ] A random seed is fixed for reproducibility

**Common Pitfalls:**
- Not monitoring validation performance during training, only discovering overfitting after the fact.
- Batch sizes too large for available memory (causes out-of-memory crashes, especially on CPU-only or low-VRAM machines).

---

### Phase 8 — Model Evaluation

**Objective:** Rigorously measure how well the fine-tuned model performs on data it has never seen (the test set).

**Why It Is Necessary:** Training/validation performance alone can be misleading; a proper held-out test evaluation is the only honest measure of real-world performance.

**Concepts to Learn:** See Section 11 (Evaluation Plan).

**Tasks:**
- Run the trained model on the test split only (never used during training or hyperparameter decisions).
- Compute the full metric suite (Section 11).
- Generate and save a confusion matrix.

**Expected Outputs:** A results table and confusion matrix saved under `results/`.

**Dependencies:** Phase 7 complete (a trained checkpoint exists).

**Validation Checklist:**
- [ ] Test data was never touched during training or preprocessing-decision-making
- [ ] All planned metrics are computed and saved, not just accuracy
- [ ] Confusion matrix is generated and visually inspected

**Common Pitfalls:**
- "Peeking" at test data during development, which invalidates the evaluation.
- Reporting only accuracy on an imbalanced dataset, which can look misleadingly high.

---

### Phase 9 — Error Analysis

**Objective:** Go beyond aggregate metrics to understand *what kinds* of inputs the model gets wrong.

**Why It Is Necessary:** Metrics tell you *how much* the model fails; error analysis tells you *why*, which is far more useful for deciding what to improve next.

**Concepts to Learn:** See Section 12 (Error Analysis Plan).

**Tasks:**
- Extract and manually review a sample of misclassified test examples.
- Categorize error types.
- Summarize findings as a short written report.

**Expected Outputs:** A written error-analysis summary, plus a saved table of example misclassifications, under `results/`.

**Dependencies:** Phase 8 complete.

**Validation Checklist:**
- [ ] At least a meaningful sample of misclassifications has been manually read (not just counted)
- [ ] Error categories are identified and documented
- [ ] Findings are written up, not left only as raw data

**Common Pitfalls:**
- Skipping this phase entirely because metrics alone seem "good enough" — this phase is often what makes the project genuinely useful/interesting versus just a number on a leaderboard.

---

### Phase 10 — Inference Pipeline

**Objective:** Wrap the trained model into a simple, reusable interface: raw text in, sentiment prediction out.

**Why It Is Necessary:** A trained model checkpoint alone isn't usable by anyone else — it needs a clean interface that handles preprocessing, tokenization, and prediction consistently, exactly matching how the model was trained.

**Concepts to Learn:** See Section 13 (Inference Pipeline Plan).

**Tasks:**
- Load a saved checkpoint.
- Apply the exact same preprocessing/tokenization used during training to new input text.
- Run prediction and convert raw model output into a human-readable label plus confidence score.

**Expected Outputs:** A reusable inference function/script, and a few example predictions saved as a demonstration.

**Dependencies:** Phase 7 complete (a trained checkpoint must exist).

**Validation Checklist:**
- [ ] Inference uses identical preprocessing/tokenization logic as training (no drift between the two)
- [ ] Output includes both the predicted label and a confidence score
- [ ] Tested on a handful of hand-written example sentences, not just dataset samples

**Common Pitfalls:**
- Preprocessing/tokenization mismatch between training and inference code (a very common real-world bug — often caused by duplicating logic instead of reusing the same shared functions).

---

### Phase 11 — Project Testing

**Objective:** Verify that each pipeline component works correctly and keeps working as the project evolves.

**Why It Is Necessary:** Automated tests catch breakage early (e.g., after refactoring) and give confidence that the "GitHub-ready" project is actually reliable, not just a one-time working script.

**Concepts to Learn:**
- *Unit testing basics* — small, automated checks that verify one specific piece of behavior.
- *Why ML projects test the pipeline mechanics (data shapes, loading, inference interface) rather than trying to "test" model accuracy itself* — accuracy is evaluated separately (Phase 8), not asserted in a pass/fail unit test.

**Tasks:** See Section 14 (Testing Plan).

**Expected Outputs:** A `tests/` folder with passing automated tests covering each major pipeline stage.

**Dependencies:** All previous implementation phases have at least a first working version.

**Validation Checklist:**
- [ ] Dataset loading is tested
- [ ] Preprocessing functions are tested on known sample inputs/outputs
- [ ] Tokenizer output shape/keys are tested
- [ ] Model loading is tested
- [ ] Inference function is tested end-to-end on a fixed example

**Common Pitfalls:**
- Trying to unit-test exact model accuracy (flaky, not a good use of unit tests) instead of testing pipeline mechanics.

---

### Phase 12 — GitHub Preparation

**Objective:** Package the completed project into a clean, professional, publicly shareable repository.

**Why It Is Necessary:** A project isn't truly "GitHub-ready" just because the code works — it needs documentation and structure so someone unfamiliar with it can understand, install, and run it.

**Concepts to Learn:** See Section 15 (GitHub Preparation Plan).

**Tasks:**
- Write a comprehensive README.
- Finalize `requirements.txt` and `.gitignore`.
- Decide on a license.
- Include sample outputs/results as documentation, not raw large files.

**Expected Outputs:** A polished repository ready to be pushed public.

**Dependencies:** All previous phases complete.

**Validation Checklist:**
- [ ] A developer unfamiliar with the project could set it up using only the README
- [ ] No dataset files or large model binaries are tracked by git
- [ ] Repository structure matches Section 3 exactly

**Common Pitfalls:**
- Accidentally committing large files (datasets, model checkpoints) before setting up `.gitignore`, bloating the repository history permanently.

---

## 6. Dataset Analysis Plan

The following should eventually be analyzed during EDA (Phase 3), without performing the analysis in this document:

- **Class distribution** — count and percentage of Positive / Negative / Neutral samples, per split (train/val/test), to quantify imbalance.
- **Missing values** — rows with empty or null text/labels.
- **Duplicate samples** — exact and near-duplicate text entries, both within and across splits (cross-split duplicates are especially important to catch, as they can leak test data into training).
- **Sentence length statistics** — distribution of word count and character count, to inform tokenization's max-length setting.
- **Noisy text analysis** — general assessment of spelling variation, non-standard grammar, and dialect mixing, since this is the defining characteristic of SentNoB.
- **Emojis** — frequency and whether they carry sentiment signal worth preserving.
- **Hashtags** — presence and format, and whether they carry meaningful content or noise.
- **URLs** — frequency, and whether they should be stripped or replaced with a placeholder token.
- **User mentions** (e.g., @-style tags) — frequency and handling.
- **English words / code-mixing** — how often Bangla text includes English words or phrases, relevant since BanglaBERT's normalizer and tokenizer must handle this correctly.
- **Label imbalance** — a focused look at how skewed the class distribution is, since this directly affects the choice of evaluation metric (favoring macro-F1 over raw accuracy) and potentially training strategy (e.g., class weighting).

---

## 7. Data Preprocessing Plan

Preprocessing decisions to evaluate later (not implement now), each with reasoning specific to using a **pretrained transformer** rather than classic ML:

| Decision | Consideration for BanglaBERT |
|---|---|
| **Unicode normalization** | Required — BanglaBERT was pretrained using a specific official normalizer; skipping this is the single most impactful mistake to avoid. |
| **URL removal** | Likely beneficial — URLs rarely carry sentiment and add noise to tokenization; consider replacing with a placeholder rather than deleting, to preserve sentence structure. |
| **Punctuation handling** | Generally should be preserved (lightly), since punctuation can carry sentiment/emphasis (e.g., "!!!", "?"); transformers handle punctuation as tokens natively, unlike classic bag-of-words models. |
| **Emoji handling** | Worth deciding explicitly after EDA — emojis can carry strong sentiment signal; converting to a text description or leaving as-is may both be reasonable depending on how the tokenizer handles them. |
| **Hashtag handling** | Consider whether to strip the `#` symbol but keep the word, since the word itself may carry sentiment. |
| **Repeated characters** (e.g., elongated words for emphasis) | Consider normalizing excessive repetition (e.g., collapsing to a max of 2 repeats) since this is common in informal/noisy text and can otherwise create many rare, out-of-vocabulary variants. |
| **Whitespace cleanup** | Straightforward and safe — collapse multiple spaces, strip leading/trailing whitespace. |
| **Stopword removal** | Generally **not recommended** for transformer models — unlike classic ML (TF-IDF/bag-of-words), transformers use context, and removing stopwords can break the grammatical structure the model relies on. |
| **Lowercasing** | Bangla script does not have a case distinction the way Latin scripts do, so this is largely not applicable in the way it would be for English; if any Latin-script/English code-mixed words are present, consider this carefully and document the decision either way. |

Each of these should get an explicit "apply" or "don't apply" decision, written down with reasoning, once Phase 3 EDA findings are available — this table is the starting checklist, not the final answer.

---

## 8. Tokenization Plan

Concepts to study and apply when this phase is implemented:

- **BanglaBERT tokenizer** — the specific tokenizer shipped with `csebuetnlp/banglabert`; must be loaded from that exact model identifier so vocabulary matches pretraining exactly.
- **WordPiece-style subword tokenization** — rather than splitting only on whole words, the tokenizer breaks unfamiliar or rare words into smaller known sub-pieces, which lets the model handle words it never saw during pretraining.
- **CLS token** — a special token added at the start of every input; its final embedding is what the classification head reads to make a prediction.
- **SEP token** — a special token marking the end of a sequence (or separating two sequences, not needed for single-sentence classification here).
- **input_ids** — the numeric IDs representing each token, which is what the model actually receives as input.
- **attention_mask** — a parallel array marking which tokens are real content versus padding, so the model ignores padding during processing.
- **Truncation** — cutting text that exceeds the chosen maximum length, and the tradeoff of losing information at the end of long comments.
- **Padding** — adding filler tokens to shorter sequences so a batch of examples can be processed together as a uniform-sized tensor.
- **Maximum sequence length** — a setting to be chosen based on Phase 3's sentence-length statistics, balancing information retention against compute cost.

---

## 9. BanglaBERT Integration Plan

- **Downloading from Hugging Face** — the model and tokenizer are fetched using the model identifier `csebuetnlp/banglabert`, cached locally after first download.
- **Tokenizer loading** — loaded from the same identifier to guarantee vocabulary/format consistency with the model.
- **Model loading** — loaded with a classification head configured for exactly 3 output labels (rather than its original pretraining objective).
- **Adapting the classifier head** — understanding that a fresh, randomly-initialized classification layer is added on top of the pretrained BanglaBERT body, and this new layer is what actually learns the sentiment task during fine-tuning.
- **Label mapping** — a single, explicit mapping between integer class IDs and human-readable labels (Positive/Negative/Neutral), defined once and reused everywhere (preprocessing, training, evaluation, inference) to avoid mismatches.
- **Saving checkpoints** — plan for where and how trained model weights are saved (e.g., after each epoch, or only the best-performing one by validation macro-F1).
- **Loading trained checkpoints** — plan for how evaluation and inference code will later reload a saved checkpoint rather than the original pretrained weights.
- **Inference workflow** — the sequence of steps (load checkpoint → preprocess input → tokenize → predict → interpret output) that Phase 10 will implement.

---

## 10. Training Strategy

Planning-level decisions (exact values to be chosen once the implementation phase begins, informed by Phase 3 EDA and available hardware):

- **Dataset splitting strategy** — prefer using SentNoB's original train/validation/test splits (if provided) over re-splitting, for comparability with previously published results.
- **Optimizer selection** — a standard choice for fine-tuning transformer models (to be selected during implementation, along with justification).
- **Scheduler** — whether/how the learning rate changes over the course of training (e.g., warm-up followed by decay), and why this is common practice for transformer fine-tuning.
- **Epochs** — how many full passes over the training data; balanced against the risk of overfitting a small fine-tuning dataset.
- **Batch size** — chosen based on available memory (GPU VRAM or system RAM if CPU-only).
- **Learning rate** — an important, sensitive hyperparameter for fine-tuning; typically much smaller than training from scratch, since only "gentle" adjustments to the pretrained weights are wanted.
- **Checkpointing** — plan to save model state periodically (e.g., every epoch) so training can be resumed or the best-performing version retained.
- **Early stopping** — plan to stop training automatically if validation performance stops improving, to avoid overfitting and wasted compute.
- **GPU utilization** — plan for detecting and using a GPU if available, with a clean fallback to CPU otherwise (project must remain usable either way).
- **Reproducibility** — fixing random seeds across all relevant libraries so results are consistent across repeated runs.

---

## 11. Evaluation Plan

| Metric | Why It's Useful |
|---|---|
| **Accuracy** | Simple, intuitive overall correctness — but misleading alone on an imbalanced dataset like SentNoB. |
| **Precision** | Of everything predicted as a given class, how much was actually correct — relevant when false positives for a class are costly. |
| **Recall** | Of everything that actually belongs to a given class, how much was correctly found — relevant when missing a class is costly. |
| **F1-score** | The harmonic mean of precision and recall, balancing both concerns for a single class. |
| **Macro F1** | Averages F1 across all classes equally, regardless of class size — the most important single metric here, since it doesn't let the majority class dominate the score on an imbalanced dataset. |
| **Weighted F1** | Averages F1 across classes weighted by class size — useful as a secondary, complementary view alongside macro F1. |
| **Confusion Matrix** | Shows exactly which classes get confused with which others — critical for understanding model behavior beyond a single number. |
| **Classification Report** | A consolidated, per-class breakdown of precision/recall/F1/support, useful as a standard, readable summary artifact. |

---

## 12. Error Analysis Plan

Systematic categories to check when reviewing misclassified examples:

- **Sarcasm** — text that says one thing but means the opposite; historically hard for sentiment models.
- **Slang** — informal vocabulary that may be underrepresented even in BanglaBERT's large pretraining corpus.
- **Code-mixed text** — Bangla mixed with English words/phrases mid-sentence.
- **Emoji-heavy comments** — where sentiment may be carried more by emoji than by words.
- **Long inputs** — comments that may have been truncated by the max sequence length, losing information.
- **Short inputs** — very brief comments with little context for the model to use.
- **Rare words** — uncommon vocabulary, spelling variants, or dialect-specific words the subword tokenizer may split awkwardly.
- **Ambiguous labels** — cases where even a human reader might reasonably disagree on the correct label, worth flagging separately from genuine model errors.

---

## 13. Inference Pipeline Plan

Planned workflow for turning a trained model into something usable on new text:

1. **Loading the trained model** — load the saved fine-tuned checkpoint (not the original pretrained weights) along with the same tokenizer used throughout the project.
2. **Preprocessing user input** — apply the *exact same* cleaning/normalization decisions finalized in Phase 4, so training and inference stay consistent.
3. **Tokenization** — apply the same tokenizer and max-length settings used during training.
4. **Prediction** — pass the tokenized input through the model to get raw output scores (logits) for each of the 3 classes.
5. **Confidence scores** — convert raw scores into interpretable probabilities (e.g., via softmax), so the output isn't just a label but also a sense of how confident the model is.
6. **Displaying results** — present the predicted sentiment label alongside its confidence score in a clear, human-readable format.

---

## 14. Testing Plan

What should be verified, at minimum, before considering the project complete:

- **Dataset loading** — confirms raw files load into the expected structure without errors, and row/column counts are sane.
- **Preprocessing** — confirms known sample inputs produce the expected cleaned output (e.g., a URL is correctly removed/replaced, normalization is correctly applied).
- **Tokenizer** — confirms tokenized output has the expected keys (input_ids, attention_mask) and shapes.
- **Model loading** — confirms the model loads and reports the correct number of output classes.
- **Training** — a minimal smoke test confirming the training loop runs for a tiny number of steps without crashing (not a full training run).
- **Evaluation** — confirms metric functions produce correctly-shaped, sane outputs given known dummy predictions/labels.
- **Inference** — confirms the end-to-end inference function returns a valid label and confidence score for a fixed example input.

---

## 15. GitHub Preparation Plan

What the final repository should include (planned, not generated in this document):

- **README.md** — project description, setup instructions, how to reproduce dataset download, how to run training/evaluation/inference, and a summary of results.
- **requirements.txt** — pinned dependency versions for reproducibility.
- **.gitignore** — excludes `data/`, `models/`, environment files, notebook checkpoints, and any other large/generated artifacts.
- **LICENSE** (optional) — an open-source license if the repository is intended to be reused by others.
- **Sample outputs** — a few example predictions and the final metrics table, included as lightweight documentation (not raw large files).
- **Screenshots** (optional) — e.g., of a confusion matrix plot, for visual documentation in the README.
- **Installation instructions** — step-by-step environment setup, matching Phase 1.
- **Usage instructions** — how to run each stage of the pipeline (download, preprocess, train, evaluate, predict) from the command line.

---

## 16. Future Improvements

Realistic next steps after the baseline project is complete:

- **Compare with other Bangla language models** (e.g., other BanglaBERT variants, or multilingual models) to contextualize how much BanglaBERT specifically contributes.
- **Hyperparameter tuning** — a more systematic search over learning rate, batch size, epochs, etc., beyond the initial reasonable defaults.
- **Data augmentation** — techniques to synthetically expand training data, particularly for underrepresented classes.
- **LoRA / PEFT (parameter-efficient fine-tuning)** — lighter-weight fine-tuning approaches that update fewer parameters, useful for faster iteration or lower-resource hardware.
- **Cross-validation** — training/evaluating across multiple folds for a more robust performance estimate than a single train/test split.
- **Model optimization** — techniques like quantization or distillation to make the final model smaller/faster for deployment.
- **Deployment as a web app or REST API** — wrapping the inference pipeline (Phase 10) behind a simple web interface or API endpoint for real-world use.

---

*End of plan.md*
