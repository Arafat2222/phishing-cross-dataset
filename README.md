# Phishing website detection under dataset and time shift

Experiment code and results for the paper
**"Phishing Website Detection under Dataset and Time Shift: Fused URL, HTML and Engineered Features"**
(under double-anonymous review; author details will be added after review).

The study trains 17 phishing detectors (7 tabular, 3 URL, 2 HTML, 4 stacks and a gated hybrid network) on two
public datasets collected about four years apart and tests every model in four settings:

| Setting | Train | Test |
|---|---|---|
| A→A | CompPhish (2024-25), 12,639 pages | held-out domain-grouped fold, 2,712 pages |
| B→B | PWD (2020-21), 20,000 pages | 5-fold domain-grouped cross-validation (out-of-fold) |
| A→B | CompPhish training set | 10,000 PWD pages (no URL or domain overlap) |
| B→A | 20,000 PWD pages | the A→A test fold (and all 15,351 CompPhish pages) |

Both datasets pass through one HTML parser and one feature extractor, so the same 70 features, the same URL
strings and the same HTML text are used on both sides.

---

## Repository layout

```
.
├── notebooks/
│   ├── 01_A_in_domain_A_to_A.ipynb        # audit of A, all 17 models on A, tests, robustness, operating points
│   ├── 02_cross_A_to_B.ipynb              # applies the A-trained models to 10,000 PWD pages
│   └── 03_B_in_domain_and_B_to_A.ipynb    # trains on PWD (B->B out-of-fold), tests on A (B->A), drift analysis
├── analysis/
│   ├── paths.py                # where the scripts read and write (environment variables)
│   ├── build_cross.py          # joins the three runs into one table of all models x four settings
│   └── extra_analyses.py       # calibration bins, error diversity, fold ranks, LightGBM SHAP and gain
├── runs/                       # outputs of the three notebooks used in the paper (no URLs, no HTML, no models)
│   ├── main/                   # notebook 01 (A->A)
│   ├── external/               # notebook 02 (A->B)
│   ├── reverse/                # notebook 03 (B->B, B->A, drift)
│   └── extra/                  # output of analysis/extra_analyses.py
├── data/README.md              # how to download and place the two datasets
├── requirements.txt
└── LICENSE
```

---

## Safety note

The HTML files of both datasets are copies of **live phishing pages**. The code reads them only as text; it never
renders a page, runs its scripts or follows its links. Do not open these files in a browser. The PWD `index.sql`
file is parsed as text and never executed.

The `runs/` folder contains scores, labels, record identifiers and metrics only. Tables that listed URLs of
misclassified pages were removed, and the PWD test sample is given as record identifiers (`rec_id`).

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The notebooks were run on Kaggle with one NVIDIA T4 GPU. A GPU is needed for the transformer models; all other
models run on CPU. Download the data as described in [`data/README.md`](data/README.md).

---

## Running the experiments

### 1. Notebooks (run in this order)

| Notebook | Needs | Produces (`runs/...`) |
|---|---|---|
| `01_A_in_domain_A_to_A` | CompPhish | `main/`: test and out-of-fold scores of all models, CV fold metrics, bootstrap CIs, paired tests, Friedman/Nemenyi test, hybrid ablation, seed study, robustness to seven page edits, leave-one-platform-out and pseudo-temporal splits, subsets, operating points, calibration, latency; the trained models (`models/`, not included here) |
| `02_cross_A_to_B` | CompPhish, PWD, the `models/` folder of notebook 01 | `external/`: A→B scores and metrics, results by URL form (homepage or deep link), paired tests, feature shift, extractor checks, the PWD test sample |
| `03_B_in_domain_and_B_to_A` | CompPhish, PWD (optionally the outputs of 01 and 02 for joint tables) | `reverse/`: B→B out-of-fold scores, B→A scores, results by attack type, paired tests, feature and technique drift, input harmonisation, LightGBM gain on B |

On Kaggle, attach the datasets (and, for notebook 02, the output of notebook 01) as inputs. Locally, run the
notebooks from the repository root; they search the current folder for `mapping.csv`, `index.sql` and the HTML
folders. Each notebook writes to `/kaggle/working` on Kaggle or to `./outputs*` locally. Copy the `tables/` and
`preds/` folders (and the `results_*.csv` files of notebook 01) into `runs/main`, `runs/external` and
`runs/reverse`.

All settings are fixed before any test set is used; the seed is 42 everywhere (three seeds for the seed study).

### 2. Post-hoc analyses

These scripts work on the `runs/` folder that comes with this repository, so they can be run without the notebooks.

```bash
cd analysis
python build_cross.py                        # -> outputs/tables/cross_summary.csv
DATA_DIR=../data python extra_analyses.py    # rebuilds runs/extra (needs data/CompPhish/features.csv)
```

Environment variables (see `analysis/paths.py`): `RUNS_DIR` (default `runs/`), `DATA_DIR` (default `data/`),
`OUT_DIR` (default `outputs/`).

---

## Where the numbers in the paper come from

| Paper | Source in `runs/` |
|---|---|
| Table 5: all models in the four settings | `main/results_test.csv`, `reverse/tables/in_domain_2021_oof.csv`, `external/tables/external_results.csv`, `reverse/tables/reverse_results.csv` (joined by `build_cross.py`) |
| Table 6: A→A test results | `main/tables/paper_main_table.csv`, `test_bootstrap_ci.csv`, `cv_mean_std.csv` |
| Table 7: cross-dataset paired tests | `external/tables/external_paired_vs_ref.csv`, `reverse/tables/reverse_paired_vs_ref.csv` |
| Table S1: selection of dataset B pages | `reverse/tables/train2021_selection_flow.csv`, `external/tables/external_selection_flow.csv` |
| Table S2: harmonisation checks | `reverse/tables/feature_harmonisation.csv`, `input_harmonisation.csv`, `compphish_reextract_vs_released.csv`; `external/tables/check_extractor_agreement.csv`, `check_reproduce_compphish_test.csv` |
| Table S3: audit of dataset A | audit section of notebook 01 |
| Table S4: model settings | model section of the notebooks; `main/tables/best_lightgbm_params.json` |
| Table S5: technique shares | `reverse/tables/drift_phishing_techniques.csv` (all 70 features: `drift_all_features.csv`) |
| Tables S6, S7: A→A full results and paired tests | `main/tables/paper_main_table.csv`, `test_bootstrap_ci.csv`, `significance_vs_best.csv` |
| Table S8: hybrid variants and seeds | `main/tables/hybrid_ablation.csv`, `seed_variance.csv` |
| Tables S9-S11: full B→B, A→B, B→A results | `reverse/tables/in_domain_2021_oof.csv`, `external/tables/external_results.csv`, `reverse/tables/reverse_results.csv` |
| Table S12: generalisation inside A | `main/tables/leave_one_platform_out.csv`, `pseudo_temporal.csv` |
| Table S13: test subsets of A | `main/tables/subset_evaluation.csv` |
| Table S14: operating points and cost | `main/tables/operating_points.csv`, `prevalence_precision.csv`, `calibration.csv`, `latency_and_training_cost.csv` |
| Friedman and Nemenyi test | `main/tables/friedman_nemenyi.csv`, `extra/mean_rank.csv`, `extra/fold_f1.csv` |
| Errors by URL form and attack group | `external/tables/external_by_url_type.csv`, `reverse/tables/reverse_by_attack_type.csv`, `main/results_by_attack_type.csv` |
| Robustness to page edits | `main/results_robustness.csv` |
| Gate weights of the hybrid | `main/tables/hybrid_gates_by_group.csv` |
| Error diversity of the best stack | `extra/diversity.csv`, `extra/phi.csv` |
| Threshold transfer | `external/tables/external_results.csv` (last column), `reverse/tables/reverse_results.csv` |

---

## Models

| View | Models |
|---|---|
| Tabular (70 features) | logistic regression; random forest and extra trees (500 trees); XGBoost (600 trees, depth 6); LightGBM (800 trees, 63 leaves); CatBoost (1,000 iterations, depth 6); LightGBM tuned with 30 Optuna trials |
| URL | character 1-5-gram TF-IDF + logistic regression; character CNN; `distilbert-base-uncased` |
| HTML | word 1-2-gram + tag 1-3-gram TF-IDF + logistic regression; `distilbert-base-multilingual-cased` (title + first 2,000 text characters) |
| Stacks (late fusion) | logistic regression on the logits of out-of-fold scores: URL+HTML TF-IDF; LightGBM + URL TF-IDF + char-CNN + HTML TF-IDF, with and without the HTML-availability flag; the same plus both transformers |
| Gated hybrid | URL char-CNN branch, HTML MLP branch (SVD-256 of the TF-IDF + flag), tabular MLP branch; softmax gate over the three 128-d embeddings; modality dropout 0.25 |

Neural network settings:

| Model / part | Layers | Training (AdamW, binary cross-entropy) |
|---|---|---|
| URL char-CNN | first 200 characters → embedding 48 → Conv1D 128 filters of width 3, 5, 7 (ReLU, global max pooling) → dropout 0.3 → dense 128 → dense 1 | lr 2e-3 (one-cycle), weight decay 1e-4, batch 128, 8 epochs |
| URL DistilBERT | 128 tokens, two-class head | lr 3e-5, weight decay 0.01, batch 32, 3 epochs, 6% warm-up |
| HTML mDistilBERT | 256 tokens, two-class head | lr 2e-5, weight decay 0.01, batch 16, 3 epochs, 6% warm-up |
| Gated hybrid (one network, trained end to end) | URL: char-CNN encoder → 128; HTML: 257 → 256 → 128 (dropout 0.3); tabular: log1p, standardised, 70 → 256 → 128 (dropout 0.2); gate: dense 3 + softmax; head: dropout 0.3 → 64 → 1 | lr 2e-3 (one-cycle), weight decay 1e-4, batch 128, 10 epochs; each page has a 25% chance that one random branch is hidden (never the last one) |

Each neural model is trained once per fold of the five-fold grouped cross-validation; its out-of-fold scores come
from the held-out fold and its test score is the mean of the five fold models. Tabular and TF-IDF models are refitted
on the whole training set for testing. Scalers, SVD, vocabularies and the dataset-statistic features F7 and F8 are
fitted inside each training fold only.

---

## Evaluation

* **Splits.** `StratifiedGroupKFold` with the registered domain as group, so no domain appears in both training and
  test data. Overlapping URLs and domains between A and B are removed before any cross-dataset test.
* **Metrics.** Accuracy, precision, recall, F1, ROC-AUC, PR-AUC, MCC, FPR; 95% CIs from 1,000 bootstrap resamples
  of the test pages.
* **Tests.** Exact McNemar test and paired bootstrap of the ROC-AUC difference against the reference stack;
  Friedman test with the Nemenyi critical difference over the five CV folds; Benjamini-Hochberg-corrected
  two-sample Kolmogorov-Smirnov tests for feature drift; Wilson intervals for technique shares.
* **Deployment measures.** TPR at fixed FPR, threshold transfer between datasets, precision at a phishing
  prevalence of 1% and 10%, Brier score and expected calibration error, latency per page.

---

## Licence and data

The code is released under the MIT licence. The datasets keep their own licences (CC BY 4.0) and must be
downloaded from their sources:

* CompPhish v4: <https://doi.org/10.17632/fmbs4kp9wz.4>
* Phishing Websites Dataset (PWD) v1: <https://doi.org/10.17632/n96ncsr5g4.1>

## Citation

The citation will be added when the paper is published.
