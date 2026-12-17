# Joins the outputs of the three runs into one table of all 17 models x four settings.
# A = CompPhish (2024-25), B = Phishing Websites Dataset (2020-21).
import os, json
from pathlib import Path
import numpy as np, pandas as pd

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # find paths.py, figstyle.py
from paths import RUNS, MAIN, EXT, REV, EXTRA, DATA_DIR, OUT_DIR
PAPER = OUT_DIR / "tables"; PAPER.mkdir(parents=True, exist_ok=True)

ORDER = ["stack_tab+url+html(noflag)", "stack_tab+url+html", "stack_all(+transformers)", "stack_url+html(TFIDF)", "hybrid_gated",
         "tab_CatBoost", "tab_LightGBM", "tab_XGBoost", "tab_LightGBM_tuned", "tab_RandomForest", "tab_ExtraTrees", "tab_LogReg",
         "url_distilbert-base-uncased", "url_charCNN", "url_charTFIDF_LR",
         "html_distilbert-base-multilingual-cased", "html_TFIDF_LR"]
NICE = {"stack_tab+url+html(noflag)": "Stack: Tab+URL+HTML (no flag)", "stack_tab+url+html": "Stack: Tab+URL+HTML",
        "stack_all(+transformers)": "Stack: all + transformers", "stack_url+html(TFIDF)": "Stack: URL+HTML TF-IDF",
        "hybrid_gated": "Gated hybrid", "tab_CatBoost": "CatBoost", "tab_LightGBM": "LightGBM", "tab_XGBoost": "XGBoost",
        "tab_LightGBM_tuned": "LightGBM (tuned)", "tab_RandomForest": "Random forest", "tab_ExtraTrees": "Extra trees",
        "tab_LogReg": "Logistic regression", "url_distilbert-base-uncased": "URL DistilBERT", "url_charCNN": "URL char-CNN",
        "url_charTFIDF_LR": "URL char TF-IDF+LR", "html_distilbert-base-multilingual-cased": "HTML mDistilBERT",
        "html_TFIDF_LR": "HTML TF-IDF+LR"}
FAMILY = {m: ("Fusion" if m.startswith(("stack", "hybrid")) else "Tabular" if m.startswith("tab_") else
              "URL" if m.startswith("url_") else "HTML") for m in ORDER}

aa = pd.read_csv(MAIN / "results_test.csv").set_index("model")
ci = pd.read_csv(MAIN / "tables/test_bootstrap_ci.csv").set_index(pd.read_csv(MAIN / "tables/test_bootstrap_ci.csv").columns[0])
bb = pd.read_csv(REV / "tables/in_domain_2021_oof.csv").set_index("model")
ab = pd.read_csv(EXT / "tables/external_results.csv").set_index("model")
rv = pd.read_csv(REV / "tables/reverse_results.csv")
ba = rv[rv.view == "main test split"].set_index("model")
ba_all = rv[rv.view == "all CompPhish"].set_index("model")

rows = []
for m in ORDER:
    rows.append({"model": m, "family": FAMILY[m],
                 "AA_f1": aa.loc[m, "f1"], "AA_auc": aa.loc[m, "roc_auc"], "AA_fpr": aa.loc[m, "fpr"], "AA_rec": aa.loc[m, "recall"],
                 "BB_f1": bb.loc[m, "f1"], "BB_auc": bb.loc[m, "roc_auc"], "BB_fpr": bb.loc[m, "fpr"], "BB_rec": bb.loc[m, "recall"],
                 "AB_f1": ab.loc[m, "f1"], "AB_f1_lo": ab.loc[m, "f1_lo"], "AB_f1_hi": ab.loc[m, "f1_hi"], "AB_auc": ab.loc[m, "roc_auc"],
                 "AB_auc_lo": ab.loc[m, "auc_lo"], "AB_auc_hi": ab.loc[m, "auc_hi"], "AB_fpr": ab.loc[m, "fpr"], "AB_rec": ab.loc[m, "recall"],
                 "BA_f1": ba.loc[m, "f1"], "BA_f1_lo": ba.loc[m, "f1_lo"], "BA_f1_hi": ba.loc[m, "f1_hi"], "BA_auc": ba.loc[m, "roc_auc"],
                 "BA_auc_lo": ba.loc[m, "roc_auc_lo"], "BA_auc_hi": ba.loc[m, "roc_auc_hi"], "BA_fpr": ba.loc[m, "fpr"], "BA_rec": ba.loc[m, "recall"],
                 "BAall_f1": ba_all.loc[m, "f1"], "BAall_auc": ba_all.loc[m, "roc_auc"]})
X = pd.DataFrame(rows).set_index("model")
X["drop_AB_auc"] = X.AA_auc - X.AB_auc
X["drop_BA_auc"] = X.BB_auc - X.BA_auc
X.to_csv(PAPER / "cross_summary.csv")
