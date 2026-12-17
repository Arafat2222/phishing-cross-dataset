"""Extra analyses of the A->A run used by several figures and by the text.

Writes to runs/extra/:
  calib.csv          reliability bins (10 equal-width) for six models
  diversity.csv      pages by number of wrong base models, and errors of the best stack
  phi.csv            error correlation (phi) between the four base models of the best stack
  mean_rank.csv      mean F1 rank over the five CV folds (Friedman/Nemenyi)
  fold_f1.csv        F1 of every model on every CV fold
  lgbm_contrib_A.npz TreeSHAP contributions of LightGBM on the A test pages
  gain_AB.csv        LightGBM gain shares, trained on A and on B

Needs runs/main, runs/reverse and DATA_DIR/CompPhish/features.csv.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import confusion_matrix, roc_auc_score

import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # find paths.py, figstyle.py
from build_cross import MAIN, REV, EXTRA, DATA_DIR, ORDER

E = EXTRA
E.mkdir(parents=True, exist_ok=True)
PA = pd.read_parquet(MAIN / "preds/test_predictions_all.parquet")

# Confusion matrices at threshold 0.5
for m in ["stack_tab+url+html(noflag)", "stack_all(+transformers)", "hybrid_gated", "tab_CatBoost"]:
    print(m, confusion_matrix(PA.label, (PA[m] >= 0.5).astype(int)).ravel())

# Reliability bins
rows = []
for m in ["stack_all(+transformers)", "stack_tab+url+html(noflag)", "hybrid_gated", "tab_CatBoost",
          "url_distilbert-base-uncased", "html_TFIDF_LR"]:
    b = np.clip((PA[m] * 10).astype(int), 0, 9)
    g = PA.groupby(b).agg(p=(m, "mean"), y=("label", "mean"), n=("label", "size")).reset_index()
    g["model"] = m
    rows.append(g)
pd.concat(rows).to_csv(E / "calib.csv", index=False)

# Error diversity of the four base models of the best stack
base = ["tab_LightGBM", "url_charTFIDF_LR", "url_charCNN", "html_TFIDF_LR"]
stack = "stack_tab+url+html(noflag)"
Er = pd.DataFrame({m: ((PA[m] >= 0.5).astype(int) != PA.label).astype(int) for m in base + [stack]})
nw = Er[base].sum(axis=1)
div = pd.DataFrame({"k": range(5), "pages": [int((nw == k).sum()) for k in range(5)],
                    "stack_wrong": [int(Er.loc[nw == k, stack].sum()) for k in range(5)]})
print(div)
div.to_csv(E / "diversity.csv", index=False)
Er[base].corr().to_csv(E / "phi.csv")

# Fold ranks by F1 (rank 1 = best) for the Friedman/Nemenyi test
F = pd.read_csv(MAIN / "tables/cv_fold_metrics.csv")
F = F[F.model.isin(ORDER)].copy()
F["rank"] = F.groupby("fold")["f1"].rank(ascending=False)
F.groupby("model")["rank"].mean().sort_values().to_csv(E / "mean_rank.csv")
F[["model", "fold", "f1"]].to_csv(E / "fold_f1.csv", index=False)

# LightGBM refitted on the A training split with the released features (F7/F8 refitted)
ft = pd.read_csv(DATA_DIR / "CompPhish/features.csv").drop_duplicates("url")
FEAT = [c for c in ft.columns if c not in ("serial_number", "url", "label")]
tr_ids = pd.read_parquet(MAIN / "preds/oof_predictions_all.parquet").serial_number
te_ids = PA.serial_number
TR = ft[ft.serial_number.isin(tr_ids)].copy()
TE = ft[ft.serial_number.isin(te_ids)].copy()
mu = TR[TR.label == 1].url_length.mean()
md = TR[TR.label == 1].domain_length.mean()
for D in (TR, TE):
    D["url_more_than_mean"] = (D.url_length > mu).astype(int)
    D["domain_more_than_mean"] = (D.domain_length > md).astype(int)
m = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=63, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, random_state=42, verbose=-1)
m.fit(TR[FEAT], TR.label)
print("refit test ROC-AUC", round(roc_auc_score(TE.label, m.predict_proba(TE[FEAT])[:, 1]), 4))
contrib = m.predict(TE[FEAT], pred_contrib=True)[:, :-1]
np.savez(E / "lgbm_contrib_A.npz", contrib=contrib, X=TE[FEAT].values, feat=np.array(FEAT))
gA = pd.Series(m.booster_.feature_importance("gain"), index=FEAT)
gB = pd.read_csv(REV / "tables/train2021_lightgbm_gain.csv", index_col=0)["gain"]
pd.DataFrame({"A": gA / gA.sum(), "B": gB / gB.sum()}).fillna(0).to_csv(E / "gain_AB.csv")
