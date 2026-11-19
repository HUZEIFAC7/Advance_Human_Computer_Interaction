"""Step 2: baselines B1-B3 (majority class, TF-IDF + logistic regression, LightGBM on style).

Usage: python src/baselines.py
Writes results/<model>.json and results/shap_lightgbm.json.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import (PROC, RESULTS, SEED, STYLE_NAMES, SWAP_LABEL, evaluate,
                    swap_style, unswap_proba)

tr, va, te = (pd.read_pickle(PROC / f"{s}.pkl") for s in ("train", "val", "test"))
Str, Sva, Ste = (np.load(PROC / f"{s}_style.npy") for s in ("train", "val", "test"))
ytr, yva, yte = tr.label.values, va.label.values, te.label.values


def save(name, res):
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=2))
    print(name, {k: round(v, 4) for k, v in res.items() if isinstance(v, float)}, flush=True)


# ---- B0 Majority class: always predict the training-set class prior (most frequent class).
prior = np.bincount(ytr, minlength=3) / len(ytr)
p = np.tile(prior, (len(te), 1))
save("majority", evaluate(yte, p, p))

# ---- B1 TF-IDF + multinomial logistic regression on [tfidf(A), tfidf(B), tfidf(A)-tfidf(B)].
vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
vec.fit(pd.concat([tr.response_a, tr.response_b]))


def tfidf_pair(a, b):
    A, B = vec.transform(a), vec.transform(b)
    return hstack([A, B, A - B]).tocsr()


Xtr = tfidf_pair(tr.response_a, tr.response_b)
Xtr_sw = tfidf_pair(tr.response_b, tr.response_a)
Xtr_aug = vstack([Xtr, Xtr_sw])
ytr_aug = np.concatenate([ytr, SWAP_LABEL[ytr]])
Xva = tfidf_pair(va.response_a, va.response_b)
best = None
for C in (0.03, 0.1, 0.3):
    lr = LogisticRegression(C=C, max_iter=2000, random_state=SEED).fit(Xtr_aug, ytr_aug)
    ll = evaluate(yva, lr.predict_proba(Xva))["log_loss"]
    print(f"  LR C={C} val log loss {ll:.4f}", flush=True)
    if best is None or ll < best[0]:
        best = (ll, C, lr)
lr = best[2]
Xte, Xte_sw = tfidf_pair(te.response_a, te.response_b), tfidf_pair(te.response_b, te.response_a)
p, ps = lr.predict_proba(Xte), unswap_proba(lr.predict_proba(Xte_sw))
res = evaluate(yte, (p + ps) / 2, ps)
np.save(RESULTS / "tfidf_lr_test_proba.npy", (p + ps) / 2)
Xva_sw = tfidf_pair(va.response_b, va.response_a)
np.save(RESULTS / "tfidf_lr_val_proba.npy", (lr.predict_proba(Xva) + unswap_proba(lr.predict_proba(Xva_sw))) / 2)
res["best_C"] = best[1]
save("tfidf_lr", res)

# ---- B2 LightGBM on the 16 style features (with swap augmentation).
Str_aug = np.vstack([Str, swap_style(Str)])
params = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=31,
              min_child_samples=50, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=1.0, seed=SEED, verbose=-1)
dtr = lgb.Dataset(Str_aug, ytr_aug, feature_name=STYLE_NAMES)
dva = lgb.Dataset(Sva, yva, reference=dtr)
gbm = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                callbacks=[lgb.early_stopping(100, verbose=False)])
p = gbm.predict(Ste, num_iteration=gbm.best_iteration)
ps = unswap_proba(gbm.predict(swap_style(Ste), num_iteration=gbm.best_iteration))
res = evaluate(yte, (p + ps) / 2, ps)
np.save(RESULTS / "lightgbm_style_test_proba.npy", (p + ps) / 2)
bi = gbm.best_iteration
np.save(RESULTS / "lightgbm_style_val_proba.npy",
        (gbm.predict(Sva, num_iteration=bi) + unswap_proba(gbm.predict(swap_style(Sva), num_iteration=bi))) / 2)
res["best_iteration"] = gbm.best_iteration
save("lightgbm_style", res)

# SHAP: mean |SHAP| per style feature, averaged over the three classes, on 3,000 test pairs.
expl = shap.TreeExplainer(gbm)
sv = expl.shap_values(Ste[:3000])
sv = np.stack(sv, -1) if isinstance(sv, list) else sv  # (n, features, classes)
imp = np.abs(sv).mean(axis=(0, 2))
shap_res = {"mean_abs_shap": dict(sorted(zip(STYLE_NAMES, imp.round(5).tolist()), key=lambda x: -x[1])),
            "mean_shap_class_A": dict(zip(STYLE_NAMES, sv[:, :, 0].mean(0).round(5).tolist()))}
np.save(RESULTS / "shap_values_lgbm.npy", sv[:, :, 0])
(RESULTS / "shap_lightgbm.json").write_text(json.dumps(shap_res, indent=2))
print(json.dumps(shap_res["mean_abs_shap"], indent=1))
