"""Step 6: calibration and ensemble, fitted on the validation set only.

(a) Temperature scaling of SA-DeBERTa.
(b) SA-DeBERTa ensemble: weighted geometric mean of SA-DeBERTa, TF-IDF + LR and LightGBM
    probabilities followed by a temperature; weights and temperature minimise validation log loss.
Usage: python src/ensemble.py
Writes results/sa_deberta_calibrated.json, results/sa_deberta_ensemble.json (+ test probabilities).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from common import PROC, RESULTS, evaluate

yva = pd.read_pickle(PROC / "val.pkl").label.values
yte = pd.read_pickle(PROC / "test.pkl").label.values
main = sys.argv[1] if len(sys.argv) > 1 else "sa_deberta"
members = [m for m in (main, "tfidf_lr", "lightgbm_style") if (RESULTS / f"{m}_val_proba.npy").exists()]
logp = {s: [np.log(np.clip(np.load(RESULTS / f"{m}_{s}_proba.npy"), 1e-7, 1)) for m in members] for s in ("val", "test")}


def combine(params, split, k):
    w, t = params[:k], params[-1]
    z = sum(wi * lp for wi, lp in zip(w, logp[split][:k]))
    return softmax(z / t, axis=1)


def nll(params, k):
    p = combine(params, "val", k)
    return -np.log(p[np.arange(len(yva)), yva] + 1e-12).mean()


def fit(k):
    x0 = np.r_[np.ones(k) / k * (k > 1) + (k == 1), 1.0]
    bounds = [(0, 3)] * k + [(0.3, 3)]
    r = minimize(nll, x0, args=(k,), bounds=bounds, method="L-BFGS-B")
    return r.x


out = {}
for name, k in [(f"{main}_calibrated", 1), (f"{main}_ensemble", len(members))]:
    if k > len(members) or (k == 1 and members[0] != main):
        continue
    params = fit(k)
    pte = combine(params, "test", k)
    res = evaluate(yte, pte)
    res["members"] = members[:k]
    res["weights"] = params[:k].round(4).tolist()
    res["temperature"] = round(float(params[-1]), 4)
    res["val_log_loss"] = float(nll(params, k))
    np.save(RESULTS / f"{name}_test_proba.npy", pte)
    (RESULTS / f"{name}.json").write_text(json.dumps(res, indent=2))
    out[name] = {k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in res.items() if k2 != "confusion"}
print(json.dumps(out, indent=1))
