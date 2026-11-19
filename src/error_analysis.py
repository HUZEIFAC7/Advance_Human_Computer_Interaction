"""Step 5: error analysis of the DeBERTa models on the test set.

Usage: python src/error_analysis.py
Writes results/error_analysis.json.
"""
import json

import numpy as np
import pandas as pd

from common import PROC, RAW, RESULTS

te = pd.read_pickle(PROC / "test.pkl")
raw = pd.read_csv(RAW, usecols=["id", "prompt"])
turns = te.id.map(dict(zip(raw.id, raw.prompt.map(lambda s: len(json.loads(s)))))).values
S = np.load(PROC / "test_style.npy")
y = te.label.values
la, lb = te.response_a.str.len().values, te.response_b.str.len().values
words = (te.response_a.str.split().str.len() + te.response_b.str.split().str.len()).values
groups = {
    "all": np.ones(len(te), bool),
    "single_turn": turns == 1,
    "multi_turn": turns > 1,
    "length_ratio<1.25": np.maximum(la, lb) / np.minimum(la, lb) < 1.25,
    "length_ratio>=2": np.maximum(la, lb) / np.minimum(la, lb) >= 2,
    "long_pair(>600_words_total)": words > 600,
    "any_code_block": (S[:, 5] + S[:, 12]) > 0,
    "any_refusal": (S[:, 6] + S[:, 13]) > 0,
}
out = {"n": {k: int(v.sum()) for k, v in groups.items()}}
for model in ("sa_deberta", "deberta_text", "sa_deberta_ensemble"):
    f = RESULTS / f"{model}_test_proba.npy"
    if not f.exists():
        continue
    proba = np.load(f)
    pred = proba.argmax(1)
    nt = y < 2
    # Non-tie accuracy: on battles the user did not call a tie, pick A or B by comparing P(A) and P(B).
    out[model + "_nontie_acc"] = round(float(((proba[nt, 1] > proba[nt, 0]).astype(int) == y[nt]).mean()), 4)
    out[model] = {k: round(float((pred[m] == y[m]).mean()), 4) for k, m in groups.items()}
    out[model + "_per_class_recall"] = {c: round(float((pred[y == i] == i).mean()), 4)
                                        for i, c in enumerate(["A", "B", "tie"])}
    out[model + "_pred_share"] = np.bincount(pred, minlength=3).round(4).tolist()
    longer = np.where(la > lb, 0, 1)
    out[model + "_predicts_longer_when_nontie_pred"] = round(float((pred[pred < 2] == longer[pred < 2]).mean()), 4)
    out["users_choose_longer_nontie"] = round(float((y[nt] == longer[nt]).mean()), 4)
(RESULTS / "error_analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
