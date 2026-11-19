"""Step 4: results table and figures (confusion matrix, training curves, SHAP).

Usage: python src/make_figures.py
Writes results/results_table.csv and reports/figures/*.png.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGS, RESULTS

plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 300})
MODELS = [("majority", "Majority class"), ("tfidf_lr", "TF-IDF + LR"), ("lightgbm_style", "LightGBM (style)"),
          ("deberta_text", "DeBERTa-v3 (text only)"), ("sa_deberta", "SA-DeBERTa (proposed)"),
          ("sa_deberta_calibrated", "SA-DeBERTa + temperature"), ("sa_deberta_ensemble", "SA-DeBERTa-Ens")]

rows = []
for key, name in MODELS:
    f = RESULTS / f"{key}.json"
    if not f.exists():
        continue
    r = json.loads(f.read_text())
    rows.append({"key": key, "Model": name, "Log loss": r["log_loss"], "Accuracy (%)": 100 * r["accuracy"],
                 "Precision (%)": 100 * r["precision"], "Recall (%)": 100 * r["recall"],
                 "F1-score (%)": 100 * r["f1"], "Swap consistency (%)": 100 * r.get("swap_consistency", np.nan)})
table = pd.DataFrame(rows).drop(columns="key").round(3)
table.to_csv(RESULTS / "results_table.csv", index=False)
print(table.to_string(index=False))

# Fig. 3 confusion matrix of the proposed model (counts and row-normalised %).
best = "sa_deberta" if (RESULTS / "sa_deberta.json").exists() else rows[-1]["key"]
cm = np.array(json.loads((RESULTS / f"{best}.json").read_text())["confusion"])
pct = cm / cm.sum(1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(3.3, 2.8))
ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center",
                color="white" if pct[i, j] > 55 else "black", fontsize=8)
short = ["A wins", "B wins", "Tie"]
ax.set_xticks(range(3), short); ax.set_yticks(range(3), short)
ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
fig.tight_layout(); fig.savefig(FIGS / "Fig3_confusion_matrix.png"); plt.close(fig)

# Fig. 4 training/validation loss and accuracy curves for both DeBERTa models.
fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
for key, name, c in [("deberta_text", "Text-only", "#888888"), ("sa_deberta", "SA-DeBERTa", "#1f5fa8")]:
    f = RESULTS / f"{key}_history.json"
    if not f.exists():
        continue
    h = pd.DataFrame(json.loads(f.read_text())).drop_duplicates("epoch", keep="first")  # drop 1-batch tail record
    axes[0].plot(h.epoch, h.train_loss, "--", color=c, label=f"{name} train")
    axes[0].plot(h.epoch, h.val_loss, "-o", ms=3, color=c, label=f"{name} val")
    axes[1].plot(h.epoch, 100 * h.train_acc, "--", color=c, label=f"{name} train")
    axes[1].plot(h.epoch, 100 * h.val_acc, "-o", ms=3, color=c, label=f"{name} val")
axes[0].set_ylabel("Log loss"); axes[1].set_ylabel("Accuracy (%)")
for a in axes:
    a.set_xlabel("Epoch"); a.grid(alpha=0.3); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIGS / "Fig4_training_curves.png"); plt.close(fig)

# Fig. 5 SHAP importance of style features (LightGBM).
f = RESULTS / "shap_lightgbm.json"
if f.exists():
    imp = json.loads(f.read_text())["mean_abs_shap"]
    pretty = {"len_diff": "Log-length difference", "word_diff": "Word-count difference", "log_chars": "Log chars",
              "log_words": "Log words", "newlines": "Line breaks", "refusal": "Refusal phrase",
              "code_blocks": "Code blocks", "list_items": "List items", "headings": "Headings"}
    def nice(n):
        base, _, side = n.rpartition("_")
        return f"{pretty[base]} ({side.upper()})" if base in pretty else pretty.get(n, n)
    names, vals = [nice(n) for n in list(imp)[:10]][::-1], list(imp.values())[:10][::-1]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.barh(names, vals, color="#1f5fa8")
    ax.set_xlabel("Mean |SHAP value|"); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIGS / "Fig5_shap_style.png"); plt.close(fig)
print("figures written to", FIGS)
