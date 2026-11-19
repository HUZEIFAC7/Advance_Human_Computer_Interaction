"""Shared helpers: paths, text parsing, style features and evaluation metrics."""
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "arena-human-preference-55k" / "train.csv"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGS = ROOT / "reports" / "figures"
for d in (PROC, RESULTS, FIGS):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASSES = ["A preferred", "B preferred", "Tie"]  # label ids 0, 1, 2


def parse_turns(s):
    """Prompts/responses are JSON lists of strings (one per turn); None marks a missing turn."""
    try:
        turns = json.loads(s)
    except (TypeError, ValueError):
        return None
    if not isinstance(turns, list) or any(t is None for t in turns):
        return None
    return "\n\n".join(t.strip() for t in turns)


# ---------------------------------------------------------------- style features
REFUSAL = re.compile(
    r"\b(i'?m sorry|i apologi[sz]e|as an ai|i cannot|i can'?t|i am unable|i'?m unable|"
    r"i'?m not able|i am not able|i do not have the ability|it is not appropriate)\b", re.I)
HEADING = re.compile(r"^\s{0,3}#{1,6}\s", re.M)
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.M)
BOLD = re.compile(r"\*\*[^*\n]+\*\*")

PER_RESPONSE = ["log_chars", "log_words", "newlines", "headings", "list_items", "code_blocks", "refusal"]
STYLE_NAMES = [f"{f}_{s}" for s in ("a", "b") for f in PER_RESPONSE] + ["len_diff", "word_diff"]


def _resp_feats(t):
    words = len(t.split())
    return [np.log1p(len(t)), np.log1p(words), t.count("\n"), len(HEADING.findall(t)),
            len(LIST_ITEM.findall(t)), t.count("```") // 2, float(bool(REFUSAL.search(t[:300])))]


def style_features(resp_a, resp_b):
    """16 features: 7 per response (A then B) + log-length and word-count differences."""
    rows = []
    for a, b in zip(resp_a, resp_b):
        fa, fb = _resp_feats(a), _resp_feats(b)
        rows.append(fa + fb + [fa[0] - fb[0], len(a.split()) - len(b.split())])
    return np.asarray(rows, dtype=np.float32)


def swap_style(X):
    """Style features of the swapped pair (B shown first)."""
    k = len(PER_RESPONSE)
    return np.hstack([X[:, k:2 * k], X[:, :k], -X[:, 2 * k:]])


SWAP_LABEL = np.array([1, 0, 2])  # A<->B, tie stays tie


def unswap_proba(p_swapped):
    """Map probabilities predicted on swapped pairs back to the original orientation."""
    return p_swapped[:, [1, 0, 2]]


# ---------------------------------------------------------------- metrics
def evaluate(y, proba, proba_swapped=None):
    """All Section 3.7 metrics. If proba_swapped is given, it is the model's output on the
    A/B-swapped test pairs (already mapped back), used for swap consistency."""
    proba = np.clip(proba, 1e-7, 1)
    proba = proba / proba.sum(1, keepdims=True)
    pred = proba.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    out = {
        "log_loss": float(log_loss(y, proba, labels=[0, 1, 2])),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(p), "recall": float(r), "f1": float(f),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }
    if proba_swapped is not None:
        out["swap_consistency"] = float((proba_swapped.argmax(1) == pred).mean())
    return out
