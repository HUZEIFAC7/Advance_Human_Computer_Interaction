"""Step 1: clean the Chatbot Arena data and make prompt-grouped 80/10/10 splits.

Usage: python src/prepare.py
Writes data/processed/{train,val,test}.pkl and results/data_stats.json.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import PROC, RAW, RESULTS, SEED, parse_turns, style_features

df = pd.read_csv(RAW)
stats = {"raw_rows": len(df), "n_models": int(pd.concat([df.model_a, df.model_b]).nunique())}
df["label"] = df[["winner_model_a", "winner_model_b", "winner_tie"]].values.argmax(1)
stats["raw_class_counts"] = df.label.value_counts().sort_index().tolist()
stats["multi_turn_share"] = float((df.prompt.map(lambda s: len(json.loads(s))) > 1).mean())

# 1. Parse JSON lists into plain text; drop rows with missing (null) turns or empty responses.
for col in ("prompt", "response_a", "response_b"):
    df[col] = df[col].map(parse_turns)
bad = df[["prompt", "response_a", "response_b"]].isna().any(axis=1)
bad |= (df.response_a.str.strip() == "") | (df.response_b.str.strip() == "")
stats["dropped_null_or_empty"] = int(bad.sum())
df = df[~bad]

# 2. Remove duplicate battles (same prompt and same pair of responses).
before = len(df)
df = df.drop_duplicates(subset=["prompt", "response_a", "response_b"])
stats["dropped_duplicates"] = before - len(df)
stats["clean_rows"] = len(df)
stats["clean_class_counts"] = df.label.value_counts().sort_index().tolist()

# Length bias in the cleaned data (share of non-tie battles won by the longer response).
nt = df[df.label < 2]
longer_a = nt.response_a.str.len() > nt.response_b.str.len()
stats["longer_wins_non_tie"] = float(((longer_a & (nt.label == 0)) | (~longer_a & (nt.label == 1))).mean())
stats["resp_chars_median"] = float(pd.concat([df.response_a, df.response_b]).str.len().median())

# 3. Split 80/10/10, keeping every battle with the same prompt in the same split.
groups = df.prompt.str.strip().str.lower()
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_idx, rest_idx = next(gss.split(df, groups=groups))
rest = df.iloc[rest_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
va_idx, te_idx = next(gss2.split(rest, groups=groups.iloc[rest_idx]))
splits = {"train": df.iloc[tr_idx], "val": rest.iloc[va_idx], "test": rest.iloc[te_idx]}

cols = ["id", "model_a", "model_b", "prompt", "response_a", "response_b", "label"]
for name, part in splits.items():
    part = part[cols].reset_index(drop=True)
    part.attrs = {}
    feats = style_features(part.response_a.tolist(), part.response_b.tolist())
    part.to_pickle(PROC / f"{name}.pkl")
    np.save(PROC / f"{name}_style.npy", feats)
    stats[f"{name}_rows"] = len(part)
    stats[f"{name}_class_counts"] = part.label.value_counts().sort_index().tolist()

(RESULTS / "data_stats.json").write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))
