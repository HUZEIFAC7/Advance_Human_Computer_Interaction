"""Step 3: fine-tune DeBERTa-v3-base as a pairwise cross-encoder.

  --mode text   -> baseline B3, text-only DeBERTa
  --mode style  -> proposed SA-DeBERTa (text encoder + style-feature MLP)

Usage: python src/train_deberta.py --mode style
Writes results/<run>.json, results/<run>_history.json and results/<run>_test_proba.npy.
"""
import argparse
import os

os.environ.setdefault("PYTORCH_JIT", "0")  # DeBERTa's TorchScript helpers stall with dynamic shapes
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from common import PROC, RESULTS, SEED, SWAP_LABEL, evaluate, swap_style, unswap_proba

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["text", "style"], required=True)
ap.add_argument("--backbone", default=str(Path(__file__).resolve().parents[1] / "models" / "deberta-v3-base"))
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--prompt_len", type=int, default=96)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--head_lr", type=float, default=1e-4)
ap.add_argument("--evals_per_epoch", type=int, default=8)
ap.add_argument("--val_subset", type=int, default=1500)
ap.add_argument("--train_frac", type=float, default=1.0)
ap.add_argument("--grad_ckpt", action="store_true")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--init", default="", help="start from these weights (e.g. a previous epoch's best model)")
ap.add_argument("--run", default="", help="run name (default: sa_deberta / deberta_text)")
ap.add_argument("--epoch_offset", type=int, default=0, help="epochs already trained before --init")
ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after this many optimizer steps")
args = ap.parse_args()
RUN = args.run or ("sa_deberta" if args.mode == "style" else "deberta_text")

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
dev = torch.device("cuda")
tok = AutoTokenizer.from_pretrained(args.backbone)

tr, va, te = (pd.read_pickle(PROC / f"{s}.pkl") for s in ("train", "val", "test"))
S = {s: np.load(PROC / f"{s}_style.npy") for s in ("train", "val", "test")}
if args.train_frac < 1:
    keep = tr.sample(frac=args.train_frac, random_state=SEED).index.values
    tr, S["train"] = tr.loc[keep].reset_index(drop=True), S["train"][keep]
mu, sd = S["train"].mean(0), S["train"].std(0) + 1e-6  # standardise style features (train stats)


def encode(texts, n):
    return tok(list(texts), add_special_tokens=False, truncation=True, max_length=n)["input_ids"]


def tokenize(df):
    r = args.max_len
    return encode(df.prompt, args.prompt_len), encode(df.response_a, r), encode(df.response_b, r)


class PairData(Dataset):
    """[CLS] prompt [SEP] response_1 [SEP] response_2 [SEP]; responses share the remaining budget."""

    def __init__(self, df, style, swap):  # swap: "random" (train), True or False (eval)
        self.p, self.a, self.b = tokenize(df)
        self.y, self.style, self.swap = df.label.values, style, swap

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        p, a, b, y, s = self.p[i], self.a[i], self.b[i], self.y[i], self.style[i:i + 1]
        do_swap = random.random() < 0.5 if self.swap == "random" else self.swap
        if do_swap:
            a, b, y, s = b, a, SWAP_LABEL[y], swap_style(s)
        budget = args.max_len - 4 - len(p)
        la = lb = budget // 2
        if len(a) < la: lb = budget - len(a)
        elif len(b) < lb: la = budget - len(b)
        cls, sep = tok.cls_token_id, tok.sep_token_id
        ids = [cls] + p + [sep] + a[:la] + [sep] + b[:lb] + [sep]
        s = ((s - mu) / sd).astype(np.float32)[0]
        return ids, s, int(y)


def collate(batch):
    n = max(len(x[0]) for x in batch)
    n = min(args.max_len, -(-n // 64) * 64)  # pad to a multiple of 64 to limit distinct shapes
    ids = torch.full((len(batch), n), tok.pad_token_id)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (x, _, _) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
    return ids, mask, torch.tensor(np.stack([x[1] for x in batch])), torch.tensor([x[2] for x in batch])


class CrossEncoder(nn.Module):
    def __init__(self, use_style):
        super().__init__()
        self.enc = AutoModel.from_pretrained(args.backbone)
        if args.grad_ckpt:
            self.enc.gradient_checkpointing_enable()
        h = self.enc.config.hidden_size
        self.use_style = use_style
        self.style_mlp = nn.Sequential(nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU()) if use_style else None
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h + (64 if use_style else 0), 256), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(256, 3))

    def forward(self, ids, mask, style):
        hs = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(hs.dtype)
        z = (hs * m).sum(1) / m.sum(1)  # mean pooling
        if self.use_style:
            z = torch.cat([z, self.style_mlp(style.to(z.dtype))], -1)
        return self.head(z)


@torch.no_grad()
def predict(model, data, bs=4):
    model.eval()
    order = np.argsort([len(x) for x in data.a])  # length-sorted batches for speed
    sub = torch.utils.data.Subset(data, order)
    out = []
    torch.cuda.empty_cache()
    for bi, (ids, mask, s, _) in enumerate(DataLoader(sub, batch_size=bs, collate_fn=collate, num_workers=0)):
        if bi and bi % 250 == 0:
            print(f"    predict {bi * bs}/{len(sub)}", flush=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(ids.to(dev), mask.to(dev), s.to(dev)).float().softmax(-1).cpu())
    p = torch.cat(out).numpy()
    res = np.empty_like(p); res[order] = p
    torch.cuda.empty_cache()
    model.train()
    return res


print(f"[{RUN}] tokenising ...", flush=True)
t0 = time.time()
train_ds = PairData(tr, S["train"], "random")
vsub = va.sample(n=min(args.val_subset, len(va)), random_state=SEED)
val_sub_ds = PairData(vsub.reset_index(drop=True), S["val"][vsub.index.values], False)
print(f"  done in {time.time() - t0:.0f}s; train {len(train_ds)}", flush=True)

model = CrossEncoder(args.mode == "style").to(dev)
if args.init:
    model.load_state_dict(torch.load(args.init, map_location="cpu"))
    print(f"[{RUN}] initialised from {args.init}", flush=True)
enc_params = list(model.enc.parameters())
other = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr}, {"params": other, "lr": args.head_lr}],
                        weight_decay=0.01)
# Fixed, seeded batch order so that a run can be resumed exactly where it stopped.
N = len(train_ds)
batches_per_epoch = (N // args.bs) // args.accum * args.accum
order = np.concatenate([np.random.RandomState(SEED + args.epoch_offset + e).permutation(N)[:batches_per_epoch * args.bs]
                        for e in range(args.epochs)]).reshape(-1, args.bs)
steps_per_epoch = batches_per_epoch // args.accum
total = steps_per_epoch * args.epochs if not args.max_steps else args.max_steps
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
eval_every = max(1, steps_per_epoch // args.evals_per_epoch)
lossf = nn.CrossEntropyLoss()
CKPT_DIR = Path(__file__).resolve().parents[1] / "models"
CKPT, BEST = CKPT_DIR / f"{RUN}_ckpt.pt", CKPT_DIR / f"{RUN}_best.pt"

history, best_ll, step, prev_minutes = [], math.inf, 0, 0.0
if args.resume and CKPT.exists():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    step, history, best_ll = ck["step"], ck["history"], ck["best_ll"]
    prev_minutes = history[-1]["minutes"] if history else 0.0
    random.seed(SEED + step); torch.manual_seed(SEED + step)
    del ck
    print(f"[{RUN}] resumed at step {step}/{total}", flush=True)

loader = DataLoader(train_ds, batch_sampler=order[step * args.accum:total * args.accum].tolist(),
                    collate_fn=collate, num_workers=2)
run_loss, run_correct, run_n = 0.0, 0, 0
t0 = time.time() - prev_minutes * 60
start_step = step
model.train()
for it, (ids, mask, s, y) in enumerate(loader):
    ids, mask, s, y = ids.to(dev), mask.to(dev), s.to(dev), y.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids, mask, s)
    loss = lossf(logits.float(), y)
    (loss / args.accum).backward()
    run_loss += loss.item() * len(y); run_correct += (logits.argmax(-1) == y).sum().item(); run_n += len(y)
    if (it + 1) % args.accum:
        continue
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % eval_every == 0 or step == total:
        ev = evaluate(val_sub_ds.y, predict(model, val_sub_ds))
        rec = {"step": step, "epoch": round(args.epoch_offset + step / steps_per_epoch, 3), "train_loss": run_loss / run_n,
               "train_acc": run_correct / run_n, "val_loss": ev["log_loss"], "val_acc": ev["accuracy"],
               "minutes": (time.time() - t0) / 60}
        history.append(rec)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        run_loss, run_correct, run_n = 0.0, 0, 0
        if ev["log_loss"] < best_ll:
            best_ll = ev["log_loss"]
            torch.save(model.state_dict(), BEST)
        (RESULTS / f"{RUN}_history.json").write_text(json.dumps(history, indent=1))
    if step % eval_every == 0 or step % 150 == 0:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "history": history, "best_ll": best_ll}, CKPT)
    if step % 50 == 0:
        el = time.time() - t0
        rate = (time.time() - t0 - prev_minutes * 60) / max(1, step - start_step)
        print(f"  step {step}/{total}  {el / 60:.1f} min  eta {rate * (total - step) / 60:.1f} min", flush=True)
    if step >= total:
        break

model.load_state_dict(torch.load(BEST, map_location="cpu"))
best = (best_ll,)
print(f"[{RUN}] best val-subset log loss {best[0]:.4f}; final evaluation ...", flush=True)
pv = predict(model, PairData(va, S["val"], False))
pvs = unswap_proba(predict(model, PairData(va, S["val"], True)))
val_full = evaluate(va.label.values, (pv + pvs) / 2, pvs)
np.save(RESULTS / f"{RUN}_val_proba.npy", (pv + pvs) / 2)
p = predict(model, PairData(te, S["test"], False))
ps = unswap_proba(predict(model, PairData(te, S["test"], True)))
res = evaluate(te.label.values, (p + ps) / 2, ps)
res["single_order"] = {k: v for k, v in evaluate(te.label.values, p).items() if k != "confusion"}
res["val"] = {k: v for k, v in val_full.items() if k != "confusion"}
res["train_minutes"] = (time.time() - t0) / 60
res["args"] = vars(args)
np.save(RESULTS / f"{RUN}_test_proba.npy", (p + ps) / 2)
(RESULTS / f"{RUN}.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: v for k, v in res.items() if k not in ("args",)}, indent=1))
