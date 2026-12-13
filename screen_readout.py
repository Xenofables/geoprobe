"""
Which models can answer a circle_inside question INSTANTLY (no thinking) from their internal state?

A causal test with an instant answer is clean only if that answer depends on the problem: with
thinking, the model can redo the math in text, so nudging its internal state changes nothing (job
8907510); Qwen3-1.7B's instant answer was "no" on 99% of problems (job 8907430). This screen
measures, per model, on --n balanced problems (one forward pass each, common.answer_now_prompt):
  accuracy   answer = yes when score > 0
  says_yes   share of "yes" answers (0.5 is unbiased)
  auroc      does the score order inside above outside? (bias-free; 0.5 = no information)
  acc_median accuracy when the cut is the median score, i.e. with the bias removed

Usage:
  python screen_readout.py --models Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B \
      --data data/geometry_notations.jsonl --out results/screen_readout.csv
"""
import argparse
import csv
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from common import answer_now_prompt, load_jsonl, load_model, yes_no_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--family", default="circle_inside")
    ap.add_argument("--notation", default="cartesian")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    rng = np.random.default_rng(args.seed)
    rows = [r for r in load_jsonl(args.data) if r["family"] == args.family and r["notation"] == args.notation]
    yes_rows = [r for r in rows if r["answer"] == "yes"]
    no_rows = [r for r in rows if r["answer"] == "no"]
    pick = [yes_rows[i] for i in rng.choice(len(yes_rows), args.n // 2, replace=False)] + \
           [no_rows[i] for i in rng.choice(len(no_rows), args.n // 2, replace=False)]
    truth = np.array([r["answer"] == "yes" for r in pick])

    table = []
    for name in args.models:
        tok, model = load_model(name)
        tok.padding_side = "left"
        yes, no = yes_no_ids(tok)
        texts = [answer_now_prompt(tok, r["prompt"]) for r in pick]
        scores = []
        for b in range(0, len(texts), args.batch_size):
            enc = tok(texts[b:b + args.batch_size], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            pos = (enc["attention_mask"].cumsum(1) - 1).clamp(min=0)
            with torch.no_grad():
                lp = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
            scores.append((lp[:, yes].logsumexp(-1) - lp[:, no].logsumexp(-1)).cpu().numpy())
        s = np.concatenate(scores)
        row = dict(model=name, n=len(s), accuracy=float(((s > 0) == truth).mean()), says_yes=float((s > 0).mean()),
                   auroc=float(roc_auc_score(truth, s)), acc_median=float(((s > np.median(s)) == truth).mean()),
                   mean_score=float(s.mean()))
        table.append(row)
        print(f"{name:20s} accuracy {row['accuracy']:.2f} | says yes {row['says_yes']:.2f} | AUROC {row['auroc']:.3f}"
              f" | accuracy with bias removed {row['acc_median']:.2f} | mean score {row['mean_score']:+.2f}")
        del model
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
