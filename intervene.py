"""
Causal tests on circle_inside: does the model USE its internal inside/outside representation?

Readout. The model solves each problem normally: Phase 1 chat prompt (thinking on), Qwen3's
recommended sampling, answer parsed from \\boxed{} after </think> (common.is_correct). An
answer that only follows the problem when the model reasons is the only kind an intervention
can meaningfully change; an instant yes/no without thinking ignored the problem (job 8907430:
"no" on 99%, 51% correct).

Where we intervene: block --layer's output at the prompt's template tail (every prompt token
after the problem text) and at every generated token. The tokens holding the numbers are left
alone, so the model can still re-read them: a strict test.

Experiment 1, steering. d = mean activation of outside problems - mean of inside problems at
--layer (training split of the saved Phase 1 activations): the model's own inside->outside gap.
Inside problems get +alpha*d (pushed toward "outside"), outside problems -alpha*d. Controls of
the same length: a random direction, and the inside-probe direction (signed the same way).
If the model uses this representation, accuracy falls as alpha grows along d, much less along
the random direction.

Experiment 2, patching. Each inside problem A is paired with an outside problem B. At layer L,
A's template-tail states are replaced by B's (prompt only); then A is solved. Rate at which A
gets B's answer, per layer.

Self-checks (the run stops if one fails): the hooked block's output equals hidden_states[layer];
the live prompt_end activation matches the saved Phase 1 activation the directions came from.

Usage:
  python intervene.py --model Qwen/Qwen3-1.7B --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-1.7b_geometry_notations_prompt --out results/qwen3-1.7b_intervene
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from common import char_to_token, chat_prompt, is_correct, load_jsonl, load_model
from train_probes import GRID, INK, INK2, SERIES, Probe, build_targets, group_split

FAMILY = "circle_inside"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--acts", required=True, help="Phase 1 activations of --data (extract_activations.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--notation", default="cartesian")
    ap.add_argument("--layer", type=int, default=17, help="steering layer (hidden_states index)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[1.0, 2.0], help="push sizes, in units of d")
    ap.add_argument("--patch_layers", type=int, nargs="+", default=[8, 12, 16, 20, 24])
    ap.add_argument("--n", type=int, default=60, help="test problems (half inside, half outside)")
    ap.add_argument("--batch_size", type=int, default=30)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    # Qwen3's recommended thinking-mode sampling (as in generate_traces.py); greedy tends to loop
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------ directions from the saved Phase 1 activations
    index = json.load(open(os.path.join(args.acts, "index.json")))
    by_id = {r["id"]: r for r in load_jsonl(args.data)}
    ii = np.array([i for i, rid in enumerate(index["ids"])
                   if by_id[rid]["family"] == FAMILY and by_id[rid]["notation"] == args.notation])
    rows = [by_id[index["ids"][i]] for i in ii]
    li = index["layers"].index(args.layer)
    A = np.load(os.path.join(args.acts, index["positions"]["prompt_end"]["file"]), mmap_mode="r")
    X = np.asarray(A[ii, li, :], dtype=np.float32)
    inside = np.array([r["answer"] == "yes" for r in rows])
    tr, te = group_split([tuple(r["prompt_numbers"]) for r in rows], args.test_frac, args.seed)
    d = X[tr & ~inside].mean(0) - X[tr & inside].mean(0)            # inside -> outside
    size = float(np.linalg.norm(d))
    names, kinds, Y = build_targets(rows)
    w = Probe(X[tr], Y[tr], kinds).model.coef_[names.index("inside")] / X[tr].std(0).clip(1e-6)
    g = rng.normal(size=X.shape[1])
    dirs = {"mean_gap": d,
            "inside_probe": -w / np.linalg.norm(w) * size,           # toward "not inside"
            "random": g / np.linalg.norm(g) * size}
    norm_x = float(np.linalg.norm(X[te], axis=1).mean())
    print(f"layer {args.layer}: |inside->outside gap| {size:.1f} = {100 * size / norm_x:.1f}% of mean |activation| "
          f"{norm_x:.1f}; cosine(gap, probe direction) {float(-w @ d / np.linalg.norm(w) / size):.2f}")

    # ------------------------------------------------ test problems, balanced
    te_in, te_out = np.flatnonzero(te & inside), np.flatnonzero(te & ~inside)
    pick = np.concatenate([rng.choice(te_in, args.n // 2, replace=False), rng.choice(te_out, args.n // 2, replace=False)])
    test = [rows[k] for k in pick]
    truth = inside[pick]
    saved = X[pick]

    tok, model = load_model(args.model)
    tok.padding_side = "left"                                         # generation needs left padding
    layers = model.model.layers
    dev, dt = model.device, model.dtype
    texts = [chat_prompt(tok, r["prompt"], enable_thinking=True) for r in test]   # = Phase 1 prompts
    tails = set()
    for r, t in zip(test, texts):
        enc = tok(t, return_offsets_mapping=True, add_special_tokens=False)
        start = t.find(r["prompt"])
        tails.add(len(enc["input_ids"]) - 1 - char_to_token(enc["offset_mapping"], start + len(r["prompt"]) - 1))
    if len(tails) != 1:
        raise SystemExit(f"CHECK FAILED: template tail length differs across prompts {tails}")
    S = tails.pop()
    stop = {tok.pad_token_id, tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")
                                                     if t in tok.get_vocab()}
    batches = [list(range(b, min(b + args.batch_size, len(test)))) for b in range(0, len(test), args.batch_size)]
    print(f"{len(test)} test problems ({truth.mean():.0%} inside); {S} template tokens after the problem text; "
          f"{len(batches)} batches per condition")

    def encode(idx):
        return tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)

    def hooked(L, fn):
        """Forward hook on block L (hidden_states index): fn(h, prefill) edits its output in place."""
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            fn(h, h.shape[1] > 1)                                     # prefill = whole prompt; decode = 1 token
            return out
        return layers[L - 1].register_forward_hook(hook)

    def forward_states(idx, Ls):
        """Template-tail states of block L outputs (dict L -> (B, S, d)) and hidden_states, one plain pass."""
        enc = encode(idx)
        pos = (enc["attention_mask"].cumsum(1) - 1).clamp(min=0)     # real tokens at 0..n-1, as in Phase 1
        cap, hs = {}, None
        handles = [hooked(L, lambda h, pre, L=L: cap.__setitem__(L, h[:, -S:].clone())) for L in Ls]
        try:
            with torch.no_grad():
                hs = model(**enc, position_ids=pos, output_hidden_states=True, logits_to_keep=1).hidden_states
        finally:
            for h in handles:
                h.remove()
        return cap, hs

    def solve(idx, edit=None, L=None):
        """Generate with an optional edit of block L's output; returns [(pred, correct, n_tokens, truncated)]."""
        enc = encode(idx)
        handle = hooked(L, edit) if edit else None
        torch.manual_seed(args.seed)
        try:
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                     temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                     pad_token_id=tok.pad_token_id)
        finally:
            if handle:
                handle.remove()
        plen, res = enc["input_ids"].shape[1], []
        for b, i in enumerate(idx):
            ids = gen[b, plen:].tolist()
            cut = next((j for j, t in enumerate(ids) if t in stop), len(ids))
            text = tok.decode(ids[:cut], skip_special_tokens=False)
            k = text.find("</think>")
            pred, ok = is_correct(text[k:] if k >= 0 else text, test[i]["answer"], "bool")
            res.append((pred, bool(ok), cut, cut == len(ids)))
        return res

    # ------------------------------------------------ self-checks
    cap, hs = forward_states(batches[0], [args.layer])
    if not torch.allclose(cap[args.layer][:, -1].float(), hs[args.layer][:, -1].float(), atol=1e-3, rtol=1e-3):
        raise SystemExit(f"CHECK FAILED: output of block {args.layer} != hidden_states[{args.layer}]")
    live = hs[args.layer][:, -1].float().cpu().numpy()
    ref = saved[batches[0]]
    cos = (live * ref).sum(1) / (np.linalg.norm(live, axis=1) * np.linalg.norm(ref, axis=1))
    print(f"check: block {args.layer} output == hidden_states[{args.layer}] OK; live vs saved Phase 1 "
          f"activation cosine min {cos.min():.4f}")
    if cos.min() < 0.98:
        raise SystemExit("CHECK FAILED: live prompt_end activations differ from the saved ones")

    results = []

    def record(experiment, condition, value, res, t0):
        preds = np.array([p == "yes" for p, _, _, _ in res])
        answered = np.array([p is not None for p, _, _, _ in res])
        ok = np.array([c for _, c, _, _ in res])
        row = dict(experiment=experiment, condition=condition, value=value, n=len(res),
                   accuracy=float(ok.mean()), answered=float(answered.mean()),
                   says_yes=float(preds[answered].mean()) if answered.any() else float("nan"),
                   acc_inside=float(ok[truth[:len(res)]].mean()) if experiment != "patch" else float("nan"),
                   acc_outside=float(ok[~truth[:len(res)]].mean()) if experiment != "patch" else float("nan"),
                   mean_tokens=float(np.mean([n for _, _, n, _ in res])),
                   truncated=float(np.mean([t for _, _, _, t in res])), minutes=round((time.time() - t0) / 60, 1))
        results.append(row)
        print(f"{experiment:6s} {condition:13s} {value:>5}: accuracy {row['accuracy']:.2f} "
              f"(inside {row['acc_inside']:.2f}, outside {row['acc_outside']:.2f}) | says yes {row['says_yes']:.2f} | "
              f"answered {row['answered']:.2f} | {row['mean_tokens']:.0f} tokens avg | {row['minutes']} min")
        return row

    # ------------------------------------------------ baseline
    t0 = time.time()
    base = [x for b in batches for x in solve(b)]
    record("steer", "none", 0, base, t0)

    # ------------------------------------------------ experiment 1: steering
    sign = torch.tensor(np.where(truth, 1.0, -1.0), dtype=dt, device=dev)   # inside: +d (toward outside)
    for name, vec in dirs.items():
        u = torch.tensor(vec, dtype=dt, device=dev)
        for alpha in args.alphas:
            t0 = time.time()
            res = []
            for b in batches:
                s = (alpha * sign[b])[:, None, None] * u
                def edit(h, pre, s=s):
                    (h[:, -S:] if pre else h).add_(s)
                res += solve(b, edit, args.layer)
            record("steer", name, alpha, res, t0)

    # ------------------------------------------------ experiment 2: patching (inside A <- outside B)
    a_idx = [i for i in range(len(test)) if truth[i]]
    b_idx = [i for i in range(len(test)) if not truth[i]]
    for L in args.patch_layers:
        t0 = time.time()
        res = []
        for k in range(0, len(a_idx), args.batch_size):
            A_, B_ = a_idx[k:k + args.batch_size], b_idx[k:k + args.batch_size]
            cap, _ = forward_states(B_, [L])
            def edit(h, pre, src=cap[L]):
                if pre:
                    h[:, -S:].copy_(src)
            res += solve(A_, edit, L)
        row = record("patch", f"layer", L, res, t0)
        row["gets_B_answer"] = float(np.mean([p == "no" for p, _, _, _ in res]))  # B is outside -> "no"
        print(f"         patched inside problems answering 'no' (B's answer): {row['gets_B_answer']:.2f}")

    keys = list(dict.fromkeys(k for r in results for k in r))
    with open(os.path.join(args.out, "causal.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(results)
    json.dump(dict(model=args.model, notation=args.notation, layer=args.layer, n=len(test), gap_size=size,
                   activation_norm=norm_x, live_vs_saved_cosine_min=float(cos.min()),
                   baseline_accuracy=results[0]["accuracy"]), open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    plot(results, args)
    print(f"wrote causal.csv, summary.json and causal.png to {args.out}")


def plot(results, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    base = results[0]["accuracy"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for (name, lab), c in zip((("mean_gap", "push along the inside->outside gap"), ("inside_probe", "push along the probe direction"),
                               ("random", "random direction, same size")), SERIES):
        r = sorted((x for x in results if x["experiment"] == "steer" and x["condition"] == name), key=lambda x: x["value"])
        a1.plot([0] + [x["value"] for x in r], [base] + [x["accuracy"] for x in r], color=c, lw=2, marker="o", ms=4,
                ls="--" if name == "random" else "-", label=lab)
    a1.set_title(f"steering at layer {args.layer}: does pushing flip the answer?", fontsize=9, color=INK, loc="left")
    a1.set_xlabel("push size (multiples of the model's own inside/outside gap)")
    a1.set_ylabel("accuracy (lower = more flipped)")
    r = sorted((x for x in results if x["experiment"] == "patch"), key=lambda x: x["value"])
    a2.plot([x["value"] for x in r], [x["gets_B_answer"] for x in r], color=SERIES[0], lw=2, marker="o", ms=4,
            label="inside problem answers 'no' (B's answer)")
    a2.set_title("patching: inside problem gets an outside problem's tail states", fontsize=9, color=INK, loc="left")
    a2.set_xlabel("layer patched")
    a2.set_ylabel("rate")
    for ax in (a1, a2):
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f"circle_inside ({args.notation}), {args.model}, model thinks before answering; "
                 f"baseline accuracy {base:.0%}", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(args.out, "causal.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
