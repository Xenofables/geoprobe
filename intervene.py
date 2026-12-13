"""
Causal tests on circle_inside: does the model USE its internal inside/outside representation?

Two readouts (--readout):
  think    the model solves the problem normally (thinking on, Qwen3 sampling); the answer is
           parsed from \\boxed{} after </think>. It can redo the math in text, so this asks
           whether the REASONED answer depends on the internal state. (Qwen3-1.7B, job 8907510:
           no push changed it, random included; no patch at layers 8-24 flipped an answer.)
  instant  the model answers at once (common.answer_now_prompt); score = log P(yes) - log P(no)
           of its next token, one forward pass. The answer can only come from the internal
           state. Needs a model whose instant score tracks the truth (screen_readout.py: AUROC
           0.92 for Qwen3-8B, 0.73 for 1.7B).

Directions at layer L, from the saved Phase 1 activations (training split):
  mean_gap      d = mean(outside) - mean(inside): the model's own inside->outside gap
  inside_probe  the inside-probe direction, toward "not inside", same length as d
  random        a random direction, same length as d
Inside problems get +alpha*d (toward outside), outside problems -alpha*d, added to block L's
output at every token after the problem text (and, with think, every generated token). The
tokens holding the numbers are left alone.

Patching: problem A gets problem B's (opposite answer) block-L states at every token after the
problem text, then answers.

Metrics
  think    accuracy; share answering yes; share answering at all
  instant  toward   mean change in score toward the pushed answer (log-odds; 0 = no effect)
           flipped  share whose decision (cut at the median baseline score) moved to the pushed answer
           auroc    does the score still separate inside from outside
           patching: moved = mean(s - s_A) / mean(s_B - s_A) (0 = A unchanged, 1 = A scores like B)
                     and the share whose decision becomes B's

Self-checks (the run stops if one fails), at every steering layer: the hooked block's output
equals hidden_states[L]; the live prompt_end activation matches the saved Phase 1 activation.

Usage:
  python intervene.py --readout think   --model Qwen/Qwen3-1.7B --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-1.7b_geometry_notations_prompt --out results/qwen3-1.7b_causal_think
  python intervene.py --readout instant --model Qwen/Qwen3-8B   --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-8b_geometry_notations_prompt --out results/qwen3-8b_causal_instant
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from common import answer_now_prompt, char_to_token, chat_prompt, is_correct, load_jsonl, load_model, yes_no_ids
from train_probes import GRID, INK, INK2, SERIES, Probe, build_targets, group_split

FAMILY = "circle_inside"  # the one family with a yes/no answer to read and flip
DEFAULTS = dict(  # per readout: steering layers (None = every 4th block), alphas, patch layers, n problems
    think=dict(layers=[17], alphas=[1.0, 2.0], patch_layers=[8, 12, 16, 20, 24], n=60, batch_size=30),
    instant=dict(layers=None, alphas=[0.5, 1.0, 2.0, 4.0], patch_layers=None, n=200, batch_size=25))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", choices=list(DEFAULTS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--acts", required=True, help="Phase 1 activations of --data (extract_activations.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--notation", default="cartesian")
    ap.add_argument("--layers", type=int, nargs="+", help="steering layers (hidden_states index)")
    ap.add_argument("--alphas", type=float, nargs="+", help="push sizes, in units of the gap d")
    ap.add_argument("--patch_layers", type=int, nargs="+")
    ap.add_argument("--n", type=int, help="test problems (half inside, half outside)")
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--max_new_tokens", type=int, default=2048, help="think readout")
    # Qwen3's recommended thinking-mode sampling (as in generate_traces.py); greedy tends to loop
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for k, v in DEFAULTS[args.readout].items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    import torch
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------ saved Phase 1 activations
    index = json.load(open(os.path.join(args.acts, "index.json")))
    n_blocks = index["layers"][-1]
    if args.layers is None:                     # every 4th block; not the last, whose saved state is post-norm
        args.layers = list(range(4, n_blocks, 4))
    if args.patch_layers is None:
        args.patch_layers = list(range(1, n_blocks + 1))
    by_id = {r["id"]: r for r in load_jsonl(args.data)}
    ii = np.array([i for i, rid in enumerate(index["ids"])
                   if by_id[rid]["family"] == FAMILY and by_id[rid]["notation"] == args.notation])
    rows = [by_id[index["ids"][i]] for i in ii]
    A = np.load(os.path.join(args.acts, index["positions"]["prompt_end"]["file"]), mmap_mode="r")
    XL = {L: np.asarray(A[ii, index["layers"].index(L), :], dtype=np.float32) for L in args.layers}
    inside = np.array([r["answer"] == "yes" for r in rows])
    tr, te = group_split([tuple(r["prompt_numbers"]) for r in rows], args.test_frac, args.seed)
    names, kinds, Y = build_targets(rows)
    j_inside = names.index("inside")

    def directions(L):
        X = XL[L]
        d = X[tr & ~inside].mean(0) - X[tr & inside].mean(0)        # inside -> outside
        size = float(np.linalg.norm(d))
        w = Probe(X[tr], Y[tr], kinds).model.coef_[j_inside] / X[tr].std(0).clip(1e-6)
        g = rng.normal(size=X.shape[1])
        norm_x = float(np.linalg.norm(X[te], axis=1).mean())
        print(f"layer {L}: |inside->outside gap| {size:.1f} = {100 * size / norm_x:.1f}% of mean |activation|; "
              f"cosine(gap, probe direction) {float(-w @ d / np.linalg.norm(w) / size):.2f}")
        return {"mean_gap": d, "inside_probe": -w / np.linalg.norm(w) * size, "random": g / np.linalg.norm(g) * size}

    # ------------------------------------------------ test problems, balanced
    te_in, te_out = np.flatnonzero(te & inside), np.flatnonzero(te & ~inside)
    pick = np.concatenate([rng.choice(te_in, args.n // 2, replace=False), rng.choice(te_out, args.n // 2, replace=False)])
    test = [rows[k] for k in pick]
    truth = inside[pick]
    push = np.where(truth, -1.0, 1.0)            # direction the push should move the yes-score

    tok, model = load_model(args.model)
    tok.padding_side = "left"                     # left padding: the prompt tail lines up on the right
    blocks = model.model.layers
    dev, dt = model.device, model.dtype
    yes, no = yes_no_ids(tok)
    phase1 = [chat_prompt(tok, r["prompt"], enable_thinking=True) for r in test]
    texts = phase1 if args.readout == "think" else [answer_now_prompt(tok, r["prompt"]) for r in test]
    after, extra = set(), set()                   # tokens after the problem text; tokens after prompt_end
    for r, p, t in zip(test, phase1, texts):
        enc = tok(p, return_offsets_mapping=True, add_special_tokens=False)
        ids_t = tok(t, add_special_tokens=False)["input_ids"]
        if ids_t[:len(enc["input_ids"])] != enc["input_ids"]:
            raise SystemExit("CHECK FAILED: the run prompt does not extend the Phase 1 prompt token-for-token")
        problem_end = char_to_token(enc["offset_mapping"], p.find(r["prompt"]) + len(r["prompt"]) - 1)
        after.add(len(ids_t) - 1 - problem_end)
        extra.add(len(ids_t) - len(enc["input_ids"]))
    if len(after) != 1 or len(extra) != 1:
        raise SystemExit(f"CHECK FAILED: prompt tail lengths differ across problems ({after}, {extra})")
    S, K = after.pop(), extra.pop()
    PE = -(K + 1)                                 # prompt_end, counted from the right
    batches = [list(range(b, min(b + args.batch_size, len(test)))) for b in range(0, len(test), args.batch_size)]
    print(f"{args.readout} readout | {len(test)} problems ({truth.mean():.0%} inside) | {S} tokens after the problem "
          f"text are edited | steering layers {args.layers} | patch layers {args.patch_layers[0]}..{args.patch_layers[-1]}")

    def encode(idx):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        return enc, (enc["attention_mask"].cumsum(1) - 1).clamp(min=0)   # real tokens at 0..n-1, as in Phase 1

    def hooked(L, fn):
        """Forward hook on block L (hidden_states index): fn(h, prefill) edits its output in place."""
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            fn(h, h.shape[1] > 1)                 # prefill = the whole prompt; decode = 1 new token
            return out
        return blocks[L - 1].register_forward_hook(hook)

    def forward(idx, edits=(), capture=(), hidden=False):
        """One pass: instant scores, captured tail states {L: (B, S, d)}, hidden_states (optional)."""
        enc, pos = encode(idx)
        cap = {}
        handles = [hooked(L, fn) for L, fn in edits]
        handles += [hooked(L, lambda h, pre, L=L: cap.__setitem__(L, h[:, -S:].clone())) for L in capture]
        try:
            with torch.no_grad():
                out = model(**enc, position_ids=pos, logits_to_keep=1, output_hidden_states=hidden)
        finally:
            for h in handles:
                h.remove()
        lp = out.logits[:, -1].float().log_softmax(-1)
        s = (lp[:, yes].logsumexp(-1) - lp[:, no].logsumexp(-1)).cpu().numpy()
        return s, cap, (out.hidden_states if hidden else None)

    stop = {tok.pad_token_id, tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")
                                                     if t in tok.get_vocab()}

    def solve(idx, edits=()):
        """think readout: generate; per problem (pred, correct, n_tokens, truncated)."""
        enc, _ = encode(idx)
        handles = [hooked(L, fn) for L, fn in edits]
        torch.manual_seed(args.seed)
        try:
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                     temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                     pad_token_id=tok.pad_token_id)
        finally:
            for h in handles:
                h.remove()
        plen, res = enc["input_ids"].shape[1], []
        for b, i in enumerate(idx):
            ids = gen[b, plen:].tolist()
            cut = next((j for j, t in enumerate(ids) if t in stop), len(ids))
            text = tok.decode(ids[:cut], skip_special_tokens=False)
            k = text.find("</think>")
            pred, ok = is_correct(text[k:] if k >= 0 else text, test[i]["answer"], "bool")
            res.append((pred, bool(ok), cut, cut == len(ids)))
        return res

    # ------------------------------------------------ self-checks at every steering layer
    _, cap, hs = forward(batches[0], capture=args.layers, hidden=True)
    for L in args.layers:
        if not torch.allclose(cap[L][:, PE].float(), hs[L][:, PE].float(), atol=1e-3, rtol=1e-3):
            raise SystemExit(f"CHECK FAILED: output of block {L} != hidden_states[{L}]")
        live, ref = hs[L][:, PE].float().cpu().numpy(), XL[L][pick[batches[0]]]
        cos = (live * ref).sum(1) / (np.linalg.norm(live, axis=1) * np.linalg.norm(ref, axis=1))
        if cos.min() < 0.98:
            raise SystemExit(f"CHECK FAILED: layer {L} live prompt_end activations differ from the saved ones "
                             f"(cosine min {cos.min():.4f})")
    print(f"check: block outputs == hidden_states and live == saved Phase 1 activations at layers {args.layers}: OK")

    results = []
    sgn = torch.tensor(-push, dtype=dt, device=dev)   # inside: +d (toward outside); outside: -d

    def push_edit(v):
        def edit(h, pre, v=v):
            (h[:, -S:] if pre else h).add_(v)   # prefill: tokens after the problem; decode: each new token
        return edit

    def patch_edit(src):
        def edit(h, pre, src=src):
            if pre:
                h[:, -S:].copy_(src)
        return edit

    if args.readout == "instant":
        def run_all(edits_for):
            return np.concatenate([forward(b, edits=edits_for(b))[0] for b in batches])

        base = run_all(lambda b: ())
        cut = float(np.median(base))
        base_dec = base > cut
        auroc0 = float(roc_auc_score(truth, base))
        print(f"baseline: accuracy {((base > 0) == truth).mean():.2f} | says yes {(base > 0).mean():.2f} | "
              f"AUROC {auroc0:.3f} | accuracy at the median cut {(base_dec == truth).mean():.2f}")
        results.append(dict(experiment="baseline", direction="none", layer=0, value=0, auroc=auroc0,
                            accuracy_median_cut=float((base_dec == truth).mean())))

        for L in args.layers:
            for name, vec in directions(L).items():
                u = torch.tensor(vec, dtype=dt, device=dev)
                line = []
                for alpha in args.alphas:
                    s = run_all(lambda b: [(L, push_edit((alpha * sgn[b])[:, None, None] * u))])
                    dec = s > cut
                    row = dict(experiment="steer", direction=name, layer=L, value=alpha,
                               toward=float(((s - base) * push).mean()),
                               flipped=float(((dec != base_dec) & (dec == (push > 0))).mean()),
                               auroc=float(roc_auc_score(truth, s)), accuracy_median_cut=float((dec == truth).mean()))
                    results.append(row)
                    line.append(f"x{alpha:g}: toward {row['toward']:+.2f}, flipped {row['flipped']:.2f}, AUROC {row['auroc']:.2f}")
                print(f"steer L{L:<3d} {name:12s} " + " | ".join(line))

        ins, outs = np.flatnonzero(truth), np.flatnonzero(~truth)
        for tag, A_, B_ in (("inside<-outside", ins, outs), ("outside<-inside", outs, ins)):
            for L in args.patch_layers:
                s_ab = []
                for k in range(0, len(A_), args.batch_size):
                    a, b = list(A_[k:k + args.batch_size]), list(B_[k:k + args.batch_size])
                    _, cap, _ = forward(b, capture=[L])
                    s_ab.append(forward(a, edits=[(L, patch_edit(cap[L]))])[0])
                s_ab = np.concatenate(s_ab)
                results.append(dict(experiment="patch", direction=tag, layer=L, value=0,
                                    moved=float((s_ab - base[A_]).mean() / (base[B_] - base[A_]).mean()),
                                    gets_B=float(((s_ab > cut) == base_dec[B_]).mean())))
            print(f"patch {tag}: moved by layer " + " ".join(
                f"L{r['layer']}:{r['moved']:+.2f}" for r in results if r["experiment"] == "patch" and r["direction"] == tag))

    else:
        def think_row(experiment, direction, L, value, res, t0):
            preds = np.array([p == "yes" for p, _, _, _ in res])
            answered = np.array([p is not None for p, _, _, _ in res])
            ok = np.array([c for _, c, _, _ in res])
            row = dict(experiment=experiment, direction=direction, layer=L, value=value, n=len(res),
                       accuracy=float(ok.mean()), answered=float(answered.mean()),
                       says_yes=float(preds[answered].mean()) if answered.any() else float("nan"),
                       mean_tokens=float(np.mean([n for _, _, n, _ in res])), minutes=round((time.time() - t0) / 60, 1))
            results.append(row)
            print(f"{experiment:6s} {direction:15s} L{L:<3d} x{value:<4g}: accuracy {row['accuracy']:.2f} | says yes "
                  f"{row['says_yes']:.2f} | answered {row['answered']:.2f} | {row['mean_tokens']:.0f} tokens | {row['minutes']} min")
            return row

        t0 = time.time()
        think_row("baseline", "none", 0, 0, [x for b in batches for x in solve(b)], t0)
        for L in args.layers:
            for name, vec in directions(L).items():
                u = torch.tensor(vec, dtype=dt, device=dev)
                for alpha in args.alphas:
                    t0 = time.time()
                    res = [x for b in batches for x in solve(b, [(L, push_edit((alpha * sgn[b])[:, None, None] * u))])]
                    think_row("steer", name, L, alpha, res, t0)
        ins, outs = [i for i in range(len(test)) if truth[i]], [i for i in range(len(test)) if not truth[i]]
        for L in args.patch_layers:
            t0 = time.time()
            res = []
            for k in range(0, len(ins), args.batch_size):
                a, b = ins[k:k + args.batch_size], outs[k:k + args.batch_size]
                _, cap, _ = forward(b, capture=[L])
                res += solve(a, [(L, patch_edit(cap[L]))])
            row = think_row("patch", "inside<-outside", L, 0, res, t0)
            row["gets_B"] = float(np.mean([p == "no" for p, _, _, _ in res]))

    keys = list(dict.fromkeys(k for r in results for k in r))
    with open(os.path.join(args.out, "causal.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(results)
    json.dump(dict(readout=args.readout, model=args.model, notation=args.notation, n=len(test), layers=args.layers,
                   alphas=args.alphas), open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    plot(results, args)
    print(f"wrote causal.csv, summary.json and causal.png to {args.out}")


def plot(results, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    steer = [r for r in results if r["experiment"] == "steer"]
    patch = sorted((r for r in results if r["experiment"] == "patch"), key=lambda r: r["layer"])
    colors = dict(zip(("mean_gap", "inside_probe", "random"), SERIES))
    if args.readout == "instant":
        top = max(args.alphas)
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for key, ax, lab in (("toward", axes[0], "score change toward the pushed answer (log-odds)"),
                             ("flipped", axes[1], "share of decisions flipped to the pushed answer")):
            for d, c in colors.items():
                r = sorted((x for x in steer if x["direction"] == d and x["value"] == top), key=lambda x: x["layer"])
                ax.plot([x["layer"] for x in r], [x[key] for x in r], color=c, lw=2, marker="o", ms=3,
                        ls="--" if d == "random" else "-", label=f"{d}, push x{top:g}")
            ax.set_xlabel("layer pushed")
            ax.set_ylabel(lab)
            ax.set_title(f"steering: {lab.split(' (')[0]}", fontsize=9, color=INK, loc="left")
        for tag, c in (("inside<-outside", SERIES[0]), ("outside<-inside", SERIES[1])):
            r = [x for x in patch if x["direction"] == tag]
            axes[2].plot([x["layer"] for x in r], [x["moved"] for x in r], color=c, lw=2, marker="o", ms=3, label=tag)
        axes[2].set_xlabel("layer patched")
        axes[2].set_ylabel("how far A's score moved toward B's (0..1)")
        axes[2].set_title("patching the tokens after the problem", fontsize=9, color=INK, loc="left")
    else:
        base = next(r for r in results if r["experiment"] == "baseline")["accuracy"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        for d, c in colors.items():
            r = sorted((x for x in steer if x["direction"] == d), key=lambda x: x["value"])
            axes[0].plot([0] + [x["value"] for x in r], [base] + [x["accuracy"] for x in r], color=c, lw=2, marker="o",
                         ms=4, ls="--" if d == "random" else "-", label=d)
        axes[0].set_xlabel(f"push size at layer {args.layers[0]} (multiples of the inside/outside gap)")
        axes[0].set_ylabel("accuracy (lower = more flipped)")
        axes[0].set_title("steering while the model thinks", fontsize=9, color=INK, loc="left")
        axes[1].plot([x["layer"] for x in patch], [x["gets_B"] for x in patch], color=SERIES[0], lw=2, marker="o", ms=4,
                     label="inside problem answers 'no' (B's answer)")
        axes[1].set_xlabel("layer patched")
        axes[1].set_ylabel("rate")
        axes[1].set_title("patching while the model thinks", fontsize=9, color=INK, loc="left")
        for ax in axes:
            ax.set_ylim(-0.02, 1.02)
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f"circle_inside ({args.notation}), {args.model}, {args.readout} readout", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(args.out, "causal.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
