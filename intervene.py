"""
Causal tests on circle_inside: does the model USE what the probes read out?

Readout. The model answers immediately: each prompt is the Phase 1 chat prompt (thinking
template, ending at prompt_end) followed by the tokenizer's own empty thinking block and
"\\boxed{", so the next token is the answer.
    score = log P(yes) - log P(no)   (yes/Yes vs no/No, over whichever are single tokens)
The model "answers yes" when score > 0.

Experiment 1, steering. Probes for inside / dist_to_center / margin are fit on the saved Phase 1
activations at --layer (training split). Each probe's weights give a direction u in activation
space; s is the natural spread of activations along u. On test problems, delta * s * u is added
to the residual stream at that layer, for each delta in --doses, plus a random direction of the
same length as the margin step. It is added at prompt_end only ("last") or at every token after
the problem text ("suffix"). If the model uses these directions: pushing "inside" up raises
P(yes), pushing distance or margin up lowers it, and the random direction does much less.

Experiment 2, patching. Each test problem A is paired with a test problem B with the opposite
answer. At every layer L, A's residual stream (output of block L) is replaced by B's at
prompt_end ("last") or at every token after the problem text ("suffix"). A layer where A's
answer flips to B's is one where those tokens already carry the answer.

Self-checks (the run stops if one fails): the answer-forcing suffix tokenizes as a pure
extension of the Phase 1 prompt; the hooked block's output equals hidden_states[layer]; the
live prompt_end activation matches the saved Phase 1 activation the probes were fit on.

Usage:
  python intervene.py --model Qwen/Qwen3-1.7B --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-1.7b_geometry_notations_prompt --out results/qwen3-1.7b_intervene
"""
import argparse
import csv
import json
import os

import numpy as np

from common import char_to_token, chat_prompt, load_jsonl, load_model
from train_probes import INK, INK2, GRID, SERIES, Probe, build_targets, group_split, score

FAMILY = "circle_inside"
DIRECTIONS = ("inside", "dist_to_center", "margin")   # pushing these up should raise / lower / lower P(yes)


def single_token_ids(tok, words):
    ids = [tok.encode(w, add_special_tokens=False) for w in words]
    return sorted({i[0] for i in ids if len(i) == 1})


def encode(tok, rows):
    """Token ids of each answer-forcing prompt, plus the shared tail lengths:
    K = tokens after prompt_end, S = tokens after the problem text (S > K)."""
    seqs, Ks, Ss = [], set(), set()
    for r in rows:
        think = chat_prompt(tok, r["prompt"], enable_thinking=True)        # Phase 1 prompt
        full = chat_prompt(tok, r["prompt"], enable_thinking=False) + "\\boxed{"
        if not full.startswith(think):
            raise SystemExit("CHECK FAILED: the no-thinking template does not extend the thinking one")
        enc = tok(think, return_offsets_mapping=True, add_special_tokens=False)
        ids_think, offs = enc["input_ids"], enc["offset_mapping"]
        ids_full = tok(full, add_special_tokens=False)["input_ids"]
        if ids_full[:len(ids_think)] != ids_think:
            raise SystemExit("CHECK FAILED: answer suffix re-tokenizes the Phase 1 prompt")
        start = think.find(r["prompt"])
        problem_end = char_to_token(offs, start + len(r["prompt"]) - 1)
        Ks.add(len(ids_full) - len(ids_think))
        Ss.add(len(ids_full) - 1 - problem_end)
        seqs.append(ids_full)
    if len(Ks) != 1 or len(Ss) != 1:
        raise SystemExit(f"CHECK FAILED: tail lengths differ across prompts (K {Ks}, S {Ss})")
    return seqs, Ks.pop(), Ss.pop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--acts", required=True, help="Phase 1 activations of --data (extract_activations.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--notation", default="cartesian")
    ap.add_argument("--layer", type=int, default=17, help="steering layer (hidden_states index)")
    ap.add_argument("--doses", type=float, nargs="+", default=[-4, -2, -1, 0, 1, 2, 4])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------ probes on the saved Phase 1 activations
    index = json.load(open(os.path.join(args.acts, "index.json")))
    by_id = {r["id"]: r for r in load_jsonl(args.data)}
    ii = np.array([i for i, rid in enumerate(index["ids"])
                   if by_id[rid]["family"] == FAMILY and by_id[rid]["notation"] == args.notation])
    rows = [by_id[index["ids"][i]] for i in ii]
    li = index["layers"].index(args.layer)
    A = np.load(os.path.join(args.acts, index["positions"]["prompt_end"]["file"]), mmap_mode="r")
    X = np.asarray(A[ii, li, :], dtype=np.float32)
    names, kinds, Y = build_targets(rows)
    tr, te = group_split([tuple(r["prompt_numbers"]) for r in rows], args.test_frac, args.seed)
    probe = Probe(X[tr], Y[tr], kinds)
    P = probe.predict(X[te])
    dirs, spread = {}, {}
    for t in DIRECTIONS:
        j = names.index(t)
        v = probe.model.coef_[j] / probe.sd           # direction in raw activation space
        dirs[t] = v / np.linalg.norm(v)
        spread[t] = float((X[tr] @ dirs[t]).std())
        print(f"probe {t:15s} layer {args.layer}: test {score(Y[te, j], P[:, j], kinds[j])['main']:.3f}"
              f" | spread along it {spread[t]:.2f}")
    g = rng.normal(size=X.shape[1])
    dirs["random"], spread["random"] = g / np.linalg.norm(g), spread["margin"]  # same step as margin
    norm_x = float(np.linalg.norm(X[te], axis=1).mean())
    print(f"mean |activation| at layer {args.layer}: {norm_x:.1f}; a 1-spread margin step is "
          f"{100 * spread['margin'] / norm_x:.1f}% of it")

    # ------------------------------------------------ model and answer-forcing prompts
    tok, model = load_model(args.model)
    layers = model.model.layers
    yes_ids, no_ids = single_token_ids(tok, ["yes", "Yes"]), single_token_ids(tok, ["no", "No"])
    if not yes_ids or not no_ids:
        raise SystemExit("CHECK FAILED: no single-token yes/no in this tokenizer")
    test_rows = [rows[k] for k in np.flatnonzero(te)]
    test_acts = X[te]
    seqs, K, S = encode(tok, test_rows)
    truth = np.array([r["answer"] == "yes" for r in test_rows])
    print(f"{len(test_rows)} test problems ({truth.mean():.0%} inside) | answer tokens yes {yes_ids} no {no_ids}"
          f" | {K} tokens after prompt_end, {S} after the problem text")
    dev = model.device
    PE = -(K + 1)                                     # prompt_end, counted from the right

    def batch(idx):
        L = max(len(seqs[i]) for i in idx)            # left padding: the tail lines up on the right
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for b, i in enumerate(idx):
            ids[b, L - len(seqs[i]):] = torch.tensor(seqs[i])
            att[b, L - len(seqs[i]):] = 1
        pos = (att.cumsum(1) - 1).clamp(min=0)        # real tokens keep positions 0..n-1, as in Phase 1
        return ids.to(dev), att.to(dev), pos.to(dev)

    def run(idx, edits=(), hidden=False):
        """edits: (hidden_states index L, fn(h) editing block L's output in place)."""
        def hook_for(fn):
            def hook(mod, inp, out):
                fn(out[0] if isinstance(out, tuple) else out)
                return out
            return hook
        handles = [layers[L - 1].register_forward_hook(hook_for(fn)) for L, fn in edits]
        ids, att, pos = batch(idx)
        try:
            with torch.no_grad():
                out = model(input_ids=ids, attention_mask=att, position_ids=pos,
                            logits_to_keep=1, output_hidden_states=hidden)
        finally:
            for h in handles:
                h.remove()
        lp = out.logits[:, -1, :].float().log_softmax(-1)
        s = (lp[:, yes_ids].logsumexp(-1) - lp[:, no_ids].logsumexp(-1)).cpu().numpy()
        return (s, out.hidden_states) if hidden else s

    batches = [list(range(b, min(b + args.batch_size, len(seqs)))) for b in range(0, len(seqs), args.batch_size)]

    # ------------------------------------------------ self-checks on the first batch
    grab = {}
    s0, hs = run(batches[0], edits=[(args.layer, lambda h: grab.__setitem__("h", h[:, PE].clone()))], hidden=True)
    if not torch.allclose(grab["h"].float(), hs[args.layer][:, PE].float(), atol=1e-3, rtol=1e-3):
        raise SystemExit(f"CHECK FAILED: output of block {args.layer} != hidden_states[{args.layer}]")
    live = hs[args.layer][:, PE].float().cpu().numpy()
    saved = test_acts[batches[0]]
    cos = (live * saved).sum(1) / (np.linalg.norm(live, axis=1) * np.linalg.norm(saved, axis=1))
    print(f"check: block {args.layer} output == hidden_states[{args.layer}] OK; "
          f"live vs saved Phase 1 activation cosine min {cos.min():.4f} mean {cos.mean():.4f}")
    if cos.min() < 0.98:
        raise SystemExit("CHECK FAILED: live prompt_end activations differ from the saved ones")

    # ------------------------------------------------ baseline
    base = np.concatenate([run(b) for b in batches])
    acc = float(((base > 0) == truth).mean())
    print(f"baseline: model answers correctly on {acc:.1%} of test problems "
          f"(says yes on {(base > 0).mean():.0%}); mean score {base.mean():+.2f}")

    # ------------------------------------------------ experiment 1: steering
    steer = []
    for where in ("last", "suffix"):
        for d in ("inside", "dist_to_center", "margin", "random"):
            u = torch.tensor(dirs[d], dtype=model.dtype, device=dev)
            for delta in args.doses:
                vec = delta * spread[d] * u
                if where == "last":
                    fn = lambda h, vec=vec: h[:, PE].add_(vec)
                else:
                    fn = lambda h, vec=vec: h[:, -S:].add_(vec)
                sc = np.concatenate([run(b, edits=[(args.layer, fn)]) for b in batches])
                steer.append(dict(where=where, direction=d, delta=delta,
                                  step_pct_of_norm=100 * abs(delta) * spread[d] / norm_x,
                                  mean_score=float(sc.mean()), p_yes=float((1 / (1 + np.exp(-sc))).mean()),
                                  says_yes=float((sc > 0).mean()), accuracy=float(((sc > 0) == truth).mean()),
                                  changed=float(((sc > 0) != (base > 0)).mean())))
            row = [r for r in steer if r["where"] == where and r["direction"] == d]
            print(f"steer {where:6s} {d:15s} says-yes by dose: "
                  + "  ".join(f"{r['delta']:+g}:{r['says_yes']:.2f}" for r in row))

    # ------------------------------------------------ experiment 2: patching
    yes_i, no_i = np.flatnonzero(truth), np.flatnonzero(~truth)
    partner = np.array([rng.choice(no_i) if t else rng.choice(yes_i) for t in truth])
    n_layers = len(layers)
    flips = {(w, L): [] for w in ("last", "suffix") for L in range(1, n_layers + 1)}
    for b in batches:
        cap = {}
        def keeper(L):
            return lambda h: cap.__setitem__(L, h[:, -S:].clone())
        run(list(partner[b]), edits=[(L, keeper(L)) for L in range(1, n_layers + 1)])
        for L in range(1, n_layers + 1):
            for where in ("last", "suffix"):
                if where == "last":
                    fn = lambda h, src=cap[L]: h[:, PE].copy_(src[:, PE])
                else:
                    fn = lambda h, src=cap[L]: h[:, -S:].copy_(src)
                sc = run(b, edits=[(L, fn)])
                flips[(where, L)].append(sc)
    ok = ((base > 0) == truth) & ((base[partner] > 0) == truth[partner])   # model right on A and B
    patch = []
    for (where, L), parts in flips.items():
        sc = np.concatenate(parts)
        to_b = (sc > 0) == truth[partner]                                  # A now gives B's answer
        patch.append(dict(where=where, layer=L, flip_rate=float(to_b[ok].mean()),
                          mean_score=float(sc[ok].mean()), n_pairs=int(ok.sum())))
    for where in ("last", "suffix"):
        print(f"patch {where:6s} flip rate by layer: "
              + " ".join(f"L{r['layer']}:{r['flip_rate']:.2f}" for r in patch if r["where"] == where))

    # ------------------------------------------------ outputs
    for name, table in (("steering.csv", steer), ("patching.csv", patch)):
        with open(os.path.join(args.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    json.dump(dict(model=args.model, notation=args.notation, layer=args.layer, n_test=len(test_rows),
                   baseline_accuracy=acc, live_vs_saved_cosine_min=float(cos.min()),
                   spread=spread, activation_norm=norm_x), open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    plot(steer, patch, acc, args)
    print(f"wrote steering.csv, patching.csv, summary.json and plots to {args.out}")


def plot(steer, patch, acc, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    colors = dict(zip(("inside", "dist_to_center", "margin", "random"), SERIES))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, where in zip(axes[:2], ("last", "suffix")):
        for d, c in colors.items():
            r = sorted((x for x in steer if x["where"] == where and x["direction"] == d), key=lambda x: x["delta"])
            ax.plot([x["delta"] for x in r], [x["says_yes"] for x in r], color=c, lw=2, marker="o", ms=3,
                    ls="--" if d == "random" else "-", label=f"push along '{d}' probe" if d != "random" else "random direction")
        ax.set_title(f"steering at layer {args.layer}, {'prompt_end only' if where == 'last' else 'all tokens after the problem'}",
                     fontsize=9, color=INK, loc="left")
        ax.set_xlabel("push (spreads of the activations along that direction)")
        ax.set_ylabel("fraction answering 'yes'")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.8)
    for where, c in (("last", SERIES[0]), ("suffix", SERIES[1])):
        r = sorted((x for x in patch if x["where"] == where), key=lambda x: x["layer"])
        axes[2].plot([x["layer"] for x in r], [x["flip_rate"] for x in r], color=c, lw=2, marker="o", ms=3,
                     label="swap prompt_end only" if where == "last" else "swap all tokens after the problem")
    axes[2].set_title("patching: A's answer flips to B's", fontsize=9, color=INK, loc="left")
    axes[2].set_xlabel("layer swapped")
    axes[2].set_ylabel("flip rate")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].grid(axis="y", color=GRID, lw=0.8)
    for ax in axes:
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f"circle_inside ({args.notation}): causal tests on {args.model}; "
                 f"baseline accuracy {acc:.0%}", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(args.out, "causal.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
