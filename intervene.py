"""
Causal tests on circle_inside: does the model USE its internal inside/outside representation, and in what form?

Two readouts (--readout):
  think    the model solves the problem normally (thinking on, Qwen3 sampling); the answer is
           parsed from \\boxed{} after </think>. It can redo the math in text, so this asks
           whether the REASONED answer depends on the internal state. (Qwen3-1.7B, job 8907510:
           no push changed it, random included; no patch at layers 8-24 flipped an answer.)
  instant  the model answers at once (common.answer_now_prompt); score = log P(yes) - log P(no)
           of its next token, one forward pass. The answer can only come from the internal
           state. Needs a model whose instant score tracks the truth (screen_readout.py: AUROC
           0.92 for Qwen3-8B, 0.73 for 1.7B).

Experiments (--experiments; think runs steer and patch, instant any). The "tail" is the S tokens after
the problem text; the tokens holding the numbers are never edited. Edits go into block L's output
(= hidden_states[L]).
  steer      push every tail token (and, with think, every generated token) along ONE direction
             measured at prompt_end, from the saved Phase 1 activations (training split):
               mean_gap      d = mean(outside) - mean(inside): the model's own inside->outside gap
               inside_probe  the inside-probe direction, toward "not inside", same length as d
               random        a random direction, same length as d
             Inside problems get +alpha*d (toward outside), outside problems -alpha*d.
  patch      problem A gets problem B's (opposite answer) states at every tail token, then answers.
             (Qwen3-8B, job 8907975: no effect up to layer 19, full transfer from layer 24.)
  locate     the same swap at ONE tail token at a time: which token carries the answer
  steer_pos  each tail token's own gap, d_p = mean(outside) - mean(inside) at token p, measured live
             on --n_fit training problems: push every tail token along its own d_p (pos_gap) or a
             random direction per token of the same size (pos_random), and each token alone at
             alpha 1 (single)
  das        distributed alignment search (Geiger et al. 2023): learn a k-dim subspace (orthonormal
             Q, d x k, shared by the tail tokens) such that swapping only A's component in it for
             B's, h_A + (h_B - h_A) Q Q^T, gives A B's answer (loss: cross-entropy to B's own yes/no
             probability), on training-problem pairs; scored on the test pairs. Controls: a random
             k-dim subspace, and the 1-dim subspace along each tail token's own gap d_p (gap_1d).
             k = 1 enough: the answer is one linear feature; k > 1 needed: a subspace; no small k
             works: not carried linearly.

Metrics (instant)
  moved    how far A's score went toward B's: mean(s - s_A) / mean(s_B - s_A); 0 = unchanged, 1 = all
           the way. For pushes: the mean change toward the pushed answer over the inside/outside score
           gap, the same scale (alpha 1 along a linear mean-difference code would give about 1).
  toward   mean change in score toward the pushed answer (log-odds; 0 = no effect)
  flipped  share whose decision (cut at the median baseline score) moved to the pushed answer
  gets_B   share whose decision becomes B's
  auroc    does the score still separate inside from outside
Metrics (think): accuracy; share answering yes; share answering at all.

Self-checks (the run stops if one fails), at every layer the experiments read from the saved
activations or edit by token: the hooked block's output equals hidden_states[L]; the live
prompt_end activation matches the saved Phase 1 activation.

Usage:
  python intervene.py --readout think   --model Qwen/Qwen3-1.7B --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-1.7b_geometry_notations_prompt --out results/qwen3-1.7b_causal_think
  python intervene.py --readout instant --model Qwen/Qwen3-8B   --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-8b_geometry_notations_prompt --out results/qwen3-8b_causal_instant \
      --experiments locate steer_pos das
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
EXPERIMENTS = ("steer", "patch", "locate", "steer_pos", "das")
DEFAULTS = dict(  # per readout; layer lists left None are set from the model's depth in main()
    think=dict(experiments=["steer", "patch"], layers=[17], alphas=[1.0, 2.0], patch_layers=[8, 12, 16, 20, 24],
               n=60, batch_size=30),
    instant=dict(experiments=list(EXPERIMENTS), layers=None, alphas=[0.5, 1.0, 2.0, 4.0], patch_layers=None,
                 n=200, batch_size=25))


def moved(s, s_a, s_b):
    """How far edited A scores (s) went from A's own (s_a) toward B's (s_b), for pairs all swapped the same way:
    0 = unchanged, 1 = all the way."""
    return float((s - s_a).mean() / (s_b - s_a).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", choices=list(DEFAULTS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--acts", required=True, help="Phase 1 activations of --data (extract_activations.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiments", nargs="+", choices=EXPERIMENTS)
    ap.add_argument("--notation", default="cartesian")
    ap.add_argument("--layers", type=int, nargs="+", help="steer layers (hidden_states index)")
    ap.add_argument("--alphas", type=float, nargs="+", help="push sizes, in units of the gap")
    ap.add_argument("--patch_layers", type=int, nargs="+")
    ap.add_argument("--locate_layers", type=int, nargs="+")
    ap.add_argument("--steer_pos_layers", type=int, nargs="+")
    ap.add_argument("--das_layers", type=int, nargs="+")
    ap.add_argument("--das_dims", type=int, nargs="+", default=[1, 4, 16], help="subspace sizes k")
    ap.add_argument("--das_steps", type=int, default=400)
    ap.add_argument("--das_batch", type=int, default=8, help="pairs per step (backprop through the upper layers)")
    ap.add_argument("--das_lr", type=float, default=1e-2)
    ap.add_argument("--n", type=int, help="test problems (half inside, half outside)")
    ap.add_argument("--n_fit", type=int, default=600, help="training problems for steer_pos gaps and das pairs")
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
    ex = set(args.experiments)
    if args.readout == "think" and ex - {"steer", "patch"}:
        ap.error(f"--readout think runs steer and patch only, not {sorted(ex - {'steer', 'patch'})}")

    import torch
    import torch.nn.functional as F
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    # ------------------------------------------------ saved Phase 1 activations
    index = json.load(open(os.path.join(args.acts, "index.json")))
    n_blocks = index["layers"][-1]
    half = n_blocks // 2
    by_depth = dict(  # the last block is left out where the saved state is read: it is post-norm
        layers=list(range(4, n_blocks, 4)),
        patch_layers=list(range(1, n_blocks + 1)),
        # the second half, where Qwen3-8B's answer moves into the tail (job 8907975: layers 20-24 of 36)
        locate_layers=list(range(half - 2, n_blocks - 3, 2)),
        steer_pos_layers=list(range(half + 2, n_blocks - 3, 4)),
        das_layers=list(range(half + 2, n_blocks - 7, 4)))
    for k, v in by_depth.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    layers_of = dict(steer=args.layers, locate=args.locate_layers, steer_pos=args.steer_pos_layers,
                     das=args.das_layers)
    check_layers = sorted({L for e, ls in layers_of.items() if e in ex for L in ls})
    gap_layers = sorted({L for e in ("steer_pos", "das") if e in ex for L in layers_of[e]})

    by_id = {r["id"]: r for r in load_jsonl(args.data)}
    ii = np.array([i for i, rid in enumerate(index["ids"])
                   if by_id[rid]["family"] == FAMILY and by_id[rid]["notation"] == args.notation])
    rows = [by_id[index["ids"][i]] for i in ii]
    A = np.load(os.path.join(args.acts, index["positions"]["prompt_end"]["file"]), mmap_mode="r")
    XL = {L: np.asarray(A[ii, index["layers"].index(L), :], dtype=np.float32) for L in check_layers}
    inside = np.array([r["answer"] == "yes" for r in rows])
    tr, te = group_split([tuple(r["prompt_numbers"]) for r in rows], args.test_frac, args.seed)
    names, kinds, Y = build_targets(rows)
    j_inside = names.index("inside")

    def saved_gap(L):
        X = XL[L]
        return X[tr & ~inside].mean(0) - X[tr & inside].mean(0)        # inside -> outside

    def directions(L):
        X, d = XL[L], saved_gap(L)
        size = float(np.linalg.norm(d))
        w = Probe(X[tr], Y[tr], kinds).model.coef_[j_inside] / X[tr].std(0).clip(1e-6)
        g = rng.normal(size=X.shape[1])
        norm_x = float(np.linalg.norm(X[te], axis=1).mean())
        print(f"layer {L}: |inside->outside gap| {size:.1f} = {100 * size / norm_x:.1f}% of mean |activation|; "
              f"cosine(gap, probe direction) {float(-w @ d / np.linalg.norm(w) / size):.2f}")
        return {"mean_gap": d, "inside_probe": -w / np.linalg.norm(w) * size, "random": g / np.linalg.norm(g) * size}

    # ------------------------------------------------ problems: test (balanced) + fit (training split, balanced)
    def balanced(split, n):
        return np.concatenate([rng.choice(np.flatnonzero(split & inside), n // 2, replace=False),
                               rng.choice(np.flatnonzero(split & ~inside), n // 2, replace=False)])

    pick = balanced(te, args.n)
    pick_fit = balanced(tr, args.n_fit)
    test, fit = [rows[k] for k in pick], [rows[k] for k in pick_fit]
    truth, fit_truth = inside[pick], inside[pick_fit]
    nt = len(test)
    push = np.where(truth, -1.0, 1.0)            # direction the push should move the yes-score

    tok, model = load_model(args.model)
    model.requires_grad_(False)                   # das trains its own subspace only
    tok.padding_side = "left"                     # left padding: the prompt tail lines up on the right
    blocks = model.model.layers
    dev, dt = model.device, model.dtype
    yes, no = yes_no_ids(tok)
    probs = test + fit                            # problem i: test for i < nt, fit after
    phase1 = [chat_prompt(tok, r["prompt"], enable_thinking=True) for r in probs]
    texts = phase1 if args.readout == "think" else [answer_now_prompt(tok, r["prompt"]) for r in probs]
    after, extra = set(), set()                   # tokens after the problem text; tokens after prompt_end
    for r, p, t in zip(probs, phase1, texts):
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
    labels = [tok.decode([t]) for t in ids_t[-S:]]
    show = [json.dumps(x)[1:-1] for x in labels]
    bs = args.batch_size
    batches = [list(range(b, min(b + bs, nt))) for b in range(0, nt, bs)]
    print(f"{args.readout} readout | {nt} test problems ({truth.mean():.0%} inside) | experiments "
          f"{' '.join(e for e in EXPERIMENTS if e in ex)} | {S} tokens after the problem text can be edited:")
    print("  tail tokens: " + "  ".join(f"{p}:{x}" for p, x in enumerate(show)) + f"   (prompt_end = {S + PE})")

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

    def run(idx, edits=(), capture=(), hidden=False):
        """One pass over problems idx: yes-scores (torch), captured tail states {L: (B, S, d)}, hidden_states."""
        enc, pos = encode(idx)
        cap = {}
        handles = [hooked(L, fn) for L, fn in edits]
        handles += [hooked(L, lambda h, pre, L=L: cap.__setitem__(L, h[:, -S:].detach().clone())) for L in capture]
        try:
            out = model(**enc, position_ids=pos, logits_to_keep=1, output_hidden_states=hidden)
        finally:
            for h in handles:
                h.remove()
        lp = out.logits[:, -1].float().log_softmax(-1)
        return lp[:, yes].logsumexp(-1) - lp[:, no].logsumexp(-1), cap, (out.hidden_states if hidden else None)

    def forward(idx, edits=(), capture=(), hidden=False):
        with torch.no_grad():
            s, cap, hs = run(idx, edits, capture, hidden)
        return s.cpu().numpy(), cap, hs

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

    # ------------------------------------------------ self-checks
    _, cap, hs = forward(batches[0], capture=check_layers, hidden=True)
    for L in check_layers:
        if not torch.allclose(cap[L][:, PE].float(), hs[L][:, PE].float(), atol=1e-3, rtol=1e-3):
            raise SystemExit(f"CHECK FAILED: output of block {L} != hidden_states[{L}]")
        live, ref = hs[L][:, PE].float().cpu().numpy(), XL[L][pick[batches[0]]]
        cos = (live * ref).sum(1) / (np.linalg.norm(live, axis=1) * np.linalg.norm(ref, axis=1))
        if cos.min() < 0.98:
            raise SystemExit(f"CHECK FAILED: layer {L} live prompt_end activations differ from the saved ones "
                             f"(cosine min {cos.min():.4f})")
    print(f"check: block outputs == hidden_states and live == saved Phase 1 activations at layers {check_layers}: OK")

    results = []
    summary = dict(readout=args.readout, model=args.model, notation=args.notation, n=nt, n_fit=len(fit),
                   experiments=[e for e in EXPERIMENTS if e in ex], tail_tokens=labels, prompt_end=S + PE,
                   alphas=args.alphas, **{f"{e}_layers": layers_of[e] for e in layers_of if e in ex})
    if "patch" in ex:
        summary["patch_layers"] = args.patch_layers

    def save():
        keys = list(dict.fromkeys(k for r in results for k in r))
        with open(os.path.join(args.out, "causal.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(results)
        json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)

    sgn = torch.tensor(-push, dtype=dt, device=dev)   # inside: +d (toward outside); outside: -d

    def push_edit(v):
        def edit(h, pre, v=v):
            (h[:, -S:] if pre else h).add_(v)   # prefill: the tail; decode: each new token
        return edit

    def patch_edit(src, p=None):
        """Prefill: the tail tokens (or tail token p alone) take src's states (src: (B, S, d))."""
        sl = slice(-S, None) if p is None else slice(p - S, (p - S + 1) or None)

        def edit(h, pre):
            if pre:
                h[:, sl].copy_(src[:, sl])
        return edit

    def subspace_edit(src, Q):
        """Prefill: each tail token p's component in span(Q[p]) (Q: (S, d, k), orthonormal columns) takes src's."""
        def edit(h, pre):
            if pre:
                t = h[:, -S:]
                c = torch.einsum("bsd,sdk->bsk", (src - t).float(), Q)
                t.add_(torch.einsum("bsk,sdk->bsd", c, Q).to(t.dtype))
        return edit

    if args.readout == "instant":
        def run_all(edits_for):
            return np.concatenate([forward(b, edits=edits_for(b))[0] for b in batches])

        base = run_all(lambda b: ())
        cut = float(np.median(base))
        base_dec = base > cut
        auroc0 = float(roc_auc_score(truth, base))
        score_gap = float(base[truth].mean() - base[~truth].mean())
        print(f"baseline: accuracy {((base > 0) == truth).mean():.2f} | says yes {(base > 0).mean():.2f} | "
              f"AUROC {auroc0:.3f} | accuracy at the median cut {(base_dec == truth).mean():.2f} | "
              f"mean score inside - outside {score_gap:.2f}")
        results.append(dict(experiment="baseline", direction="none", layer=0, value=0, auroc=auroc0,
                            accuracy_median_cut=float((base_dec == truth).mean())))
        summary["score_gap"] = score_gap

        def steer_row(experiment, direction, L, alpha, s, **extra):
            dec = s > cut
            toward = float(((s - base) * push).mean())
            row = dict(experiment=experiment, direction=direction, layer=L, value=alpha, toward=toward,
                       moved=toward / score_gap, flipped=float(((dec != base_dec) & (dec == (push > 0))).mean()),
                       auroc=float(roc_auc_score(truth, s)), accuracy_median_cut=float((dec == truth).mean()), **extra)
            results.append(row)
            return row

        ins, outs = np.flatnonzero(truth), np.flatnonzero(~truth)
        PAIRS = (("inside<-outside", ins, outs), ("outside<-inside", outs, ins))

        def tails(idx, L):
            """Block-L tail states of test problems idx, batch by batch."""
            return [forward(list(idx[k:k + bs]), capture=[L])[1][L] for k in range(0, len(idx), bs)]

        def swap(L, A_, srcs, make_edit):
            """Scores of problems A_, batch k edited with make_edit(srcs[k])."""
            return np.concatenate([forward(list(A_[k * bs:(k + 1) * bs]), edits=[(L, make_edit(src))])[0]
                                   for k, src in enumerate(srcs)])

        def swap_row(experiment, direction, L, A_, B_, s, value=0, **extra):
            row = dict(experiment=experiment, direction=direction, layer=L, value=value,
                       moved=moved(s, base[A_], base[B_]),
                       gets_B=float(((s > cut) == base_dec[B_]).mean()), **extra)
            results.append(row)
            return row

        if "steer" in ex:
            for L in args.layers:
                for name, vec in directions(L).items():
                    u = torch.tensor(vec, dtype=dt, device=dev)
                    line = []
                    for alpha in args.alphas:
                        row = steer_row("steer", name, L, alpha,
                                        run_all(lambda b: [(L, push_edit((alpha * sgn[b])[:, None, None] * u))]))
                        line.append(f"x{alpha:g}: moved {row['moved']:+.2f}, flipped {row['flipped']:.2f}, "
                                    f"AUROC {row['auroc']:.2f}")
                    print(f"steer L{L:<3d} {name:12s} " + " | ".join(line))
            save()

        if "patch" in ex:
            for tag, A_, B_ in PAIRS:
                mv = [swap_row("patch", tag, L, A_, B_, swap(L, A_, tails(B_, L), patch_edit))["moved"]
                      for L in args.patch_layers]
                print(f"patch {tag}: moved by layer " + " ".join(f"L{L}:{m:+.2f}" for L, m in zip(args.patch_layers, mv)))
            save()

        if "locate" in ex:
            for L in args.locate_layers:
                for tag, A_, B_ in PAIRS:
                    srcs = tails(B_, L)
                    mv = [swap_row("locate", tag, L, A_, B_, swap(L, A_, srcs, lambda src, p=p: patch_edit(src, p)),
                                   position=p)["moved"] for p in range(S)]
                    print(f"locate L{L:<3d} {tag}: moved by tail token " + " ".join(f"{p}:{m:+.2f}" for p, m in enumerate(mv)))
                save()

        if gap_layers:
            # each tail token's inside->outside gap, live, on the fit problems; das also keeps their states and scores
            sums = {L: torch.zeros(2, S, model.config.hidden_size, dtype=torch.float32, device=dev) for L in gap_layers}
            norms = {L: torch.zeros(S, dtype=torch.float32, device=dev) for L in gap_layers}
            das_layers = args.das_layers if "das" in ex else []
            fit_tail, fit_s = {L: [] for L in das_layers}, []
            for k in range(0, len(fit), bs):
                loc = np.arange(k, min(k + bs, len(fit)))
                s, cap, _ = forward(list(nt + loc), capture=gap_layers)
                fit_s.append(s)
                lab = torch.tensor(fit_truth[loc], device=dev)
                for L in gap_layers:
                    x = cap[L].float()
                    sums[L][0] += x[lab].sum(0)
                    sums[L][1] += x[~lab].sum(0)
                    norms[L] += x.norm(dim=-1).sum(0)
                    if L in fit_tail:
                        fit_tail[L].append(cap[L])
            n_in = int(fit_truth.sum())
            gaps = {L: sums[L][1] / (len(fit) - n_in) - sums[L][0] / n_in for L in gap_layers}   # (S, d)
            fit_tail = {L: torch.cat(v) for L, v in fit_tail.items()}
            fit_s = np.concatenate(fit_s)
            summary["gaps"] = {}
            for L in gap_layers:
                size = gaps[L].norm(dim=1)
                ref = torch.tensor(saved_gap(L), device=dev)
                cos = (gaps[L] @ ref) / (size * ref.norm())
                pct = (100 * size / (norms[L] / len(fit))).tolist()
                summary["gaps"][L] = dict(percent_of_activation=pct, cosine_with_prompt_end_gap=cos.tolist())
                print(f"layer {L} gap per tail token (% of |activation|): " + " ".join(f"{p}:{v:.1f}" for p, v in enumerate(pct)))
                print(f"layer {L} cosine(token gap, saved prompt_end gap): " + " ".join(f"{p}:{v:.2f}" for p, v in enumerate(cos.tolist())))

        if "steer_pos" in ex:
            for L in args.steer_pos_layers:
                D = gaps[L]
                R = torch.tensor(rng.normal(size=tuple(D.shape)), dtype=torch.float32, device=dev)
                R *= D.norm(dim=1, keepdim=True) / R.norm(dim=1, keepdim=True)
                for name, V in (("pos_gap", D.to(dt)), ("pos_random", R.to(dt))):
                    line = []
                    for alpha in args.alphas:
                        row = steer_row("steer_pos", name, L, alpha,
                                        run_all(lambda b: [(L, push_edit((alpha * sgn[b])[:, None, None] * V))]))
                        line.append(f"x{alpha:g}: moved {row['moved']:+.2f}, flipped {row['flipped']:.2f}")
                    print(f"steer_pos L{L:<3d} {name:10s} " + " | ".join(line))
                mv = []
                for p in range(S):
                    V = torch.zeros_like(D)
                    V[p] = D[p]
                    V = V.to(dt)
                    mv.append(steer_row("steer_pos", "single", L, 1.0,
                                        run_all(lambda b: [(L, push_edit(sgn[b][:, None, None] * V))]), position=p)["moved"])
                print(f"steer_pos L{L:<3d} single token x1: moved " + " ".join(f"{p}:{m:+.2f}" for p, m in enumerate(mv)))
                save()

        if "das" in ex:
            f_in, f_out = np.flatnonzero(fit_truth), np.flatnonzero(~fit_truth)
            fit_s_t = torch.tensor(fit_s, device=dev)
            hb = args.das_batch // 2
            subspaces = {}

            def train(L, k):
                W = torch.nn.Parameter(torch.randn(gaps[L].shape[1], k, device=dev))
                opt = torch.optim.Adam([W], lr=args.das_lr)
                t0, hist = time.time(), []
                for step in range(1, args.das_steps + 1):
                    a = np.concatenate([rng.choice(f_in, hb), rng.choice(f_out, hb)])     # A: half inside, half outside
                    b = np.concatenate([rng.choice(f_out, hb), rng.choice(f_in, hb)])     # B: the opposite answer
                    bt = torch.as_tensor(b, device=dev)
                    Q = torch.linalg.qr(W).Q.expand(S, -1, -1)
                    s = run(list(nt + a), edits=[(L, subspace_edit(fit_tail[L][bt], Q))])[0]
                    q = torch.sigmoid(fit_s_t[bt])
                    loss = -(q * F.logsigmoid(s) + (1 - q) * F.logsigmoid(-s)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sv = s.detach().cpu().numpy()
                    hist.append((loss.item(), np.mean([moved(sv[h], fit_s[a[h]], fit_s[b[h]])     # per direction
                                                       for h in (slice(None, hb), slice(hb, None))])))
                    if step % 100 == 0:
                        lo, mv = np.mean(hist[-100:], axis=0)
                        print(f"das L{L:<3d} k={k:<3d} step {step}: loss {lo:.3f} | training pairs moved {mv:+.2f} | "
                              f"{(time.time() - t0) / 60:.1f} min")
                return torch.linalg.qr(W.detach()).Q

            for L in args.das_layers:
                srcs = {tag: tails(B_, L) for tag, A_, B_ in PAIRS}

                def score(name, Q, k):
                    return [swap_row("das", tag, L, A_, B_, swap(L, A_, srcs[tag], lambda src: subspace_edit(src, Q)),
                                     value=k, subspace=name)["moved"] for tag, A_, B_ in PAIRS]

                U = gaps[L] / gaps[L].norm(dim=1, keepdim=True)                   # (S, d): each token's unit gap
                g1 = score("gap_1d", U[:, :, None], 1)
                print(f"das L{L:<3d} gap_1d (each token's own gap direction): moved {g1[0]:+.2f} / {g1[1]:+.2f} "
                      f"(inside<-outside / outside<-inside)")
                for k in args.das_dims:
                    Q = train(L, k)
                    learned = score("learned", Q.expand(S, -1, -1), k)
                    rand = score("random", torch.linalg.qr(torch.randn(Q.shape, device=dev)).Q.expand(S, -1, -1), k)
                    align = (U @ Q).norm(dim=1).tolist()   # cosine between each token's gap and the subspace
                    subspaces[f"L{L}_k{k}"] = Q.cpu().numpy()
                    summary.setdefault("das_gap_alignment", {})[f"L{L}_k{k}"] = align
                    print(f"das L{L:<3d} k={k:<3d} test pairs: learned moved {learned[0]:+.2f} / {learned[1]:+.2f} | "
                          f"random {rand[0]:+.2f} / {rand[1]:+.2f} | cosine(token gap, subspace) "
                          + " ".join(f"{p}:{v:.2f}" for p, v in enumerate(align)))
                    np.savez(os.path.join(args.out, "das_subspaces.npz"), **subspaces)
                    save()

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
        if "steer" in ex:
            for L in args.layers:
                for name, vec in directions(L).items():
                    u = torch.tensor(vec, dtype=dt, device=dev)
                    for alpha in args.alphas:
                        t0 = time.time()
                        res = [x for b in batches for x in solve(b, [(L, push_edit((alpha * sgn[b])[:, None, None] * u))])]
                        think_row("steer", name, L, alpha, res, t0)
        if "patch" in ex:
            ins, outs = [i for i in range(nt) if truth[i]], [i for i in range(nt) if not truth[i]]
            for L in args.patch_layers:
                t0 = time.time()
                res = []
                for k in range(0, len(ins), bs):
                    a, b = ins[k:k + bs], outs[k:k + bs]
                    _, cap, _ = forward(b, capture=[L])
                    res += solve(a, [(L, patch_edit(cap[L]))])
                row = think_row("patch", "inside<-outside", L, 0, res, t0)
                row["gets_B"] = float(np.mean([p == "no" for p, _, _, _ in res]))

    save()
    plot(results, args, ex, show)
    print(f"wrote causal.csv, summary.json and causal.png to {args.out}")


def plot(results, args, ex, show):
    """One panel per experiment that ran (steer_pos: two)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

    def rows(e, **kv):
        return [r for r in results if r["experiment"] == e and all(r.get(k) == v for k, v in kv.items())]

    dir_colors = dict(zip(("mean_gap", "inside_probe", "random"), SERIES))
    pair_colors = dict(zip(("inside<-outside", "outside<-inside"), SERIES))
    heat = LinearSegmentedColormap.from_list("heat", ["#ffffff", SERIES[0]])

    def title(ax, text):
        ax.set_title(text, fontsize=9, color=INK, loc="left")

    def heatmap(ax, rs, what):
        layers = sorted({r["layer"] for r in rs})
        M = np.array([[np.mean([r["moved"] for r in rs if r["layer"] == L and r["position"] == p])
                       for p in range(len(show))] for L in layers])
        ax.imshow(M, cmap=heat, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6, color="white" if v > 0.6 else INK)
        ax.set_xticks(range(len(show)), show, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(layers)), layers)
        ax.set_ylabel("layer")
        ax.spines[:].set_visible(False)
        title(ax, what)

    def lines(ax, xlabel, ylabel, text):
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.legend(fontsize=7, frameon=False)
        title(ax, text)

    panels = []
    if args.readout == "instant":
        if "steer" in ex:
            def p_steer(ax):
                top = max(args.alphas)
                for d, c in dir_colors.items():
                    r = sorted(rows("steer", direction=d, value=top), key=lambda x: x["layer"])
                    ax.plot([x["layer"] for x in r], [x["moved"] for x in r], color=c, lw=2, marker="o", ms=3,
                            ls="--" if d == "random" else "-", label=f"{d}, push x{top:g}")
                lines(ax, "layer pushed", "moved toward the pushed answer", "steering along the prompt_end gap")
            panels.append(p_steer)
        if "patch" in ex:
            def p_patch(ax):
                for tag, c in pair_colors.items():
                    r = sorted(rows("patch", direction=tag), key=lambda x: x["layer"])
                    ax.plot([x["layer"] for x in r], [x["moved"] for x in r], color=c, lw=2, marker="o", ms=3, label=tag)
                lines(ax, "layer patched", "how far A's score moved toward B's", "swapping all tail tokens")
            panels.append(p_patch)
        if "locate" in ex:
            panels.append(lambda ax: heatmap(ax, rows("locate"), "swapping ONE tail token (moved, both directions)"))
        if "steer_pos" in ex:
            def p_steer_pos(ax):
                for L, c in zip(args.steer_pos_layers, SERIES * 3):
                    for name, ls in (("pos_gap", "-"), ("pos_random", "--")):
                        r = sorted(rows("steer_pos", direction=name, layer=L), key=lambda x: x["value"])
                        ax.plot([0] + [x["value"] for x in r], [0] + [x["moved"] for x in r], color=c, lw=2, ls=ls,
                                marker="o", ms=3, label=f"L{L} {'own gap' if name == 'pos_gap' else 'random'}")
                ax.axhline(1, color=INK2, lw=0.8, ls=":")
                lines(ax, "push size (multiples of each token's own gap)", "moved toward the pushed answer",
                      "pushing every tail token along its own gap")
            panels.append(p_steer_pos)
            panels.append(lambda ax: heatmap(ax, rows("steer_pos", direction="single"),
                                             "pushing ONE tail token along its own gap, x1"))
        if "das" in ex:
            def p_das(ax):
                for L, c in zip(args.das_layers, SERIES * 3):
                    for name, ls in (("learned", "-"), ("random", "--")):
                        r = rows("das", subspace=name, layer=L)
                        ks = sorted({x["value"] for x in r})
                        ax.plot(ks, [np.mean([x["moved"] for x in r if x["value"] == k]) for k in ks], color=c, lw=2,
                                ls=ls, marker="o", ms=3, label=f"L{L} {name}")
                    g = rows("das", subspace="gap_1d", layer=L)
                    ax.plot([1], [np.mean([x["moved"] for x in g])], color=c, marker="D", ms=6, ls="none",
                            label=f"L{L} own gap, 1-dim")
                ax.axhline(1, color=INK2, lw=0.8, ls=":")
                ax.set_xscale("log", base=2)
                ax.set_xticks(args.das_dims, [str(k) for k in args.das_dims])
                lines(ax, "subspace size k (dimensions swapped)", "how far A's score moved toward B's",
                      "swapping only a k-dim subspace of the tail (DAS)")
            panels.append(p_das)
    else:
        if "steer" in ex:
            def p_think_steer(ax):
                base = rows("baseline")[0]["accuracy"]
                for d, c in dir_colors.items():
                    r = sorted(rows("steer", direction=d), key=lambda x: x["value"])
                    ax.plot([0] + [x["value"] for x in r], [base] + [x["accuracy"] for x in r], color=c, lw=2, marker="o",
                            ms=4, ls="--" if d == "random" else "-", label=d)
                ax.set_ylim(-0.02, 1.02)
                lines(ax, f"push size at layer {args.layers[0]} (multiples of the inside/outside gap)",
                      "accuracy (lower = more flipped)", "steering while the model thinks")
            panels.append(p_think_steer)
        if "patch" in ex:
            def p_think_patch(ax):
                r = sorted(rows("patch"), key=lambda x: x["layer"])
                ax.plot([x["layer"] for x in r], [x["gets_B"] for x in r], color=SERIES[0], lw=2, marker="o", ms=4,
                        label="inside problem answers 'no' (B's answer)")
                ax.set_ylim(-0.02, 1.02)
                lines(ax, "layer patched", "rate", "patching while the model thinks")
            panels.append(p_think_patch)

    cols = min(3, len(panels))
    nrows = -(-len(panels) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(5 * cols, 3.9 * nrows), squeeze=False)
    for ax, draw in zip(axes.flat, panels):
        draw(ax)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(f"circle_inside ({args.notation}), {args.model}, {args.readout} readout", fontsize=10, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(args.out, "causal.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
