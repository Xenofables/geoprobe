"""
Causal tests on circle_inside: does the model USE its internal representations, where, and in what form?

Two readouts (--readout):
  think    the model solves the problem normally (thinking on, Qwen3 sampling); the answer is
           parsed from \\boxed{} after </think>. It can redo the math in text, so this asks
           whether the REASONED answer depends on the internal state. (Qwen3-1.7B, job 8907510:
           no push changed it, random included; no patch at layers 8-24 flipped an answer.)
  instant  the model answers at once (common.answer_now_prompt); score = log P(yes) - log P(no)
           of its next token, one forward pass. The answer can only come from the internal
           state. Needs a model whose instant score tracks the truth (screen_readout.py: AUROC
           0.92 for Qwen3-8B, 0.73 for 1.7B).

Sites: named tokens of each prompt, found from the dataset's character spans (make_dataset.render):
the last token of each stated number (p1.x, p1.y: center; r: radius; p2.x, p2.y: point), the token
closing each point (p1, p2), the question mark (?), the last token of the problem text
(problem_end), and the S tokens after it, the "tail" (t0 ... t{S-1}; prompt_end is one of them).
Edits go into block L's output (= hidden_states[L]).

Experiments (--experiments; think runs steer and patch, instant any):
  steer      push every tail token (and, with think, every generated token) along ONE direction
             measured at prompt_end, from the saved Phase 1 activations (training split):
               mean_gap      d = mean(outside) - mean(inside): the model's own inside->outside gap
               inside_probe  the inside-probe direction, toward "not inside", same length as d
               random        a random direction, same length as d
             Inside problems get +alpha*d (toward outside), outside problems -alpha*d.
  patch      problem A gets problem B's (opposite answer) states at every tail token, then answers.
             (Qwen3-8B, job 8907975: no effect up to layer 19, full transfer from layer 24.)
  locate     the same swap at ONE site at a time: which token carries the answer, layer by layer.
             (Qwen3-8B, job 8908286: from layer 20 the tail token `{` alone carries it, 0.90 at 24.)
  steer_pos  each tail token's own gap, d_p = mean(outside) - mean(inside) at token p, measured live
             on --n_fit training problems: push every tail token along its own d_p (pos_gap) or a
             random direction per token of the same size (pos_random), and each token alone at
             alpha 1 (single)
  das        distributed alignment search (Geiger et al. 2023): learn a k-dim subspace (orthonormal
             Q, d x k, shared by the tail tokens) such that swapping only A's component in it for
             B's, h_A + (h_B - h_A) Q Q^T, gives A B's answer (loss: cross-entropy to B's own yes/no
             probability), on training-problem pairs; scored on the test pairs. Controls: a random
             k-dim subspace, and the 1-dim subspace along each tail token's own gap d_p (gap_1d).
  numbers    change a stated number inside the model vs in the text. At the number's last token, push
             the state by delta * u, u = d(state)/d(value) (least squares over the fit problems, all
             five numbers as regressors); compare each test problem's score change with the change
             from writing value + delta in the prompt. Slope 1 and high correlation: the internal edit
             acts like the text edit, so the answer is still computed from that representation after
             layer L. The text edits' geometry: correlation of their score changes with how far each
             edit moves the point into the circle (dist - r before minus after); for a coordinate it
             changes sign with the side of the center the point is on, which no single yes/no
             direction can mimic.
  intermediates  where each step of the inside test can be read, nothing edited. At every problem site,
             prompt_end and "{", for each listed layer: a ridge probe (train_probes.Probe) for (px - cx)^2,
             (py - cy)^2, dist^2, dist and dist - r, fit on the fit problems and scored (R^2) on the test
             problems. gain = R^2 minus the R^2 of the stated numbers alone, each through any function of
             its own (number_features "additive"): a site that beats it holds the numbers combined.
  step_push  where each step is used. For each step q and each push site (the point's x, y and ")",
             "?", problem_end, prompt_end, "{", and the point's three tokens together), at each layer:
             push the state by +/-delta * u, u = d(state)/d(q) with the five stated numbers held fixed
             (least squares over the fit problems, the numbers as further regressors). delta is
             --push_size units of distance on the average fit problem (2 * mean distance of them per
             unit for the squared steps). Each push changes dist - r on each test problem by a known
             amount (Step.dmargin); writing the radius --push_size smaller or larger measures the score
             change for a change of +/-push_size, so scaled per problem it predicts the push's effect.
             Slope 1 and high correlation with that prediction: the answer reads q there. Control: a
             random direction the size of the dist arrow at each site, judged as a distance push.
  step_swap  how much of the answer each step carries, in locate's units. For the same sites, groups,
             layers and directions u as step_push, swap only A's component along u/|u| for B's (A and B
             test problems with opposite answers, both ways), and report moved. Beside it: the whole
             state of those sites swapped (as in locate), and a random 1-dim direction.
  number_swap  how much of the answer each stated number's value carries at its own token: swap only the
             component along d(state)/d(value) (the numbers experiment's fit), beside the whole token (as in
             locate) and a random 1-dim direction; moved, at --number_layers.

Metrics (instant)
  moved    how far A's score went toward B's: mean(s - s_A) / mean(s_B - s_A); 0 = unchanged, 1 = all
           the way. For pushes: the mean change toward the pushed answer over the inside/outside score
           gap, the same scale (alpha 1 along a linear mean-difference code would give about 1).
  toward   mean change in score toward the pushed answer (log-odds; 0 = no effect)
  flipped  share whose decision (cut at the median baseline score) moved to the pushed answer
  gets_B   share whose decision becomes B's
  auroc    does the score still separate inside from outside
  numbers: slope and corr of internal-push score changes on text-edit score changes, per number and
           layer, against a random direction of the same size
Metrics (think): accuracy; share answering yes; share answering at all.

Self-checks (the run stops if one fails): each site's token holds its character; at every layer an
experiment edits by site, the hooked block's output equals hidden_states[L] and the live prompt_end
activation matches the saved Phase 1 activation.

Usage:
  python intervene.py --readout think   --model Qwen/Qwen3-1.7B --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-1.7b_geometry_notations_prompt --out results/qwen3-1.7b_causal_think
  python intervene.py --readout instant --model Qwen/Qwen3-8B   --data data/geometry_notations.jsonl \
      --acts $WORK/acts/qwen3-8b_geometry_notations_prompt --out results/qwen3-8b_causal_instant \
      --experiments locate numbers
"""
import argparse
import csv
import json
import math
import os
import time
from typing import Callable, NamedTuple

import numpy as np
from sklearn.metrics import r2_score, roc_auc_score

from common import answer_now_prompt, char_to_token, chat_prompt, is_correct, load_jsonl, load_model, yes_no_ids
from make_dataset import render
from train_probes import GRID, INK, INK2, SERIES, Probe, build_targets, group_split, number_features

FAMILY = "circle_inside"  # the one family with a yes/no answer to read and flip
NUMBERS = ("p1.x", "p1.y", "r", "p2.x", "p2.y")  # its stated numbers: center, radius, point
ANCHORS = ("p1.x", "p1.y", "p1", "r", "p2.x", "p2.y", "p2", "?", "problem_end")  # sites in the problem text
PUSH_SITES = ("p2.x", "p2.y", "p2", "?", "problem_end")  # where the steps can be read (job 8912955), with
POINT = ("p2.x", "p2.y", "p2")                           # prompt_end and "{"; POINT is also pushed as one group
EXPERIMENTS = ("steer", "patch", "locate", "steer_pos", "das", "numbers", "number_swap", "intermediates", "step_push",
               "step_swap")
DEFAULTS = dict(  # per readout; layer lists left None are set from the model's depth in main()
    think=dict(experiments=["steer", "patch"], layers=[17], alphas=[1.0, 2.0], patch_layers=[8, 12, 16, 20, 24],
               n=60, batch_size=30),
    instant=dict(experiments=list(EXPERIMENTS), layers=None, alphas=[0.5, 1.0, 2.0, 4.0], patch_layers=None,
                 n=200, batch_size=25))


def moved(s, s_a, s_b):
    """How far edited A scores (s) went from A's own (s_a) toward B's (s_b), for pairs all swapped the same way:
    0 = unchanged, 1 = all the way."""
    return float((s - s_a).mean() / (s_b - s_a).mean())


def token_sites(tok, row, prompt):
    """Token index of each site of `row` inside `prompt` (a chat prompt holding row["prompt"]), and the
    prompt's length in tokens. Stops if a site's token does not hold its character."""
    offsets = tok(prompt, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    at, text = prompt.find(row["prompt"]), row["prompt"]
    chars = {f: b - 1 for f, (a, b) in row["spans"].items()}
    chars["?"] = text.index("?", max(chars.values()))
    chars["problem_end"] = len(text) - 1
    sites = {}
    for f, c in chars.items():
        i = char_to_token(offsets, at + c)
        if not offsets[i][0] <= at + c < offsets[i][1]:
            raise SystemExit(f"CHECK FAILED: {row['id']} site {f}: token {i} does not hold character {c}")
        sites[f] = i
    return sites, len(offsets)


def number(row, field):
    """Value of a stated number: a slot (r) or a point coordinate (p1.x)."""
    if field in row["slots"]:
        return row["slots"][field]
    p, c = field.split(".")
    return row["points"][int(p[1:]) - 1]["xy".index(c)]


def shifted(row, field, delta):
    """row's points and slots with one stated number changed by delta."""
    points, slots = [list(p) for p in row["points"]], dict(row["slots"])
    if field in slots:
        slots[field] += delta
    else:
        p, c = field.split(".")
        points[int(p[1:]) - 1]["xy".index(c)] += delta
    return points, slots


def center_distance(points):
    """Distance from a circle_inside problem's point to the circle's center."""
    (h, k), (px, py) = points[0], points[1]
    return math.hypot(px - h, py - k)


def margin(points, slots):
    """dist - r of a circle_inside problem: negative inside, positive outside."""
    return center_distance(points) - slots["r"]


def squared_dmargin(points, slots, delta):
    """Change of dist - r when dist^2 (or one of its terms, dx^2 or dy^2) changes by delta."""
    d = center_distance(points)
    return math.sqrt(max(d * d + delta, 0.0)) - d


class Step(NamedTuple):
    """One step of the inside test: its value; how changing it by delta changes dist - r; and whether it is in
    squared length units (then one unit of distance is 2 * distance of it)."""
    value: Callable
    dmargin: Callable
    squared: bool


# The steps of "is the point inside the circle?", in order. Each needs stated numbers combined (dx alone would not:
# px - cx is a sum of one function of each number), so reading one beyond what any function of each number on its
# own explains (number_features "additive") means the model computed it.
INTERMEDIATES = {
    "dx2": Step(lambda points, slots: (points[1][0] - points[0][0]) ** 2, squared_dmargin, True),   # (px - cx)^2
    "dy2": Step(lambda points, slots: (points[1][1] - points[0][1]) ** 2, squared_dmargin, True),   # (py - cy)^2
    "dist2": Step(lambda points, slots: center_distance(points) ** 2, squared_dmargin, True),
    "dist": Step(lambda points, slots: center_distance(points), lambda points, slots, delta: delta, False),
    "margin": Step(margin, lambda points, slots, delta: delta, False),                                # dist - r
}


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
    ap.add_argument("--number_layers", type=int, nargs="+")
    ap.add_argument("--number_shifts", type=int, nargs="+", default=[-2, 2], help="numbers: value changes (delta)")
    ap.add_argument("--intermediate_layers", type=int, nargs="+")
    ap.add_argument("--step_layers", type=int, nargs="+", help="step_push and step_swap")
    ap.add_argument("--push_size", type=int, default=2,
                    help="step_push: pushes of +/- this many units of distance; the radius is rewritten as much")
    ap.add_argument("--n", type=int, help="test problems (half inside, half outside)")
    ap.add_argument("--n_fit", type=int, default=600, help="training problems for gaps, das pairs, number directions")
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
        # the problem's sites early, the tail late (job 8908286: the answer reaches `{` at layers 20-24 of 36)
        locate_layers=list(range(4, n_blocks - 3, 4)),
        steer_pos_layers=list(range(half + 2, n_blocks - 3, 4)),
        das_layers=list(range(half + 2, n_blocks - 7, 4)),
        number_layers=sorted({2, 4, 6, 8, *range(12, half + 3, 4)}),
        intermediate_layers=list(range(2, n_blocks, 2)),
        step_layers=list(range(4, n_blocks - 3, 4)))
    for k, v in by_depth.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    layers_of = dict(steer=args.layers, locate=args.locate_layers, steer_pos=args.steer_pos_layers,
                     das=args.das_layers, numbers=args.number_layers, intermediates=args.intermediate_layers,
                     number_swap=args.number_layers, step_push=args.step_layers, step_swap=args.step_layers)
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

    def run_text(problem_text):
        return (chat_prompt(tok, problem_text, enable_thinking=True) if args.readout == "think"
                else answer_now_prompt(tok, problem_text))

    texts = [run_text(r["prompt"]) for r in probs]
    sites_of, tails, extras = [], set(), set()
    for r, t in zip(probs, texts):
        phase1 = chat_prompt(tok, r["prompt"], enable_thinking=True)
        if not t.startswith(phase1):
            raise SystemExit("CHECK FAILED: the run prompt does not extend the Phase 1 prompt")
        sites, n_phase1 = token_sites(tok, r, phase1)
        n = len(tok(t, add_special_tokens=False)["input_ids"])
        sites_of.append((sites, n))
        tails.add(n - 1 - sites["problem_end"])
        extras.add(n - n_phase1)
    if len(tails) != 1 or len(extras) != 1:
        raise SystemExit(f"CHECK FAILED: prompt tail lengths differ across problems ({tails}, {extras})")
    S, K = tails.pop(), extras.pop()
    PE = -(K + 1)                                 # prompt_end, counted from the right
    TAIL = [f"t{p}" for p in range(S)]
    SITES = list(ANCHORS) + TAIL
    SITE = {s: j for j, s in enumerate(SITES)}
    OFF = np.array([[n - sites[s] for s in ANCHORS] + [S - p for p in range(S)] for sites, n in sites_of])  # from the end
    ids_t = tok(texts[0], add_special_tokens=False)["input_ids"]
    label = {s: json.dumps(tok.decode([ids_t[len(ids_t) - OFF[0, SITE[s]]]]))[1:-1] for s in SITES}
    bs = args.batch_size
    batches = [np.arange(b, min(b + bs, nt)) for b in range(0, nt, bs)]
    print(f"{args.readout} readout | {nt} test problems ({truth.mean():.0%} inside) | experiments "
          f"{' '.join(e for e in EXPERIMENTS if e in ex)}")
    print("  sites (first problem): " + "  ".join(f"{s}:{label[s]}" for s in SITES) + f"   (prompt_end = t{S + PE})")

    def encode(txts):
        enc = tok(txts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        return enc, (enc["attention_mask"].cumsum(1) - 1).clamp(min=0)   # real tokens at 0..n-1, as in Phase 1

    def gather(h, cols):
        """(B, n, d) states at token columns cols (B, n)."""
        return h[torch.arange(h.shape[0], device=h.device)[:, None], cols]

    def scatter(h, cols, x):
        h[torch.arange(h.shape[0], device=h.device)[:, None], cols] = x.to(h.dtype)

    def hooked(L, fn, cols):
        """Forward hook on block L (hidden_states index): fn(h, cols, prefill) edits its output in place."""
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            fn(h, cols, h.shape[1] > 1)           # prefill = the whole prompt; decode = 1 new token
            return out
        return blocks[L - 1].register_forward_hook(hook)

    def site_cols(idx, width, sites):
        """Token columns (B, n_sites) of the sites in a left-padded batch `width` tokens wide."""
        return torch.as_tensor(width - OFF[np.ix_(idx, [SITE[s] for s in sites])], device=dev)

    def yes_score(logits):
        lp = logits[:, -1].float().log_softmax(-1)
        return lp[:, yes].logsumexp(-1) - lp[:, no].logsumexp(-1)

    def run(idx, edits=(), capture=None, hidden=False):
        """One pass over problems idx. edits: (layer, sites, fn); capture: {key: (layer, sites)}.
        Returns yes-scores (torch), captured states {key: (B, n_sites, d)}, hidden_states."""
        idx = np.asarray(idx)
        enc, pos = encode([texts[i] for i in idx])
        width = enc["input_ids"].shape[1]
        cap = {}
        handles = [hooked(L, fn, site_cols(idx, width, sites)) for L, sites, fn in edits]
        handles += [hooked(L, lambda h, c, pre, k=k: cap.__setitem__(k, gather(h, c).detach().clone()),
                           site_cols(idx, width, sites)) for k, (L, sites) in (capture or {}).items()]
        try:
            out = model(**enc, position_ids=pos, logits_to_keep=1, output_hidden_states=hidden)
        finally:
            for h in handles:
                h.remove()
        return yes_score(out.logits), cap, (out.hidden_states if hidden else None)

    def forward(idx, edits=(), capture=None, hidden=False):
        with torch.no_grad():
            s, cap, hs = run(idx, edits, capture, hidden)
        return s.cpu().numpy(), cap, hs

    def score_texts(txts):
        """Unedited yes-scores of any prompts."""
        out = []
        for k in range(0, len(txts), bs):
            enc, pos = encode(txts[k:k + bs])
            with torch.no_grad():
                out.append(yes_score(model(**enc, position_ids=pos, logits_to_keep=1).logits).cpu().numpy())
        return np.concatenate(out)

    stop = {tok.pad_token_id, tok.eos_token_id} | {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")
                                                     if t in tok.get_vocab()}

    def solve(idx, edits=()):
        """think readout: generate; per problem (pred, correct, n_tokens, truncated)."""
        idx = np.asarray(idx)
        enc, _ = encode([texts[i] for i in idx])
        width = enc["input_ids"].shape[1]
        handles = [hooked(L, fn, site_cols(idx, width, sites)) for L, sites, fn in edits]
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
    _, cap, hs = forward(batches[0], capture={L: (L, TAIL) for L in check_layers}, hidden=True)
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
                   experiments=[e for e in EXPERIMENTS if e in ex], sites=label, prompt_end=f"t{S + PE}",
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
        """Add v (broadcast to (B, n_sites, d)) at the sites; while generating (think), to each new token."""
        def edit(h, cols, pre):
            if pre:
                scatter(h, cols, gather(h, cols) + v)
            else:
                h.add_(v)
        return edit

    def patch_edit(src):
        """The sites take src's states (B, n_sites, d)."""
        def edit(h, cols, pre):
            if pre:
                scatter(h, cols, src)
        return edit

    def subspace_edit(src, Q):
        """Each site p's component in span(Q[p]) (Q: (n_sites, d, k), orthonormal columns) takes src's."""
        def edit(h, cols, pre):
            if pre:
                x = gather(h, cols)
                c = torch.einsum("bsd,sdk->bsk", (src - x).float(), Q)
                scatter(h, cols, x + torch.einsum("bsk,sdk->bsd", c, Q).to(x.dtype))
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

        def states(idx, L, sites):
            """Block-L states of test problems idx at the sites, batch by batch: [(B, n_sites, d)]."""
            return [forward(idx[k:k + bs], capture={0: (L, sites)})[1][0] for k in range(0, len(idx), bs)]

        def swap(L, sites, A_, srcs, make_edit):
            """Scores of problems A_, batch k edited at the sites with make_edit(srcs[k])."""
            return np.concatenate([forward(A_[k * bs:(k + 1) * bs], edits=[(L, sites, make_edit(src))])[0]
                                   for k, src in enumerate(srcs)])

        def swap_row(experiment, direction, L, A_, B_, s, value=0, **extra):
            row = dict(experiment=experiment, direction=direction, layer=L, value=value,
                       moved=moved(s, base[A_], base[B_]), gets_B=float(((s > cut) == base_dec[B_]).mean()), **extra)
            results.append(row)
            return row

        if "steer" in ex:
            for L in args.layers:
                for name, vec in directions(L).items():
                    u = torch.tensor(vec, dtype=dt, device=dev)
                    line = []
                    for alpha in args.alphas:
                        row = steer_row("steer", name, L, alpha,
                                        run_all(lambda b: [(L, TAIL, push_edit((alpha * sgn[b])[:, None, None] * u))]))
                        line.append(f"x{alpha:g}: moved {row['moved']:+.2f}, flipped {row['flipped']:.2f}, "
                                    f"AUROC {row['auroc']:.2f}")
                    print(f"steer L{L:<3d} {name:12s} " + " | ".join(line))
            save()

        if "patch" in ex:
            for tag, A_, B_ in PAIRS:
                mv = [swap_row("patch", tag, L, A_, B_, swap(L, TAIL, A_, states(B_, L, TAIL), patch_edit))["moved"]
                      for L in args.patch_layers]
                print(f"patch {tag}: moved by layer " + " ".join(f"L{L}:{m:+.2f}" for L, m in zip(args.patch_layers, mv)))
            save()

        if "locate" in ex:
            for L in args.locate_layers:
                for tag, A_, B_ in PAIRS:
                    srcs = states(B_, L, SITES)
                    mv = {s: swap_row("locate", tag, L, A_, B_,
                                      swap(L, [s], A_, srcs, lambda src, j=j: patch_edit(src[:, j:j + 1])),
                                      site=s)["moved"] for j, s in enumerate(SITES)}
                    print(f"locate L{L:<3d} {tag}: moved by site " + " ".join(f"{s}:{m:+.2f}" for s, m in mv.items()))
                save()

        # ------------------------------------------------ fit problems: one pass for everything learned from them
        das_layers = args.das_layers if "das" in ex else []
        push_sites = list(PUSH_SITES) + [f"t{S + PE}", TAIL[-1]]          # and prompt_end and "{"
        step_groups = {s: [s] for s in push_sites} | {"point": list(POINT)}  # edited one site, or the point at once
        # least squares of a site's state on quantities of the problem: name -> (a row's columns, sites, layers)
        regressions = {}
        if {"numbers", "number_swap"} & ex:
            regressions["numbers"] = (lambda r: [number(r, f) for f in NUMBERS], list(NUMBERS), args.number_layers)
        if {"step_push", "step_swap"} & ex:                                   # each step, the numbers held fixed
            regressions.update({q: (lambda r, st=st: [st.value(r["points"], r["slots"])]
                                    + [number(r, f) for f in NUMBERS], push_sites, args.step_layers)
                                for q, st in INTERMEDIATES.items()})
        if gap_layers or regressions:
            d_model = model.config.hidden_size
            fit_ix = nt + np.arange(len(fit))
            Z = {n: np.array([[1.0] + cols(r) for r in fit]) for n, (cols, _, _) in regressions.items()}  # intercept first
            Zt = {n: torch.tensor(z, dtype=torch.float32, device=dev) for n, z in Z.items()}
            sums = {L: torch.zeros(2, S, d_model, device=dev) for L in gap_layers}
            norms = {L: torch.zeros(S, device=dev) for L in gap_layers}
            ZH = {(n, L): torch.zeros(len(sites), Z[n].shape[1], d_model, device=dev)
                  for n, (_, sites, layers) in regressions.items() for L in layers}
            site_norm = {key: torch.zeros(zh.shape[0], device=dev) for key, zh in ZH.items()}
            fit_tail, fit_s = {L: [] for L in das_layers}, []
            capture = {("tail", L): (L, TAIL) for L in gap_layers}
            capture.update({("sites", L, tuple(sites)): (L, sites) for _, sites, layers in regressions.values()
                            for L in layers})
            for k in range(0, len(fit), bs):
                loc = np.arange(k, min(k + bs, len(fit)))
                s, cap, _ = forward(fit_ix[loc], capture=capture)
                fit_s.append(s)
                lab = torch.tensor(fit_truth[loc], device=dev)
                for L in gap_layers:
                    x = cap[("tail", L)].float()
                    sums[L][0] += x[lab].sum(0)
                    sums[L][1] += x[~lab].sum(0)
                    norms[L] += x.norm(dim=-1).sum(0)
                    if L in fit_tail:
                        fit_tail[L].append(cap[("tail", L)])
                for n, L in ZH:   # Z^T H per site, for least squares of its state on the regression's columns
                    x = cap[("sites", L, tuple(regressions[n][1]))].float()
                    ZH[(n, L)] += torch.einsum("bz,bsd->szd", Zt[n][torch.as_tensor(loc, device=dev)], x)
                    site_norm[(n, L)] += x.norm(dim=-1).sum(0)
            fit_s = np.concatenate(fit_s)
            fit_tail = {L: torch.cat(v) for L, v in fit_tail.items()}

        def slopes(n, L):
            """Least-squares coefficients of each site's block-L state on regression n's columns: (sites, columns, d)."""
            ZtZ_inv = torch.tensor(np.linalg.inv(Z[n].T @ Z[n]), dtype=torch.float32, device=dev)
            return torch.einsum("zy,syd->szd", ZtZ_inv, ZH[(n, L)])

        if gap_layers:
            n_in = int(fit_truth.sum())
            gaps = {L: sums[L][1] / (len(fit) - n_in) - sums[L][0] / n_in for L in gap_layers}   # (S, d)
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
                                        run_all(lambda b: [(L, TAIL, push_edit((alpha * sgn[b])[:, None, None] * V))]))
                        line.append(f"x{alpha:g}: moved {row['moved']:+.2f}, flipped {row['flipped']:.2f}")
                    print(f"steer_pos L{L:<3d} {name:10s} " + " | ".join(line))
                mv = [steer_row("steer_pos", "single", L, 1.0,
                                run_all(lambda b: [(L, [t], push_edit(sgn[b][:, None, None] * D[p].to(dt)))]),
                                site=t)["moved"] for p, t in enumerate(TAIL)]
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
                    s = run(nt + a, edits=[(L, TAIL, subspace_edit(fit_tail[L][bt], Q))])[0]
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
                srcs = {tag: states(B_, L, TAIL) for tag, A_, B_ in PAIRS}

                def score(name, Q, k):
                    return [swap_row("das", tag, L, A_, B_, swap(L, TAIL, A_, srcs[tag], lambda src: subspace_edit(src, Q)),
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

        if "numbers" in ex:
            # the text edits: each number written delta larger, every test problem; geometry: how far the same
            # edit moves the point into the circle, margin before - margin after (dist - r)
            real = {}
            for f in NUMBERS:
                real[f], geo = [], []
                for dl in args.number_shifts:
                    edited = [shifted(r, f, dl) for r in test]
                    real[f].append(score_texts([run_text(render(r["family"], r["notation"], r["template"], *e)[0])
                                                for r, e in zip(test, edited)]) - base)
                    geo.append([margin(r["points"], r["slots"]) - margin(*e) for r, e in zip(test, edited)])
                real[f], geo = np.concatenate(real[f]), np.concatenate(geo)
                c = float(np.corrcoef(real[f], geo)[0, 1])
                summary.setdefault("number_text_edits", {})[f] = dict(mean_abs_change=float(np.abs(real[f]).mean()),
                                                                     corr_with_geometry=c)
                print(f"numbers {f:5s} written {'/'.join(f'{dl:+d}' for dl in args.number_shifts)} in the text: mean |score "
                      f"change| {np.abs(real[f]).mean():.2f}; correlation with the geometric prediction {c:+.2f}")
            for L in args.number_layers:
                coef = slopes("numbers", L)                            # (number sites, 1 + numbers, d)
                line = []
                for j, f in enumerate(NUMBERS):
                    u = coef[j, j + 1]                                 # this site's state per unit of its own number
                    g = torch.tensor(rng.normal(size=u.shape[0]), dtype=torch.float32, device=dev)
                    out = {}
                    for name, v in (("number", u), ("random", g / g.norm() * u.norm())):
                        dv = np.concatenate([run_all(lambda b: [(L, [f], push_edit((dl * v).to(dt)))]) - base
                                             for dl in args.number_shifts])
                        out[name] = (float(dv @ real[f] / (real[f] @ real[f])), float(np.corrcoef(dv, real[f])[0, 1]))
                    pct = float(100 * u.norm() * max(map(abs, args.number_shifts)) / (site_norm[("numbers", L)][j] / len(fit)))
                    results.append(dict(experiment="numbers", direction=f, layer=L, value=max(args.number_shifts),
                                        slope=out["number"][0], corr=out["number"][1], random_slope=out["random"][0],
                                        random_corr=out["random"][1], push_percent=pct))
                    line.append(f"{f}: slope {out['number'][0]:+.2f} corr {out['number'][1]:+.2f} "
                                f"(random {out['random'][0]:+.2f}/{out['random'][1]:+.2f}, push {pct:.1f}%)")
                print(f"numbers L{L:<3d} internal edit vs text edit | " + " | ".join(line))
                save()

        if "intermediates" in ex:
            sites = list(ANCHORS) + [f"t{S + PE}", TAIL[-1]]      # the problem's sites, prompt_end and "{"
            Ls = args.intermediate_layers
            states = {L: [] for L in Ls}
            for k in range(0, len(probs), bs):                      # every test and fit problem, all layers at once
                _, cap, _ = forward(np.arange(k, min(k + bs, len(probs))), capture={L: (L, sites) for L in Ls})
                for L in Ls:
                    states[L].append(cap[L].float().cpu().numpy())
            states = {L: np.concatenate(v) for L, v in states.items()}                 # (problems, sites, d)
            names = list(INTERMEDIATES)
            Yq = np.array([[st.value(r["points"], r["slots"]) for st in INTERMEDIATES.values()] for r in probs])
            kinds_q = ["reg"] * len(names)
            fit_ix, test_ix = nt + np.arange(len(fit)), np.arange(nt)

            def r2s(X):
                """Test R^2 of each intermediate from features X of every problem, fit on the fit problems."""
                P = Probe(X[fit_ix], Yq[fit_ix], kinds_q).predict(X[test_ix])
                return {n: float(r2_score(Yq[test_ix, q], P[:, q])) for q, n in enumerate(names)}

            nums = np.array([[number(r, f) for f in NUMBERS] for r in probs], dtype=float)
            base_r2 = {kind: r2s(number_features(nums, kind)) for kind in ("linear", "additive")}
            summary["intermediate_baselines"] = base_r2
            print("intermediates: R2 from the stated numbers alone | " + " | ".join(
                f"{n}: straight line {base_r2['linear'][n]:+.2f}, each on its own {base_r2['additive'][n]:+.2f}"
                for n in names))
            for L in Ls:
                best = {}
                for j, s in enumerate(sites):
                    for n, r2 in r2s(states[L][:, j]).items():
                        results.append(dict(experiment="intermediates", direction=n, layer=L, site=s, r2=r2,
                                            gain=r2 - base_r2["additive"][n]))
                        if n not in best or r2 > best[n][1]:
                            best[n] = (s, r2)
                print(f"intermediates L{L:<3d} best token | " + " | ".join(
                    f"{n}: {label[s]} ({s}) {r2:.2f} ({r2 - base_r2['additive'][n]:+.2f})" for n, (s, r2) in best.items()))
                save()

        if "step_push" in ex:
            k = args.push_size
            # the radius written k smaller (sgn +1) or larger (-1): the score change for dist - r moved by +/-k
            real = {sgn: score_texts([run_text(render(r["family"], r["notation"], r["template"],
                                                      *shifted(r, "r", -sgn * k))[0]) for r in test]) - base
                    for sgn in (1, -1)}
            summary["radius_edits"] = {f"radius {-sgn * k:+d}": float(real[sgn].mean()) for sgn in (1, -1)}
            print("step_push: radius written " + ", ".join(f"{-sgn * k:+d}: mean score change {real[sgn].mean():+.2f}"
                                                        for sgn in (1, -1)) + f" (dist - r moved by +/-{k})")
            mean_dist = float(np.mean([center_distance(r["points"]) for r in fit]))
            judge = dict(INTERMEDIATES, random=INTERMEDIATES["dist"])   # a random push is judged as a distance push
            for L in args.step_layers:
                arrows = {q: slopes(q, L)[:, 1] for q in INTERMEDIATES}  # (push sites, d): the state per +1 of q
                g = torch.tensor(rng.normal(size=tuple(arrows["dist"].shape)), dtype=torch.float32, device=dev)
                arrows["random"] = g / g.norm(dim=1, keepdim=True) * arrows["dist"].norm(dim=1, keepdim=True)
                mean_norm = site_norm[("dist", L)] / len(fit)            # mean |state| at each push site
                best = {}
                for q, U in arrows.items():
                    st = judge[q]
                    delta = k * (2 * mean_dist if st.squared else 1)     # k units of distance on the average problem
                    # the radius edit scaled, problem by problem, by how far this push moves dist - r
                    pred = np.concatenate([real[sgn] * np.abs([st.dmargin(r["points"], r["slots"], sgn * delta)
                                                               for r in test]) / k for sgn in (1, -1)])
                    for name, gs in step_groups.items():
                        j = [push_sites.index(s) for s in gs]
                        V = U[j]
                        dv = np.concatenate([run_all(lambda b: [(L, gs, push_edit((sgn * delta * V).to(dt)))]) - base
                                             for sgn in (1, -1)])
                        row = dict(experiment="step_push", direction=q, site=name, layer=L, value=delta,
                                   slope=float(dv @ pred / (pred @ pred)), corr=float(np.corrcoef(dv, pred)[0, 1]),
                                   mean_plus=float(dv[:nt].mean()), mean_minus=float(dv[nt:].mean()),
                                   push_percent=float((100 * delta * V.norm(dim=1) / mean_norm[j]).mean()))
                        results.append(row)
                        if q not in best or row["corr"] > best[q]["corr"]:
                            best[q] = row
                print(f"step_push L{L:<3d} best site | " + " | ".join(
                    f"{q}: {r['site']} corr {r['corr']:+.2f} slope {r['slope']:+.2f} (push {r['push_percent']:.0f}%)"
                    for q, r in best.items()))
                save()

        def unit(u):
            """Unit directions (..., d) as one-column subspaces (..., d, 1)."""
            return (u / u.norm(dim=-1, keepdim=True))[..., None]

        def one_dim_swaps(experiment, L, sites, groups):
            """Between test problems with opposite answers, both ways: swap the whole block-L state of each group of
            sites, and separately only its component along each of the group's unit directions. groups: {name: (its
            sites, {direction: (n its sites, d, 1)})}. Records moved; returns {(direction, group): moved, both ways}."""
            mv = {}
            for tag, A_, B_ in PAIRS:
                srcs = states(B_, L, sites)
                for name, (gs, lines) in groups.items():
                    j = [sites.index(s) for s in gs]
                    edits = {"whole": lambda src, j=j: patch_edit(src[:, j])} | {
                        q: (lambda src, j=j, Q=Q: subspace_edit(src[:, j], Q)) for q, Q in lines.items()}
                    for q, make_edit in edits.items():
                        row = swap_row(experiment, q, L, A_, B_, swap(L, gs, A_, srcs, make_edit), site=name, pair=tag)
                        mv.setdefault((q, name), []).append(row["moved"])
            return {k: float(np.mean(v)) for k, v in mv.items()}

        if "step_swap" in ex:
            for L in args.step_layers:
                arrows = {q: slopes(q, L)[:, 1] for q in INTERMEDIATES}  # (push sites, d): the state per +1 of q
                arrows["random"] = torch.tensor(rng.normal(size=tuple(arrows["dist"].shape)), dtype=torch.float32,
                                                device=dev)
                mv = one_dim_swaps("step_swap", L, push_sites, {
                    name: (gs, {q: unit(u[[push_sites.index(s) for s in gs]]) for q, u in arrows.items()})
                    for name, gs in step_groups.items()})
                best = {q: max((m, name) for (q2, name), m in mv.items() if q2 == q) for q in ["whole", *arrows]}
                print(f"step_swap L{L:<3d} best site (moved, both directions) | " + " | ".join(
                    f"{q}: {name} {m:+.2f}" for q, (m, name) in best.items()))
                save()

        if "number_swap" in ex:
            for L in args.number_layers:
                coef = slopes("numbers", L)                            # (number sites, 1 + numbers, d)
                g = torch.tensor(rng.normal(size=(len(NUMBERS), coef.shape[-1])), dtype=torch.float32, device=dev)
                mv = one_dim_swaps("number_swap", L, list(NUMBERS), {   # each number at its own token
                    f: ([f], {"value": unit(coef[j:j + 1, j + 1]), "random": unit(g[j:j + 1])})
                    for j, f in enumerate(NUMBERS)})
                print(f"number_swap L{L:<3d} moved (both directions), whole token / its value only / random | "
                      + " | ".join(f"{f}: {mv[('whole', f)]:+.2f} / {mv[('value', f)]:+.2f} / {mv[('random', f)]:+.2f}"
                                   for f in NUMBERS))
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
                        res = [x for b in batches for x in solve(b, [(L, TAIL, push_edit((alpha * sgn[b])[:, None, None] * u))])]
                        think_row("steer", name, L, alpha, res, t0)
        if "patch" in ex:
            ins, outs = np.flatnonzero(truth), np.flatnonzero(~truth)
            for L in args.patch_layers:
                t0 = time.time()
                res = []
                for k in range(0, len(ins), bs):
                    a, b = ins[k:k + bs], outs[k:k + bs]
                    src = forward(b, capture={0: (L, TAIL)})[1][0]
                    res += solve(a, [(L, TAIL, patch_edit(src))])
                row = think_row("patch", "inside<-outside", L, 0, res, t0)
                row["gets_B"] = float(np.mean([p == "no" for p, _, _, _ in res]))

    save()
    plot(results, args, ex, SITES, label)
    print(f"wrote causal.csv, summary.json and causal.png to {args.out}")


def plot(results, args, ex, sites, label):
    """One panel per experiment that ran (steer_pos and numbers: two each)."""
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
        cols = [s for s in sites if any(r["site"] == s for r in rs)]
        layers = sorted({r["layer"] for r in rs})
        M = np.array([[np.mean([r["moved"] for r in rs if r["layer"] == L and r["site"] == s]) for s in cols]
                      for L in layers])
        ax.imshow(M, cmap=heat, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6, color="white" if v > 0.6 else INK)
        ax.set_xticks(range(len(cols)), [label[s] if s.startswith("t") else s for s in cols],
                      rotation=60, ha="right", fontsize=7)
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
            panels.append(lambda ax: heatmap(ax, rows("locate"), "swapping ONE token (moved, both directions)"))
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
        if "numbers" in ex:
            style = {"p1.x": (SERIES[0], "-"), "p1.y": (SERIES[0], "--"), "r": (SERIES[1], "-"),
                     "p2.x": (SERIES[2], "-"), "p2.y": (SERIES[2], "--")}
            names = {"p1.x": "center x", "p1.y": "center y", "r": "radius", "p2.x": "point x", "p2.y": "point y"}
            for key, what in (("slope", "slope"), ("corr", "correlation")):
                def p_numbers(ax, key=key, what=what):
                    for f, (c, ls) in style.items():
                        r = sorted(rows("numbers", direction=f), key=lambda x: x["layer"])
                        ax.plot([x["layer"] for x in r], [x[key] for x in r], color=c, ls=ls, lw=2, marker="o", ms=3,
                                label=names[f])
                    r = rows("numbers")
                    Ls = sorted({x["layer"] for x in r})
                    ax.plot(Ls, [np.mean([x[f"random_{key}"] for x in r if x["layer"] == L]) for L in Ls], color=INK2,
                            ls=":", lw=1.5, label="random direction, same size")
                    ax.axhline(1, color=INK2, lw=0.8, ls=":")
                    lines(ax, "layer edited", f"{what}: internal edit vs text edit",
                          f"changing a number inside the model vs in the text ({what})")
                panels.append(p_numbers)
        def best_layer_grid(ax, experiment, names, key, what):
            """Rows: the steps; columns: the sites, in order; each cell its best value over layers (averaged over
            rows that repeat a step, site and layer, such as both swap directions), and that layer."""
            rs = rows(experiment)
            cols = [s for s in [*sites, "point"] if any(r["site"] == s for r in rs)]
            cell = {}
            for r in rs:
                cell.setdefault((r["direction"], r["site"], r["layer"]), []).append(r[key])
            best = {(n, s): max((float(np.mean(v)), L) for (n2, s2, L), v in cell.items() if (n2, s2) == (n, s))
                    for n in names for s in cols}
            M = np.array([[best[(n, s)][0] for s in cols] for n in names])
            ax.imshow(M, cmap=heat, vmin=0, vmax=1, aspect="auto")
            for (i, j), v in np.ndenumerate(M):
                ax.text(j, i, f"{v:.2f}\nL{best[(names[i], cols[j])][1]}", ha="center", va="center",
                        fontsize=5, color="white" if v > 0.6 else INK)
            ax.set_xticks(range(len(cols)), [label[s] if s.startswith("t") else s for s in cols],
                          rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(len(names)), names)
            ax.spines[:].set_visible(False)
            title(ax, what)

        if "intermediates" in ex:
            panels.append(lambda ax: best_layer_grid(ax, "intermediates", list(INTERMEDIATES), "gain",
                                                     "readable: R2 above each number on its own (best layer)"))
        if "step_push" in ex:
            panels.append(lambda ax: best_layer_grid(ax, "step_push", [*INTERMEDIATES, "random"], "corr",
                                                     "used: push vs the scaled radius edit, correlation (best layer)"))
        if "step_swap" in ex:
            panels.append(lambda ax: best_layer_grid(ax, "step_swap", ["whole", *INTERMEDIATES, "random"], "moved",
                                                     "carried: swapping only that step, moved (best layer)"))
        if "number_swap" in ex:
            panels.append(lambda ax: best_layer_grid(ax, "number_swap", ["whole", "value", "random"], "moved",
                                                     "carried: swapping only a number's value, moved (best layer)"))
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
