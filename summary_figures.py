"""
Summary figures for the write-up, drawn from saved results (no GPU, nothing re-run on the model):
  layers.png      probe R^2 for the distance between two points, layer by layer (Qwen3-1.7B and 8B), against
                  baselines that see only the stated numbers
  baselines.png   best probe R^2 at prompt_end (Qwen3-1.7B and 8B) vs regressions that see only the stated
                  numbers: linear and each number on its own (any curve, summed) as baselines, and the numbers'
                  squares and products as a ceiling (distance squared is exactly a sum of them)
  wording.png     Qwen3-8B circle problems, layer by layer: a probe fit and tested on each wording, and the
                  coordinates probe tested unchanged on the complex wordings
  screen.png      can each model answer at once? AUROC of its instant yes/no score (screen_readout.py)
  steer_vs_swap.png  Qwen3-8B, the tail tokens edited layer by layer, on one 0-1 scale: their whole state
                  swapped; pushed 4x along the probe's direction or the gap measured at prompt_end; pushed 1x
                  along each token's own inside/outside gap; and a random push of that size
  text_edits.png  one number rewritten +/-2 in the question: does Qwen3-8B's instant score move the way
                  the geometry says? (intervene.py --experiments numbers)
  number_dial.png the same numbers nudged inside the model instead, by layer: does the nudge change the score
                  the way rewriting the number does?
  distance_push.png  the model's own distance to the center pushed at the point's tokens, by layer: does it
                  change the score the way rewriting the radius does? (job 8911085, intervene.py at 8d345aa;
                  the same push is now step_push's dist at the "point" site)

Usage: python summary_figures.py --results results --data data/geometry_notations.jsonl --out results/figures
"""
import argparse
import csv
import functools
import json
import os

import numpy as np

from common import load_jsonl
from make_dataset import NOTATIONS
from train_probes import BASELINES, GRID, INK, INK2, SERIES, Probe, add_scores, build_targets, group_split, number_features

TARGETS = [("distance", "dist", "distance between\ntwo points"),
           ("circle_inside", "dist_to_center", "distance to the\ncircle's center"),
           ("circle_inside", "margin", "distance minus\nradius")]
MODELS = [("qwen3-8b", "Qwen3-8B"), ("qwen3-1.7b", "Qwen3-1.7B")]
BASE_LABEL = {  # degree-2 is handed the squares and products the distance formula is built from: a ceiling
    "linear": "baseline: the numbers, straight line",
    "additive": "baseline: each number on its own",
    "poly2": "ceiling: the numbers' squares and products"}
NUMBER_LABEL = {"p1.x": "center x", "p1.y": "center y", "r": "radius", "p2.x": "point x", "p2.y": "point y"}
WORDING = {"cartesian": "coordinates", "complex": "complex plane", "complex_alg": "algebra"}
PROMPT_END = dict(position="prompt_end", subset="all")   # every probe row these figures read


@functools.cache
def probe_rows(results, tag):
    """The rows of a model's Phase 1 results.csv (train_probes.py)."""
    return tuple(csv.DictReader(open(os.path.join(results, f"{tag}_geometry_notations_prompt", "results.csv"))))


def curve(rows, **match):
    """Layers and scores of the rows matching every given column, in layer order."""
    pts = sorted((int(r["layer"]), float(r["main"])) for r in rows if all(r[k] == v for k, v in match.items()))
    return [L for L, _ in pts], [s for _, s in pts]


@functools.cache
def number_baselines(data):
    """(family, target, baseline) -> test score of the number-only baselines, on train_probes' cartesian split."""
    rows_all = load_jsonl(data)
    base = {}
    for fam in {f for f, _, _ in TARGETS}:
        rows = [r for r in rows_all if r["family"] == fam and r["notation"] == "cartesian"]
        names, kinds, Y = build_targets(rows)
        nums = np.array([r["prompt_numbers"] for r in rows], dtype=float)
        tr, te = group_split([tuple(r["prompt_numbers"]) for r in rows], 0.2, 0)
        res = []
        for b in BASELINES:
            F = number_features(nums, b)
            add_scores(res, {}, b, -1, Y[te], Probe(F[tr], Y[tr], kinds).predict(F[te]), names, kinds)
        base.update({(fam, r["target"], r["probe"]): r["main"] for r in res})
    return base


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, max(b.get_height(), 0) + 0.015, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=7, color=INK)


def own_probe(tag, results, family, target, notation="cartesian"):
    """Layer curve of the probe fit and tested on one wording, at prompt_end."""
    return curve(probe_rows(results, tag), probe="hidden", family=family, target=target, notation=notation,
                 train_notation=notation, **PROMPT_END)


def layers(args, plt):
    base = number_baselines(args.data)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for (tag, name), c, (dx, dy) in zip(MODELS, SERIES, ((0, 0.05), (6, -0.19))):   # labels in empty space
        L, v = own_probe(tag, args.results, "distance", "dist")
        ax.plot(L, v, color=c, lw=2, marker="o", ms=2.5, label=f"{name}: probe on its hidden state")
        i = int(np.argmax(v))
        ax.annotate(f"{v[i]:.2f} at layer {L[i]}", (L[i], v[i]), xytext=(L[i] + dx, v[i] + dy), ha="center",
                    fontsize=8, color=c, arrowprops=dict(arrowstyle="-", color=c, lw=0.8))
    for b, ls in zip(BASELINES, ("--", "-.", ":")):
        ax.axhline(base[("distance", "dist", b)], color=INK2, ls=ls, lw=1, label=BASE_LABEL[b])
    ax.set_xlabel("layer (0 = the token itself, before any block)")
    ax.set_ylabel("test R², distance between two points")
    ax.set_ylim(-0.08, 1.05)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("Readable from layer 1, sharpest in the middle layers", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    return fig


def steer_vs_swap(args, plt):
    """Qwen3-8B, instant answer, the 12 tail tokens, one scale. Swapping their whole state with an opposite problem's
    and pushing them 4x along a direction measured at prompt_end (job 8907975) vs pushing each token 1x along its own
    inside/outside gap, measured at that token (steer_pos, job 8908286), with a random push of that same size. A push's
    'moved' is its change toward the pushed answer over the mean inside-outside score gap, as intervene.py defines it;
    for job 8907975 that gap, for the same 200 test problems and baseline, is in the later numbers run's summary."""
    rows = list(csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant", "causal.csv"))))
    pos = list(csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_locate-steer_pos-das",
                                                "causal.csv"))))
    gap = json.load(open(os.path.join(args.results, "qwen3-8b_causal_instant_numbers", "summary.json")))["score_gap"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    swap = sorted({int(r["layer"]) for r in rows if r["experiment"] == "patch"})
    ax.plot(swap, [np.mean([float(r["moved"]) for r in rows if r["experiment"] == "patch" and int(r["layer"]) == L])
                   for L in swap], color=SERIES[0], lw=2.4, marker="o", ms=3, label="swap the whole state")
    own = sorted((int(r["layer"]), float(r["moved"])) for r in pos
                 if r["experiment"] == "steer_pos" and r["direction"] == "pos_gap" and float(r["value"]) == 1.0)
    ax.plot(*zip(*own), color=SERIES[1], lw=2.4, marker="o", ms=3,
            label="push each token along its own gap, ×1")
    for d, c, lab in (("inside_probe", SERIES[6], "push along the inside probe's direction, ×4"),
                      ("mean_gap", SERIES[2], "push along the end-of-prompt gap, ×4")):
        pts = sorted((int(r["layer"]), float(r["toward"]) / gap) for r in rows
                     if r["experiment"] == "steer" and r["direction"] == d and float(r["value"]) == 4.0)
        ax.plot(*zip(*pts), color=c, lw=1.3, marker="o", ms=2.5, label=lab)
    rnd = sorted((int(r["layer"]), float(r["moved"])) for r in pos
                 if r["experiment"] == "steer_pos" and r["direction"] == "pos_random" and float(r["value"]) == 1.0)
    ax.plot(*zip(*rnd), color=INK2, lw=1.5, ls="--", marker="o", ms=2.5,
            label="random push, same size as orange")
    ax.set_ylim(-0.1, 1.12)
    ax.set_xlabel("layer edited")
    ax.set_ylabel("how far the answer moved\n(0 = unchanged, 1 = all the way)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("Editing the 12 tokens after the question, one layer at a time", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    return fig


def wording(args, plt):
    rows, base = probe_rows(args.results, "qwen3-8b"), number_baselines(args.data)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4))
    for ax, (target, ylab, lo, note) in zip(axes, (
            ("inside", "test AUROC, inside the circle?", 0.4, ""),
            ("dist_to_center", "test R², distance to the center", -0.3, "dashed values below −0.3 run off the chart"))):
        ax.text(0.98, 0.03, note, transform=ax.transAxes, ha="right", fontsize=7, color=INK2)
        for n, c in zip(NOTATIONS, SERIES):
            ax.plot(*own_probe("qwen3-8b", args.results, "circle_inside", target, n), color=c, lw=2,
                    label=f"fit and tested on {WORDING[n]}")
        for n, c in zip(NOTATIONS[1:], SERIES[1:]):
            ax.plot(*curve(rows, probe="transfer", family="circle_inside", target=target, notation=n,
                           train_notation="cartesian", **PROMPT_END),
                    color=c, lw=2, ls="--", label=f"coordinates probe tested on {WORDING[n]}")
        ax.axhline(base[("circle_inside", target, "linear")], color=INK2, ls=":", lw=1.2,
                   label="baseline: numbers, linear")
        ax.set_ylim(lo, 1.02)
        ax.set_xlabel("layer")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.suptitle("Qwen3-8B, circle problems: each wording on its own (solid) vs the coordinates probe moved over (dashed)",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    return fig


def baselines(args, plt):
    base = number_baselines(args.data)
    best = {(tag, f, t): max(own_probe(tag, args.results, f, t)[1]) for tag, _ in MODELS for f, t, _ in TARGETS}
    series = [(f"{name} (probe on its activations)", [best[(tag, f, t)] for f, t, _ in TARGETS], c)
              for (tag, name), c in zip(MODELS, SERIES)]
    series += [(BASE_LABEL[b], [base[(f, t, b)] for f, t, _ in TARGETS], c)
                for b, c in zip(BASELINES, ["#c9c9c9", "#9a9a9a", "#5f5f5f"])]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    w = 0.16
    for i, (label, vals, c) in enumerate(series):
        bar_labels(ax, ax.bar(np.arange(len(TARGETS)) + (i - 2) * w, vals, w, color=c, label=label))
    ax.set_xticks(range(len(TARGETS)), [lab for _, _, lab in TARGETS])
    ax.set_ylabel("test R² (best layer)")
    ax.set_ylim(-0.05, 1.3)   # room for the legend above the bars
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    ax.set_title("Unstated distances are readable from the activations, far beyond any per-number encoding",
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    return fig


def screen(args, plt):
    rows = list(csv.DictReader(open(os.path.join(args.results, "screen_readout.csv"))))
    fig, ax = plt.subplots(figsize=(5, 3.4))
    names = [r["model"].split("/")[-1] for r in rows]
    bars = ax.bar(names, [float(r["auroc"]) for r in rows], color=SERIES[0], width=0.55)
    bar_labels(ax, bars)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, 0.52, f"says yes\n{float(r['says_yes']):.0%}", ha="center",
                fontsize=7, color="white")
    ax.axhline(0.5, color=INK2, lw=1, ls=":", label="chance")
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("AUROC of the instant yes/no score")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("Answering 'inside the circle?' with no thinking (200 problems)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    return fig


def number_dial(args, plt):
    """Qwen3-8B (intervene.py --experiments numbers): nudging a number's token along its '+1' direction vs rewriting
    the number in the question, by layer: correlation of the two score changes over the test problems."""
    rows = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_numbers", "causal.csv")))
            if r["experiment"] == "numbers"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    coords = [f for f in NUMBER_LABEL if f != "r"]
    for i, f in enumerate(coords):
        L, v = zip(*sorted((int(r["layer"]), float(r["corr"])) for r in rows if r["direction"] == f))
        ax.plot(L, v, color="#8AA4C8", lw=1.4, marker="o", ms=2.5,
                label="each coordinate (center and point, x and y)" if i == 0 else None)
    L, v = zip(*sorted((int(r["layer"]), float(r["corr"])) for r in rows if r["direction"] == "r"))
    ax.plot(L, v, color=SERIES[1], lw=2.6, marker="o", ms=3.5, label="radius")
    layers_ = sorted({int(r["layer"]) for r in rows})
    ax.plot(layers_, [np.mean([float(r["random_corr"]) for r in rows if int(r["layer"]) == L]) for L in layers_],
            color=INK2, ls=":", lw=1.6, label="random direction, same size (average)")
    ax.set_ylim(-0.1, 1.0)
    ax.set_xticks(layers_)
    ax.set_xlabel("layer edited")
    ax.set_ylabel("correlation with rewriting the number\n(1 = same effect on every problem)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_title("Nudging a number inside the model vs rewriting it in the question", fontsize=9, color=INK,
                 loc="left")
    fig.tight_layout()
    return fig


def distance_push(args, plt):
    """Qwen3-8B (job 8911085, intervene.py at 8d345aa): the point's tokens pushed along d(state)/d(distance to the
    center), the stated numbers held fixed, vs the radius rewritten by the opposite amount in the question, by layer:
    correlation of the two score changes over the test problems, with same-size controls."""
    rows = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_distance", "causal.csv")))
            if r["experiment"] == "distance"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name, color, lw, ls, ms, label in (
            ("point_x", "#8AA4C8", 1.4, "-", 2.5, "the point's x value, same size"),
            ("random", INK2, 1.6, ":", 2.5, "random direction, same size"),
            ("distance", SERIES[1], 2.6, "-", 3.5, "distance to the center")):
        L, v = zip(*sorted((int(r["layer"]), float(r["corr"])) for r in rows if r["direction"] == name))
        ax.plot(L, v, color=color, lw=lw, ls=ls, marker="o", ms=ms, label=label)
    ax.set_ylim(-0.2, 1.0)
    ax.set_xticks(sorted({int(r["layer"]) for r in rows}))
    ax.set_xlabel("layer edited")
    ax.set_ylabel("correlation with rewriting the radius\n(1 = same effect on every problem)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=7, frameon=False, loc="upper left")
    ax.set_title("Pushing the model's own distance at the point vs rewriting the radius", fontsize=9, color=INK,
                 loc="left")
    fig.tight_layout()
    return fig


STEP_LABEL = {"dx2": "(px − cx)²", "dy2": "(py − cy)²", "dist2": "distance²", "dist": "distance", "margin": "distance − r"}
SITE_LABEL = {**NUMBER_LABEL, "p1": "center )", "p2": "point )", "?": "?", "problem_end": "end of question",
              "t4": "end of prompt", "t11": "{", "point": "point, all 3"}


def step_grids(plt, rows, steps, sites, key, title):
    """One layer x token heatmap per step of the inside test, on one 0-1 color scale."""
    from matplotlib.colors import LinearSegmentedColormap
    heat = LinearSegmentedColormap.from_list("heat", ["#ffffff", SERIES[0]])
    layers = sorted({int(r["layer"]) for r in rows})
    val = {(r["direction"], r["site"], int(r["layer"])): float(r[key]) for r in rows}
    fig, axes = plt.subplots(1, len(steps), figsize=(2.3 * len(steps) + 0.8, 4.6), sharey=True, layout="constrained")
    for ax, (q, name) in zip(axes, steps.items()):
        M = np.array([[val[(q, s, L)] for s in sites] for L in layers])
        im = ax.imshow(M, cmap=heat, vmin=0, vmax=1, aspect="auto")
        if len(layers) * len(sites) <= 80:                       # small grids carry their numbers
            for (i, j), v in np.ndenumerate(M):
                ax.text(j, i, f"{v:.2f}".lstrip("0").replace("-0", "-"), ha="center", va="center", fontsize=6,
                        color="white" if v > 0.6 else INK)
        ax.set_xticks(range(len(sites)), [SITE_LABEL[s] for s in sites], rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(layers)), layers, fontsize=7)
        ax.set_title(name, fontsize=10, color=INK)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("layer")
    fig.colorbar(im, ax=axes, shrink=0.7, pad=0.01)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    return fig


def steps_read(args, plt):
    """Qwen3-8B (intervene.py --experiments intermediates, job 8912955): how well each step of the inside test can be
    read at each token and layer, as test R^2 above the stated numbers taken one at a time."""
    rows = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_intermediates",
                                                       "causal.csv"))) if r["experiment"] == "intermediates"]
    sites = list(dict.fromkeys(r["site"] for r in rows))
    return step_grids(plt, rows, STEP_LABEL, sites, "gain",
                      "Where each step can be read: test R² above the written numbers taken one at a time")


def steps_used(args, plt):
    """Qwen3-8B (intervene.py --experiments step_push, job 8913173): pushing each step's '+1' direction at one token,
    or at the point's three tokens together, vs the radius rewrite scaled by that push's effect on distance - r:
    correlation over the test problems. distance and distance - r share one row: with the radius held fixed in the
    fit their directions are the same."""
    rows = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_step_push", "causal.csv")))
            if r["experiment"] == "step_push"]
    steps = {q: STEP_LABEL[q] for q in ("dx2", "dy2", "dist2")} | {"dist": "distance (= distance − r here)"}
    sites = list(dict.fromkeys(r["site"] for r in rows))
    return step_grids(plt, rows, steps, sites, "corr",
                      "Where each step is used: pushing it there vs what geometry predicts (correlation)")


def text_edits(args, plt):
    edits = json.load(open(os.path.join(args.results, "qwen3-8b_causal_instant_numbers", "summary.json")))
    edits = edits["number_text_edits"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    keys = list(NUMBER_LABEL)
    bars = ax.bar([NUMBER_LABEL[k] for k in keys], [edits[k]["corr_with_geometry"] for k in keys], width=0.55,
                  color=[SERIES[1] if k == "r" else SERIES[0] for k in keys])
    bar_labels(ax, bars, "{:+.2f}")
    for b, k in zip(bars, keys):
        ax.text(b.get_x() + b.get_width() / 2, -0.07, f"|Δscore| {edits[k]['mean_abs_change']:.1f}", ha="center",
                fontsize=7, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylim(-0.1, 0.7)
    ax.set_ylabel("correlation of the score change\nwith the geometric change")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Qwen3-8B, one number rewritten ±2: the instant answer follows geometry\n"
                 "for the radius, barely for the coordinates", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/geometry_notations.jsonl")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    os.makedirs(args.out, exist_ok=True)
    for name, draw in (("layers", layers), ("baselines", baselines), ("wording", wording), ("screen", screen),
                       ("steer_vs_swap", steer_vs_swap), ("text_edits", text_edits), ("number_dial", number_dial),
                       ("distance_push", distance_push), ("steps_read", steps_read), ("steps_used", steps_used)):
        fig = draw(args, plt)   # each figure lays itself out
        fig.savefig(os.path.join(args.out, f"{name}.png"), dpi=170)
        plt.close(fig)
        print(f"wrote {args.out}/{name}.png")


if __name__ == "__main__":
    main()
