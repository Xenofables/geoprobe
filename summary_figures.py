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
  answer_tokens.png  Qwen3-8B, tokens after the question swapped with an opposite problem's, layer by layer:
                  all 12, only "{", only the end of the prompt (where the probes read)
  text_edits.png  one number rewritten +/-2 in the question: does Qwen3-8B's instant score move the way
                  the geometry says? (intervene.py --experiments numbers)
  numbers_carried.png  each written number's token swapped with an opposite problem's, whole or only its value,
                  by layer: how far the answer moves (intervene.py --experiments number_swap)
  answer_path.png the answer's route: one whole token swapped, every token and layer, beside only one quantity
                  swapped (the radius's value; the point's distance and squared offsets) on the same rows
  steps_read.png  each step of the inside test ((px - cx)^2 ... distance - r), layer x token: how well it can be
                  read, above the numbers taken one at a time (intervene.py --experiments intermediates)
  steps_used.png  the point's three tokens swapped with an opposite problem's, whole or only along one step's
                  direction, by layer: how much of the answer each carries (intervene.py --experiments step_swap)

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


def answer_tokens(args, plt):
    """Qwen3-8B, instant answer: how far the answer moves when tokens after the question are swapped with a problem
    that has the opposite answer, layer by layer (both directions averaged): all 12 of them (patch, job 8907975),
    only "{" and only the end of the prompt, where the probes read (locate, job 8908991)."""
    patch = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant", "causal.csv")))
             if r["experiment"] == "patch"]
    locate = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_locate-numbers",
                                                          "causal.csv"))) if r["experiment"] == "locate"]

    def by_layer(rows):
        layers = sorted({int(r["layer"]) for r in rows})
        return layers, [np.mean([float(r["moved"]) for r in rows if int(r["layer"]) == L]) for L in layers]

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for rows, c, lw, label in ((patch, SERIES[0], 2.4, "swap all 12 tokens after the question"),
                               ([r for r in locate if r["site"] == "t11"], SERIES[1], 2.4, "swap only “{”"),
                               ([r for r in locate if r["site"] == "t4"], SERIES[2], 1.6,
                                "swap only the end of the prompt (where the probe reads)")):
        ax.plot(*by_layer(rows), color=c, lw=lw, marker="o", ms=3, label=label)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel("layer swapped")
    ax.set_ylabel("how far the answer moved\n(0 = unchanged, 1 = all the way)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("Swapping tokens after the question with an opposite problem's", fontsize=9, color=INK, loc="left")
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


STEP_LABEL = {"dx2": "(px − cx)²", "dy2": "(py − cy)²", "dist2": "distance²", "dist": "distance", "margin": "distance − r"}
# the step maps follow the swap heatmap they sit beside (intervene.py's locate panel): its layers, its site names
# (tail tokens by their text), a one-decimal number in every cell, white to blue over 0-1
GRID_LAYERS = list(range(4, 33, 4))
SITE_LABEL = {"t4": "\\n", "t11": "{", "point": "p2.x+p2.y+p2"}


def cell_means(rows, key):
    """{(direction, site, layer): mean of key} over rows sharing a cell (both swap directions), and the cells that
    rows mark unmeasured."""
    cells = {}
    for r in rows:
        cells.setdefault((r["direction"], r["site"], int(r["layer"])), []).append(float(r[key]))
    return ({k: float(np.mean(v)) for k, v in cells.items()},
            {(r["direction"], r["site"], int(r["layer"])) for r in rows if r.get("unmeasured")})


def draw_grid(ax, M, cols, layers, title, gaps=frozenset()):
    """One layer x column heatmap in the swap heatmap's style: white to blue over 0-1, a one-decimal number in every
    cell; cells (row, column) in gaps were not measured and are drawn in grey italics."""
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(M, cmap=LinearSegmentedColormap.from_list("heat", ["#ffffff", SERIES[0]]), vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        gap = (i, j) in gaps
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, style="italic" if gap else "normal",
                color=INK2 if gap else "white" if v > 0.6 else INK)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(layers)), layers)
    ax.set_title(title, fontsize=10, color=INK)
    ax.spines[:].set_visible(False)


def step_grids(plt, rows, steps, sites, key, title, nrows, note=None):
    """One layer x token heatmap per step of the inside test, in the swap heatmap's style, nrows rows of them.
    Rows marked unmeasured are drawn in grey italics; note explains them under the figure."""
    val, unmeasured = cell_means(rows, key)
    layers = [L for L in GRID_LAYERS if any(k[2] == L for k in val)]   # the heatmap's layers this run has
    ncols = -(-len(steps) // nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(0.34 * len(sites) * ncols + 1.0, 3.1 * nrows + 0.4),
                             squeeze=False, layout="constrained")
    for ax, (q, name) in zip(axes.flat, steps.items()):
        draw_grid(ax, np.array([[val[(q, s, L)] for s in sites] for L in layers]), [SITE_LABEL.get(s, s) for s in sites],
                  layers, name, {(i, j) for i, L in enumerate(layers) for j, s in enumerate(sites) if (q, s, L) in unmeasured})
    for ax in axes.flat[len(steps):]:
        ax.set_visible(False)
    for row in axes:
        row[0].set_ylabel("layer")
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    if note:
        fig.supxlabel(note, fontsize=7, color=INK2, x=0.01, ha="left")
    return fig


def steps_read(args, plt):
    """Qwen3-8B (intervene.py --experiments intermediates, job 8912955): how well each step of the inside test can be
    read at each token and layer, as test R^2 above the stated numbers taken one at a time."""
    rows = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_intermediates",
                                                       "causal.csv"))) if r["experiment"] == "intermediates"]
    sites = list(dict.fromkeys(r["site"] for r in rows))
    return step_grids(plt, rows, STEP_LABEL, sites, "gain",
                      "Where each step can be read: test R² above the written numbers taken one at a time", nrows=2)


def steps_used(args, plt):
    """Qwen3-8B (intervene.py --experiments step_swap, job 8914327): at the point's three tokens together, how far the
    answer moves when their whole state, or only their component along one step's direction, is swapped with an
    opposite problem's (both directions averaged), by layer."""
    rows = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_step_swap", "causal.csv")))
            if r["experiment"] == "step_swap" and r["site"] == "point"]
    val, _ = cell_means(rows, "moved")
    layers = sorted({L for _, _, L in val})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for q, c, lw, ls, label in (("whole", SERIES[0], 2.4, "-", "swap the whole state"),
                                ("dist", SERIES[1], 2.4, "-", "swap only the distance"),
                                ("dx2", SERIES[2], 1.4, "-", "swap only (px − cx)²"),
                                ("dy2", SERIES[6], 1.4, "-", "swap only (py − cy)²"),
                                ("random", INK2, 1.5, "--", "swap a random direction")):
        ax.plot(layers, [val[(q, "point", L)] for L in layers], color=c, lw=lw, ls=ls, marker="o", ms=3, label=label)
    ax.set_ylim(-0.05, 0.6)
    ax.set_xticks(layers)
    ax.set_xlabel("layer swapped")
    ax.set_ylabel("how far the answer moved\n(0 = unchanged, 1 = all the way)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("The point's three tokens, swapped with an opposite problem's", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    return fig


def number_rows(args):
    """Qwen3-8B (intervene.py --experiments number_swap, job 8914897, layers 2-20): each stated number's token swapped
    with an opposite problem's, whole or only along its value direction. Later layers: the whole-token swaps of the
    same pairs from the locate run (job 8908991); the value-only swap was not run there and is an unmeasured 0, since
    the whole token it is part of moves the answer by 0.00."""
    rows = [r for r in csv.DictReader(open(os.path.join(args.results, "qwen3-8b_causal_instant_number_swap",
                                                       "causal.csv"))) if r["experiment"] == "number_swap"]
    run = {int(r["layer"]) for r in rows}
    later = [dict(r, direction="whole") for r in csv.DictReader(open(os.path.join(
                 args.results, "qwen3-8b_causal_instant_locate-numbers", "causal.csv")))
             if r["experiment"] == "locate" and r["site"] in NUMBER_LABEL and int(r["layer"]) not in run]
    gaps = [dict(direction="value", site=f, layer=L, moved=0.0, unmeasured=True)
            for f in NUMBER_LABEL for L in sorted({int(r["layer"]) for r in later})]
    return rows + later + gaps


def gap_note(rows):
    return (f"Grey italics: not run; 0 since the whole token moves 0.00 from layer "
            f"{min(int(r['layer']) for r in rows if r.get('unmeasured'))}.")


def numbers_carried(args, plt):
    """Each stated number's token swapped, whole or only its value, by layer: how far the answer moves."""
    rows = number_rows(args)
    return step_grids(plt, rows, {"whole": "the whole token", "value": "only its value"}, list(NUMBER_LABEL), "moved",
                      "What each number's token carries (moved)", nrows=1, note=gap_note(rows))


def answer_path(args, plt):
    """Qwen3-8B, instant answer, one figure for the answer's route. Left: one token's whole state swapped with an
    opposite problem's, every token and layer (locate, job 8908991). Right, on the same rows: only one quantity swapped,
    at the radius (its value; number_swap) and at the point's three tokens (whole beside distance and the squared
    offsets; step_swap, job 8914327). How far the answer moves, both directions averaged."""
    run = os.path.join(args.results, "qwen3-8b_causal_instant_locate-numbers")
    locate = [dict(r, direction="whole") for r in csv.DictReader(open(os.path.join(run, "causal.csv")))
              if r["experiment"] == "locate"]
    label = json.load(open(os.path.join(run, "summary.json")))["sites"]          # the run's own token texts
    sites = list(dict.fromkeys(r["site"] for r in locate))
    whole, _ = cell_means(locate, "moved")
    numbers = number_rows(args)
    num, num_gaps = cell_means(numbers, "moved")
    step, _ = cell_means([r for r in csv.DictReader(open(os.path.join(
        args.results, "qwen3-8b_causal_instant_step_swap", "causal.csv"))) if r["experiment"] == "step_swap"], "moved")
    cols = [(num, "value", "r", "radius: its value"), (step, "whole", "point", "point: whole (3 tokens)"),
            (step, "dist", "point", "point: distance"), (step, "dx2", "point", "point: (px − cx)²"),
            (step, "dy2", "point", "point: (py − cy)²")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(0.32 * (len(sites) + len(cols)) + 1.8, 4.2), layout="constrained",
                               gridspec_kw={"width_ratios": [len(sites), len(cols)]})
    draw_grid(a, np.array([[whole[("whole", s, L)] for s in sites] for L in GRID_LAYERS]),
              [label[s] if s.startswith("t") else s for s in sites], GRID_LAYERS, "swap one whole token")
    draw_grid(b, np.array([[src[(q, s, L)] for src, q, s, _ in cols] for L in GRID_LAYERS]), [c[3] for c in cols],
              GRID_LAYERS, "swap only one quantity",
              {(i, j) for i, L in enumerate(GRID_LAYERS) for j, (src, q, s, _) in enumerate(cols)
               if src is num and (q, s, L) in num_gaps})
    a.set_ylabel("layer")
    fig.suptitle("How far the answer moves when part of the state is swapped with an opposite problem's (0 to 1)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.supxlabel(gap_note(numbers), fontsize=7, color=INK2, x=0.01, ha="left")
    return fig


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
                       ("answer_tokens", answer_tokens), ("text_edits", text_edits), ("numbers_carried", numbers_carried), ("answer_path", answer_path),
                       ("steps_read", steps_read), ("steps_used", steps_used)):
        fig = draw(args, plt)   # each figure lays itself out
        fig.savefig(os.path.join(args.out, f"{name}.png"), dpi=170)
        plt.close(fig)
        print(f"wrote {args.out}/{name}.png")


if __name__ == "__main__":
    main()
