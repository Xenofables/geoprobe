"""
Summary figures for the write-up, drawn from saved results (no GPU, nothing re-run on the model):
  baselines.png   best probe R^2 at prompt_end (Qwen3-1.7B and 8B) vs baselines that see only the stated
                  numbers: linear, each number on its own (any curve, summed), degree-2 products
  screen.png      can each model answer at once? AUROC of its instant yes/no score (screen_readout.py)
  text_edits.png  one number rewritten +/-2 in the question: does Qwen3-8B's instant score move the way
                  the geometry says? (intervene.py --experiments numbers)

Usage: python summary_figures.py --results results --data data/geometry_notations.jsonl --out results/figures
"""
import argparse
import csv
import json
import os

import numpy as np

from common import load_jsonl
from train_probes import BASELINES, GRID, INK, INK2, SERIES, Probe, add_scores, build_targets, group_split, number_features

TARGETS = [("distance", "dist", "distance between\ntwo points"),
           ("circle_inside", "dist_to_center", "distance to the\ncircle's center"),
           ("circle_inside", "margin", "distance minus\nradius")]
MODELS = [("qwen3-8b", "Qwen3-8B"), ("qwen3-1.7b", "Qwen3-1.7B")]
BASE_LABEL = {"linear": "numbers, linear", "additive": "each number on its own", "poly2": "numbers, degree-2"}
NUMBER_LABEL = {"p1.x": "center x", "p1.y": "center y", "r": "radius", "p2.x": "point x", "p2.y": "point y"}


def style(plt):
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def bar_labels(ax, bars, fmt="{:.2f}"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, max(b.get_height(), 0) + 0.015, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=7, color=INK)


def baselines(args, plt):
    rows_all = load_jsonl(args.data)
    best = {}  # (model tag, family, target) -> best R^2 over layers at prompt_end, cartesian
    for tag, _ in MODELS:
        for r in csv.DictReader(open(os.path.join(args.results, f"{tag}_geometry_notations_prompt", "results.csv"))):
            if (r["probe"] == "hidden" and r["position"] == "prompt_end" and r["notation"] == "cartesian"
                    and r["train_notation"] == "cartesian" and r["subset"] == "all"):
                key = (tag, r["family"], r["target"])
                best[key] = max(best.get(key, -1.0), float(r["main"]))
    base = {}
    for fam in {f for f, _, _ in TARGETS}:
        rows = [r for r in rows_all if r["family"] == fam and r["notation"] == "cartesian"]
        names, kinds, Y = build_targets(rows)
        nums = np.array([r["prompt_numbers"] for r in rows], dtype=float)
        tr, te = group_split([tuple(r["prompt_numbers"]) for r in rows], 0.2, 0)   # train_probes' split
        res = []
        for b in BASELINES:
            F = number_features(nums, b)
            add_scores(res, {}, b, -1, Y[te], Probe(F[tr], Y[tr], kinds).predict(F[te]), names, kinds)
        base.update({(fam, r["target"], r["probe"]): r["main"] for r in res})

    series = [(f"{name} (probe on its activations)", [best[(tag, f, t)] for f, t, _ in TARGETS], c)
              for (tag, name), c in zip(MODELS, SERIES)]
    series += [(f"baseline: {BASE_LABEL[b]}", [base[(f, t, b)] for f, t, _ in TARGETS], c)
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
    for name, draw in (("baselines", baselines), ("screen", screen), ("text_edits", text_edits)):
        fig = draw(args, plt)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{name}.png"), dpi=170)
        plt.close(fig)
        print(f"wrote {args.out}/{name}.png")


if __name__ == "__main__":
    main()
