"""
Train linear probes on saved activations, one per (position, family, notation, layer), and
compare them against baselines that only see the numbers written in the prompt.

What gets trained: ridge regressions (and ridge classifiers for yes/no targets). The language
model is never trained or changed. Each fit takes about a second on a CPU.

Baselines and controls (all in results.csv):
  numbers_linear    ridge on the raw numbers stated in the prompt. If the hidden-state probe
                    beats this, the model has computed something that is not a linear function
                    of what it read, e.g. a distance.
  numbers_additive  ridge on any function of each number on its own, summed (one indicator per
                    number and value). Beating it means the model COMBINED numbers: a distance
                    needs products like x1*x2, which no per-number encoding holds, however curved.
  numbers_poly2     ridge on all degree-2 products of those numbers (stronger baseline).
  shuffled        the probe refit at its best layer with training labels shuffled.
                  It should score about 0 R^2 / 0.5 AUROC; if not, the split is leaking.
  layer 0         the embedding layer, plotted as the first point of each curve.

Notations (make_dataset.py --notations): one problem worded with Cartesian points, complex
numbers in the complex plane, or bare complex algebra. Each notation gets its own probes
(probe=hidden). Every probe is also tested, unchanged, on the held-out problems of each other
notation of its family:
  transfer      each notation's activations first centered on that notation's own training-split
                mean (uses no labels; removes a constant "which notation is this" offset)
  transfer_raw  no centering
High transfer means the model holds the quantity in one notation-independent linear code.
In results.csv, `notation` is what a row was tested on and `train_notation` what it was fit on.

Train/test split is by the numbers in the problem and shared by every notation, so neither a
paraphrase nor a rewording of a test problem is ever trained on.

Usage:
  python train_probes.py --data data/geometry.jsonl --acts acts/qwen3-8b_prompt --out results/qwen3-8b_prompt
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures

from common import load_jsonl
from make_dataset import NOTATIONS

ALPHAS = np.logspace(-1, 6, 15)
BASELINES = {  # number_features kind -> (line style, plot label)
    "linear": ("--", "baseline: stated numbers, linear"),
    "additive": ("-.", "baseline: each stated number on its own"),
    "poly2": (":", "baseline: stated numbers, degree-2")}
COMPARE_POSITIONS = ["prompt_end", "think_50", "pre_mention", "think_end"]
# reference categorical palette, fixed order; gray tones for reference lines and text
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def number_features(nums, kind):
    """Features of the stated numbers (rows x numbers, in each family's fixed order) for a baseline:
    linear    the numbers themselves
    additive  one indicator per (number, value): any function of each number on its own, summed.
              Nothing that combines numbers, such as the x1*x2 inside (x1 - x2)^2.
    poly2     the numbers and all their degree-2 products"""
    if kind == "linear":
        return nums
    if kind == "additive":  # categories from all rows: no labels involved, and unseen values get 0
        return OneHotEncoder(sparse_output=False).fit_transform(nums)
    return PolynomialFeatures(2, include_bias=False).fit_transform(nums)


def group_split(groups, test_frac, seed):
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_test = max(1, int(round(test_frac * len(uniq))))
    test_groups = set(uniq[:n_test])
    test = np.array([g in test_groups for g in groups])
    return ~test, test


def build_targets(rows):
    """Matrix of targets for one family. Adds log_<name> for positive, wide-range targets,
    since models may encode magnitudes roughly logarithmically."""
    names, kinds, cols = [], [], []
    for name, kind in rows[0]["target_types"].items():
        v = np.array([float(r["targets"][name]) for r in rows])
        names.append(name)
        kinds.append(kind)
        cols.append(v)
        if kind == "reg" and v.min() > 0 and v.max() / v.min() > 20:
            names.append(f"log_{name}")
            kinds.append("reg")
            cols.append(np.log(v))
    return names, kinds, np.stack(cols, 1)


class Probe:
    """One multi-output ridge fit (separate alpha per target) on standardized inputs.
    Regression targets are standardized for the fit and mapped back by predict(); yes/no
    targets are fit as -1/+1, so the sign of a prediction is the class."""

    def __init__(self, Xtr, Ytr, kinds):
        self.mu, self.sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        self.reg = np.array([k == "reg" for k in kinds])
        Y = np.array(Ytr, dtype=float)
        self.ymu, self.ysd = np.zeros(Y.shape[1]), np.ones(Y.shape[1])
        self.ymu[self.reg] = Y[:, self.reg].mean(0)
        self.ysd[self.reg] = Y[:, self.reg].std(0) + 1e-12
        Y[:, ~self.reg] = 2 * Y[:, ~self.reg] - 1  # {0,1} -> {-1,+1}
        Y = (Y - self.ymu) / self.ysd
        self.model = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit((Xtr - self.mu) / self.sd, Y)

    def predict(self, X):
        P = self.model.predict((X - self.mu) / self.sd).reshape(len(X), -1)
        return P * self.ysd + self.ymu


def score(y, p, kind):
    if kind == "clf":
        out = dict(accuracy=float(np.mean((p > 0) == (y > 0.5))))
        out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        out["main"] = out["auroc"]
    else:
        # A constant prediction has no rank order (e.g. layer 0, where the probed token's
        # embedding is identical in every prompt): Spearman is undefined there.
        rho = float(spearmanr(y, p).statistic) if np.ptp(p) > 0 else float("nan")
        out = dict(r2=float(r2_score(y, p)), spearman=rho)
        out["main"] = out["r2"]
    return out


def add_scores(results, base, probe, layer, Y, P, names, kinds, subset="all"):
    """Append one results row per target; return {target: main score}."""
    mains = {}
    for j, (n, k) in enumerate(zip(names, kinds)):
        s = score(Y[:, j], P[:, j], k)
        results.append(dict(base, probe=probe, layer=layer, target=n, subset=subset, **s))
        mains[n] = s["main"]
    return mains


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--acts", required=True, help="directory written by extract_activations.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", nargs="*", default=None)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--min_items", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    index = json.load(open(os.path.join(args.acts, "index.json")))
    by_id = {r["id"]: r for r in load_jsonl(args.data)}
    ids, fams, layers = index["ids"], index["families"], index["layers"]
    correct = index.get("correct")
    positions = args.positions or list(index["positions"])
    families = args.families or sorted(set(fams))

    results = []
    for pos in positions:
        meta = index["positions"][pos]
        A = np.load(os.path.join(args.acts, meta["file"]), mmap_mode="r")
        valid = np.array(meta["valid"])
        for fam in families:
            ii = np.array([i for i in range(len(ids)) if fams[i] == fam and valid[i]])
            if len(ii) < args.min_items:
                print(f"[skip] {pos}/{fam}: {len(ii)} items")
                continue
            rows = [by_id[ids[i]] for i in ii]
            names, kinds, Y = build_targets(rows)
            nums = np.array([r["prompt_numbers"] for r in rows], dtype=float)
            nots = np.array([r["notation"] for r in rows])
            tr, te = group_split([tuple(r["prompt_numbers"]) for r in rows], args.test_frac, args.seed)
            ok = np.array(correct)[ii] if correct is not None else None

            cells = {}  # notation -> row mask, for notations with enough usable items
            for n in NOTATIONS:
                m = nots == n
                if not m.any():
                    continue
                if m.sum() < args.min_items:
                    print(f"[skip] {pos}/{fam}/{n}: {m.sum()} items")
                elif any(k == "clf" and len(np.unique(Y[tr & m, j])) < 2 for j, k in enumerate(kinds)):
                    print(f"[skip] {pos}/{fam}/{n}: a yes/no target has one class in train")
                else:
                    cells[n] = m

            # baselines that see only the stated numbers
            feats = {name: number_features(nums, name) for name in BASELINES}
            base = {}
            for n, m in cells.items():
                base[n] = dict(position=pos, family=fam, notation=n, train_notation=n,
                               n_train=int((tr & m).sum()), n_test=int((te & m).sum()))
                for name, F in feats.items():
                    P = Probe(F[tr & m], Y[tr & m], kinds).predict(F[te & m])
                    add_scores(results, base[n], f"numbers_{name}", -1, Y[te & m], P, names, kinds)

            # hidden-state probes, layer by layer; each fit is tested on every notation
            best = {}  # (train notation, test notation, target) -> (layer index, score)
            for li, layer in enumerate(layers):
                X = np.asarray(A[ii, li, :], dtype=np.float32)
                mean = {n: X[tr & m].mean(0) for n, m in cells.items()}
                for a, ma in cells.items():
                    probe = Probe(X[tr & ma], Y[tr & ma], kinds)
                    for b, mb in cells.items():
                        tb = te & mb
                        if a == b:
                            P = probe.predict(X[tb])
                            mains = add_scores(results, base[a], "hidden", layer, Y[tb], P, names, kinds)
                            if ok is not None:  # does the representation differ when the model is wrong?
                                for sub, s in [("correct", ok[tb]), ("incorrect", ~ok[tb])]:
                                    for j, (n, k) in enumerate(zip(names, kinds)):
                                        if s.sum() >= 20 and (k == "reg" or len(np.unique(Y[tb][s, j])) == 2):
                                            results.append(dict(base[a], probe="hidden", layer=layer, target=n,
                                                                subset=sub, **score(Y[tb][s, j], P[s, j], k)))
                        else:
                            row = dict(base[b], train_notation=a, n_train=base[a]["n_train"])
                            mains = add_scores(results, row, "transfer", layer, Y[tb],
                                               probe.predict(X[tb] - mean[b] + mean[a]), names, kinds)
                            add_scores(results, row, "transfer_raw", layer, Y[tb], probe.predict(X[tb]),
                                       names, kinds)
                        for n, v in mains.items():
                            if (a, b, n) not in best or v > best[(a, b, n)][1]:
                                best[(a, b, n)] = (li, v)

            # shuffled-label control at each target's best layer
            rng = np.random.default_rng(args.seed + 1)
            for a, ma in cells.items():
                perm = rng.permutation(int((tr & ma).sum()))
                own = {n: best[(a, a, n)] for n in names}
                for li in sorted({v[0] for v in own.values()}):
                    X = np.asarray(A[ii, li, :], dtype=np.float32)
                    P = Probe(X[tr & ma], Y[tr & ma][perm], kinds).predict(X[te & ma])
                    for j, (n, k) in enumerate(zip(names, kinds)):
                        if own[n][0] == li:
                            results.append(dict(base[a], probe="shuffled", layer=layers[li], target=n,
                                                subset="all", **score(Y[te & ma, j], P[:, j], k)))
                for b in cells:
                    summary = ", ".join(f"{n}={best[(a, b, n)][1]:.2f}@L{layers[best[(a, b, n)][0]]}"
                                        for n in names)
                    what = a if a == b else f"{a}->{b}"
                    print(f"{pos:12s} {fam:14s} {what:24s} best: {summary}")

    import csv
    keys = ["position", "family", "notation", "train_notation", "target", "probe", "layer", "subset",
            "main", "r2", "spearman", "accuracy", "auroc", "n_train", "n_test"]
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    print(f"wrote {len(results)} rows to {args.out}/results.csv")
    if not args.no_plots:
        plot(results, args.out)


def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    R = defaultdict(list)
    for r in results:
        if r["subset"] == "all":
            R[(r["position"], r["family"])].append(r)

    def own(rows, n):
        """Rows fit and tested on notation n (hidden probes, baselines, shuffled control)."""
        return [r for r in rows if r["notation"] == n and r["train_notation"] == n]

    def curve(rows, probe, target):
        return [r for r in rows if r["probe"] == probe and r["target"] == target]

    def panel(ax, rows, target, series):
        """series: (color, linestyle, label, rows); baselines and control come from `rows`."""
        kind_auc = any(r.get("auroc") is not None and "r2" not in r for r in rows if r["target"] == target)
        for color, ls, label, pts in series:
            pts = sorted(pts, key=lambda r: r["layer"])
            ax.plot([r["layer"] for r in pts], [r["main"] for r in pts], color=color, lw=2, ls=ls,
                    marker="o", ms=3, label=label)
        for name, (ls, lab) in BASELINES.items():
            b = curve(rows, f"numbers_{name}", target)
            if b:
                ax.axhline(b[0]["main"], color=INK2, ls=ls, lw=1, label=lab)
        sh = curve(rows, "shuffled", target)
        if sh:
            ax.plot(sh[0]["layer"], sh[0]["main"], "x", color=INK, ms=6, ls="none",
                    label="control: shuffled labels")
        ax.set_title(target, fontsize=9, color=INK, loc="left")
        ax.set_ylabel("test AUROC" if kind_auc else "test R²")
        ax.set_ylim(0.4 if kind_auc else -0.1, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    def figure(targets, title, fname, draw, legend_top=0.95, bbox=None):
        ncol = min(3, len(targets))
        nrow = int(np.ceil(len(targets) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.7 * nrow), squeeze=False)
        for ax, t in zip(axes.flat, targets):
            draw(ax, t)
            ax.set_xlabel("layer")
        for ax in axes.flat[len(targets):]:
            ax.axis("off")
        fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
        kw = dict(bbox_to_anchor=bbox) if bbox else {}
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", ncol=4,
                   fontsize=7, frameon=False, **kw)
        fig.tight_layout(rect=(0, 0, 1, legend_top))
        fig.savefig(os.path.join(out, fname), dpi=150)
        plt.close(fig)

    for (pos, fam), rows in R.items():
        nots = [n for n in NOTATIONS if own(rows, n)]
        targets = list(dict.fromkeys(r["target"] for r in rows))
        for n in nots:
            cell = own(rows, n)
            figure(targets, f"{fam} ({n}): linear probe by layer at '{pos}'", f"probe_{pos}_{fam}_{n}.png",
                   lambda ax, t: panel(ax, cell, t, [(SERIES[0], "-", "hidden-state probe",
                                                      curve(cell, "hidden", t))]))
        if len(nots) >= 2:  # one panel per target: every notation, plus transfer from the first
            ref = nots[0]

            def draw(ax, t):
                series = [(SERIES[i], "-", f"probe on {n}", curve(own(rows, n), "hidden", t))
                          for i, n in enumerate(nots)]
                series += [(SERIES[i], "--", f"{ref} probe tested on {n}",
                            [r for r in curve(rows, "transfer", t)
                             if r["train_notation"] == ref and r["notation"] == n])
                           for i, n in enumerate(nots) if n != ref]
                panel(ax, own(rows, ref), t, series)

            figure(targets, f"{fam}: same problems in different notations, at '{pos}'",
                   f"notations_{pos}_{fam}.png", draw, legend_top=0.88, bbox=(1, 0.97))

    # trace mode: compare a few positions in the reasoning trace, one line each
    have = sorted({p for p, _ in R})
    cmp_pos = [p for p in COMPARE_POSITIONS if p in have]
    if len(cmp_pos) >= 2:
        for fam in sorted({f for _, f in R}):
            for n in NOTATIONS:
                by_pos = {p: own(R.get((p, fam), []), n) for p in cmp_pos}
                if not any(by_pos.values()):
                    continue
                targets = list(dict.fromkeys(r["target"] for rs in by_pos.values() for r in rs))
                figure(targets, f"{fam} ({n}): probe quality at different points in the reasoning trace",
                       f"positions_{fam}_{n}.png",
                       lambda ax, t: panel(ax, by_pos[cmp_pos[0]], t,
                                           [s for s in [(SERIES[i], "-", p, curve(by_pos[p], "hidden", t))
                                                        for i, p in enumerate(cmp_pos)] if s[3]]),
                       legend_top=0.90, bbox=(1, 0.97))


if __name__ == "__main__":
    main()
