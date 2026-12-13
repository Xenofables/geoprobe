# geoprobe: do LLMs represent geometry while they solve geometry problems?

This is a Gurnee & Tegmark-style probing study ("Language Models Represent Space and Time",
arXiv:2310.02207) applied to math. We give an open-weight model geometry problems and save
its hidden states at every layer. Then we train small linear probes to read out quantities
the problem never states, such as the distance between two points or a rectangle's missing
side. If a probe can recover those quantities, and beats a baseline that only sees the
numbers in the prompt, the model computed them internally.

**You don't train the LLM.** It stays frozen. You only train linear probes, which are ridge
regressions that take about a second each on a CPU.

## Files

| File | What it does |
|---|---|
| `make_dataset.py` | Generates synthetic geometry problems with hidden "target" quantities, in one or more notations |
| `extract_activations.py` | Runs the model and saves hidden states (`--mode prompt` or `--mode trace`) |
| `generate_traces.py` | Phase 2: lets the model reason (thinking mode) and saves the exact tokens |
| `train_probes.py` | Trains per-layer probes and baselines; writes `results.csv` and plots |
| `summary_figures.py` | Summary figures from saved results (no GPU): probes vs number-only baselines, which model sizes can answer instantly, and whether rewritten numbers move the answer the geometric way |
| `intervene.py`, `run_intervene.sbatch` | Causal tests on `circle_inside`: push the state along the inside/outside gap, swap it with another problem's (all of the tail, one token, or a learned subspace via distributed alignment search), change a stated number inside the model and compare with changing it in the text, read where each step of the inside test is held (squared offsets, distance, distance − radius), or push each step and compare with the geometric effect of changing the radius, and read the answer |
| `common.py` | Shared helpers (chat template, answer parsing) |
| `config.sh` | Where big files go (picked per account: scratch, class-project storage, or home) and which model to use |
| `setup_env.sh` | One-time Python environment and model download (the sbatch jobs run it themselves if the env is missing) |
| `run_phase1.sbatch`, `run_phase2.sbatch` | Slurm jobs for Nexus |
| `tests/smoke_test.sh` | CPU-only check of the dataset + probe code using fake activations |
| `CLAUDE.md`, `docs/RESEARCH_NOTES.md` | Full project context, data formats, status, roadmap |

## The dataset

`python make_dataset.py` writes about 7,000 problems in 5 families:

| Family | Asked | Hidden targets the probe looks for |
|---|---|---|
| `midpoint` | x of midpoint | mid_x, mid_y, dx. **Control:** all are linear in the stated numbers |
| `distance` | distance AB | dist, dist², abs_dx, abs_dy |
| `triangle_area` | area | area, perimeter, longest side, orientation (yes/no) |
| `circle_inside` | inside? (yes/no) | inside, distance to center, margin (distance − radius) |
| `rect_diagonal` | area | **height**, which is never stated or asked: it's the intermediate step |

Each problem stores `prompt_numbers`, the numbers written in the prompt, which feed the
baselines. Problems with the same numbers always fall in the same train/test split.

## Notations: the same problems in complex-number form

`data/geometry_notations.jsonl` (16,500 problems) words each coordinate problem three ways
with the same numbers:

| `notation` | Example (distance) |
|---|---|
| `cartesian` | Point A is at (1, -3) and point B is at (5, 10). What is the distance between A and B? |
| `complex` | In the complex plane, point A is 1 - 3i and point B is 5 + 10i. What is the distance between A and B? |
| `complex_alg` | Let z = 1 - 3i and w = 5 + 10i. Compute \|z - w\|. (no geometry words) |

`train_probes.py` fits probes per notation and also tests each probe unchanged on the
other notations (`probe=transfer` in `results.csv`, plotted in `notations_*.png`). If a probe
trained on Cartesian prompts reads the distance out of `|z - w|` prompts, the model uses one
notation-independent representation of it. Run it with
`DATASET=geometry_notations sbatch run_phase1.sbatch`. The Cartesian rows are identical to
`data/geometry.jsonl`, and so are their ids. Regenerate it with:

```
python make_dataset.py --families midpoint distance triangle_area circle_inside \
    --notations cartesian complex complex_alg --out data/geometry_notations.jsonl
```

