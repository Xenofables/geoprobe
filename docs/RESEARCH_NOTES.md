# Research notes: geoprobe

Background, research questions, how to read the results, and what to build next. The
operational details (file formats, commands, gotchas) are in ../CLAUDE.md.

## 1. Background

**How the probing track came about.** The original project (still running in parallel) turns
natural-language proofs into claim-dependency DAGs. It asks whether graph properties predict
proof quality beyond length and text features (H1), and whether graph-guided DPO improves
generated proofs (H2). It builds on ProofTrace/GIPS (arXiv:2611.08412), ProofFlow
(arXiv:2510.15981) and ProofRank (arXiv:2605.10379). The team added a second, exploratory
direction: look *inside* the model while it does math. The motivation is Tegmark's work
showing LLMs carry linear "world model" representations. Mathematicians ask the same question
about AI-generated math: is there real reasoning underneath, or surface pattern-matching?
The team works in pairs. Abdullah and Nimal take probing, and any progress on either track
can be presented.

**The two tracks compared.** The graph track is *behavioral*: it judges and improves outputs.
This track is *mechanistic*: it asks where the computation lives. Section 6 lists a possible
bridge between them.

**The template paper.** Gurnee & Tegmark (2023) ran Llama-2 on place names and dates, saved
the last-token residual stream at every layer, and fit ridge probes to latitude/longitude and
year. Linear probes worked, improved through the early-to-middle layers, and plateaued around
mid-depth. MLP probes barely beat linear ones, which they read as evidence the representation
is linear. They also found single neurons aligned with the probe directions, and showed causal
effects by pinning or ablating those neurons. Their own caveat applies to us: linear
decodability doesn't prove the model *uses* the feature.

**What we change.** (a) The model doesn't recall a stored fact. It has to *compute* the
quantity from numbers in the prompt, so we need baselines that rule out simply reading the
numbers. (b) Reasoning models produce a thinking trace, so we can probe *over time* as well
as over layers.

## 2. Research questions

| # | Question | Main measurement |
|---|---|---|
| RQ1 | After reading a problem, are unstated quantities (distance, distance to center, area) linearly decodable beyond what the stated numbers give? At which layers? | Phase 1: probe R² by layer vs. `numbers_linear` |
| RQ2 | Is a **never-asked intermediate** (rectangle `height`) represented, and does it appear at *earlier* layers than the final answer (`area`)? | Phase 1: layer where each curve reaches ~90% of its maximum |
| RQ3 | During thinking, does decodability rise, and is the answer decodable **before it is written** (`pre_mention`)? | Phase 2: `positions_*.png` |
| RQ4 | When the model answers wrong, is the representation degraded, or does it encode the model's *own wrong* answer? | Phase 2: `subset=correct/incorrect`, plus the "truth vs belief" analysis (§5) |
| RQ5 | Is it causal: does intervening on the representation change the answer? | Activation patching / steering (§5) |
| RQ6 | How do these depend on scale (1.7B/4B/8B) and on thinking vs. non-thinking mode? | Repeat Phase 1/2 |
| RQ7 | Is the representation tied to the notation? Reword the same problems with complex numbers (`3 - 4i` in the complex plane, or bare `\|z - w\|`): does a probe trained on Cartesian prompts still read the quantity? | Phase 1 on `data/geometry_notations.jsonl`: `transfer` rows, `notations_*.png` (§4 P9) |

RQ1 and RQ2 are the minimum viable result. RQ3–RQ5 are what makes this more than a
replication.

## 3. How to read the results

**Metrics.** For regression targets, `main` = test R²: 1 is perfect, 0 is no better than
predicting the mean, and it can go negative. Spearman measures rank agreement only. It
saturates before R² when the model encodes a monotone but nonlinear (e.g., log) version of
the quantity. For yes/no targets, `main` = AUROC, where 0.5 is chance.

**Evidence ladder** (each rung needs the ones below it):
1. The shuffled control is near 0 R² / 0.5 AUROC. Otherwise the split leaks; stop and debug.
2. `midpoint` targets are decoded well. This is the sanity check: they're linear in the inputs.
3. For a nonlinear target (`dist`, `dist_to_center`, `height`, `area`), the probe clearly
   beats `numbers_linear` at middle or late layers, but not at layer 0. **This is the core
   RQ1 claim.**
   The probe also clearly beats `numbers_additive` (any function of each number on its own,
   summed): then the model has combined numbers (a distance needs x1*x2), not just stored each
   one in a curved code. Qwen3-1.7B, prompt_end: dist 0.79 vs 0.17, dist_to_center 0.83 vs
   0.07, margin 0.86 vs 0.30; triangle orientation stays at chance (0.50 vs 0.56).
4. The probe approaches or beats `numbers_poly2`. That baseline is deliberately strong
   (`dist_sq` is exactly degree 2, so it gets 1.0 there). Matching it means the model's
   internal computation is about as good as an explicit quadratic feature map.
5. Results hold across 3 seeds, at a validation-selected layer, and against a
   randomly-initialized-model control.
6. A causal intervention moves the answer.

**Patterns to expect or watch for.**
- Curves that rise and then plateau mid-network: the Tegmark pattern.
- A `log_` target beating its raw version suggests logarithmic number encoding.
- `problem_end` vs `prompt_end`: the template tokens between them give the model a few more
  computation steps. Improvement at `prompt_end` hints that computation happens over the
  final tokens.
- If everything, including `dist`, is high at layer 0, the probe is reading token identity,
  meaning a confound. Check the bag-of-tokens / random-model controls.

**If results are null.** That's still presentable. It would mean "this model doesn't linearly
compute X before writing" and would fit the finding that two places' hidden states predicted
distance poorly (R² 0.20; arXiv:2505.20874). It would also motivate Phase 2: maybe the
computation only happens in the trace.

## 4. Experiment roadmap (in priority order)

**P0: first real run.** In an interactive GPU shell, run
`extract_activations.py --mode prompt --limit 50` with Qwen3-1.7B. Check `index.json`
(layers = 29 for 1.7B), the array shapes, and that rows aren't all zeros. Fix any
transformers-version errors.

**P1: Phase 1 on Qwen3-1.7B, then 4B and 8B.** Deliverables: layer curves for `distance`,
`circle_inside` and `rect_diagonal`, plus a table of best-layer R² minus `numbers_linear`.

**P2: make Phase 1 robust.**
- Choose the layer on a validation split. In `train_probes.py`, split train into train/val
  per family by group, pick the layer per target on val, and report test at that layer.
- Run seeds 0–2 and plot mean ± spread.
- Random-init control: build the model from `AutoConfig` with random weights,
  `AutoModelForCausalLM.from_config(cfg)`, extract activations the same way, and run the same
  probes. Whatever survives there is probe capacity or token identity, not learned computation.
- An MLP probe comparison (e.g., `sklearn.neural_network.MLPRegressor`, 1 hidden layer of
  256) at a few layers, to test the linearity claim as Tegmark did.

**P3: Phase 2 traces.** Run `N_PER_FAMILY=20` to time it, then 200 or more. Hand-check 20
traces for `pre_mention` correctness. Main figure: `positions_<family>.png`.

**P4: truth vs. belief (RQ4).** In trace mode, add a target `model_pred` (the parsed `pred`
from traces) for numeric families. Train the probe on correct items only, where truth equals
the prediction. Then, on incorrect items, check whether the probe's output is closer to the
true value or to the model's wrong answer. "Closer to the wrong answer" means the model
computed a wrong value internally. "Closer to truth" means the error arises later, during
readout or writing. This is a strong, simple result.

**P5: causality (RQ5).** Implemented for `circle_inside` in `intervene.py` (`run_intervene.sbatch`).
The readout must be an answer that depends on the problem: forced to answer instantly (no thinking),
Qwen3-1.7B said "no" to 99% of problems (51% correct), so nothing could move it. The model therefore
thinks and answers normally. Steering pushes layer 17 along the model's own inside->outside gap (mean
outside activation minus mean inside), at the template tail and every generated token, against a
same-length probe direction and random direction; patching swaps an outside problem's template-tail
states into an inside problem. Background on the two methods follows; activation patching is cleaner.

Results so far. Qwen3-1.7B, thinking (job 8907510): nothing moved the reasoned answer. Qwen3-8B,
instant answer (job 8907975): pushing along the prompt_end gap or the probe direction, up to 4x
the gap, moved the score no more than a random push; swapping all tail states had no effect up to
layer 19 and fully transferred the answer from layer 24 (0.45 at 20, 0.92 at 23). So the answer
lives in the tail from layer 24, but not along the direction measured at prompt_end. Three
follow-ups (`--experiments locate steer_pos das`) ask in what form:
- *locate*: swap one tail token at a time, to find the tokens that carry the answer.
- *steer_pos*: measure each tail token's own inside->outside gap (live, on training problems) and
  push every token along its own gap; alpha 1 along a linear mean-difference code would move the
  answer about all the way (moved ~1).
- *das* (distributed alignment search, Geiger et al. 2023): learn a k-dim subspace whose swap
  alone transfers the answer, k = 1, 4, 16, against random subspaces and each token's gap
  direction. One dimension enough: a linear feature; more needed: a subspace; none small: not
  linear. Caveat (Makelov et al. 2023): a learned subspace swap can also work by activating a
  dormant pathway, so check that a 1-dim solution lines up with the tokens' own gaps.

Qwen3-8B, job 8908286 (`results/qwen3-8b_causal_instant_locate-steer_pos-das`). The answer is
stored linearly, as one direction, on the last prompt token `{` (of `\boxed{`):
- *locate*: swapping `{` alone moves 0.39 (layer 20), 0.60 (22), 0.90 (24), 0.96 (32); `boxed`
  0.05-0.09; every other tail token, prompt_end included, 0.00 at every layer.
- *steer_pos*: the inside->outside gap at `{` is 7-18% of the activation (prompt_end: under 2%)
  and orthogonal to the prompt_end gap. Pushing each token along its own gap moves 1.04-1.07 at
  alpha 1 from layer 24 (0.53 at 20), linear in alpha, every flippable decision flipped by alpha
  2; a random direction of the same size per token moves at most 0.13. `{` alone gives 0.94-1.01,
  and the per-token effects add up.
- *das*: swapping each token's natural gap direction alone (untrained) transfers what the full
  swap does: 0.44 vs 0.45 at layer 20, 0.96-1.02 at 24 and 28. Learned subspaces do no better
  with k = 4 or 16 than with k = 1; random ones 0. At layer 20 the learned ones move 0.88-1.00,
  past the full swap's 0.45: the overshoot of the caveat above, so the evidence rests on the
  untrained direction.
So the probes' prompt_end reading (AUROC 0.96) is an unused copy; the answer the model gives is
read from one direction at `{`, written there between layers 20 and 24.

That is how the answer is stored, not whether it comes from geometry. Next (`--experiments
locate numbers`): `locate` now also swaps single tokens of the problem itself (each number's last
token, the tokens closing the center and the point, the `?`), to trace where the answer forms
before it reaches `{`; `numbers` changes a stated number inside the model (push the number's token
along d(state)/d(value)) and compares each problem's score change with writing value + 2 in the
text. Moving the point right should push it out when it is right of the center and in when it is
left, so the text edits' score changes should track how far each edit moves the point into the
circle (dist - r before minus after); an internal edit that
reproduces them problem by problem feeds the same distance computation, and the layer where that
stops working is where the coordinates have been consumed.

Qwen3-8B, jobs 8908991 (locate, `results/qwen3-8b_causal_instant_locate-numbers`) and 8909135
(numbers, `results/qwen3-8b_causal_instant_numbers`):
- *locate* (moved, both directions averaged): layers 4-12 the number tokens carry the answer
  (radius ~0.45, each coordinate 0.04-0.19); layer 16 the center has been read (0.02-0.05),
  radius 0.30, point x 0.28; layer 20 radius 0.05, point x 0.11, the point's `)` 0.11, `{` 0.39;
  layer 24 on only `{` (0.90-0.96). The answer is assembled around the point, the last number
  written, then moved to `{`.
- *numbers*, text edits (+/-2): every number moves the score about 1-1.4 log-odds, but it tracks the
  geometric change (dist - r before minus after) well only for the radius (corr 0.55); center x/y
  0.10/0.15, point x/y 0.22/0.21. The instant answer leans on "bigger radius, inside" and follows
  the point's position relative to the center only weakly.
- *numbers*, internal edits: the radius token holds a linear size value the answer reads: slope
  0.13 (layer 6), 0.30 (12), 0.24 (16), 0.03 (20), corr ~0.6, random ~0. No coordinate shows one
  (slope ~0.01 at every layer). A straight push may not mimic a digit change (numbers may be coded
  nonlinearly), so the next test patches the real x+2 state from the edited prompt instead.
- *Interchange intervention / activation patching*: pick problems A and B from the same
  family and template with different numbers. Run B and record its hidden state at
  (layer l, position `prompt_end`). Run A with that state replaced by B's, generate, and see
  whether A's answer switches to B's. Sweep l. The answer stops switching once l is early
  enough that the model re-reads the prompt tokens through attention. That transition layer
  shows where the result has been "moved" to the last token.
- *Probe steering*: add δ·v at layer l, where v is the probe direction mapped back to raw
  activation space. `fit_eval` currently doesn't return coefficients, so refactor it to
  return `coef_` and the scalers. The raw-space direction for target j is
  `v_j = coef_[j] / sd_x * sd_y[j]`; shift the prediction by δ with `Δx = δ · v_j / ||v_j||²`.
  Probe directions are often *not* the causal directions, so a null result here is weak
  evidence, while a positive one is strong.
- Hook sketch (hidden_states[l] = output of decoder block l-1):
  ```python
  block = model.base_model.layers[l - 1]
  def hook(mod, inp, out):
      h = out[0] if isinstance(out, tuple) else out   # output type varies by transformers version
      h[:, pos, :] = patched_vec                      # or: h[:, pos, :] += delta * v
      return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
  handle = block.register_forward_hook(hook)
  # Only patch on the first forward (the prompt) during generate(): guard with a flag,
  # because with the KV cache later calls see only the new token.
  handle.remove()
  ```

**P6: transfer.** Train the `dist` probe on `distance` and test it on `dist_to_center` in
`circle_inside` (same quantity, different problem). Transfer would mean a shared "distance"
representation, like Tegmark's cross-entity generalization.

**P7: thinking vs. non-thinking.** Use `--no_thinking` for both prompt-mode extraction and
generation, and compare accuracy and probe curves.

**P8: real problems.** The MATH dataset's geometry subset. There are no per-problem latent
values there, so probe *correctness*, i.e., predict whether the model will answer correctly
from the `prompt_end` state. That links to the hidden-state verifier literature.

**P9: notation invariance (RQ7).** `DATASET=geometry_notations sbatch run_phase1.sbatch`.
Each coordinate problem appears as `cartesian`, `complex` (complex plane, geometry words
kept) and `complex_alg` (only complex algebra: `|z - w|`, `Re((z + w)/2)`, `|z - c| < r`;
triangle area has no algebraic form). All three share numbers, targets and the train/test
split. Readings:
- *Within-notation* curves similar across notations, and *centered transfer* close to them:
  one shared, notation-independent code for the quantity. This is the strongest result,
  because in `complex_alg` nothing says "distance".
- Within-notation high but transfer low: the quantity is computed in every notation, but along
  notation-specific directions.
- `complex_alg` within-notation low while `complex` is high: the model computes distance when
  told it is geometry, not when it only sees `|z - w|`.
- `transfer_raw` far below `transfer`: the notation shifts activations by a constant offset.
  That is a format signal, which a single linear probe can't absorb without centering.
  Centering uses only unlabeled activations of the target notation.
- Report Spearman alongside R²: it ignores the remaining offset and scale mismatch.

## 5. Extra analysis ideas (cheap)

- **Layer of first decodability per target**: the first layer where R² ≥ 0.5 × max.
  Compare `height` vs `area`, and `dx/dy` vs `dist_sq` vs `dist`. A consistent order (inputs
  → intermediates → answer) is a clean story about the order of computation.
- **Error vs. magnitude**: do probe residuals grow with the target's size (log-like encoding)?
- **PCA of the best-layer states** colored by the target: a nice slide visual if a clear
  gradient appears.

## 6. Bridge to the graph track (optional)

At each claim in a proof, does the hidden state encode which earlier claims that step depends
on? Use the graph track's DAG extraction to get edge labels per claim, then probe pairs of
claim states for "is there an edge?". A positive result would connect "proof structure in the
text" (graph track) with "proof structure in the model" (this track).

## 7. Suggested presentation outline

1. Motivation: is LLM math backed by internal computation? (Tegmark analogy)
2. Setup: synthetic geometry families, frozen Qwen3, linear probes, baselines
3. Phase 1 curves: `dist` / `height` vs. stated-numbers baselines, with controls
4. Intermediate before answer? (RQ2 layer ordering)
5. Phase 2: decodability through the trace; before vs. after it's written
6. Errors: truth vs. belief
7. Caveats (decodable ≠ used; confounds) and next steps (causal patching)
8. How this complements the graph–proof track

## 8. References

- Gurnee & Tegmark, *Language Models Represent Space and Time*, ICLR 2024, arXiv:2310.02207
- Hewitt & Liang, *Designing and Interpreting Probes with Control Tasks*, EMNLP 2019, arXiv:1909.03368
- Belinkov, *Probing Classifiers: Promises, Shortcomings, and Advances*, Computational Linguistics 2022, arXiv:2102.12452
- *Linear Spatial World Models Emerge in Large Language Models*, arXiv:2506.02996
- *Can LLMs Learn to Map the World from Local Descriptions?*, arXiv:2505.20874 (pairwise distance poorly decodable linearly)
- *Linear Probes Detect Task Format, Not Reasoning Mode in Language Model Hidden States*, arXiv:2606.02907 (a cautionary tale about confounds)
- Qwen Team, *Qwen3 Technical Report*, arXiv:2505.09388
- Original-track papers: ProofTrace/GIPS arXiv:2611.08412, ProofFlow arXiv:2510.15981, ProofRank arXiv:2605.10379
