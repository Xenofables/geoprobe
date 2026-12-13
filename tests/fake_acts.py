"""
Write FAKE activations in the exact format extract_activations.py produces, so train_probes.py
can be tested without a GPU or a model.

Planted structure: every layer carries the stated numbers linearly; the hidden targets are added
with a strength that ramps up from layer 2 to layer 8 (and is stronger at later trace positions).
So a working probe pipeline should show curves rising after layer 2, the linear-numbers baseline
near 0 for nonlinear targets, and the shuffled control near 0.
All notations of a family share the target directions, and each notation adds its own constant
offset vector: a random part, plus a shift along the target directions (0, +1.5, -1.5 standard
deviations). A probe can't ignore that shift, so centered transfer between notations should
work and raw transfer should not.

Usage: python tests/fake_acts.py <data.jsonl> <out_dir> prompt|trace
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import load_jsonl
from make_dataset import NOTATIONS
data, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]
rows = load_jsonl(data)
rng = np.random.default_rng(0)
if mode == "trace":
    rows = [r for i, r in enumerate(rows) if i % 7 == 0]
N, L, d = len(rows), 13, 256
os.makedirs(out, exist_ok=True)
W_num = rng.normal(size=(6, d)); W_t = rng.normal(size=(8, d))
W_fmt = {n: rng.normal(scale=3.0, size=d) + s * W_t.sum(0)  # per-notation offset
         for n, s in zip(NOTATIONS, (0.0, 1.5, -1.5))}
def z(v): v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-9)
positions = ["prompt_end"] if mode == "prompt" else ["prompt_end", "think_50", "pre_mention", "think_end"]
fams = [r["family"] for r in rows]
correct = [bool(rng.random() < 0.7) for _ in rows] if mode == "trace" else None
index = dict(model="fake", mode=mode, thinking=True, ids=[r["id"] for r in rows], families=fams,
             correct=correct, layers=list(range(L)), hidden_size=d, positions={})
for pi, pos in enumerate(positions):
    A = np.zeros((N, L, d), np.float32)
    for fam in set(fams):
        ii = [i for i in range(N) if fams[i] == fam]
        nums = np.array([rows[i]["prompt_numbers"] for i in ii], float)
        nums = np.pad((nums - nums.mean(0)) / (nums.std(0) + 1e-9), ((0, 0), (0, 6 - nums.shape[1])))
        T = np.stack([z([rows[i]["targets"][t] for i in ii]) for t in rows[ii[0]]["targets"]], 1)
        for l in range(L):
            ramp = min(1.0, max(0.0, (l - 2) / 6)) * (0.5 + 0.5 * pi / max(1, len(positions) - 1))
            fmt = np.stack([W_fmt[rows[i]["notation"]] for i in ii])
            A[ii, l] = nums @ W_num + ramp * (T @ W_t[:T.shape[1]]) + fmt + rng.normal(scale=3.0, size=(len(ii), d))
    valid = [True] * N if pos != "pre_mention" else [rows[i]["answer_type"] == "float" for i in range(N)]
    np.save(os.path.join(out, f"acts_{pos}.npy"), A.astype(np.float16))
    index["positions"][pos] = dict(file=f"acts_{pos}.npy", valid=valid)
json.dump(index, open(os.path.join(out, "index.json"), "w"))
print("fake acts", N, L, d, positions)
