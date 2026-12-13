#!/bin/bash
# CPU-only end-to-end check of make_dataset.py + train_probes.py using fake activations.
# Runs in a few minutes. Does NOT exercise the model code (extract/generate need a GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
python make_dataset.py --n_per_family 400 --notations cartesian complex complex_alg --out "$T/geometry.jsonl"
python tests/fake_acts.py "$T/geometry.jsonl" "$T/acts_prompt" prompt
python train_probes.py --data "$T/geometry.jsonl" --acts "$T/acts_prompt" --out "$T/res_prompt"
python tests/fake_acts.py "$T/geometry.jsonl" "$T/acts_trace" trace
python train_probes.py --data "$T/geometry.jsonl" --acts "$T/acts_trace" --out "$T/res_trace" --min_items 30
python - "$T" <<'PY'
import sys, pandas as pd
d = pd.read_csv(f"{sys.argv[1]}/res_prompt/results.csv")
dist = d[(d.family == "distance") & (d.target == "dist")]
cart = dist[(dist.notation == "cartesian") & (dist.train_notation == "cartesian")]
hid = cart[cart.probe == "hidden"]["main"].max()
lin = cart[cart.probe == "numbers_linear"]["main"].iloc[0]
shuf = cart[cart.probe == "shuffled"]["main"].iloc[0]
xfer = dist[(dist.train_notation == "cartesian") & (dist.notation == "complex_alg")]
tr = xfer[xfer.probe == "transfer"]["main"].max()
raw = xfer[xfer.probe == "transfer_raw"]["main"].max()
print(f"distance/dist: best probe R2={hid:.2f}  linear baseline={lin:.2f}  shuffled={shuf:.2f}")
print(f"  cartesian probe on complex_alg: centered transfer R2={tr:.2f}  raw transfer R2={raw:.2f}")
assert hid > 0.7 and lin < 0.2 and shuf < 0.2, "planted signal not recovered: something is broken"
assert tr > 0.7, "shared planted direction not recovered across notations: transfer is broken"
assert raw < tr - 0.3, "planted notation offset did not hurt raw transfer: centering is untested"
print("SMOKE TEST PASSED")
PY
echo "outputs in $T"
