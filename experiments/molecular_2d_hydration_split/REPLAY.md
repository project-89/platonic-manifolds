# Replaying I5N

**PRELIMINARY / EXPLORATORY** · The [I5M data, terms and numerical environment](../molecular_2d_hydration_balance/REPLAY.md) apply unchanged. No new external data, cloud compute or model weights are required. Start in a clean Platonic Manifolds checkout. Preserve the existing archive and use a new external directory. Other numerical libraries can introduce roundoff differences.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_split
r=results/molecular_2d_hydration_split
original=results/molecular_2d_hydration_balance
work=$(mktemp -d)
(cd "$original" && shasum -a 256 -c receipts.sha256)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_split"
python -B -m "$m.report"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
python -B -m "$m.report" "$work/scores" --write
for file in "$r"/scores/*.npz "$r"/scores/switches.csv; do
    cmp "$file" "$work/scores/$(basename "$file")"
done
python - "$r" "$work" <<'PY'
from pathlib import Path
import json,sys
a,b = [json.loads((Path(d)/"scores/report.json").read_bytes()) for d in sys.argv[1:]]
for item in (a,b):
    item.pop("seal")
assert a==b
PY
```

**PROVEN (Lean 4)** · Run the [Lean checker](lean/README.md) separately with the specified mathlib checkout.

## Archive layout

**PRELIMINARY / EXPLORATORY** · I5M shared scores remain in their [original archive](../../results/molecular_2d_hydration_balance/scores/lock.json). The split experiment reads those exact margins and the corresponding frozen chart arrays. The [I5N setup](../../results/molecular_2d_hydration_split/scores/setup.npz) has 60 reference pairs followed by 322 test comparisons, including overlapping checks. Test order is direct, reserved, indirect, direct gap and indirect gap. Each group lists melting before hydration. Pair indices refer to the 120 fitting molecules followed by the I5M candidate rows. The [switch table](../../results/molecular_2d_hydration_split/scores/switches.csv) uses zero-based I5M candidate rows without that offset, includes connectivity keys and reports all calibrated ZeroNN decisions. A positive margin favors the correct assignment.

**PRELIMINARY / EXPLORATORY** · Per-arm archives save draw × test margins, three fit × three evaluation wording × test margins at the observed assignment, and task × fitting wording × draw ranks. The observed assignment is first. Four diagnostic arms also store shared and separate training scores per fitting wording and pair, held-out supported lengths and the ambient-space reconstruction. The interference archive records targeted swaps and random partitions separately. A true entry in the partition array places the reference in the melting fit. Equal-weight averages of seed-wise credits summarize each random dictionary family.

**PRELIMINARY / EXPLORATORY** · The I5M shared replay ran at 35eed2a. Protocol and implementation were locked at cf42ea3. Two runs at that lock agreed byte-for-byte including reports. Raw scores were archived at 5d14fc4. A later checkout changes the recorded commit and consequent seals. See [independent review](REVIEW.md).
