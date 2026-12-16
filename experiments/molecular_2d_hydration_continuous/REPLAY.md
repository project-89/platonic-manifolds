# Replaying I5O

**PRELIMINARY / EXPLORATORY** · Start at the root of a clean Platonic Manifolds checkout. The [I5M numerical environment, measurement sources and data terms](../molecular_2d_hydration_balance/REPLAY.md) apply, including the Bradley Open v2 melting archive and the direct and indirect Henry data. Preserve the upstream attribution and license conditions. The archived arrays suffice for CPU replay with no model weights or network access. Other numerical libraries can introduce roundoff differences.

## Offline replay

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
m=experiments.molecular_2d_hydration_continuous
r=results/molecular_2d_hydration_continuous
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_continuous"
python -B -m "$m.report"
python -B -m "$m.report" "$r/original"
python -B -m "$m.bare"
python -B -m "$m.view"
python -B -m "$m.measure" "$work/scores"
python -B -m "$m.report" "$work/scores" --write
for f in "$r"/scores/*.npz; do
    cmp "$f" "$work/scores/$(basename "$f")"
done
python - "$r" "$work" <<'PY'
from pathlib import Path
import json,sys
a,b = [json.loads((Path(d)/"scores/report.json").read_bytes()) for d in sys.argv[1:]]
for entry in (a,b):
    entry.pop("seal")
assert a==b
PY
```

**PROVEN (Lean 4)** · Run the [Lean checker](lean/README.md) separately against its pinned mathlib.

## Optional tokenization replay

**PRELIMINARY / EXPLORATORY** · Set BASE to the [I5K language input directory](../molecular_2d_hydration_language/REPLAY.md#rebuild-the-language-inputs) with gpt2_tokenizer.json, spectral_prefix.npz and input/tokens.npz. Only these three inputs are used. The [ZeroNN atlas](../../atlases/partial_9b2_window5/README.md) supplies token probabilities and the spectral prefix. A full language input rebuild requires the same original vocabulary ordering for the control dictionaries.

```sh
python -B -m "$m.prepare" "$BASE" "$work/inputs"
python -B -m "$m.bare" "$BASE" "$work/bare"
cmp "$work/inputs/texts.json" "$r/inputs/texts.json"
cmp "$work/inputs/inputs.npz" "$r/inputs/inputs.npz"
cmp "$work/bare/bare.npz" "$r/bare/bare.npz"
```

## Archive layout

**PRELIMINARY / EXPLORATORY** · The 228 rows in [texts.json](../../results/molecular_2d_hydration_continuous/inputs/texts.json) reference I5M candidate indices. Each contributes melting then hydration, in native digits, converted digits, native words and converted words order. The 517-column weighted token table uses the saved vocabulary and corresponding dictionary rows. Each group file contains row indices, joint bands encoded as three times hydration band plus melting band, and 1,000 assignments starting with identity. Only groups of at least four contribute to the within-band comparisons.

**PRELIMINARY / EXPLORATORY** · Per-property archives contain centered edges and residuals, cell contributions, per-anchor choices and full draws. The [primary pre-run record](../../results/molecular_2d_hydration_continuous/scores/pre.json) names the axes. Numeric draws are comparator × assignment. Raw language draws are link × dictionary × format × assignment, adjusted draws omit dictionary. The [post hoc control](../../results/molecular_2d_hydration_continuous/bare/pre.json) retains its own weighted inputs, indices into the original dictionary, both link draws by format and per-anchor choices.

**PRELIMINARY / EXPLORATORY** · Input generation was locked at ff72a39, original scoring at f844066, corrected scoring at e40d584 and the separate bare-number comparison at ff10c0c. Each ran twice from its clean commit with byte-identical results. Input, primary and post hoc archives landed at 7072cb0, 5800708 and 56d085e. Later checkouts change the recorded commit and dependent seals. See the [review log](REVIEW.md) for the control correction and replay scope.
