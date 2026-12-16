# Replaying the Riemann number experiments

The archived results can be checked offline. The hidden table has an independent exact solution. The language probes reuse saved token vectors and can be repeated without recreating the source corpus. Keep the raw observations and write any new runs to a fresh directory.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · From a clean Platonic Manifolds checkout use Python 3.11.7, NumPy 2.4.6 and SciPy 1.17.1. The optional input rebuild uses tokenizers 0.23.3. Other numerical libraries, thread settings or hardware can alter floating-point bytes. Raw arrays and deterministic reports matched between ordinary and optimized Python on the original machine. Runtime and peak memory are separate JSON records. A later commit changes the recorded revision and dependent digests.

### Archived checks

```sh
set -e
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
m=experiments.geometry_of_number
r=results/geometry_of_number
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.anonymous.test_study" "$m.test_geometry" "$m.test_position"
python -B -O -m unittest "$m.anonymous.test_study" "$m.test_geometry" "$m.test_position"
python -B -m "$m.anonymous.study" --check "$r/anonymous"
python -B -O -m "$m.anonymous.exact"
for module in report position order view; do
    python -B -m "$m.$module"
done
```

**PROVEN (Lean 4)** · Check the [formal receipt](lean/README.md) separately with the pinned Lean and prebuilt mathlib. The checker shares the existing read-only verification utilities from the molecular geometry study.

### Full CPU reconstruction

```sh
work=$(mktemp -d)
python -B -m "$m.anonymous.study" "$work/anonymous" > "$work/table-timing.json"
python -B -m "$m.measure" "$work/language" > "$work/language-timing.json"
python -B -m "$m.report" "$work/language" --write
for stage in position order; do
    python -B -m "$m.$stage" "$work/$stage" > "$work/$stage-timing.json"
done
python - "$r" "$work" <<'PY'
import json,sys
from pathlib import Path
original,again = map(Path,sys.argv[1:])
for stage in ("anonymous","language","position","order"):
    for f in (original/stage).glob("*.npz"):
        assert f.read_bytes()==(again/stage/f.name).read_bytes(), f.name
    a,b = (json.loads((d/stage/"report.json").read_bytes()) for d in (original,again))
    key = "lock" if stage=="anonymous" else "seal"
    a.pop(key)
    b.pop(key)
    assert a==b, stage
    print(stage, "matched")
PY
```

**PRELIMINARY / EXPLORATORY** · Each stage reads the frozen upstream inputs from the repository. R-D verifies its sum margins against the archived R-C rows. The optional rebuild requires the original [partial atlas](../../atlases/partial_9b2_window5/README.md) and leading-space-sensitive GPT-2 tokenizer. Set BASE to a directory containing the pinned spectral_prefix.npz and gpt2_tokenizer.json. See [provenance](../molecular_2d_zeronn/ATLAS.md) for the source. No new corpus was trained or independently collected.

```sh
python -B -m "$m.setup" "$BASE" "$work/inputs"
cmp "$r/inputs/rows.npz" "$work/inputs/rows.npz"
cmp "$r/inputs/panel.json" "$work/inputs/panel.json"
```

### Locks and data layout

| Stage · PRELIMINARY / EXPLORATORY | Clean code | Archive | What is saved |
|---|---|---|---|
| R-A | c413423 | cd24442 | Anonymous keys, ordered triples, shuffled outputs, occurrence counts, singular values, candidate counts and predictions by seed |
| Language setup | 9c4268f | f3eb706 | All strings, case indices, selected rings, 1,302 dictionary rows, token IDs, lengths and frequencies |
| R-B | 7912863 | 0495859 | Edges, predicted nuisance contributions, coefficients, margins, neighbor IDs, final weights, permutation, capital and update norms |
| R-C | 1736f3a | 0d0e278 | Multiset class representatives, lengths, source cases and signed margins |
| R-D | 929fb68 | 379d623 | First collisions, squared distances, separation flags, all cases and margins for each intervention |

**PRELIMINARY / EXPLORATORY** · R-B view archives stack direct, adaptive, frozen, reassigned, overlap and 8 permuted dictionaries. Edges follow ring order starting with a shared factor. The group sizes are 26, 24 and 16. Margin columns correspond to the original crossing and translated interior. Neighbor indices are zero-based and denote values offset by 100. R-C and R-D case columns give gap, sign, category (0 inside, 1 near crosses, 2 far crosses), anchor, near and far. R-D stacks pooled, ordered and 8 scrambled variants. R-D choices are inside, near crosses, matched inside and matched near crosses. Sign screens and matched strata are descriptive.

[Arithmetic audit](anonymous/REVIEW.md) · [Language and formal scope audits](REVIEW.md) · [Complete empirical manifest](../../results/geometry_of_number/receipts.sha256) · [Lean receipt](lean/receipt.json)
