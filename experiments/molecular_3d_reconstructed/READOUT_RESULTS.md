# M3D-04 · Does a continuous vote make the molecular atlas more predictive?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HONEST NULL on both decisions · 15 December 2026**

Two histories can arrive at the same geometry. The old vote gave them
different forecasts at 12 of 120 geometries. A continuous vote raised
that count to 118, yet its average normalized squared error **rose 1.84%**.
Hydrogen exchange makes the distinction concrete. All 23 pairs gained
distinct forecasts and the family error went up.

Where the old weights were identical, the new forecasts captured a little
more of the difference between directions. They also misplaced the center
of the pair by enough to erase that gain. Almost all the overall damage
came from the 12 pairs the old vote already distinguished. A simple direct
comparison using the previous electronic alignment still did better than
either live atlas vote. The cutoff hid directional variation, but removing
it did not solve prediction on these paths.

[Prior result](NATIVE_RESULTS.md) · [Preregistration](READOUT_PROTOCOL.md) ·
[Source review](READOUT_REVIEW_R1.md) · [Independent scoring](READOUT_REVIEW_POST.md) ·
[Raw predictions and primary weights](../../results/molecular_3d_reconstructed/readout01/raw.json.gz) ·
[All 33 comparisons and diagnostics](../../results/molecular_3d_reconstructed/readout01/summary.json)

## The one change

**PRELIMINARY / EXPLORATORY.** We reused the saved 16D live and exchange-control
coordinates from M3D-03. We [replayed](readout_matrices.py) the original
solves for the remaining similarities and checked every old prediction.
The original K evolved under driven CLR with τ = 500 in the primary arm.
We added no dynamics. The [new vote](readout.py) weights references
exponentially by similarity. Each query alone sets the scale so that
1 / Σw² = 10, the concentration of ten equal votes. No row hit the cap.

The target is the signed change in Born–Oppenheimer energy to the next
saved point per mass-weighted distance, in Hartree per bohr √u. Each
LP096 geometry is approached from both ends. Each reference set excludes
the entire target family. The two substitutions stay together.
The 240 rows overlap along six previously examined paths. There are no
independent-trial significance claims.

**PROVEN (Lean 4).** [Five results](lean/Readout.lean) include the bound
on forecast movement by the reference label range times weight total
variation. A change d from p toward target y improves squared error exactly
when 2d(y − p) > d². The proof concerns real arithmetic under its premises.
It gives no guarantee of useful movement. All five axiom checks used only
propext, Classical.choice and Quot.sound.

## Forecast error

**PRELIMINARY / EXPLORATORY.** A loss ratio of 1 is the lowest possible
error for a predictor forced to return one answer per pair and given
each pair's true mean. This oracle is used only for scoring. Divide each
path's mean squared error by its mean squared target half-difference,
then average within family and equally across families. Lower is better.
Gain is hard minus continuous loss. Positive values favor smoothing.

| Held-out family | Pairs | Hard | Continuous | Gain |
|---|---:|---:|---:|---:|
| Hydrogen exchange | 23 | 1.10495 | 1.11898 | -0.01402 |
| Malonaldehyde proton transfer | 21 | 0.90540 | 1.02010 | -0.11470 |
| Two substitutions together | 38 | 1.15929 | 1.14834 | 0.01094 |
| Diels–Alder | 19 | 1.01167 | 1.00676 | 0.00491 |
| Amide surrogate, first step | 19 | 1.07492 | 1.05880 | 0.01612 |
| **Equal-family mean** | 120 | 1.05125 | 1.07060 | -0.01935 |

**PRELIMINARY / EXPLORATORY.** The [paired decomposition](readout_summary.py)
separates squared error of the pair mean from squared error of the signed
half-difference. Rows below contribute to the same total with original
path denominators. They are not subgroup averages.

| Old weights for opposite approaches | Pairs | Mean gain | Directional gain | Total gain |
|---|---:|---:|---:|---:|
| Identical | 108 | −0.001511 | +0.001304 | −0.000208 |
| Different | 12 | −0.003088 | −0.016055 | −0.019143 |
| **All** | **120** | **−0.004599** | **−0.014751** | **−0.019350** |

Of the 108 identical votes, 106 gained a forecast gap above 10⁻¹² in
target units. Across all 120 pairs, median weight total variation rose
from zero to 0.001054. The median continuous gap was 9.11 × 10⁻⁷ and
the median of its rowwise upper bounds was 1.25 × 10⁻⁴. The per-pair
values are in the summary. These medians describe sensitivity only.

- **Readout · HONEST NULL.** Three of five families improved, short of
  four. Total and directional errors rose overall. Total error also rose
  on the previously identical votes.
- **Physical transfer · HONEST NULL.** Zero families beat the oracle
  with continuous voting. The continuous live atlas (1.07060) beat the
  snapshot (1.07986) and endpoint-frozen control (1.87889). It lost to
  reset (1.06349), mean K (1.05851), predicting zero (1.05711) and
  direct affinity with previous electronic alignment (hard 1.02518,
  continuous 1.00733). The latter bypasses atlas settling. All gate
  margins, including the query swap, remain in the summary.

## Limits and next test

**PRELIMINARY / EXPLORATORY.** The prior result motivated this test on
the same exposed data. Five paths cover local segments. Only hydrogen
exchange reached the original minimum-basin criterion. The electronic
paths, channel choices and drive were supplied. All primary reference
solves reached the 200-step limit. This comparison establishes neither
convergence nor spontaneous assembly. It gives no estimate for new
compounds or language alignment.

**HYPOTHESIS.** A useful history coordinate must add predictive information
beyond the direction of approach. On unseen families, compare live K
against direct previous alignment and a matched geometric displacement
control with the same current state. Require lower error on an independent
physical outcome before testing correspondence with language. No new
chemistry, language evaluation or benchmark was run here.

## Offline verification

**PRELIMINARY / EXPLORATORY.** One CPU worker replayed 55 fits and scored
7,920 continuous predictions in 12.20 s after imports, with peak RSS
122,077,184 bytes and no abstentions. Independent scoring agreed within
10⁻¹². Reverse-order replay with optimization matched the lock, compressed
raw data and summary byte for byte. Resource measurements are checked by
hash. All 33 tests passed in both modes, including eight new tests.

From the platonic-manifolds root use the [recorded environment](../../results/molecular_3d_reconstructed/readout01/lock.json)
and local Foundation build with Lean 4.31.0-rc1. The last two test modules
need RDKit 2025.9.1. Readout and native checks alone cover 19 tests.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/readout_inputs.sha256"
(cd "$r/readout01" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/Readout.lean"
python -B -m unittest "$pkg.test_readout" "$pkg.test_native" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -O -m unittest "$pkg.test_readout" "$pkg.test_native" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -m "$pkg.readout_run" --summarize readout01
python -B -O -m "$pkg.readout_run" --verify readout01
```

- Plan `5304247318e201ceb38c435ba00a23440a6efcc5`, code `12e68f47186f356cb6f5afce2f0d76f8cc9b9e7a`, receipts `a67608d23776d9d0c8900f8300d09e01d063a7b8`.
- Pre-run bundle SHA-256 `30952d242c587af2e34b662a95e3540c4bc064d7567dc462a81a2d22e9022154`.
- Raw SHA-256 `3328fb03b2ac581f3e9439d370aae3ef810b1c68bf2c491d659e8564247639b2`.
- Summary SHA-256 `d1bc3a8c45ecf91b99f848d8114c1386c869a0cfba6fc13e020aad5ba61469a5`.
- [Manifest](../../results/molecular_3d_reconstructed/readout01/receipts.sha256) SHA-256 `05a3b09cfaec0d884d6e42f969279a9bdffb65f11cef9eaffdb3e5f95e849c3d`.
