# M3D-01 · Reconstructed atoms in the R3D molecular spectrum

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · 15 December 2026**

The atomic export works in R3D. On ten molecules, replacing graph
distances with the archived 3D distances moved the spectrum much more
than replacing the conventional atomic table. Even changing the hydrogen
convention alone had an effect comparable to changing the whole table.

**The living and frozen atomic solutions were indistinguishable by the
preregistered test.** For every molecule, even repeating either solve
with another seed moved the spectrum more than switching between living
and frozen. That result limits what this spherical density readout can
tell us about upstream adaptation. Whether the geometry of a molecule
without text helps identify a language state remains open.

[Preregistration](PROTOCOL.md) · [Verbatim independent review](REVIEW_POST.md) ·
[All paired results](../../results/molecular_3d_reconstructed/pilot01/summary.json) ·
[Per-molecule spectra and audit](../../results/molecular_3d_reconstructed/pilot01/raw.json)

## What moved the spectrum?

**PRELIMINARY / EXPLORATORY** · Each entry is the median across the
same ten structures of the within-molecule root-mean-square difference
over 24 natural-log normalized Debye powers, dimensionless. Larger
changes indicate sensitivity. There is no accuracy score.

| Change at fixed readout | Median RMS |
|---|---:|
| Living vs frozen atomic settling | 3.85449 × 10⁻¹¹ |
| Largest within-arm solver change per molecule | 1.71795 × 10⁻⁵ |
| Living vs living with analytic free H | 6.66518 × 10⁻⁷ |
| WK95 with analytic free H vs isolated Hiso | 7.31267 × 10⁻⁶ |
| WK95 with analytic free H vs bonded H | 0.00327986 |
| Living vs legacy WK95 with analytic free H | 0.00442668 |
| Living vs WK95 Hiso | 0.00442155 |
| Living vs WK95 with bonded H | 0.00317276 |
| Living vs permuted density shapes at fixed Z | 0.0821984 |
| Living with Euclidean vs bond-path distances | 0.290231 |
| Legacy WK95 with Euclidean vs bond-path distances | 0.290212 |

**Bridge PASS · Resolution HONEST NULL.** For each row, subtract the
largest of six within-arm changes (seed, degree or radius for living
and frozen) from its living–frozen difference. The median paired margin
was −1.71794 × 10⁻⁵. **0/10** were positive, below the six required in
addition to a positive median. The changes use the exported alternate
solutions. No solver was rerun. This conservative diagnostic includes
changes shared by both arms. It cannot establish a physical zero or a
statistical uncertainty bound.

## What was verified?

**PRELIMINARY / EXPLORATORY** · The audit checked **1,011/1,011**
main rows with zero exclusions and all 15 original M2D-01 split receipts.
The structure match used archived row ID and ChEMBL ID, the parent IK14
and a replayed pH 7.4 state. The coordinate file has no IK14 field.
Using the protonation engine's returned atom order reproduced every
explicit-H atomic number and symmetrized MMFF94s charge exactly. Covalent
bond distances ranged from 0.9671 to 2.1001 Å. The 523 rows with nonzero
formal charge include four of the ten pilot rows.

| Element | Matched / containing | Element | Matched / containing |
|---|---:|---|---:|
| H | 1,011 / 1,011 | P | 17 / 17 |
| C | 1,011 / 1,011 | S | 252 / 252 |
| N | 889 / 889 | Cl | 196 / 196 |
| O | 901 / 901 | Br | 21 / 21 |
| F | 183 / 183 | I | 8 / 8 |

Only rows `609, 726, 728, 718, 615, 640, 859, 592, 336, 585` received
spectra. They are the first unused training rows containing I, Br, Cl,
S, P, F, O, N, C and H respectively, in fold 0 draw 0's first 768.
Selection guarantees a row for each element. The sample cannot estimate
a population effect. The cohort was already screened for 3D compatibility.

- Both density representations reproduced all 480 nonzero-k samples and
  20 zero limits within 6.40 × 10⁻¹⁴ electrons. Maximum |f(0)−Z| was
  7.603 × 10⁻¹³ electrons. The two routes use radial electrons per
  bohr and volume density per Å³, respectively. The 24 k values run from
  0.3 to 6.0 Å⁻¹ on the exact v1 grid. Only the WK95 fits use s = k/(4π).
- The nine heavy WK95 fits and the free-H and bonded-H settings reproduced
  v1 values exactly. WK95 Hiso has f(0) = 0.999978, analytic free H has
  1 and the bonded fit has 0.9995266523. Keeping the fitted zero values
  preserves the legacy normalization. The table contrast includes these
  small electron-count residuals. It does not isolate shape alone.
- [The adapter](adapter.py) uses the full ordered-pair sum. The [paired
  calculation](pilot.py) cross-checks it against v1's diagonal plus twice
  the upper triangle. Worst absolute raw or log discrepancy was
  3.55 × 10⁻¹⁴, with zero clipped spectra. D2 is calculated by
  v1 and shared unchanged across density arms within each geometry.

The archive contains one best conformer of the first isomer. Its spectra
are distinct from the v1.1 ensemble readout. The atom tables are static
samples of upstream living and frozen solutions. The comparison introduces
no new coupling dynamics. Neutral spherical densities omit charge transfer,
ionic deformation and bond density. Pair distances cannot resolve mirror
images. The graph control uses the same protonated atoms and partial charges,
so it is separate from the M2D-01 graph-only prediction baseline.

## Sources and reuse

All source paths below are relative to their owning repository. The
[manifest](inputs.sha256) pins the local inputs. The [protocol](PROTOCOL.md)
lists the original Foundation and Wayfaring paths and commits. Byte copies
in [inputs](../../results/molecular_3d_reconstructed/inputs/) allow offline
replay without external checkouts. The v2 provenance records the SHA-256 of
the ignored v1.1 archive. ChEMBL structures retain the [database notice and
attribution](../molecular_2d_scaling/REPLAY.md#origins) under CC BY-SA 3.0.

- [v1 form factors and Debye block](../r3d_v1_molecular_resonance/r3d_v1_physics.py)
  and its actual [legacy table](../r3d_zero_nn_electron_density/waasmaier_kirfel_1995.json).
- [v1.1 conformer policy](../r3d_v1_molecular_resonance/r3d_v1_1_physics.py),
  [cohort exporter](../r3d_v1_molecular_resonance/compute_r3d_v1_1_cohort.py)
  and [archived parent structures](../r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json).
- [Coverage and panel](coverage.py) use [the M2D-01 split archive](../../results/molecular_2d_scaling/raw/)
  and the [v2 atom-order checks](../r3d_v2_pharmacophore_field/verify_r3d_v2_gates_post_audit.py).
  Subject names, class labels, language arrays and prior predictions play
  no role in the calculation.

The atomic interface needs only NumPy. Each request returns new float64
arrays in the caller's atom order. Unknown elements and alternate k grids
raise an error. Choose the hydrogen treatment by explicit arm name.

```python
from experiments.molecular_3d_reconstructed.adapter import FormFactors

table = FormFactors()
fk, f0 = table.atomic_form_factors([8, 1, 1], arm="living")
# fk.shape == (3, 24), f0.shape == (3,)
# Other arms include frozen, wk95_free, wk95_hiso, wk95_bonded and permuted.
```

## Reproduce locally

From the platonic-manifolds root, use Python 3.11.7, NumPy 2.4.6,
SciPy 1.17.1 and RDKit 2025.09.1. Byte parity also depends on the platform
and math libraries. The recorded system was macOS arm64. The run uses
a single CPU worker. The input and source paths must match their Git
lock. The simultaneous 2D work is outside this path-specific check.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c experiments/molecular_3d_reconstructed/inputs.sha256
(cd results/molecular_3d_reconstructed/pilot01 && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$pkg.test_bridge"
python -B -O -m unittest "$pkg.test_bridge"
python -B -m "$pkg.run" --verify pilot01
python -B -O -m "$pkg.run" --verify pilot01
```

All nine tests passed in both modes. Both replays reproduced the lock,
raw data and summary byte for byte. The original run took 5.26 s after
imports with peak RSS 162,332,672 bytes. The [resource record](../../results/molecular_3d_reconstructed/pilot01/resources.json)
is hash-checked separately. The [driver](run.py) refuses to overwrite
any recorded run.

**Local provenance**

- Plan `bcf37eb2dd540b114e7d70356c3f2a08dab21afd`
- Code `583e959c5d7b279b9344ab9bdbf1175540fd370d`
- Results `a28ac10060d1ef2f27bdd1025f29d4d4ba441f7b`
- LP096 SHA-256 `070adb72b410e7263fd62a9b30aa28003ca1f4481d3859a3066191fffc24c8eb`
- Conformer SHA-256 `1c67ec2ddf777309f8fe6aa3e3ec3a923531f0017eb6c41ab4584514a27ebcb6`
- [Receipt manifest](../../results/molecular_3d_reconstructed/pilot01/receipts.sha256)
  SHA-256 `c79b2775903d7a695378217cbae024d48c1dda521589220007303c8c436da95d`

**HYPOTHESIS · on hold.** A future language test can ask whether 3D adds
information after controlling for connectivity, molecular size, hydrogen
convention and spelling. It must keep the same geometries across atomic
arms. No large benchmark, state retrieval or release was run here.
