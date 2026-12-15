# M3D-05 · Is the memory older than the last step useful?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · HONEST NULL on both decisions · 15 December 2026**

Adding a coupling value to the incoming motion and electronic measurements
reduced average error on both targets. But **one step of coupling evolution
from equilibrium did better than carrying the entire history**. Retaining
the older history raised normalized force error by 3.77% and energy error
by 0.42% relative to that one step. It won on force in one of five families.

There is a clue about where the cost arose. With the reference atlas
unchanged, returning the full history to a query helped slightly. When
we also built the reference atlas with full histories, its larger error
outweighed that small benefit. Even predicting no change beat the full
atlas on both outcomes. An atlas can be sensitive to history and still
organize its neighbors poorly for the question we ask.

[Preregistration](TRANSITION_PROTOCOL.md) · [Pre-run review](TRANSITION_REVIEW_R1.md) ·
[Independent audit](TRANSITION_REVIEW_POST.md) · [Raw forecasts](../../results/molecular_3d_reconstructed/transition01/raw.json.gz) ·
[Full results](../../results/molecular_3d_reconstructed/transition01/summary.json) ·
[Prior readout study](READOUT_RESULTS.md)

## What the molecule was allowed to know

**PRELIMINARY / EXPLORATORY.** We held out each reaction family in turn,
including both substitutions together. For each of 120 interior geometries
we asked what changes next when approaching from either end. The 240
forecasts per method overlap within six previously studied LP096 paths.
All outcomes, including their past values, were excluded from the inputs.

The primary outcome is the change in **magnitude of the combined nuclear
force vector** per mass-weighted distance, using the stored norm of the
Cartesian energy gradient (Hartree/bohr). The secondary is the change
in total energy (Hartree) per the same distance (bohr √u). Both have a
sign. These electronic calculations are independent of the diagnostic
K integration. The same solver constructed the paths.

We [built each approach](transition_states.py) from the current channel
measurements, a summary of all interatomic distances, incoming changes in
distances, step size, and the previous electronic alignment and equilibrium
coupling. No centered derivative, path position or other traversal is
available. The one-step arm starts at the previous equilibrium K*. The
live arm brings K forward all the way from the starting endpoint. Both
receive exactly the same last drive. They share the same [settling and
voting procedure](transition_atlas.py).

**PROVEN (Lean 4).** [Five results](lean/Transition.lean) isolate the
incoming state for a shared drive, including exact agreement for equal
initial states. A shared sequence of n updates with Lipschitz bound q
can transmit at most qⁿ times the original gap. No q below one is
established for LP096. The numerical integrator and prediction are
outside the proof. All five checks used only propext, Classical.choice
and Quot.sound.

## Family holdouts

**PRELIMINARY / EXPLORATORY.** Lower is better. Divide each path's MSE by
the best possible MSE for a forecast forced to give one answer to both
approaches and granted the true pair mean. Average paths in each family,
then the five families equally. A ratio below 1 beats that shared-answer
oracle. The three columns for each target are identical in visible inputs
except for the memory slot. Last leaves it empty, one integrates the
incoming step, and live carries the entire history.

| Family | Force last | Force one | Force live | Energy last | Energy one | Energy live |
|---|---:|---:|---:|---:|---:|---:|
| Hydrogen exchange | 4.70248 | 4.07929 | 4.24051 | 3.08483 | 3.52302 | 3.60043 |
| Proton transfer | 1.28461 | 1.30891 | 1.30895 | 3.34528 | 3.20600 | 3.21071 |
| Two substitutions | 3.25479 | 2.82715 | 3.04161 | 4.24019 | 3.57196 | 3.55445 |
| Diels–Alder | 1.23086 | 1.26250 | 1.25703 | 1.38904 | 1.35765 | 1.35856 |
| Amide surrogate | 1.93840 | 1.71212 | 1.76374 | 1.01190 | 1.01185 | 0.99926 |
| **Family average** | **2.48223** | **2.23799** | **2.32237** | **2.61425** | **2.53410** | **2.54468** |

- **Older history · HONEST NULL.** The force forecast improved over last
  in three families and over one in only Diels–Alder. Four wins were
  required against each. The force directional error was 0.98824 versus
  0.96542 and 0.97815 respectively. Energy improved over last in four
  families and over one in two. Better energy directional error than one
  (2.24843 vs 2.30076) did not offset the added pair-mean error.
- **Atlas transfer · HONEST NULL.** The live atlas beat the shared-answer
  oracle in zero families for force and one for energy. Predicting zero
  change scored 1.93593 and 1.05711. Direct comparison of snapshots had
  the lowest observed force error. Direct comparison using previous
  alignment had the lowest energy error. Those rankings are descriptive.

## Where history changed the prediction

**PRELIMINARY / EXPLORATORY.** Live K and one-step K differed by over
10⁻¹² in at least one channel in 139 of 240 rows. Replacing just the
query memory on the same live reference atlas (clamp) changed 108 force
forecasts and 100 energy forecasts above 10⁻¹² in their respective units.
All came from those 139 rows. Rebuilding the references changed forecasts
above threshold on all 240 rows with one-step queries held fixed.

**PRELIMINARY / EXPLORATORY · Descriptive accounting after scoring.**
[This calculation](transition_contributions.py) subtracts the locked
losses in two stages. Positive numbers add error. Start at one, rebuild
the references using full history while keeping one-step queries (clamp),
then restore the queries' own histories (live).

| Change in normalized loss | Force | Energy |
|---|---:|---:|
| Reference rebuild, clamp minus one | +0.084814 | +0.012105 |
| Query memory, live minus clamp | −0.000437 | −0.001521 |
| **Net, live minus one** | **+0.084377** | **+0.010584** |

The reference change includes the training scales, affinities, settling,
insertion and vote. This decomposition depends on intervention order.
It cannot identify a single failing stage. Of the 101 rows below or at
the K threshold, 31 had exactly equal K and 70 had small differences.
[Contributions by group](../../results/molecular_3d_reconstructed/transition01_accounting/contributions.json)
retain the original path denominators. Even the 31 identical rows
contributed +0.01997 to the force loss through changed references alone.

## All controls

**PRELIMINARY / EXPLORATORY.** Atlas uses eight query-edge updates, fixed
uses the initial insertion against the same anchors, and direct uses the
input affinity. All use the same continuous vote with effective count 10.
The [protocol](TRANSITION_PROTOCOL.md) defines the controls. In particular
previous reuses the five original fields, while motion adds the approach
to a snapshot. No arm can replace the primary after inspection.

| State | Force atlas | Force fixed | Force direct | Energy atlas | Energy fixed | Energy direct |
|---|---:|---:|---:|---:|---:|---:|
| snapshot | 1.93759 | 1.82341 | 1.81622 | 1.10295 | 1.06284 | 1.09101 |
| motion | 2.98471 | 2.86199 | 2.30742 | 2.59105 | 3.18377 | 2.32661 |
| previous | 2.49193 | 2.19342 | 2.17933 | 1.11934 | 1.13573 | 1.00733 |
| last | 2.48223 | 2.46889 | 2.53941 | 2.61425 | 3.19122 | 2.37737 |
| one | 2.23799 | 2.22595 | 2.49303 | 2.53410 | 3.07681 | 2.32588 |
| clamp | 2.32281 | 2.37061 | 2.52467 | 2.54620 | 3.12529 | 2.33195 |
| live | 2.32237 | 2.36675 | 2.53027 | 2.54468 | 3.12740 | 2.32486 |
| frozen | 2.98309 | 2.99877 | 2.32538 | 3.68010 | 3.83874 | 2.56066 |
| uniform | 2.48223 | 2.46889 | 2.53941 | 2.61425 | 3.19122 | 2.37737 |
| mean | 2.45762 | 2.60427 | 2.50087 | 1.80503 | 2.39104 | 2.17325 |
| swap | 2.53753 | 2.25651 | 2.22097 | 3.58788 | 3.41473 | 2.64823 |
| shuffle | 2.32833 | 2.37466 | 2.53585 | 2.55585 | 3.14430 | 2.32470 |

## Interpretation and limits

**PRELIMINARY / EXPLORATORY.** Retire the claimed benefit of older memory
and of atlas transfer for this test. The one-step value is a deterministic
transformation of the last measurements. It can change the distance rule
without introducing new evidence about the past. The six driven paths
use two investigator-selected channels. Five cover local segments. The
incoming geometry is summarized and supplies no physical velocities.
The finite integration clock and seed are externally imposed. K exerts
no force on the nuclei here. All five live reference fits reached the
200-step cap without convergence, with participation ratios 2.81–2.99
in 16 dimensions. The findings concern these finite-time representations.

**HYPOTHESIS.** Before trying to align reactions with language, test
whether the neighbors induced by a change of state share a response on
unseen reactions. Hold current structure and candidate neighbors fixed
and compare the effect of local motion and older history separately.
This study provides no evidence of spontaneous assembly, useful molecular
memory in independent chemistry, or language alignment.

## Offline verification and custody

**PRELIMINARY / EXPLORATORY.** One CPU worker ran 60 fits, 2,880 queries
and 8,640 predictions per target in 11.68 s after imports, peak RSS
134,512,640 bytes. No abstentions or capped vote temperatures. Carried
K reproduced M3D-03 exactly and matched LP096 forward values to 2.56 ×
10⁻¹⁵. The previous-alignment energy forecasts matched M3D-04 to 2.09 ×
10⁻¹⁷. Independent rescoring reproduced the four null decisions, and
an independent last-interval integration agreed within 3 × 10⁻¹⁵.
All 43 tests passed in both modes, including ten new tests.
Optimized reverse-order replay reproduced the lock, compressed rows and
summary byte for byte. Resource measurements are checked by hash.

Use the [recorded environment](../../results/molecular_3d_reconstructed/transition01/lock.json)
from the platonic-manifolds root and the local Foundation Lean 4.31.0-rc1
build. Only the bridge and geometry tests need RDKit 2025.9.1.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/transition_inputs.sha256"
(cd "$r/transition01" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/Transition.lean"
python -B -m unittest "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -O -m unittest "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
python -B -m "$pkg.transition_run" summarize
python -B -O -m "$pkg.transition_run" verify
shasum -a 256 -c "$r/transition01_accounting/receipts.sha256"
python -B -O -m "$pkg.transition_contributions" | cmp - "$r/transition01_accounting/contributions.json"
```

- Plan `0ab062aec47d2971965da1974c5a99b5463fbb3c`, code `9472f7b7c35e493f8dc369cc2bd6fd67646b90bd`, receipts `31d7ad646610c64af2eb95acf48231349a2a168c`, accounting `073432423c998a09be8232e52a98dc2201eac1b8`.
- Pre-run bundle SHA-256 `56af8639d4fa9cf86884c389dc7e9bfbdcc01e615423dbd8c29edcef1733b049`.
- Raw SHA-256 `1e7be613daa7439449a218049bf7731f3f221d1b33b0eecdf7d11f00c03e6b7c`.
- Summary SHA-256 `ee256d571b46f837c8bc3f4ee2eab94660d9e4bfaf1216cdd6bb0cfc4ce4014f`.
- [Manifest](../../results/molecular_3d_reconstructed/transition01/receipts.sha256) SHA-256 `c7ed2639c84918a10c061a5440d578351e614420d3b1b7f10d0845b666d582b5`.
- [Accounting manifest](../../results/molecular_3d_reconstructed/transition01_accounting/receipts.sha256) SHA-256 `460dc832e8cf9ce7bf570f100d7fa0ab2ac676161caad9fd853c112bb2ffb107`.
