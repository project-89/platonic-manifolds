## Story Emerging from the Data

We asked whether a new molecule's own tension helps predict how it
bends, and whether settling helps find the right neighbors. Keeping
local tension helped on average, but it hurt the forecast for azide
and the settled map did no better than some simpler alternatives.
At the strongest compression, several molecules resisted bending
more than any example the map could borrow from. A separate calculation
confirmed that the resistance we were trying to predict is physically
meaningful within this model. The next test should expand the range
of resistance in the reference set and check whether that fixes the
misses on fresh cases.

## Technical Details & Receipts

**M3D-12 · PRELIMINARY / EXPLORATORY · 16 December 2026.**
Both preregistered primary claims returned **HONEST NULL**.
[Interactive comparison](../../results/molecular_3d_reconstructed/tension01/comparison.html)
· [Machine summary](../../results/molecular_3d_reconstructed/tension01/summary.json)
· [Preregistration](TENSION_PROTOCOL.md).

### Transfer to new compositions

**PRELIMINARY / EXPLORATORY · primary 6-31+G(d,p).**
The same adaptive votes predicted either the whole sideways response
or just the fixed-length resistance, restoring the test ion's own
tension in the latter case. The split reduced overall RMSE by **22.7%**.
The predictions went from detecting 0 of 3 negative responses to 3
of 3, with 1 new false alarm. A negative response means that the force
encourages a further bend on the prescribed path. Errors below are
RMSE in Hartree/bohr², with equal weight per ion.

| Ion | Whole response | Local tension kept | Correct signs, whole → split |
|---|---:|---:|---:|
| N₃⁻ | 0.056949 | 0.079610 | 3 → 4 |
| OCN⁻ | 0.072801 | 0.053756 | 3 → 4 |
| NO₂⁺ | 0.087708 | 0.063725 | 4 → 3 |
| HCO⁺ | 0.087198 | 0.030892 | 3 → 4 |
| **Overall** | **0.077200** | **0.059671** | **13 → 15** |

The split gate required lower error by more than 0.0002 in every
group, more correct signs overall, no group losing signs, improved
negative detection and no additional false alarms. The azide error
and nitronium false alarm each block a pass. None of the primary
truths or predictions fell in the ±0.0001 unresolved band for these
two methods. See [scoring](tension_score.py) for all methods.

### What did the neighbors add?

**PRELIMINARY / EXPLORATORY.** The adaptive map was better than the
reference mean, shuffled links and direct votes on average. It did
not beat fixed insertion or static inputs. The settling gate required
beating each specified control on every ion by more than 0.0002,
with at least the same total sign accuracy and both signs present.
All 8 fits including both basis settings reached 6,400 steps without
meeting the solver's convergence condition. All scores concern the
fixed budget. No vote cap was hit.

| Method | Overall RMSE | Correct signs |
|---|---:|---:|
| Adaptive with stretch measurements and T | 0.059671 | 15 |
| Same inputs with fixed insertion | 0.059669 | 15 |
| Same inputs with direct voting | 0.061647 | 15 |
| Same inputs with shuffled links | 0.101776 | 15 |
| Adaptive with static overlap and T | 0.059227 | 15 |
| Adaptive with base features and T | 0.059372 | 15 |
| Adaptive with stretch measurements, T only at readout | 0.059023 | 15 |
| Mean reference resistance plus T | 0.094120 | 15 |
| T alone | 0.177653 | 12 |
| Predict zero | 0.183999 | 0 |

All rows except the last two keep the local T and transfer only the
remaining resistance. Even a uniform reference average gets the same
15 signs. The substantial error difference versus the shuffled map
concerns magnitude. For the adaptive split, mean squared forecast
was 0.034242, twice the mean product with the target was 0.064537
and MSE was 0.003561. The reference-only mean split also beat the
mean whole-response forecast (0.094120 versus 0.125355). This is a
useful correction independent of how neighbors are chosen.

### Why the map missed the hardest cases

**PRELIMINARY / EXPLORATORY · diagnostic.** The directly calculated
fixed-length bend resistance agreed with k−T within 1.80×10⁻⁶
Hartree/bohr² on all 16 structures. Replacing the target with T plus
the independent fixed-length calculation kept both nulls. This
checks the mechanics within the same electronic model. It leaves
open whether the neighbors can supply the right amount of resistance.

At 90% of design lengths, the strongly compressed N₃⁻, OCN⁻ and NO₂⁺
required B of 0.31392, 0.26809 and 0.28589. The largest reference
value was 0.26291. No convex average can reach those magnitudes, even
if it can place all its weight on the strongest reference. The new
90% cases also extend beyond the original minimum length scale of 92%.
On N₃⁻ the actual response was close to zero (−0.00717). The split
got the sign right while predicting −0.15521. That overstatement is
why error grew for this ion despite the sign improvement.

For NO₂⁺ at 90%, the local term was −0.21531. The true resistance
of +0.28589 more than compensated, leaving **+0.07057**. The adaptive
reader supplied only +0.16765, giving **−0.04766**. The original
whole-response forecast happened to give +0.07521. The lost sign is
a concrete cost of averaging the wrong amount of resistance.

**PROVEN (Lean 4) · post hoc, conditional.** The local
[nitronium ceiling](lean/TensionCeiling.lean) proves that every
normalized split forecast for 25 references under the stated moment,
concentration and tension bounds is **at most −0.0285**. It uses a
nonnegative sum of squares. It holds regardless of how the anchors
settle. Changing the reference distribution, concentration or form
of prediction can change the conclusion.

**PRELIMINARY / EXPLORATORY · application of that result.**
The [premise check](tension_limits.py) treats stored binary64 inputs
as exact rationals and normalizes the weights exactly. The mean B was
0.102678, centered sum of squares 0.117492 and query tension −0.215311.
All 16 primary vote vectors on that case met the theorem's assumptions.
The maximum difference from the recorded predictions was below
7.23×10⁻¹⁷. This numerical check is separate from the formal proof.

The preregistered Cauchy and convex bounds excluded 6 split targets
and 7 whole-response targets from the possible ranges. Only the
compressed NO₂⁺ sign was ruled out by the split bounds. From the
[post hoc error accounting](../../results/molecular_3d_reconstructed/tension01/limits.json),
projecting each target onto its permitted outer interval yields an
optimistic split RMSE floor of 0.045529. This accounts for at least
58.2% of observed split squared error with the same reference labels
and weight concentration. The four most compressed structures
contributed 84.0% of that method's observed squared error. A floor
does not show that the remaining error can be removed.

### Sensitivity to the calculation

**PRELIMINARY / EXPLORATORY · diagnostic only.** On the smaller 6-31G
setting the split met its criteria. RMSE fell from 0.073141 to
0.049042, correct signs rose from 13 to 16, and settling still failed
its separate gate. Only compressed NO₂⁺ changed sign across the two
settings, from −0.07333 to +0.07057. The larger basis was selected in
advance because of [previous sign changes](RESPONSE_RESULTS.md).
Neither basis provides experimental ground truth. Retain the primary
null even though the lower-cost check passed.

On the independent longitudinal movement using only the static arm
and the smaller basis, adaptive RMSE was 0.880437, fixed 0.880597,
direct 0.891573, shuffled 1.498616, mean 1.396385 and zero 2.452044.
This is a different deformation with a different response scale.
The near tie between adaptive and fixed links gives little reason
to credit plasticity for this result.

### Frozen design and scope

**PRELIMINARY / EXPLORATORY.** The [preregistration](TENSION_PROTOCOL.md)
and [inputs](tension_inputs.sha256) precede all new measurements.
The 25 previously studied structures of CO₂, N₂O, HCN, HNC and FHF⁻
were the entire reference pool. We made a single set of blind forecasts
for N₃⁻, OCN⁻, NO₂⁺ and HCO⁺ at 90%, 96%, 100% and 108% of their
specified design lengths. Group identity and scale are absent from
the features. No fresh structure voted for another. Composition hashes
exclude even the same elemental composition under another charge.
The 16 rows are correlated within 4 ions, all straight triatomics.
They share electron counts and topology with references. The experiment
cannot establish transfer to unrelated scaffolds or reaction dynamics.

The [instrument](response_force.py) uses LP096 restricted Hartree–Fock.
The original 6-31G stretch measurements supply the visible features.
Both the local tension and the primary target come from 6-31+G(d,p)
including diffuse and polarization functions. We reused 15 sealed
reference measurements at the larger basis and completed 10.
The [driver](tension_run.py) generated and saved maps, predictions and
physical bounds before starting any fresh sideways measurement.
[Blind receipts](../../results/molecular_3d_reconstructed/tension01/forecasts.json.gz)
were also committed before scoring.

For a relative sideways displacement of the center, k is the negative
slope of the force along that displacement. A positive value pushes
the middle atom back toward straightness. A negative value encourages
a further bend in this constrained calculation. Neither sign establishes
stability of a free molecule. The [path checks](tension_paths.py)
independently move the terminal atoms to keep both adjacent lengths
constant. The local term T is the sum of each terminal atom's inward
force divided by its adjacent distance. The remaining response B = k−T
is the curvature for a bend at fixed lengths in the same displacement
units. The measured derivative and stiffness units are Hartree/bohr².

**PROVEN (Lean 4) under the stated premises.** The [local proof](lean/Tension.lean)
shows that, for common weights, transferring only B and adding the
query's T shifts the original forecast by T minus the neighbors'
weighted T. The resulting error is exactly the error of transferring
B. Convex votes must lie in the reference B interval shifted by the
query's T. This arithmetic does not prove the physical interpretation
of B, the choice of neighbor or any numerical result.

**PRELIMINARY / EXPLORATORY.** The [atlas](tension_atlas.py) uses
16-dimensional unit rows with spectral capital combining alignment
and participation ratio. Its reference-only scales, random start,
effective size of 10 votes, and 8 query-link updates are matched
across methods. The base input contains distances, nuclear charge
sums, alignment, bond index and current force, each summarized
across pairs. The static arm adds valence overlap, and the response
arm adds measured stretch resistance. Each includes local T. The
original response arm omits T from the distance calculation alone.
Direct votes skip the atlas. Fixed insertion keeps the initial links,
while shuffled insertion permutes their targets before adapting them.
Reference coordinates stay fixed when a test molecule enters.
The atlas dynamics organize similar measurements. They exert no
force on simulated atoms. No chemical assembly, language alignment
or reciprocal molecular feedback was tested.

### Decision for the next comparison

**HYPOTHESIS.** Test reference coverage before increasing the settling
budget. Replace some redundant references with more compressed examples
chosen by a fixed geometry rule on reference compositions alone. Compare
equal-size reference sets with identical readers, measurement budgets
and independent fresh cases. Record the reachable sign and error limits
before scoring. A gain only from retaining T or changing the concentration
would not establish that settling gives better neighbors. No further
experiment, benchmark or language run was launched.

### Verification and custody

**PRELIMINARY / EXPLORATORY.** [Pre-run review](TENSION_REVIEW_R1.md)
· [Independent post-run audit](TENSION_REVIEW_POST.md).
The [resource record](../../results/molecular_3d_reconstructed/tension01/resources.json)
lists 767 new electronic solves, 8 reference fits, 175.30 s after
imports, peak RSS 169,312,256 bytes, one CPU worker, one BLAS thread,
no accelerator and no abstentions. It excludes the separate replay.
On the new fixed-length bends, maximum step-halving discrepancy was
1.46×10⁻⁵ Hartree/bohr² or less. The alternate cold center agreed
at recorded precision. Both Python modes passed all 99 tests. The
local proofs compiled with Lean 4.31.0-rc1 using only the standard
allowlist. Reverse case and fit execution reproduced the scientific
receipts byte for byte. Resource metadata was checked by hash.

Run from the leaf root with the [locked environment](../../results/molecular_3d_reconstructed/tension01/lock.json),
the original sibling LP096 checkout in the [manifest](tension_inputs.sha256)
and RDKit 2025.9.1 for legacy tests. The primary summary and supplementary
accounting can be rebuilt directly from the saved rows without running
new electronic solves. Full verification repeats all solves.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/tension01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/tension_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
for f in Tension TensionCeiling Readout Settling; do lean -DwarningAsError=true "$d/lean/$f.lean"; done
for opt in "" "-O"; do
  python -B $opt -m unittest "$pkg.test_tension" "$pkg.test_tension_paths" "$pkg.test_tension_score" "$pkg.test_response" "$pkg.test_response_atlas" "$pkg.test_response_score" "$pkg.test_grid" "$pkg.test_origins" "$pkg.test_insertion" "$pkg.test_dimension" "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
done
python -B -m "$pkg.tension_run" summarize
python -B -m "$pkg.tension_limits" | cmp - "$r/limits.json"
python -B -m "$pkg.tension_view"
python -B -O -m "$pkg.tension_run" verify
```

- Plan `5bc0867`, code `bf2f00d`, blind forecasts `3f47c8d`, held-out measurements `863e037`, supplementary analysis, audit and [viewer](tension_view.py) `b6778da`.
- Input manifest SHA-256 `64b59553cd98d2a816b95965d429e1e345df8af922c4840fc195e710eb16b684`.
- Pre-run bundle SHA-256 `3f92028efe0dde63af3cb22941fd9a192ee0aeb3927e9a9531081922eb40fcea`.
- Blind forecasts SHA-256 `a295dba3141dba7bd5f25d5c6f0f3360a42e25401141fd8d03ffb3d1891a22f0`.
- [Primary manifest](../../results/molecular_3d_reconstructed/tension01/receipts.sha256) SHA-256 `b75cf38cf03ad040d03d07b03c418aee32128bed3b7f96c42328de0a067dcebb`.
- Summary SHA-256 `3d51a981c8ae2ae1d73c4e2dfe0b9f72e40ec17d3647423b729d2bbad1ccfc98`.
- Limits SHA-256 `ee5f0771f9ac7ebd9242357791120a15eb9f471986f7cb30ddf8470fdac5b9da`.
- Interactive comparison SHA-256 `18b9fccf7943ad3468f76ec0dda0552138bb68544f0545755639369ec44c67aa`.
