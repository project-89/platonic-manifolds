## Story Emerging from the Data

We asked what moves a substitution through the map and whether those
movements help us predict what happens next. **The strongest influence
on the initial pull was how far apart the solver saved the snapshots.**
The substitutions were recorded at wider intervals than the reference
reactions. That difference gave the map a powerful clue about how the
paths had been recorded.

There was useful chemical information too. Taking away how the atoms
were approaching each other hurt force forecasts on both paths.
Remembering how their couplings had changed helped predict energy
changes and hurt predictions of changes in force strength.

The specific connections that developed failed the main test. Adapting
them made the forecasts smaller and reduced an initially large error.
When we made competing forecasts equally small, the fixed connections
did better on both paths. The map could settle successfully by its
own rules while choosing chemically misleading examples.

The next comparison should record different reactions at the same
spacing and check whether neighbors stay together when the spacing
changes. Then we can ask if molecules that respond similarly to a small
disturbance make more useful neighbors. We'd want that evidence before
interpreting a match to language as shared chemistry.

## Technical Details & Receipts

**M3D-09 · PRELIMINARY / EXPLORATORY · HONEST NULL · 16 December 2026.**
[Locked protocol](ORIGINS_PROTOCOL.md) · [Full scores](../../results/molecular_3d_reconstructed/origins01/summary.json) ·
[Interactive comparison](../../results/molecular_3d_reconstructed/origins01/origins.html) ·
[Pre-run review](ORIGINS_REVIEW_R1.md) · [Independent post-run audit](ORIGINS_REVIEW_POST.md) ·
[Prospective physical comparison](RESPONSE_DESIGN.md)

### What actually moved

**PRELIMINARY / EXPLORATORY.** We read the immutable positions from
[M3D-08](INSERTION_RESULTS.md). Primary map p=1 at 16D, gentler insertion
q=½. All 164 references came from R1, R2, R4 and R5. The symmetric
substitution R3 and asymmetric substitution R6 were held out together.
Each supplied both approaches to 19 interior geometries. The stronger
q=1 and the previous map p=½ are descriptive sensitivity checks. The
primary reference solve hit 6400 steps without convergence.

The atlas uses several distinct mechanisms.

- **Input.** The solver's geometry, electronic observations, incoming
  changes, spacing and driven molecular K shape the starting links.
  The two approaches are ordered by increasing or decreasing archived
  path coordinate. Neither direction identifies a measured velocity.
- **Placement.** The combined pull of the reference points sets the
  starting direction exactly. Its tangent component vanishes there.
  The penalty for crowding supplies the initial turn. Attraction then
  resists moving away. The reader gives greater influence to closer
  points with continuous votes of effective size 10.
- **Adaptation.** Agreement and maintenance change the arriving point's
  incident links. Each placement restarts along their new combined pull.
  The incoming molecular K remains as recorded. These incident links
  do not exert forces on atoms. No external target enters settling.

**ALGEBRAIC IDENTITY.** With local placement cost U, fixed pull a,
covariance C and coefficient b as defined in the protocol, each chord
x→y contributes a·(y−x) from attraction and −b(x+y)C·(y−x)/2 from
crowding to the drop in U. Attraction over a placement sums to
−‖a‖‖end−start‖²/2. Its sign is forced by the initialization. These
identities explain why a cost drop by itself says little about prediction.

**PRELIMINARY / EXPLORATORY.** [Work accounting](origins_work.py) over
9 placements of each arrival, with 40 inner budgets per placement.
The top rows give dimensionless mean work and Euclidean chord lengths.
The bottom rows are mean final lengths of accumulated changes to the
pull from 8 updates. The vectors add before taking norms.

| Quantity on the primary map | q=½ | q=1 |
|---|---:|---:|
| Attraction contribution to local cost drop | −0.08848 | −0.19417 |
| Crowding contribution | +0.13302 | +0.43418 |
| Local cost drop | +0.04454 | +0.24001 |
| Start-to-end displacement per placement | 0.74246 | 1.11527 |
| Change between successive starting points, excluding initial zero | 0.00602 | 0.00586 |
| Final pull change from agreement | 0.05951 | 0.03291 |
| Final pull change from maintenance | 0.02622 | 0.02531 |
| Net final pull change | 0.03514 | 0.01618 |

The position moved much farther during a placement than the starting
point shifted between placements. For q=½ the initial consensus scored
2.00583 on force. The first placement raised loss to 5.39564. Across
all placements the inner moves added 10.26901 to loss and restart jumps
subtracted 10.04679, ending at 2.22805. These are successive differences
of scores, not separate causal effects. The last turn improved R3 by
1.81338 and hurt R6 by 0.53812. A live attraction-only control with
q=0 ended at 2.03481. Direct descriptor voting scored 4.86157.

### Main decision at matched forecast size

**PRELIMINARY / EXPLORATORY.** Predict signed change in the norm of the
Cartesian energy gradient per mass-weighted path distance. Divide path
MSE by its mean squared half-difference between opposite targets, then
average paths equally. Lower is better. Energy uses the same convention
with its own floor. For matching, rescale the entire vector of forecasts
within each path and outcome to the native RMS. This needs no target
labels but is a retrospective comparison across arrivals. At equal size,
squared-loss differences depend only on signed agreement with the data.

| Primary force comparison | R3 | R6 | Family |
|---|---:|---:|---:|
| Predict no change | 1.33178 | 1.13266 | 1.23222 |
| Adaptive links | 2.17718 | 2.27892 | 2.22805 |
| Initial links fixed | 8.03770 | 2.75358 | 5.39564 |
| Fixed, matched size | 1.97500 | 2.15866 | 2.06683 |
| Shuffled gains, median | 2.81683 | 2.02310 | 2.33031 |
| Shuffled, matched median | 1.71541 | 2.04550 | 1.84692 |
| Adaptive wins over raw shuffles | 18/32 | 11/32 | 16/32 |
| Adaptive wins over matched shuffles | 2/32 | 4/32 | 3/32 |

Neither path beat the matched fixed forecast or reached 24/32 matched
wins. The earlier shuffle was reproduced and excluded from this panel.
The family median is taken after pairing within seed. These are
repeated interventions on the same cases. They provide no estimate of
uncertainty across new chemistry. Scaling the original links to the
final mean alone scored 4.69875 before forecast-size matching.

On p=1, q=1, adaptive force loss was 6.94958 and won only 1/32 matched
family comparisons. On p=½, q=½ the adaptive score was 2.31982 and
won 27/32 at family level, with 22/32 and 25/32 on the paths. It lost
to matched fixed links on R3. That dependence on the chosen reference
geometry limits the generality of the negative result.

For secondary energy, p=1, q=½ scored 4.96969 against matched fixed
4.30696, matched shuffle median 4.34341 and zero 1.03088. Pure
attraction scored 1.02920, a small aggregate gain over zero with
opposite results on R3 and R6.

### Which inputs mattered

**PRELIMINARY / EXPLORATORY.** [Interventions](origins_probe.py) and
[summary](origins_summary.py) on the primary map. The pull column is the
mean norm of each block's Shapley vector over all 64 masks. Subset benefit
averages force loss reductions over orders of inclusion. Omission benefit
is the loss with that input removed minus full loss, rescaling initial
links to the original mean. Both signs favor inclusion when positive.
Vote movement is mean total variation on removal. The last column shows
the corresponding energy benefit. These are effects of the specified
measurements and masking choices. They do not isolate physical causes.

| Block | Pull | Vote movement | Force subset benefit | Force omission benefit | Energy omission benefit |
|---|---:|---:|---:|---:|---:|
| Path spacing | 0.22509 | 82.73% | +0.28035 | +2.54914 | −2.36870 |
| Incoming geometric changes | 0.05373 | 53.07% | +0.65105 | +3.24402 | −1.37141 |
| Current geometry | 0.05146 | 38.91% | +0.89262 | +1.92407 | −1.49989 |
| Current electronics | 0.02614 | 45.53% | −1.64275 | −1.01629 | −2.89804 |
| Previous electronics | 0.01625 | 33.85% | −0.88895 | −0.92903 | −0.25222 |
| Carried molecular K | 0.00975 | 22.48% | −0.28774 | −0.70373 | +0.61485 |

Removing the incoming geometric changes cost +5.96384 on R3 and +0.52420
on R6. Among the 12 individual fields, the current pair distance
(+2.69711) and incoming change in that distance (+2.34231) helped both
paths. Removing carried K improved force on both and hurt energy on both.
Its conditional impact is compatible with redundancy or misweighting.
An earlier history may still be present through correlated inputs.

The empty mask retains full reference degrees. Its q=½ live loss was
1.23263 versus 2.22805 for all inputs. The signed subset benefits sum to
the difference. There were 76 capped votes, all in the empty **direct**
mask where every reference ties and gets uniform weight. Those votes
affect direct subset attribution only. No primary vote was capped.

### How sampling entered the geometry

**Post hoc · PRELIMINARY / EXPLORATORY.** After spacing led the locked
attribution we [audited](origins_spacing.py) the existing path intervals
without rerunning placement. The upstream LP096 source identified in
[the inventory](RESPONSE_DESIGN.md), lines 5364, 5423, 5461, 5527, 5597
and 5700, set nominal mass-weighted path steps individually. The measured
intervals differ from those settings. All units below are bohr √u.

| Path | Nominal step | Observed median | Above reference maximum |
|---|---:|---:|---:|
| R1 | 0.25 | 0.24994 | — |
| R2 | 0.16 | 0.15974 | — |
| R4 | 0.28 | 0.27985 | — |
| R5 | 0.24 | 0.23880 | — |
| R3 | 0.55 | 0.54938 | 38/38 |
| R6 | 0.45 | 0.44776 | 35/38 |

The maximum observed reference interval was 0.27997. In the standardized
squared descriptor distance, the spacing term alone contributed a median
**82.77%** of R3-to-reference distance and **66.40%** for R6. This
fraction precedes the nonlinear affinity, degree normalization and vote.
It measures a different quantity from vote movement. It is a possible
sampling confound, with no demonstration of target leakage.

**HYPOTHESIS.** Before a response comparison, sample the same physical
regions on common and deliberately varied grids across families.
Hold evaluation positions and the future prediction interval fixed.
Recompute incoming differences, drive integration, scales, references
and query links consistently for each sampling condition. Compare
with and without the explicit interval field. Deleting that field alone
leaves sampling information in derivatives, history and the map itself.
Then test [independent response probes](RESPONSE_DESIGN.md). The current
archive contains no matched per-atom force vectors or multi-atom
reciprocal feedback intervention. Neither new reactions nor language
alignment were tested.

### Verification and custody

**PROVEN (Lean 4).** Existing [pair](lean/NativeAtlas.lean),
[readout](lean/Readout.lean) and [loss](lean/Settling.lean) results
rechecked with Lean 4.31.0-rc1 under the standard axiom allowlist. Their
scope is arithmetic on supplied votes and targets. The numerical
mechanics and software checks are separate.

**PRELIMINARY / EXPLORATORY.** All 72 tests passed in both Python modes.
The [driver](origins_run.py) used one CPU worker and one BLAS thread,
14.03 s after imports and 403,193,856 peak RSS bytes. No accelerator,
abstentions or reference refits. All 56 input digests and 8 locked
source digests were checked. Reverse traversal of conditions reproduced
both gzip receipts, the environment lock and summary byte for byte.
The resource receipt is hash checked. Use the [locked environment](../../results/molecular_3d_reconstructed/origins01/lock.json)
plus RDKit 2025.9.1 for legacy tests. Run from the leaf root.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/origins01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/origins_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
for f in NativeAtlas Readout Settling; do lean -DwarningAsError=true "$d/lean/$f.lean"; done
for opt in "" "-O"; do
  python -B $opt -m unittest "$pkg.test_origins" "$pkg.test_insertion" "$pkg.test_dimension" "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
done
python -B -m "$pkg.origins_run" summarize
python -B -O -m "$pkg.origins_run" verify
python -B -m "$pkg.origins_spacing" | cmp - "$r/spacing.json"
python -B -m "$pkg.origins_view"
```

- Plan `b3b5056c49c4a04ddd0dc22b4d5a9ba4578b9ac6`, code `55648dd64165174f2af811d2945949bb667a1a06`, raw `d6a14671b62e59954ad08f9526d8734cd84018df`, review and supplements `6688253c614bd781950cafe5949936d4c4bde9f0`.
- [Inputs](origins_inputs.sha256) SHA-256 `83fbeea12427a52aa0ec320af321fa330b1819d6b46d5b8b798fcb6f61d3fe53`.
- Pre-run bundle SHA-256 `d8c15b517314c4866a8d79c4a4cb9676bfc373792c2cdc066a438c4eba565654`.
- [Receipt manifest](../../results/molecular_3d_reconstructed/origins01/receipts.sha256) SHA-256 `861ae3a60283db72d448f946cc728bfaaf4e12f5b2fca32ff818d5ff173e79c0`.
- Summary SHA-256 `78a25cd8135fea216b34ff0661896f42fc2de7f1ca09369b359011369f84b89c`.
- [Supplementary spacing audit](../../results/molecular_3d_reconstructed/origins01/spacing.json) SHA-256 `2ce3da29bbee9b15417c5e13f5c1c8fcaa2df78b0086ca3b02cccb0afc641279`.
- Interactive comparison SHA-256 `56d99c941aae93fdfce2eb07d2f1e12199841c584ee14bf574b6e38aab5e24cd`.
