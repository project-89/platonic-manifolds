## Story Emerging from the Data

We asked whether stretching a molecule tells us how it will respond to
a sideways push. Adding that information did little for accuracy, and
the map missed every case where compression encouraged further bending.
For the cases that held up in a more detailed calculation, the averaging
rule itself made a correct answer impossible. Keeping each molecule's
own tension and asking its neighbors only about the remaining bending
resistance helped, including with simpler ways of choosing neighbors.
The next test should separate those contributions from the start and
see which one transfers to fresh molecules.

## Technical Details & Receipts

**M3D-11 · PRELIMINARY / EXPLORATORY · HONEST NULL · 16 December 2026.**
[Protocol](RESPONSE_PROTOCOL.md) · [Interactive comparison](../../results/molecular_3d_reconstructed/response01/push_pull.html)
· [Primary scores](../../results/molecular_3d_reconstructed/response01/summary.json).
The preregistered claim failed. The subsequent analysis identifies
a limit of the readout and a possible improvement. The original scores stand.

### What we measured

**PRELIMINARY / EXPLORATORY.** We generated 25 new linear structures,
5 length scales each for CO₂, N₂O, HCN, HNC and FHF⁻. We held out
each composition in turn, keeping the two isomers together. The small
linear systems give a clean split between axial and transverse motion.
They replace the [previous archived reaction paths](GRID_RESULTS.md)
for this experiment because the archive lacks independent vector forces.
These are designed geometries, including compressed ones. They are
neither a sample of optimized molecules nor 25 independent families.

The [force instrument](response_force.py) calls the locked LP096
electronic solver in restricted Hartree–Fock (RHF), 6-31G, with no
external training. We displaced every pair along its separation with
the center of mass fixed and relaxed the electrons. The map received
only the straight-structure observations and axial probes. We sealed
[all votes](../../results/molecular_3d_reconstructed/response01/maps.json.gz)
before calculating any test structure's sideways response. The hidden
displacement moves the middle atom relative to both ends, then removes
the common translation. For the relative displacement q, we report
k = −dF_q/dq in Hartree/bohr². Positive k restores the straight line,
negative k encourages a further bend on this particular constrained
slice. Neither sign alone establishes the fate of a free molecule.

The [atlas](response_atlas.py) uses reference-only scales and the same
16D spectral capital, eight adaptive insertion updates and effective
vote size of 10 in all folds. Its alignment and spread terms organize
the reference map. The externally imposed displacements and the RHF
forces are separate from that optimization. No energy from the atlas
acts back on a nucleus. We have not measured a history-dependent force
from CliffordCLR, a spontaneous reaction or a language correspondence.

### Did axial resistance help?

**PRELIMINARY / EXPLORATORY.** Root mean squared error in Hartree/bohr².
Lower is better. Overall is the square root of mean group MSE. Base
uses distances, charge sums, alignment, bond index and current forces.
Static adds present valence overlap. Response adds axial stiffness
instead. Each added block is three values. The response arm also pays
for extra electronic solves. All pair summaries lose pair identity.

| Inputs and reader | CO₂ | N₂O | HCN + HNC | FHF⁻ | Overall |
|---|---:|---:|---:|---:|---:|
| **Response, adaptive** | 0.080304 | 0.075351 | 0.065862 | 0.029880 | **0.065873** |
| Static, adaptive | 0.079088 | 0.075121 | 0.064360 | 0.035645 | 0.065785 |
| Base, adaptive | 0.079797 | 0.075738 | 0.067889 | 0.025693 | 0.065903 |
| Response, direct | 0.076389 | 0.074455 | 0.061932 | 0.024995 | 0.062927 |
| Static, direct | 0.075612 | 0.074037 | 0.060632 | 0.056598 | 0.067228 |
| Base, direct | 0.076605 | 0.074510 | 0.059676 | 0.015004 | 0.061657 |
| Response, fixed insertion | 0.080017 | 0.074841 | 0.071043 | 0.031969 | 0.067218 |
| Response, shuffled links | 0.118940 | 0.106548 | 0.091346 | 0.028885 | 0.093110 |
| Reference mean | 0.109190 | 0.101831 | 0.092350 | 0.020169 | 0.088356 |
| Existing tension alone | 0.158717 | 0.105552 | 0.067179 | 0.077856 | 0.108290 |
| Zero | 0.148060 | 0.118854 | 0.102651 | 0.064931 | 0.112696 |

[Scoring](response_score.py) required an advantage exceeding 0.0002
over each of 8 controls per group. No group passed. Both the adaptive
and direct readers improved over matched static inputs only for FHF⁻.
Direct response voting beat adaptive response voting in every group.
Seven of 12 fits converged. The CO₂ fits and the N₂O response and static
fits reached 6,400 steps. None of the votes hit a cap.

The adaptive response vote moved by 7.30% of the mass relative to
static/adaptive and by 24.86% relative to response/direct on average.
Its mean squared forecast was 0.006841 and twice the mean product of
forecast and target was 0.015202, giving MSE 0.004339 after including
the zero forecast loss. The map tracked some variation in the response
despite missing all 5 negative signs. Three targets were outside their
available label ranges, two high CO₂ values and one low N₂O value.
The HCN/HNC misses were inside the range.

### Where the direction was lost

**PROVEN (Lean 4) · conditional arithmetic.** [Response.lean](lean/Response.lean)
shows that in a local polynomial model E(s,b) = A(s) + k b²/2,
all axial-only records can agree for different k. The supplied bend
force and centered energy then recover k. An axial test needs empirical
transfer across related systems. The example does not characterize RHF.

**PROVEN (Lean 4) · conditional arithmetic, post hoc.** The
[HCN fold theorem](lean/ResponseFloor.lean) establishes a stronger
obstacle for this particular readout. For 15 reference values with
mean ≥0.08 and centered sum of squares ≤0.106, any unit-mass vote
with sum of squared weights ≤0.100001 predicts **at least +0.0205**.
The proof expands a nonnegative sum of squares. It applies regardless
of reference arrangement, solver duration or link dynamics. Substituting
different labels, changing concentration or adding other information to
the forecast can change the conclusion.

**PRELIMINARY / EXPLORATORY · application to saved data.** The
[exact rational check](response_floor.py) of the binary64 values
finds mean 0.080030, centered sum of squares 0.105248 and minimum
label −0.108916. All 120 stored HCN/HNC vote vectors across all arms
meet the premises after exact normalization. Recomputed forecasts
differ from the recorded ones by at most 2.66×10⁻¹⁷. This check is
separate from the proof. The 3 negative HCN/HNC cases that persisted
in both basis choices were outside reach even though negative examples
were available to vote.

For interpretation, centering both vectors and applying Cauchy–Schwarz
gives p ≥ μ − σ√(N/n_eff − 1) with population standard deviation σ.
Here negativity would require n_eff below 7.842. That condition
is necessary only. No bandwidths were tuned or rerun on these cases.
See the [floor record](../../results/molecular_3d_reconstructed/response01/floor.json).

### What pushes and what pulls?

**PRELIMINARY / EXPLORATORY · supplementary.** We separated two different
ways of accounting for the same total stiffness. For HCN with both
distances compressed to 92% of design, the explicit nuclear repulsion
contributed −6.0840 and the remaining electronic contribution +6.0136.
The small difference was **−0.07037**. In the second accounting,
compression contributed −0.17864 while resisting a bend with adjacent
lengths held fixed contributed +0.10827. The sums agree. Adding all
four terms together would double count the response.

**ALGEBRAIC IDENTITY.** At the straight geometry, the chain rule gives
k = T + B, where T is the sum of each terminal inward force divided
by the adjacent length, and B is the stiffness along a bend with those
lengths fixed. See the [derivation and analysis plan](RESPONSE_DIAGNOSTIC.md),
frozen during execution before inspecting the forecasts. B is inferred
by subtraction here, subject to finite-step error. All 25 primary B
values were positive. Where k went negative, compression outweighed B.

**PRELIMINARY / EXPLORATORY · outside the primary gate.** Keeping
the same votes, we transferred only the reference values of B, then
added the held-out molecule's T from its original forces. This changes
what is predicted. Each molecule now retains a local contribution that
averaging previously smoothed away. [Calculation](response_tension.py)
· [All restored forecasts](../../results/molecular_3d_reconstructed/response01/tension.json).

| Forecast | Original RMSE | Restored RMSE |
|---|---:|---:|
| Response, adaptive | 0.065873 | 0.051823 |
| Static, adaptive | 0.065785 | 0.052466 |
| Base, adaptive | 0.065903 | 0.052306 |
| Response, direct | 0.062927 | 0.051148 |
| Response, fixed insertion | 0.067218 | 0.051367 |
| Response, shuffled links | 0.093110 | 0.060700 |
| Reference mean | 0.088356 | 0.060058 |

Adaptive response RMSE fell by 21.3% and detected 4/5 primary negative
cases with one false alarm (CO₂ at 96%) and a miss (HNC at 96%).
Its group RMSEs became 0.079638, 0.036880, 0.047880 and 0.027348
in table order CO₂, N₂O, HCN/HNC and FHF⁻. T alone identified all 5
but gave 6 false alarms. Even the mean and snapshot methods improved
overall after restoration. Direct and fixed insertion remained
competitive. These data support testing the decomposition further.
They give no distinct advantage to a living map.

### Physical sensitivity and limits

**PRELIMINARY / EXPLORATORY.** At the 5 design lengths the preregistered
6-31+G(d,p) check retained every positive sign, with changes ranging
from −0.00664 for HNC to +0.10619 for N₂O. These changes prompted
a [separately locked follow-up](RESPONSE_SIGN_CHECK.md) on all 10
compressed cases. It reused the geometries and displacement directions
without any refits. The [side-by-side measurements](../../results/molecular_3d_reconstructed/response01_sign/summary.json)
changed the conclusion for two of the original negative cases.

| Molecule and length | 6-31G k | 6-31+G(d,p) k | Sign |
|---|---:|---:|---|
| CO₂ 92% | −0.04225 | +0.02319 | Reversed |
| N₂O 92% | −0.10892 | +0.02212 | Reversed |
| HCN 92% | −0.07037 | −0.06212 | Negative in both |
| HNC 92% | −0.10847 | −0.11522 | Negative in both |
| HNC 96% | −0.01296 | −0.01938 | Negative in both |

The other 5 compressed cases remained positive. None fell inside
the unresolved band. All three persistent negatives come from **one**
composition holdout. The basis check was prompted by the primary data,
and both calculations share the electronic approximation and code.
This is sensitivity to the choice of basis, without evidence of basis
convergence. The larger basis was never used for a second forecast test.

**HYPOTHESIS.** On fresh systems, predict the fixed-length contribution
and restore the measured tension before scoring, matching the information
and resources available to direct controls. Check a second deformation
mode and physical resolution first. Require sign-sensitive performance
and report when the vote cannot express the observed response. Set
concentration without inspecting new outcomes. A change in the
readout alone could explain future gains. Test this before scaling
or attempting transfer to language.

### Verification and custody

**PRELIMINARY / EXPLORATORY.** [Pre-run review](RESPONSE_REVIEW_R1.md)
· [Primary audit](RESPONSE_REVIEW_POST.md) · [Supplement review](RESPONSE_SIGN_REVIEW.md)
· [Supplement audit](RESPONSE_SIGN_POST.md). The primary audit concerns
the original nominal check only. Both runs used one CPU worker, one
BLAS thread, zero accelerators and zero abstentions. The [primary driver](response_run.py)
recorded 582 electronic solves, 12 reference fits, 56.61 s after imports
and peak RSS 138,739,712 bytes. The [supplement](response_sign.py)
added 50 solves in 25.93 s, peak RSS 145,293,312 bytes. Counts exclude
the separate full replays. The original solver, basis, archives and all
preceding receipts were left intact.

Maximum calibration discrepancy across rotation, translation and
terminal reversal was 3.16×10⁻⁹ in the respective atomic units. Across
the main probes the maximum net force and torque norms were 4.11×10⁻¹³
and 3.90×10⁻¹¹ or smaller. Step halving changed k by at most
1.38×10⁻⁵. Independent cold-start energy curvature differed from the
withheld force slope by at most 4.96×10⁻⁷ and reproduced the null.
The [numerical checks](response_observations.py) concern the declared
electronic model. All scientific files reproduced byte for byte when
reversing the fit order and, for the addendum, the case order.
Resource files are hash checked separately. All 90 tests passed
in both Python modes. Lean 4.31.0-rc1 reported only the standard
allowlisted axioms.

Run in the leaf root with the [locked local environment](../../results/molecular_3d_reconstructed/response01/lock.json),
the sibling Rung 2.5 source and basis paths in the [manifest](response_inputs.sha256),
and RDKit 2025.9.1 for legacy tests. The study includes a C99 compiler
step in a temporary directory under each results path.

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/response_inputs.sha256"
for run in response01 response01_sign; do (cd "$r/$run" && shasum -a 256 -c receipts.sha256); done
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
for f in ResponseFloor Response Readout Settling; do lean -DwarningAsError=true "$d/lean/$f.lean"; done
for opt in "" "-O"; do
  python -B $opt -m unittest "$pkg.test_response" "$pkg.test_response_atlas" "$pkg.test_response_score" "$pkg.test_grid" "$pkg.test_origins" "$pkg.test_insertion" "$pkg.test_dimension" "$pkg.test_settling" "$pkg.test_transition" "$pkg.test_native" "$pkg.test_readout" "$pkg.test_bridge" "$pkg.test_geometry"
done
python -B -m "$pkg.response_run" summarize
python -B -O -m "$pkg.response_run" verify
python -B -O -m "$pkg.response_sign" verify
python -B -m "$pkg.response_tension" | cmp - "$r/response01/tension.json"
python -B -m "$pkg.response_floor" | cmp - "$r/response01/floor.json"
python -B -m "$pkg.response_view"
```

- Primary plan `58c30ba`, code `9068ade`, receipts `0744db4`, audit `4803fd2`.
- Tension note `3601f20`, calculation `7331950`. Basis addendum `8b330dc`, code `e01bcd3`, receipts `7f6a1b4`. Supplement audit, conditional bound and [viewer](response_view.py) `a2f7af2`.
- Input manifest SHA-256 `cae6ed6be7004d15865aebe2f308a1b7e08a18ccc5508be73213dedf6d298af4`.
- Pre-run bundle SHA-256 `c972bb11ecff835f1fdf724088573d09b4351019a89c957bd28340eb0c2fddb7`.
- [Primary manifest](../../results/molecular_3d_reconstructed/response01/receipts.sha256) SHA-256 `7f050ddca0122a1c35729bb5fe5c8f25657f5cce9daa3912fe7a40ffcaa7a38e`.
- Sealed maps SHA-256 `cc7a2c771b4c00d03c99d6d1ba3d6b03a85d38ba462884e57d26cd4a97e4e76e`.
- Summary SHA-256 `07f02ad0bece94f416b5abbe88ab79ae61fcba7df8f3d6f8298756f7fe63e831`.
- Tension accounting SHA-256 `1eed1c84c897637ef65cd7068a041b837f82fc43c5f67f5799f1920c3f34496b`.
- [Supplement manifest](../../results/molecular_3d_reconstructed/response01_sign/receipts.sha256) SHA-256 `73064d6b3b01b14d1fb97d4dcf05c1ea10f94ed99aa8046b0a02666a303a7be9`.
- Readout floor SHA-256 `4af91ec10eeaa0bd9dd5b432a78eae1510513c2f2063babe80a6f67c69305ba3`.
- Interactive comparison SHA-256 `72d490098088462e8ffb8d567e83f22ab1c044fe8793397469181fc87442ec4d`.
