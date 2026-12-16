# After The Platonic Manifold

**Research priorities · 14 December 2026**

Two paper briefs for the [flagship](../papers/the_platonic_manifold/README.md).
Proposed experiments are **HYPOTHESIS**. Neither proposal is a locked
preregistration or an approved release.

## Story Emerging from the Data

**MEASURED (Audited)** · The 2D study could steer a model toward a drug class,
yet a class centroid did better. The EEG studies could distinguish eyes open from
eyes closed, yet passive scalp recordings did poorly on semantic tests. Both
results leave the same question. **When the broad category stays fixed, what
detail can a second measurement recover?**

The two papers need different answers. Chemistry can use a blinded assignment of
two structures to two names in a new scaffold family. EEG needs an intervention
in which a live participant can guide the system more effectively than a
time-matched replay. Each study must make the simpler explanation competitive.

**HYPOTHESIS · Related research** · [Riemann — The Geometry of Number](GEOMETRY_OF_NUMBER.md)
asks which relationships determine distances. The arithmetic program grew from the
molecular temperature controls and has its own proof and experiment records.

## 1. Molecular geometry beyond drug names

**Working draft · [A Molecule Without Its Name](../papers/drafts/molecular_geometry/main.pdf)**
· [Editable manuscript](../papers/drafts/molecular_geometry/MANUSCRIPT.md)
· [Evidence, replay and editorial reviews](../papers/drafts/molecular_geometry/README.md)

**MEASURED (Audited)** · A molecular vector can change a generated class.
**PRELIMINARY / EXPLORATORY** · On held-out drugs the fitted map also
predicts some of the variation between name states. The advantage disappears
when a spelling prediction is removed, and few extra names win at the output.
**HYPOTHESIS** · Do any shared relations survive a change of vocabulary?
The draft separates this question from successful supervised transfer.
Fresh 14B results remain outstanding. The earlier planning notes below are
retained as development history.

### What readers should see first

- **MEASURED (Audited)** · In [E7c](../experiments/zero_nn_e7_frontier/README.md),
  79 eligible pairs across five fixed language models gave 34.68% class steering
  against 2.03% for a wrong-class donor. Names alone reached 30.89%. Training
  class centroids reached 41.01%. The comparison with names was inconclusive.
  The 17 novel-scaffold pairs were too few for a positive claim.
- **PRELIMINARY / EXPLORATORY** · In the [new development probe](../experiments/zero_nn_e7_frontier/NAME_ALIGNMENT_DEV.md),
  the adaptive graph matched 73.21% of same-class structure/name assignments
  after averaging across classes. Fixed Capital reached 73.61%. The spelling of
  a name is a potential shortcut even when classes match. These percentages
  measure assignment, a different task from E7c steering.
- **PRELIMINARY / EXPLORATORY** · On [the A2 superclass holdout](../results/FINDINGS_LIVING_MANIFOLD_ENGINE_2026-11-29.md),
  raw kernel novelty reached 0.8626 AUROC and static projected surprise reached
  0.6253. Retain the unprojected similarities. [Paper 02](../papers/02_3d_molecular_resonance/README.md)
  asks a distinct question about adding 3D fields. Keep this paper strictly 2D.

See the [Program 4B roadmap](MOLECULAR_2D_ROADMAP.md), including
[the second 2D experiment](../experiments/molecular_2d_geometry/README.md)
and the [proof cross-check](../experiments/molecular_2d_geometry/lean/README.md).

### First scaling results · PRELIMINARY / EXPLORATORY

[The 2D sweep](../experiments/molecular_2d_scaling/README.md) held the
same 128 labeled references fixed within each fold and draw. Widening from
16 to 256 dimensions changed macro recall by −0.07 points at 128 structures
and +2.31 at 768. Additional labels contributed most of the total improvement.
The [interactive grid](../results/molecular_2d_scaling/scaling.html)
compares both label budgets with the measured effective dimension. The live
arm did not beat fixed Capital on average. Spelling alone still led on the
within-class name task. All of these molecules remain development cases.

### Direct and composed alignment · PRELIMINARY / EXPLORATORY

[M2D-L1](../experiments/molecular_2d_alignment/README.md) tested the
original scaling question directly. On the same 768 paired molecules
and 256D geometry, Qwen layer 14 Top-10 rose from 15.13% to 31.06%
when the alignment widened from 16D to 256D. The two-step rotation
through ZeroNN language reached 28.72%. Incorporate word-piece controls
into the paper. Even masked descriptions gave 68.97% same-class
assignment with atlas vectors and 73.66% with random token vectors.
Repeated target terms survive name masking. Require independent
descriptions and a common retrieval target for the next comparison.

[M2D-L2](../experiments/molecular_2d_zeronn/README.md) measured direct
2D-to-ZeroNN correspondence with no language model. A 1,024D spectral
view of 9.2B tokens gave 21.56% Top-10, falling to 5.26% for random
molecular rows. Randomized word pieces retained 21.98% with real
structures. With no fitted rotation, the post hoc name similarity left
after class and weighted token overlap was 0.0271 CKA for the atlas
and −0.0005 for random token vectors. Separate this lead from the
earlier causal class steering result. See the [replication plan](MOLECULAR_2D_ROADMAP.md#m2d-l3--does-the-remaining-similarity-generalize--hypothesis).

**PRELIMINARY / EXPLORATORY** · [M2D-06A](../experiments/molecular_2d_matrix/README.md)
scaled the 2D graph to 100,000 structures. The best systematic-name
Top-10 was 92.19% against a direct chemical vote of 91.41% and a
random-token bridge of 91.60% on the same targets. English descriptions
peaked at 21.88% on their separate panel. Treat systematic naming as a
positive control for structure retrieval. The [isometry bound](../experiments/molecular_2d_matrix/lean/README.md)
also rules out exact alignment of the original unit vectors at the best
name setting. Reserve independent, vocabulary-controlled descriptions
for testing corpus-specific information and shared subspaces.

**PRELIMINARY / EXPLORATORY** · [M2D-L3A](../experiments/molecular_2d_subspace/README.md)
tested fresh scaffolds. The unfitted English residual after wording
controls was −0.0005 and 0.0069 in the two halves. Neither passed the
test against zero. The 32D projected spaces also failed the angle
test even when a rotation saw all answers. The [panel proof](../experiments/molecular_2d_subspace/lean/README.md)
explains why rotation cannot repair a discrepancy between Grams.
Report the name correspondence and the failed approximation together.

**PRELIMINARY / EXPLORATORY** · [M2D-L3B](../experiments/molecular_2d_multiview/README.md)
measured that language-side agreement on separately credited ChEBI and
NCI Thesaurus descriptions. On new multi-ring scaffolds the two sources
gave higher cosine for the same compound than for a matched neighbor
(0.519 versus 0.477). Their CKA was 0.085. The [joint agreement bound](../experiments/molecular_2d_multiview/lean/README.md)
limits the mean CKA of any one molecular profile with these two text
profiles to 0.737. The primary set was too small for statistical claims.
This limits the proposed test on these encodings.

**PRELIMINARY / EXPLORATORY** · [M2D-L3C](../experiments/molecular_2d_aspects/README.md)
held molecule identity constant while changing the subject of the text.
On 45 held-out molecules, same-topic agreement exceeded crossed agreement
by .076, compared with .108 for weighted counts. The graph aligned
more with structural descriptions. Four fitted directions failed the
test of topic preference across sources. The strongest shared direction
tracked heteroatom count and was almost parallel to the first molecular
principal component. Keep the 15-pair limitation
and the fixed-edge control in the paper.

**PRELIMINARY / EXPLORATORY** · [M2D-L3D](../experiments/molecular_2d_replication/README.md)
tested the exploratory rank-two result on 688 unseen scaffolds. The
sources used disjoint molecules because the full paired inventory was
exhausted. Before wording adjustment, NCIt structural axes beat
functional axes on both ChEBI panels for structural text. They did the
same on functional text. Adjustment reversed the structural preference
on panel B. No comparison beat all controls. Report the shared chemical
variation and failed topic-specific screen together. See the separate
molecular donor intervention below.

**PRELIMINARY / EXPLORATORY** · [M2D-I1](../experiments/molecular_2d_intervention/README.md)
tested 119 same-class pairs in three frozen decoders. The 2D donor patch
scored 49.16% on mechanism assignment. The model's actual named state
reached 57.70%, while reading the complete named prompt reached 80.11%.
A single midpoint state carried limited evidence of identity. Calibrate
where to insert information before using this endpoint on fresh scaffolds.
Keep the [two-way flips](../results/molecular_2d_intervention/intervention.html)
visible alongside relative preference. No evidence here promotes the
historical drug-class result to molecule-specific steering.

**PROVEN (Lean 4)** · [Swap identities](../experiments/molecular_2d_intervention/lean/README.md)
explain why a common class patch must tie under deterministic scoring.

**PROVEN (Lean 4)** · [Deflation](../experiments/molecular_2d_replication/lean/README.md)
explains why the principal-component control refits on centered residual
training rows.

**PROVEN (Lean 4)** · The [subspace results](../experiments/molecular_2d_aspects/lean/README.md)
explain the meaning of projection overlap, including its independence
from rotations within each fitted space. They establish no biological
prediction or language-model steering.

**PRELIMINARY / EXPLORATORY** · [M2D-I2](../experiments/molecular_2d_sites/README.md)
calibrated the intervention. Moving the entire early name span gave
79.44% on held-out mechanism assignments. On another 27 pairs the native
control reached 76.54% and direct molecular transfer 45.68%. Before
decoding, a post hoc measurement gave 71.60% correct live-to-native
state assignment at a mean direction cosine of 0.03954. Fingerprints
scored 77.78%. Report the weak bias toward the right name state alongside
the failure to reliably steer mechanism preference. Match name morphology
and retain the native and compressed-native controls on new scaffolds.

**PROVEN (Lean 4)** · [I2 identities](../experiments/molecular_2d_sites/lean/README.md)
specify the algebra of residual substitution and the validation margin.

**PRELIMINARY / EXPLORATORY** · [I3](../experiments/molecular_2d_names/README.md)
tested the early subject span on a new set of matched donors. Direct
molecular assignment reached 44.44% for hidden states and 57.41% for
names across 18 pairs. No molecular route cleared the ten-test screen.
The ATC groups and compounds changed from I2, so spelling does not have
an isolated causal interpretation. All 68 structures had appeared as
unlabeled supplements. Count historical exposure by connectivity, retain
the name-through-atlas control, and reserve a new inventory for confirmation.

**PRELIMINARY / EXPLORATORY · HONEST NULL** · [I4](../experiments/molecular_2d_triples/README.md)
found no corrected spelling effect with a fixed molecular donor on 21
triples. Separate the two contributions to the paired score. A
post hoc all-role comparison reached 38.10% live state identification
and 37.04% raw name choice against 36.51% raw name choice under unrelated
donors. A future paper should test balanced identification against ECFP4
and report actual decoder winners alongside state and preference scores.

**PRELIMINARY / EXPLORATORY** · The [Qwen2.5 CUDA sweep](../experiments/molecular_2d_gpu/CUDA_RESULTS.md)
localized a state-matching signal at 7B and 14B. At 14B the ZeroNN
route chose 30/63 names against 22/63 for both unrelated donors and
shuffled fits. Its lead over matched Gaussian codes was three decisions
with an interval crossing zero. Replicate on fresh triples before making
a language-geometry or model-scaling claim. The assay used forced choice.

**PRELIMINARY / EXPLORATORY** · The [fresh 7B study](../experiments/molecular_2d_replication_gpu/README.md)
replicated state matching on 274 stem-matched triples. Accuracy fell
from 44.65% to 30.41% when the target was the state left after spelling
prediction. The 14B name claim remains open. Test the incremental
information from structure after a cross-fitted spelling baseline.

**PROVEN (Lean 4)** · [Rival contrasts](../experiments/molecular_2d_triples/lean/README.md)
separate the fixed patch, changing rival patches and normalization terms.

**PROVEN (Lean 4)** · [Matching](../experiments/molecular_2d_names/lean/README.md)
separates exact feature cancellation from approximate lexical balance.

### Decisive study · HYPOTHESIS

**Question.** Does a 2D graph improve prediction of a frozen recipient's
molecule-specific representation beyond name morphology and class on new scaffolds?
The target is a model representation. This design cannot establish biochemical
activity or clinical utility.

1. **Seal a fresh cohort.** Treat E7c, R3D and every previously examined cohort
   as development data. Record the database release and query, canonical fragment,
   all ATC codes, connectivity block, generic Murcko scaffold and name-stem family.
   Exclude prior connectivity blocks and scaffolds from confirmation. Group before
   splitting. Decide how acyclic and multi-label cases are handled before looking
   at model scores. Freeze a strict stratum with no listed stem and maximum
   ECFP4 similarity to train below 0.40. Check feasibility using counts alone.
2. **Make a hard choice.** Pair two distinct held-out structures from the same
   class. Match name length, lexical similarity to training names and tokenizer
   length. Use disjoint pairs within scaffold blocks when possible. Determine
   eligibility without consulting baseline recall. Freeze recipients, layer,
   prompt, subject-token locator and extraction checks. Evaluate the whole sealed
   set, with abstentions and invalid rows reported.
3. **Isolate the information.** Fit name-only and class-only predictors on
   training prompts. Form out-of-fold residuals of the recipient's hidden
   vectors after these controls. Fit an orthogonal map from graph coordinates
   to the residuals on training rows only. Freeze the nuisance fit and map for
   validation and confirmation. Use the same selection budget for a second
   name-only predictor of the residuals. Include raw 2D kernels, fixed Lohe,
   Nyström, frozen Capital, gain-only and fixed supercritical controls alongside
   live query-edge CLR. Label the models as frozen measurement instruments.
4. **Score matched versus swapped.** Use the signed difference of the two
   assignment scores and half credit for ties. The proposed primary contrast is
   the class-balanced paired gain from adding graph information over the best
   validation-selected name/class control in the strict stratum. Average across
   the fixed recipients within pair. Resample independent scaffold blocks.
   Randomize structure assignments within the matched sets and refit the full
   pipeline under the null. Measure live versus frozen on the identical pairs
   as a separate contrast. Retain actual raw scores and ordered IDs, including
   every excluded row and its reason.
5. **Decide before inference.** Use development data to set the smallest useful
   effect, independent-block count, seeds, multiplicity family and precision
   target. Lock these, the split hashes and the code before extraction. If the
   primary adjusted interval includes zero, withhold the incremental geometry
   claim. If the adaptive arm cannot beat the static and gain controls, withhold
   the adaptation claim. Report an underpowered strict stratum as inconclusive.
   Any subsequent injection experiment needs a distinct causal endpoint that
   changes under a same-class swap.

**Feasibility so far** · In the development cohort, 152 strict same-class
pairs reduce to 39 under greedy sampling without group reuse. See the
[split and power calculation](../experiments/molecular_2d_scaling/README.md#can-the-geometry-identify-a-molecule-inside-its-class).
Repeat the count on a fresh cohort and power the paired comparison with
spelling before committing GPU time.
The planned main figure follows one pair through both assignments and shows
how much of the measured signal survives each control.

## 2. EEG across independent sittings

**Working title** · *Can a four-channel EEG signal guide a blind choice after
the headset moves?*

Build on [Paper 08](../papers/08_zero_nn_neural_language_manifold/README.md)
and the [Paper 09 draft](../papers/09_zero_nn_closed_loop_eeg_language_diffusion/README.md).
The live experiment belongs in [Paper 09, section 7](../papers/09_zero_nn_closed_loop_eeg_language_diffusion/MANUSCRIPT.md#7-next-experimental-gates-phase-4-live-human-protocol-hypothesis).
Its public release remains on hold.

### What readers should see first

- **MEASURED (Audited)** · [Pilot L2](../experiments/zero_nn_eeg_manifold/results_pilot_l2_gauge_curvature_and_causal_burg_eeg.json)
  measured eyes-open versus eyes-closed discrimination on Muse 2. This is a
  binary state signal. [The 128-channel passive semantic test](../experiments/zero_nn_eeg_manifold/results_pilot_h2_v3_audited_final.json)
  returned 0.4999 two-way accuracy. Report intracortical speech and fMRI evidence
  under their own acquisition modalities.
- **PRELIMINARY / EXPLORATORY** · [K9](../experiments/zero_nn_eeg_manifold/results_pilot_k9_anchor_gated_realtime_sync_and_steering.json)
  found that simple two-anchor centroids could outperform CLR under simulated
  drift. [K10b](../experiments/zero_nn_eeg_manifold/results_pilot_k10b_unified_brain_prior_diffusion.json)
  and [K10c](../experiments/zero_nn_eeg_manifold/results_pilot_k10c_larger_verbalizer_swap.json)
  used offline simulations built from one person's EEG windows and separate
  fMRI targets. A fluent verbalizer can obscure a weak input channel.

### Decisive study · HYPOTHESIS

**Question.** Does correctly timed feedback from the participant increase
correct blind choices after a headset reseat, at a fixed time and calibration
budget?

1. Start with the proposed four to five independently reseated sittings as
   feasibility work. Record sitting, participant, calibration, order, dwell,
   missing windows, signal quality and the exact prior for each block. Separate
   raw participant data from public anonymized receipts. Freeze any prior and
   preprocessing using training sittings only.
2. Randomize polarity and counterbalance trial order. Give the participant the
   target privately. Keep it out of the decoder, prompts, timing and stopping
   rules. Blind scoring to live versus yoked feedback. Use an unrelated block's
   recorded signal for the replay, matched on duration and cue schedule.
3. Use [Muse Studio](../experiments/zero_nn_eeg_manifold/muse_studio/) to compare
   anchor-gated live CLR, fixed calibration, a simple anchor centroid, ungated
   adaptation and severed or shifted input. Include an eye-movement or
   peripheral-signal comparator. Keep identical display, compute, latency,
   reset and abstention rules. Test the pipeline on replay before collection.
4. Estimate the within-sitting live-minus-yoked difference in correct choices
   per scheduled trial at a fixed deadline. Count abstentions in the denominator.
   Report false commits, latency and information rate separately. Preserve
   contiguous time blocks under permutation, refit within folds and estimate
   uncertainty across sittings or participants. Overlapping windows do not
   increase the number of independent sittings.
5. Lock the minimum effect and power calculation before confirmation. Withhold
   the live control claim if the adjusted interval includes zero. If peripheral
   signals suffice, limit the claim to a deliberate interface. If the simple
   centroid ties or wins, withhold the adaptive advantage. A single participant
   only supports a within-person result. A passive semantics claim requires a
   separate held-out stimulus test.

**First deliverable** · A blinded replay schedule and a scoring dry run with
synthetic target assignments. The [Phase 4 tests](../experiments/zero_nn_eeg_manifold/muse_studio/test_phase4_diffusion_studio.py)
already exercise device replay, isolation of demo sessions and timing guards.
These software checks rely on a local Muse recording kept outside the public
archive. They do not supply evidence from independently reseated sittings.
The planned main figure shows correct, false and missing commits on the same time
axis by sitting, with live and yoked trials interleaved.

## What Lean establishes

**PROVEN (Lean 4)** · The declarations below were checked against the generated
registry of `project-89/Foundation` at
`1275b3032d0f1ceef12093b85bc8f7a8af557079`. Each has `kind: proven`,
`sorry: false` and the standard axiom basis. The statements have explicit
premises. Python conformance, experimental performance and generalization
remain empirical questions.

| Foundation module and declaration | Scope for the two studies |
| --- | --- |
| `PlatonicProcrustes.orthogonal_procrustes_optimal` | PROVEN (Lean 4) · Given the SVD premises, the orthogonal solution minimizes the stated fit error. It gives no held-out guarantee. |
| `ZeroNNFrontier.cross_modal_procrustes_transfer_bound` | PROVEN (Lean 4) · Two orthogonal maps into a common target compose with a bound in terms of their residuals. Report both errors. |
| `CoherenceCapitalLohe.coherenceCapital_PR_nystrom_selfTuning_fixedPoint` | PROVEN (Lean 4) · The positive-spectrum construction solves a trace-constrained relaxation at p = 1/2. Unit-row, finite-rank iterations can differ. |
| `UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds.unified_alignment_clifford_clr_survival_and_monotonicity` | PROVEN (Lean 4) · For fixed positive alignment, rate and coordination, a unique positive equilibrium exists exactly when c r > 4. The probe changes c in time. |
| `ZeroNNBCISpeechAndCouplingLaws.dual_gram_orthogonal_sensor_invariance` | PROVEN (Lean 4) · Orthogonal sensor changes preserve the sample Gram. A real reseat may violate this assumption. |
| `ZeroNNAnchorGatedRealtimeSyncLaws.anchor_gated_dual_timescale_sync_vs_dwell_erasure` | PROVEN (Lean 4) · Ungated exponential centering erases a sustained offset under the model. Matched anchors supply a control. |
| `ZeroNNUnifiedBrainPriorAndPolarityRandomizationLaws.blind_probe_polarity_randomization_bias_annihilation_and_balanced_signal` | PROVEN (Lean 4) · Random polarity cancels the specified bias under the theorem's sampling assumptions. It cannot remove timing or target leakage. |

## Reproduction entry points

Run the historical checks from the repository root. The new molecule probe has
its own [pinned command and development receipt](../experiments/zero_nn_e7_frontier/NAME_ALIGNMENT_DEV.md).

```sh
python papers/the_platonic_manifold/reproduce.py
python experiments/zero_nn_e7_frontier/reproduce_e7c.py
python papers/08_zero_nn_neural_language_manifold/reproduce.py
python papers/09_zero_nn_closed_loop_eeg_language_diffusion/reproduce.py
```
