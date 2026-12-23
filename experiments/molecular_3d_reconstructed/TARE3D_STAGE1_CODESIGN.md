# M3D-26 (`tare3d01`) · Independent Stage-1 Co-Design Review (Astra)

- **Reviewer:** `gpt-6.3-astra` (`reasoningEffort = xhigh`, independent read-only audit/co-design)
- **Repository state inspected:** `platonic-manifolds` at `e8432b0fc0cf4f9721aed7436f0b64c7fa7b19a5` (M3D-25 results commit `62f4b19f6f0dcc0b3362e096468feef3d5ae3c22`)
- **Disposition:** `PROCEED WITH CORRECTIONS`
- **Archival normalization note:** Local absolute workstation path prefixes in markdown links were normalized to repository-relative paths; all prose, numbers, tables, equations, and recommendations below are preserved verbatim.

---

The proposed study is worth pursuing, with several important corrections. The previous results suggest that a model can receive the right geometric information yet still favor its habitual wording. Correcting that preference could unlock much more reliable speech. But the old transcripts also reveal that the change between answers is uneven, and that seemingly harmless molecular noise can produce sizeable steering differences. The next experiment should establish whether prompt calibration genuinely improves reliable communication, whether it merely makes the decoder more sensitive, and whether the living lattice contributes an independent advantage when the environment changes.

## Technical Co-Design Critique & Recommendations

**Disposition — PROCEED WITH CORRECTIONS**

**Evidence tier — HYPOTHESIS** for M3D-26. The retrospective observations below are **PRELIMINARY / EXPLORATORY**. Proposed mathematical identities become **PROVEN (Lean 4)** only after kernel verification.

I recommend retaining dual-7B, making prompt taring the primary scientific contribution, preserving the viewpoint experiment, and separating the living environment-switching claim into its mechanistic and functional parts.

There are **four design corrections that should be resolved before locking the confirmatory protocol**.

| Priority | Finding | Required correction |
|---|---|---|
| P0 | Archived greedy decoding already contradicts exact monotonicity | Define a bounded transition region with independently checked flanks |
| P0 | The inherited exclusion universe misses superseded M3D-22 cohorts | Recover their missing structures and include M3D-25 R1 and M2D-L20 |
| P1 | Prompt-specific calibration changes the meaning of unscreened transfer | Freeze every prompt, retain every failure, distinguish calibrated transfer from genuine zero-screen transfer |
| P1 | Positive CLR mobility alone cannot establish attractor switching or functional superiority | Require a directional drive condition, continuous state carryover and matched adaptation controls |

### 1. The most important new finding — the decoder has a transition region

I independently joined the archived M3D-25 molecular doses to the generated transcripts and rescored them using the locked parser. I sorted the primary-arm observations by the actual scalar multiplying the steering field, including `alpha`.

| Model and endpoint | Earliest positive verdict | Latest negative verdict | Adjacent positive-to-negative reversals |
|---|---:|---:|---:|
| Qwen ring open, dynamic | −0.747742 | −0.726881 | 19 |
| OLMo-2 ring open, dynamic | −0.881203 | −0.878762 | 1 |
| Qwen chiral open, dynamic | −1.166830 | −1.043271 | 14 |
| Qwen chiral open, constant | −1.648312 | −1.408175 | 5 |
| OLMo-2 ring open, constant | −0.372372 | −0.458083 | 0 |

These are observations at sampled doses, rather than estimates of unsampled boundaries.

For example, Qwen's archived ring-open dynamic run produced the following sequence.

| Actual steering scalar | Parsed answer |
|---:|---|
| −0.748581 | Same side |
| −0.747742 | Opposite sides |
| −0.746739 | Same side |
| −0.746248 | Opposite sides |

Consequently, the proposed condition `s_neg_hi < s_pos_lo` is already violated by the primary M3D-25 data for both ring recipients.

There is another reachable failure. The archived Qwen `ring_open_1` screen at `+1.25` produced *“in opposite planes, achieving a trans arrangement.”* The locked geometric parser returned `none`, despite clean positive outputs at lower strengths.

A strict globally monotone, completely parsed search could therefore declare the very endpoint we want to rescue unavailable.

The mechanistic interpretation should be a **bounded region of unstable greedy decisions**. Possible contributors include BF16 rounding, changes in token competition and different subsequent generation histories. The observations establish nonmonotonicity, without uniquely identifying its cause.

### 2. Recommended molecule-blind tare algorithm

#### 2.1 Define one scalar coordinate

Let $u$ denote the actual scalar multiplying the frozen atlas field. In M3D-25 notation,

$$
u=\alpha s_{\mathrm{mol}}.
$$

Perform the search directly in $u$, using `alpha=1` in the GPU helper. Add the tare in these same units.

The archived Qwen ring transition around molecular dose `−0.97` corresponds to approximately `−0.7275` in actual field units. Confusing these coordinates would materially miscalibrate the experiment.

The tare is indexed by the complete immutable combination

$$
(\text{model},\text{revision},\text{cut},\text{atlas},
\text{prompt},\text{lead-in},\text{routing},\text{decoder}).
$$

A change to any of these creates a different calibration condition.

#### 2.2 Freeze the following algorithm before any new LLM calls

I recommend this concrete initial specification.

1. Evaluate a uniform grid on `[-2,+2]` with spacing `1/32`, including zero.
2. Use the production greedy cached decoder, production batch shape, exact tokenizer and chat template, `28` generated tokens, fixed EOS handling and the original geometric parser.
3. Record all four outcomes `negative`, `positive`, `none`, `conflict`, together with truncation, token IDs, generated text and token competition margins.
4. Require both polarities. Never reverse the atlas orientation to make a failed prompt qualify.
5. Define

$$
L=\max\{u:\operatorname{parse}(u)=-1\},\qquad
R=\min\{u:\operatorname{parse}(u)=+1\}.
$$

6. Set the candidate center $t=(L+R)/2$, allowing $L>R$ when the overlap is confined to a narrow transition region.
7. Require `abs(t) <= 1.5` and `abs(L-R) <= 0.375`.
8. Require clean negative and positive flanks from `0.1875` through `0.50` on their respective sides of the center. Reject contradictory polarity outside the transition region. Report remote unparsed tails separately.
9. Validate the frozen center on a staggered half-grid, plus fixed probes at $t\pm0.25$ and $t\pm0.50$. No recentering after validation.
10. Declare `UNAVAILABLE` if the checks fail. Preserve the complete failed trace.

The numerical grid and guard widths above are **design recommendations**, informed by the old observations. They must be committed prospectively. I would avoid adaptive bisection as the sole search because it assumes precisely the monotonicity that the archived data contradict.

Call this a **decoder transition center**. A genuine neutral equilibrium would require stronger dynamical evidence. The resulting greedy decoder may still produce a definite answer at the center.

#### 2.3 Production parity is particularly important here

The old oracle screen and production evaluator use different helpers, and the post-run audit documented Qwen cached-versus-uncached near-tie discrepancies.

Use one production generation implementation for both taring and molecular evaluation. Repeat the calibration grid under a deterministic row permutation and audit duplicate-dose rows in different batch positions. Require stable flank verdicts and identical production replays for the claimed deterministic controls.

Preserve the existing header isolation, zero-intervention, post-header activation, gamma and norm preflights.

### 3. Clipping, symmetry and the causal intervention

My recommendation is symmetric clipping **around the tare center**.

For a prespecified absolute field limit $U=2$, define

$$
D_t=U-|t|,\qquad
d_t(s)=\operatorname{clip}(\alpha s,-D_t,D_t),
$$

$$
u_t(s)=t+d_t(s).
$$

Then, over real arithmetic,

$$
u_t(-s)=2t-u_t(s),\qquad |u_t(s)|\le U.
$$

Ordinary clipping of the final sum to `[-2,+2]` generally destroys the first identity. An unclipped sum preserves oddness around the center but can reach `±4.0` under the proposed chiral settings, outside the proposed calibration range.

**There is a causal subtlety.** The symmetric safety cap itself changes molecular amplitude. A comparison of `tared + capped` against the original uncapped M3D-25 intervention confounds two changes.

Run three continuous conditions.

| Condition | Effective scalar | Interpretation |
|---|---|---|
| Historical untared | $\alpha s$ | Exact old intervention |
| Amplitude-matched untared | $d_t(s)$ | Identical usable amplitude budget |
| Tared | $t+d_t(s)$ | Isolated translation effect |

Require improvement over the amplitude-matched condition and report improvement over the historical condition for the prospective rescue claim.

Record saturation by model, prompt, class, ring cell and arm. In particular, a large tare may leave little usable amplitude and collapse the continuous and sign-only conditions toward identical interventions.

The exact sign swap must be

$$
u_{\mathrm{swap}}=t-d_t(s).
$$

Negating the entire effective dose would invert the prompt correction as well as the molecular information.

Finally, all real-arithmetic identities need separate floating-point checks. Bitwise equality of identical inputs is achievable with deterministic arithmetic and execution. Exact oddness after addition and BF16 application requires empirical verification or a deliberately quantized representable scalar grid.

### 4. Leakage, blind controls and cliff sensitivity

#### 4.1 What taring can and cannot create

For a fixed prompt, deterministic decoder $G_p$, tare $t$ and molecular readout $f$,

$$
f(X)=f(Y)\Longrightarrow
G_p(u_t(f(X)))=G_p(u_t(f(Y))).
$$

Therefore a truly pair-invariant blind control cannot acquire nonzero `both_correct` on opposite-label partners simply through taring.

This conclusion requires identical prompt IDs, lead-in, atlas, routing mode, effective scalar, decoding implementation and effective numerical execution.

The tare search does use semantic polarity information through its parser and the labeled text atlas. It is molecule-blind and independent of held-out chemistry labels. Describe it as **text-supervised, molecule-blind decoder calibration**. Avoid broader claims of complete label blindness.

#### 4.2 Independent-conformer noise is a real issue

I measured the old normalized dose arrays directly.

| Archived control | Median absolute partner-dose difference | Maximum difference | Pairs straddling zero |
|---|---:|---:|---:|
| Ring `metric_ratio` | 0.3090 | 1.5464 | 19.44% |
| Chiral `e3_mirror_blind`, independent conformers | 0.3804 | 2.3025 | 17.78% |
| Chiral `e3_mirror_blind`, exact mirrors | 0 | 0 | 0% |
| `blind_2d`, ring and chiral | 0 | 0 | 0% |

The independent-conformer E(3) differences are substantial after calibration and RMS normalization. An ideal centered sign decoder on those archived E(3) doses would produce `8.89%` both-correct and `8.89%` both-reversed.

That is consistent with a control that occasionally distinguishes independently sampled conformers without consistently identifying handedness.

I recommend six mandatory checks.

- **Exact mirror identity.** Verify feature residuals, raw readout residuals, effective-dose equality, generated token IDs, termination positions and decoded text. Require `100%` identity on both blind controls.
- **Independent-conformer null.** Keep `C_test_ind` primary. Report both-correct, both-reversed, signed discrimination and the full partner-difference distribution.
- **Noise attenuation.** Prespecify `ε ∈ {0, 0.01, 0.05, 0.10, 0.25, 1}` multiplying molecular increments around the fixed tare. Evaluate the same attenuation for live, E(3), metric and shuffled controls on a fixed balanced diagnostic subset.
- **Tare perturbation.** Evaluate $t\pm0.0625$ and $t\pm0.125$ without refitting. Report worst-case effects and retention of the primary advantage.
- **Independent conformer replication.** Generate a second predeclared seed ensemble for a fixed subset. Measure sign reproducibility of live and blind partner contrasts.
- **Raw normalization audit.** Report calibration RMS, raw and normalized partner differences, clipping fractions and signed dose margins. Never normalize an almost-zero blind residual into an apparently strong signal without disclosure.

The key scientific distinction is between stable geometric information and sensitivity to arbitrarily small perturbations. A result that survives only at a single center should be reported as a narrow decoder-calibration effect.

`unpatched_tared` is also a misleading name. Call the zero-molecule condition `tare_only`. Keep the true `unpatched` condition separately.

### 5. Dynamic versus constant routing — run both fairness comparisons

The archived OLMo-2 observations strongly motivate a threshold-shift explanation. The dynamic transition occurred around `−0.88`, whereas the sampled constant-direction transition lies between roughly `−0.46` and `−0.37`.

This makes prompt calibration a particularly informative intervention.

I recommend the following routing-by-offset matrix on both locked ring prompts and Qwen's locked chiral prompt.

| Routing | Zero offset | Dynamic tare | Constant tare |
|---|---|---|---|
| Dynamic | D0 | DD | DC |
| Constant | C0 | CD | CC |

Each routing mode receives an independently determined molecule-blind center using exactly the same algorithm and search budget.

The contrasts answer different questions.

- `D0 − C0` reproduces the original intervention comparison.
- `DD − CD` tests direction at the same dynamic-derived offset.
- `DC − CC` tests direction at the same constant-derived offset.
- `DD − CC` tests equally calibrated end-to-end performance.
- `(DD − CC) − (D0 − C0)` measures how much the routing difference changes after calibration.

Use a common symmetric amplitude budget for these comparisons,

$$
D=U-\max(|t_{\mathrm{dyn}}|,|t_{\mathrm{const}}|).
$$

If one routing mode cannot be calibrated, report its failure explicitly. An arbitrary zero-offset substitute cannot support a claim of matched calibration.

The implementation in [speak3d_gpu.py:425](speak3d_gpu.py#L425) currently constructs the constant direction from the dynamic field norm and the scalar sign. Under taring, that sign must be the **effective scalar sign**, including the tare.

For an identical history $h$,

$$
F_D(h,u)=u\,v(h),\qquad
F_C(h,u)=u\,\|v(h)\|\,\hat c,
$$

with $\|\hat c\|=1$, gives identical intervention norms.

Once generated histories diverge, each arm evaluates its own history. The guarantee is same-history counterfactual norm matching. Independently tared arms also have different effective scalar magnitudes, so their total intervention energies need separate reporting.

If the OLMo inversion disappears after matched calibration, that supports the threshold-shift hypothesis. Establishing practical equivalence requires a prospectively chosen equivalence margin and uncertainty interval.

### 6. The prospective amplitude-by-taring experiment

Use the same fresh structural components in every cell.

| | Continuous molecular dose | Sign-only dose |
|---|---|---|
| Untared | $d_t(s)$ | $d_t(\operatorname{sign}s)$ |
| Tared | $t+d_t(s)$ | $t+d_t(\operatorname{sign}s)$ |

Keep `sign(0)=0`. The ring-cell classification is a prespecified moderator, never a treatment selected after scoring.

For `both_correct` outcome $Y$, define

$$
\Delta_{\mathrm{tare,cont}}
=Y_{T,C}-Y_{0,C},
$$

$$
\Delta_{\mathrm{tare,sign}}
=Y_{T,S}-Y_{0,S},
$$

$$
I=\Delta_{\mathrm{tare,cont}}-\Delta_{\mathrm{tare,sign}}.
$$

The anticipated pattern is a large positive continuous-dose rescue, a smaller sign-only rescue owing to its existing ceiling, and a larger continuous rescue in `r6` than `r5`.

Include the historical uncapped arm, `local_plane`, and magnitude shuffling within sign. Keep amplitude shuffling separate from molecular reassignment.

A successful tared continuous arm demonstrates that continuous geometry can communicate reliably after decoder calibration. **It does not establish that continuous magnitude carries information beyond molecular sign.** That stronger claim requires superiority over appropriately matched sign-only and shuffled-magnitude controls.

Also record independent puckering observables after inclusion. Ring size alone cannot establish that puckering caused the amplitude attenuation.

### 7. Recommended confirmatory gates

Keep a fixed Holm-5 family with familywise `α = 0.05`. Preserve unavailable slots at `p=1`.

| Gate | Confirmatory hypothesis | Required recipients | Recommended decision rule |
|---|---|---|---|
| **T1** | Prospective rescue of locked ring-open prompts | Qwen ∧ OLMo-2 | Absolute quality, positive matched tare effect, historical rescue, controls and pooled `r6` rescue |
| **T2** | Prompt-specific calibrated transfer to new ring wording | Qwen ∧ OLMo-2 | Four locked prompts, all retained, mean gate and breadth requirement |
| **T3** | Prompt-specific calibrated transfer to new chiral wording | Qwen primary | Four locked prompts on independent conformers, exact mirror audit, mandatory controls |
| **T4** | Reversed-view sensitivity at a prospectively selected depth | Molecule-blind eligible recipients | Fixed depth-selection rule, matched two-view reversal, fresh molecular confirmation |
| **T5** | Functional advantage from continuous living environment switching | CPU ∧ predeclared eligible speech endpoints | State carryover, bidirectional switching, held-out advantage against frozen and matched static controls |

#### T1 — strict prospective rescue

Preserve the old prompts and gains.

- Qwen `ring_open_1`, `cut21`, `α=0.75`.
- OLMo-2 `ring_open_3`, `cut24`, `α=1.00`.

For each recipient require:

- `both_correct > 0.50`.
- `exact_acc > 0.65`.
- `pair_disc > 0.65`.
- Positive paired improvement over amplitude-matched untared and historical untared.
- Positive paired improvement over `blind_2d`, `metric_ratio`, `tare_only` and the reassignment null.
- Per-class parsing `>= 0.80`, conflict `<= 0.05`.
- `swap pair_disc < 0.50`, together with positive reversed-pair evidence.
- Pooled `r6` both-correct above `0.50` and positive matched tare improvement.

Require positive observed improvement in each `r6` cell as a breadth condition. If the intended claim is statistically established rescue of **every** cell, include three separate cell-level tests in the intersection-union gate.

The latter is appreciably more demanding. For `n=36`, the inherited Bernoulli-KL bound requires at least `27/36` successes against `0.50` at a one-sided `0.01` cutoff.

#### T2 and T3 — four new prompts each

Choose **four**, frozen before the first new model invocation. Preserve the full prompt, lead-in and lexical exclusion constraints.

Each prompt receives the identical fixed tare procedure. No candidate replacements, altered lead-ins or prompt-specific gain adjustments.

I recommend:

- Equal weighting across all four prompts within each structural component.
- Absolute and paired-improvement tests on the resulting component means.
- At least three of four prompts must qualify and meet the prespecified descriptive quality and improvement conditions.
- An unavailable prompt receives its original untared output as the deployment fallback, contributing zero tare improvement. Preserve its explicit failed-calibration status.
- Report all four results individually.

For an inferential claim that at least three prompts individually improve, use a valid partial-conjunction test. With four prompt-level p-values, a conservative valid choice for three-of-four is `min(1, 2 × p_(3))`.

**Important terminology correction.** Running a scalar search on each new prompt is prompt-specific calibration. It supports transfer to prospectively fixed, unscreened-for-selection wording.

For genuine zero-screen transfer, add a secondary arm applying a single offset obtained from the old locked prompt to every new prompt without examining any of their generated calibration outputs. Include a shuffled-offset control across prompts. These distinguish generic bias correction from prompt-specific calibration.

For T3, retain Qwen as the fixed primary recipient. OLMo-2 chiral and Qwen direct-ring unlocking deserve a prespecified secondary eligibility ledger. If promoting either to a confirmatory claim, allocate its hypothesis slot before screening. Do not silently strengthen or weaken the family after seeing availability.

#### T4 — viewpoint reversal

Use the proposed depths.

| Model | 50% | Approximately 62.5% | 75% |
|---|---:|---:|---:|
| Qwen | 14 | 18 | 21 |
| OLMo-2 | 16 | 20 | 24 |

Qwen's `cut18` is actually `64.29%` of 28 layers. Report the rounded layer selection accurately.

Build a separate away-calibrated atlas at every depth. Keep continuation ordering, polarity, view-neutral wording and molecular doses identical across views. The only change in the user question is the viewing direction.

I recommend:

- One fixed gain and the same six locked reversal slots at every depth.
- Qualification requiring bilateral away and toward reversal on at least four of six slots with prespecified nonzero margin floors.
- Select the **shallowest qualifying depth** for each recipient, before molecular access.
- Evaluate all depths descriptively.
- Keep `p_T4=1` if no depth qualifies.

For prior-centered margin $c_v(x)$ and true signed handedness $y$, define the strict per-molecule reversal outcome as

$$
\mathbf 1\{yc_{\rm away}>\delta
\;\land\;
yc_{\rm toward}<-\delta\}.
$$

Also report raw-margin reversal, both views jointly correct, both jointly incorrect, both reversal directions, ties and the complete sign contingency table.

Retain a positive control in which literal R/S information is supplied textually, with no answer-mapping hint. This distinguishes a failure of the recipient to follow viewpoint instructions from a failure of the injected representation.

Do not use separately fitted away and toward tares in this causal probe. They could manufacture a viewpoint effect.

A positive earlier-depth result would support depth-dependent accessibility of viewpoint-sensitive information. A negative result across three depths establishes a boundary for these interventions and prompts. It cannot localize a unique internal reasoning stage.

### 8. Statistical safeguards

The previous protocol provides a useful starting point, with three necessary refinements.

**Independent sampling units.** Collapse all prompt, recipient-specific repeated measures, conformers, mirror copies, perturbations and environment revisits to their parent structural components for each endpoint. Use a common resampling index across paired arms. Preserve ring-cell stratification.

**Paired tests.** For binary `both_correct` contrasts between two fixed arms, use the one-sided exact discordant-pair test under its exchangeability premise. For averaged prompt outcomes and factorial interactions, use a prespecified bounded-mean test or a justified component-level resampling procedure. The old sign-flip symmetry assumption does not automatically hold for arbitrary averaged differences.

One simple conservative option for $\Delta_i\in[-1,1]$ is the inherited bounded-mean KL test applied to $(1+\Delta_i)/2$ against `0.50`.

**Reassignments.** The M3D-25 amendment correctly acknowledged that molecular reassignment creates dependence between components. Four GPU reassignment realizations are useful controls, but the sign-flip p-value against their average lacks an automatic exact randomization interpretation.

There is an efficient solution here. For fixed prompt and routing, generation depends exclusively on the supplied scalar. A permutation of molecular doses therefore permutes the corresponding deterministic transcripts. Verify this equivalence against the four real GPU reassignment arms, then generate `9,999+` additional reassignment null realizations by permuting the archived output rows on CPU, within the prespecified strata.

This preserves the dose distribution and gives a direct conditional randomization test under the stated correspondence-exchangeability null without thousands of GPU runs.

For every conjunction gate,

$$
p_g=\max_j p_{g,j}.
$$

Set it to one if mandatory deterministic hygiene fails. Apply Holm once across the five slots. Report component bootstrap confidence intervals alongside the corrected decisions.

Finally, `pair_disc = exact_acc + (1-parsed_cov)/2` is an existing algebraic identity. Preserve both metrics and their thresholds, without presenting them as independent confirmations.

### 9. Fresh cohort integrity — a concrete exclusion gap

I independently inspected the archived cohort locks and reconstructed the available flat-SMILES union.

#### 9.1 Retained and superseded structures

| Source | Incremental unique flat structures |
|---|---:|
| Inherited M3D-25 historical fingerprint reference | 36,013 |
| M3D-25 final cohort | +540 |
| M3D-25 rejected R1 beyond final and history | +31 |
| M2D-L20 calibration and test | +1,200 |
| M3D-22 superseded R1–R3 pair manifests beyond the above | +352 |
| **Verified available union before unresolved historical anchors** | **38,136** |

I verified the M2D-L20 archive against its external lock and canonicalized the structures using RDKit `2025.09.1`. The development trial has a different file digest but the same `1,200` connectivity keys and SMILES. Its alternative bundle also adds no keys.

The significant missing source is older and easy to overlook.

The inherited M3D-22 recovery in [ring3d_cohort.py:331](ring3d_cohort.py#L331) recovers the **final** `4,700` retained structures. M3D-22 also has three preserved superseded cohorts.

I compared the archived anchor signatures using precisely the packed atom-pair, topological-torsion and rounded descriptor convention used by the recovery code.

| Superseded cohort | Anchor signatures absent from final anchors |
|---|---:|
| R1 | 988 |
| R2 | 66 |
| R3 | 30 |
| **Union** | **1,022** |

These are distinct missing **anchor signatures**, not yet a proven count of additional unique molecules beyond the entire historical union.

**Required correction:** parameterize the existing anchor recovery against each superseded M3D-22 bundle and lock. Recover all historical anchor structures, verify their split seals, and add the deduplicated union. Include the already recovered M3D-23 rejected R1, all M3D-24 calibration/anchor/test structures, and both M3D-25 cohorts.

Until that recovery is complete, `38,136` is a verified lower bound for the available fingerprint reference, not the final exclusion count.

#### 9.2 Actual shard provenance

| Shards | Verified prior use |
|---|---|
| `001–003,043` | Permanent development exclusions |
| `004–042` | M3D-24 multi-site and both M3D-25 single-site cohorts |
| `020–041` | Also used in later M2D studies including L20 |
| `044–068` | M3D-22 single-site mining, including superseded runs |
| `069–124` | M3D-23 single-site mining |
| `069–092` | Also M3D-23 rejected R1 |

The correct description is **fresh structurally excluded molecules from previously scanned source shards**.

I recommend locking the entire non-development shard universe and a deterministic priority order beginning with `044–124`, followed by `004–042` if required. The archived counts give `119,431,215` records across the non-development shards. The terminal shard is partial.

Do not claim untouched PubChem shards or that every previously scanned record is spent.

#### 9.3 Additional exclusion precautions

- Compute raw and standardized parent connectivity keys, source-InChI keys, stereo-stripped canonical SMILES, and multiring Murcko scaffolds using one pinned chemistry implementation.
- Maintain global key, scaffold and fingerprint restrictions across **every split and ring cell**. The old selection helper recreates `used_ik14` and `used_mr` locally on each call while carrying only the fingerprint list globally.
- Use stereo-blind Morgan radius two, `2048` bits and strict Tanimoto `<0.40`.
- Verify the inherited historical coverage separately by identity and fingerprint availability. The old historical archive contains `125,652` M2D keys but only `16,824` historical flat SMILES across its combined sources. A claim of fingerprint separation against every historical key requires recovering the corresponding structures.
- State explicitly whether development-shard exclusion is identity/scaffold-based or also fingerprint-based. The earlier protocol used keys and multiring scaffolds for development singletons.
- Distinguish previously locked, prepared or scored structures from records encountered only in outcome-blind source scanning.
- Preserve failed and superseded selection receipts, including incomplete candidate cohorts.
- Verify actual structural components after selection. Assigning consecutive integers to rows does not by itself establish independence.

Keep `A_cal` strictly free of nonaromatic rings. The previous run retained only `60` eligible alkene pairs. I recommend a prespecified calibration ladder of `120 → 90 → 60`, without weakening chemistry or historical exclusions.

Preserve `B_test=180`, `36/cell`, `C_cal=120` and `C_test=180` as targets. Freeze any fallback ladder before scanning. For chirality, retain exact `rdCIPLabeler`, unique potential stereochemistry, genuine four-coordinate centers after hydrogen addition and coordinate-based validation on every conformer and reflected copy.

The previous mirror implementation uses the exact reflection `(-x,y,z)`. Specify that transform explicitly.

### 10. T5 — living CLR environment switching

This is a worthwhile hypothesis, but the proposed interpretation requires substantial care.

I verified the previous calibration arrays and observed:

| Calibration environment | Normal-bundle feature | Chiral Clifford feature |
|---|---|---|
| Alkene calibration | Active | Identically zero |
| Chiral calibration | Identically zero | Active |

The living ring solution assigned `84.46%` normalized channel weight to the normal bundle. The chiral solution assigned only `30.42%` to the Clifford channel.

Therefore, the previous experiment does not justify a requirement that chirality should necessarily attract a majority of the simplex weight.

There is a deeper confound. Changing from the alkene to chiral calibration environment also changes which physical features exist. A switch can be explained partly by channel availability. A static method with the same environment information may already perform well.

#### 10.1 The actual continuous experiment

Carry the entire state

$$
x=(x_0,x_{\rm global},x_{\rm metric},x_{\rm normal},x_{\rm chiral})
$$

through the ordered environment sequence. Include the regularization coordinate and conserved budget.

The existing [integrator](speak3d_physics.py#L374) initializes `x = ones` on every invocation. Calling it independently for each phase would fail to test continuous adaptation.

Require:

- Explicit `x_initial` and exact state handoff.
- No reset, artificial floor injection or temperature intervention at switches.
- Fixed environment-specific calibration kernels and fixed reference losses defined independently of the entering state.
- Equal physical integration horizons across treatments.
- Logged accepted time increments, including completion of any remainder after adaptive step halving.
- Nominal/refined agreement, budget error, minimum amplitude, conditioning and capital traces throughout each phase.
- Capital jumps caused by changing the external environment recorded separately from within-phase ascent.

The current midpoint helper halves a rejected step but does not integrate the unused remainder. Correct that before making quantitative switch-time comparisons.

Use `A₁ → C → A₂` with disjoint calibration pools if supply permits. Otherwise, reuse `A₁` explicitly as a return-to-known-environment diagnostic. Repeated measurements on the same held-out partners do not create additional independent observations.

#### 10.2 Required matched controls

| Comparator | What it tests |
|---|---|
| Previous-environment frozen state | Cost of retaining the wrong coupling allocation |
| Static uniform | Value beyond equal channel allocation |
| Static uniform with live-matched effective regularization | Channel adaptation beyond shrinkage |
| Calibration-optimized static/KTA | Competitive static geometry selection |
| Single-channel physical readout | Whether channel mixing contributes additional value |
| Restarted living CLR | Whether continuous carryover helps or harms |
| Frozen initial predictive drive | Dependence on updated geometric feedback |
| Shuffled calibration correspondence | Dependence on meaningful environmental information |

Give every arm the same current calibration examples and readout-refitting rights. A frozen prior-attractor arm should ordinarily freeze its coupling allocation while permitting the same current-environment readout fit.

Add a calibration-only availability-matched control or a future mixed-channel environment in which both target channels have nonzero variance. Otherwise restrict the interpretation to adaptation across these particular heterogeneous environments.

#### 10.3 Separate mechanistic and functional success

**T5a — mechanistic.** Require conserved budget, continuously positive amplitudes, meaningful state motion, correct directional reallocation on both switches, and convergence or recovery relative to a prespecified environment-specific reference.

**T5b — functional.** Require improved held-out molecular MSE and downstream speech over the mandatory frozen and well-regularized static comparators. Use fixed final-time and preferably integrated transient regret, since endpoint-only comparisons can conceal adaptation speed.

The compound T5 passes only if both succeed.

There is a serious ceiling risk. In the old ring cohort, `living_clr`, `static_uniform` and `static_live_lambda_matched` each had `100%` sign-based both-correct. Taring may eliminate essentially all downstream differences.

Preserve that as an honest possible null. If a living advantage is confined to molecular precision or adaptation speed, report exactly that.

### 11. Lean 4 companion — recommended theorem set

Reuse [Speak3DClosure.lean](lean/Speak3DClosure.lean) and [ScaleInvariantMultiSite.lean](lean/ScaleInvariantMultiSite.lean).

I recommend the following declarations for the proposed `Tare3DClosure.lean`.

| Proposed theorem | Exact mathematical content |
|---|---|
| `centered_clip_bounded` | For $0\le D\le U-|t|$, prove $|t+\operatorname{clipSym}(D,z)|\le U$. |
| `centered_clip_odd` | Prove $T_t(-z)+T_t(z)=2t$. |
| `tare_blind_transcript_obstruction` | Equal molecular readouts imply equal greedy transcripts and verdicts under arbitrary fixed molecule-blind tare. |
| `tare_blind_pair_zero` | Identical verdicts imply `bothCorrect = 0` and `pairDisc = 1/2`, including abstention and conflict. |
| `reflection_odd_tared_readout` | For $f(JX)=-f(X)$, derive centered antisymmetry after positive scale and symmetric clipping. |
| `threshold_bias_blocks_switch` | For an affine monotone decision score $b+ku$, $k>0$, show $|b|>k|d|$ forces identical strict signs at $\pm d$. |
| `threshold_exact_tare_restores` | For $t=-b/k$, $d>0$, prove opposite strict signs at $t\pm d$. |
| `threshold_approx_tare_margin` | If $|t+b/k|\le e$ and $d>e$, prove both signs with score margin at least $k(d-e)$. |
| `same_history_const_norm_match` | For unit constant direction $c$, prove $\|uv\|=\|u\|v\|c\|$ in unambiguous scalar/vector notation. |
| `paired_tare_increment_match` | For the same history and centered displacement, translated interventions have identical scalar increments relative to their respective tares. |
| `switched_clr_phase_ascent` | With fixed environment and positive mobility, derive conserved budget and strict capital ascent whenever drives differ. |
| `switched_clr_positive_floor` | Reuse the floored-capital lower bound independently in each phase and propagate positive initial state across a finite switch sequence. |
| `directional_drive_melting_bound` | Given $m_i\ge m_*>0$ and $c_i-\mu\ge\delta>0$ on an interval, prove $x_i(T)-x_i(0)\ge m_*\delta T$. |

The approximate-tare theorem is especially valuable because it connects finite calibration resolution to a necessary molecular clearance margin.

For CLR, the existing mathematics already gives

$$
\dot F=\sum_i a_i m_i(c_i-\mu)^2.
$$

Nonuniform drives with positive mobilities imply strict capital ascent within a fixed environment.

For a particular channel,

$$
\dot x_i=m_i(c_i-\mu).
$$

Positive mobility alone permits `c_i=μ` and hence zero velocity forever. It does not guarantee recovery, dominance or finite-time switching. The directional drive gap is essential.

For the implemented Bessel mobility, prove positivity from the actual positive-domain properties of the ratio, or keep those properties as explicit premises with a separate analytic bridge. Do not silently assume the desired conclusion.

None of these theorems establishes an affine threshold inside a real language model, numerical GPU equivalence, global convergence of the implemented switching process or downstream capability.

### 12. Compute scope and execution recommendation

**Keep M3D-26 dual-7B.**

The immediate research question concerns calibration, direction, amplitude and adaptation. Adding larger recipients introduces a new scale variable, different atlas geometries, additional eligibility decisions and uncertain hardware availability.

The previous L4 executions took `2,657.5 s + 1,993.4 s = 77.5 minutes` before the proposed expanded prompt and depth matrix. I would not preregister `60–75 minutes` as guaranteed for M3D-26.

The best compute savings are:

- Batch scalar-grid probes as heterogeneous doses in the existing 60-row production helper.
- Reuse deterministic generated outputs for verified scalar reassignments.
- Generate `tare_only` and true unpatched baselines once per configuration.
- Restrict the full routing-by-offset matrix to the locked mechanistic prompts.
- Run T4 depth screening before molecular evaluation.
- Run the full CLR comparison on CPU, with a fixed speech subset of mandatory comparators and checkpoints.
- Budget a hardware-contingent extension only after closing the dual-7B study.

Reserve 13B/14B for a separate prospective replication with its own compute and multiplicity plan.

### 13. Recommended custody sequence

1. **Commit 1a** — Lock the new prompt inventory, gains, parser, tare search, fallback, depth selection, amplitude controls, inference rules, cohort supply ladder and formal statements.
2. **Molecule-blind screen** — Archive complete production-decoder traces, centers, failed calibrations, routing comparisons and depth eligibility.
3. **Commit 1b** — Freeze the resulting eligibility ledger and formal companion without adjusting the original decision rules.
4. **Outcome-blind cohort preparation** — Complete historical exclusion recovery, seal cohorts, fit calibration-only readouts, export label-free test-dose bundles and certify the live trajectory.
5. **Bounded pre-run review** — One full scientific review and one verification of corrections.
6. **Commit 2** — Clean execution lock followed by the full planned GPU evaluation.
7. **Commit 3** — Independent transcript rescoring, statistical recomputation, trajectory checks and publication of every success, failure and unavailable gate.

### Technical Details & Receipts

**Repository inspected:** `platonic-manifolds` at `e8432b0fc0cf4f9721aed7436f0b64c7fa7b19a5`.

**M3D-25 results commit:** `62f4b19f6f0dcc0b3362e096468feef3d5ae3c22`.

Primary sources reviewed include the [results report](SPEAK3D_RESULTS.md), [independent post-run audit](SPEAK3D_REVIEW_POST.md), [confirmatory protocol](SPEAK3D_PROTOCOL.md), [amendment](SPEAK3D_AMENDMENT_V1.md), [prompt inventory](speak3d_prompts.py), [parser](speak3d_parser.py), [cohort miner](speak3d_cohort.py), [physics implementation](speak3d_physics.py) and [analysis implementation](speak3d_analyze.py).

Independently checked artifact digests:

| Artifact | SHA-256 |
|---|---|
| M3D-25 cohort bundle | `1b4e500c14911adcfdaae68d2c58eed7407e4974e6b4ec0ae4f2491f98d4f4e3` |
| M3D-25 dose bundle | `2ae539a8ec3c04127e5c66efa703bda24a0495737174bffb93d5ed0f54242c86` |
| Qwen transcripts | `a2cb9839646b1c155a328761b82cdb9e06f8864ace4ea4b5e011ef4050b4db76` |
| OLMo-2 transcripts | `a7a72c0810ab2b2afea272e71fbb553d66e6dfa3aaa2ac18c6e54991942fb801` |
| M2D-L20 cohort | `a6077a2fbb033a6f234397913795dc42a90969f6c2da77043c532bfc9835d180` |

This review was strictly read-only. No files or Git state were modified, no new GPU evaluations or molecular mining runs were performed, and no new Lean declarations were compiled. Historical anchor reconstruction remains a required preparation step.

**Final recommendation — PROCEED WITH CORRECTIONS.** The strongest prospective result would establish that a fixed, molecule-blind calibration procedure reliably restores communication across fresh molecular structures and predeclared wording, while preserving exact blind-control obstructions and surviving deliberate perturbations of the decoder boundary. The living switching experiment should retain its own independent opportunity to succeed or fail.
