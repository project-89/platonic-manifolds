# M3D-27 (`joint3d01`) — Stage-1 Independent Co-Design (Verbatim Normalized Record)

- **Reviewer:** `codex / gpt-6.3-astra` (`reasoningEffort: "xhigh"`), read-only Stage-1 Co-Design prior to Commit-1a.
- **Status:** Normalized verbatim record (absolute workstation path prefixes replaced with repo-relative paths; zero edits to analytical content).

---

## Story emerging from the data

The most promising result is that different aspects of a molecule appear to have separate channels through which they can reach a language model. One model already combines those channels remarkably well. The other understands the spatial relationship reliably but struggles with the chemical descriptions. We should now test whether that separation survives genuine molecular variation, unfamiliar wording, and deliberate interference.

The prompt-calibration result is equally interesting. A model can receive surprisingly accurate molecular information and still habitually choose the wrong word. Moving its starting point can restore communication. The next study should distinguish whether that improvement comes from correcting the starting point, correcting the shape of the calibration geometry, or both.

The living-lattice question needs one important correction. I replayed the previous experiment and found that supposedly irrelevant channels **did affect its numerical predictions**, although almost none of those changes reached the verbal answers. The new study should deliberately measure interference and then test whether adaptation removes it.

My recommendation is to proceed with all three tracks under one preregistration, while keeping their scientific verdicts independent. The joint language experiment, the prompt-calibration experiment, and the adaptive-physics experiment can each succeed or fail on their own merits.

# Technical Details & Receipts

**Proposed study:** `M3D-27 / joint3d01`
**Evidence tier:** `HYPOTHESIS` until execution and independent audit.
**Reconnaissance:** `PRELIMINARY / EXPLORATORY`.

## 1. Five corrections before locking

### 1.1 The synthetic swap result is mathematically redundant

In the [probe’s joint scorer](probe_2d3d_frontiers.py), all eight vertices of the binary cube are evaluated. Negating one coordinate permutes that same cube, and the scorer continues comparing against the original labels.

Consequently, for any deterministic classifier on the complete balanced cube,

$$A_j^{\mathrm{swap}(i)}=\begin{cases}1-A_j & i=j,\\ A_j & i\ne j.\end{cases}$$

I verified this identity against **all 72 reported model × order × swap × output-bit comparisons**.

The perfect OLMo-2 identity matrix therefore follows automatically from its perfect joint classification. It provides no additional independent evidence of surgical control.

**Fix:** Measure paired prediction changes and continuous score changes at fixed real molecular inputs, with varying signal magnitudes. Retain synthetic swaps as implementation checks.

### 1.2 The reported angles describe mean directions

The [angle calculation](probe_2d3d_frontiers.py) measures rank-one mean post-header directions. It does not establish orthogonality of the complete local calibration fields.

Also, high-dimensional unrelated directions commonly have large angles. Compare against matched random directions and examine local cross-talk before making a substantive geometric claim.

Qwen's chemistry accuracy was `84.375%` under `stack_add` and `65.625%` under `stack_cr_ortho`. The latter is the relevant comparator for its surgical result.

### 1.3 The benzene panel has already been used

The provenance is unambiguous.

- `experiments/molecular_2d_cross_generalization/prepare.py:326` created `fresh_pairs.json`.
- `experiments/molecular_2d_free_gen/prepare.py:372` explicitly reused the L16 panel.
- `experiments/molecular_3d_reconstructed/probe_2d3d_prep.py:84` selected its calibration and evaluation rows from that same file.
- L14 used the earlier L8/L9 lineage.

**Mine fresh PubChem pairs for both calibration and evaluation.** Exclude all 900 L16 pairs.

A second detail matters for reproducibility. `experiments/molecular_2d_broader_scaffolds/prepare.py:157` already returns square-root fingerprint counts. The reconnaissance preparation applies another square root, producing fourth-root counts. Preserve that exact implementation for the replication arm. Record the conventional single-square-root kernel as a separate CPU diagnostic.

### 1.4 The previous parity explanation is approximate on the actual cohort

I recomputed the archived `C_cal` kernels using the original `build_channel_kernel_pair` and replayed `predict_cavity_readout` on the archived switching states.

| Calibration channel | $\max |K y|$ |
|---|---:|
| `Global_Spec3D` | 0.643305 |
| `Metric3D_2D_Ratio` | 0.398873 |
| `NormalBundle_Resolvent` | 0 |
| `Chiral3D_Clifford` | 256.570226 |

`experiments/molecular_3d_reconstructed/tare3d_cohort.py:133` embeds the two partners independently. The exact mirror is a separate diagnostic.

Holding the chiral coupling and ridge term fixed, I zeroed the other three channel contributions without renormalization.

| Phase-2 arm | Original MSE | Chiral-only MSE | RMS prediction change | Sign changes |
|---|---:|---:|---:|---:|
| Previous frozen | 0.244093 | 0.242058 | 0.049470 | 0/360 |
| Living | 0.249174 | 0.248198 | 0.031426 | 1/360 |

The original measurements reproduce. The exact cancellation theorem remains valid under exact mirror symmetry, but the independent-conformer experiment has small residual interference.

### 1.5 Complete cis/trans calibration pairs would recreate a cancellation

For any stereo-blind 2D kernel, the two members of an identical-connectivity cis/trans pair have identical kernel columns. With complete balanced pairs and opposite stereo labels,

$$K_{\mathrm{pol}}y_{\mathrm{stereo}} = K_{\mathrm{chem}}y_{\mathrm{stereo}} = 0.$$

This holds regardless of all three channels being reflection-even.

Furthermore, the previous paired-contrast loss assumes opposite labels within every pair. Polarity and core composition are identical within a cis/trans pair, making that objective inappropriate for those phases.

**Fix both problems with singleton calibration and paired evaluation.** This is the most important change in the proposed design.

---

## 2. Four confirmatory hypotheses

I recommend the following Holm-4 family, one-sided familywise $\alpha=0.05$.

| Gate | Confirmatory claim | Required population |
|---|---|---|
| **J1** | Independent single-axis calibrations support accurate, selective joint molecular communication | Both 7B recipients |
| **J2** | The original equilateral 2D tare replicates on untouched molecular scaffolds | OLMo-2 |
| **J3** | Affine calibration recovers Qwen's missing third class and improves molecular generation | Qwen |
| **J4** | Continuous living switching improves molecular precision and downstream joint communication over matched frozen controls | Both switched phases, both recipients |

Use intersection-union testing within each gate. Set its composite $p$-value to the maximum required constituent $p$-value. Any failed deterministic requirement or unavailable mandatory endpoint sets $p_J=1$.

Archive the literal CIP scale boundary and digit-free puckering screen separately. Neither requires another sweep here.

## 3. Track A — Real 2D+3D composition

### 3.1 Cohort

Use `experiments/molecular_3d_reconstructed/ring3d_cohort.py:807`, requiring a unique eligible saturated 5/6-membered ring, exactly two assigned addressed substituent sites, no competing stereo tuple and two independent PubChem cis/trans records for evaluation.

Define the three reference labels before mining.

| Axis | Negative | Positive |
|---|---|---|
| P | TPSA $\le 40\;\text{Å}^2$ | TPSA $\ge 55\;\text{Å}^2$ |
| C | All-carbon addressed ring | Addressed ring containing N or O |
| S | Cis | Trans |

Exclude intermediate TPSA values. Treat P as a **polar surface area proxy**. Report LogP separately and avoid equating this target with measured solubility.

My historical feasibility check found only seven high-TPSA carbocycle pairs among the prior 180 ring pairs when requiring stricter joint TPSA/LogP criteria; TPSA alone yielded 22 high-TPSA carbocycle pairs, while TPSA $\ge 55$ and LogP $\le 1.5$ yielded five. Among multiring carbocycles, the corresponding counts were 16 and one. This favors a single prespecified polarity target.

**Proposed allocation**

- Calibration: 16 independently scaffolded singleton molecules per P×C×S cell, 128 total. Select one stereoisomer per connectivity, balancing S by design.
- Evaluation: 24 independently scaffolded cis/trans pairs per P×C cell, 96 pairs or 192 molecules.
- Outcome-blind supply fallback: 12 calibration singletons per cell and 18 evaluation pairs per P×C cell. Below that, mark unavailable.
- Equalize ring size, attachment distance and heavy-atom bands across P×C using deterministic stratified matching. Report residual imbalance.
- Generate four independently seeded converged conformers per molecule. No admission based on prediction, normal-bundle margin, or puckering amplitude.

Extend `experiments/molecular_3d_reconstructed/tare3d_exclusions.py:349` with every M3D-26 split, superseded cohorts, both new tracks and the complete historical benzene panels. Enforce standardized connectivity, flat SMILES, nonempty multiring Murcko scaffold and historical stereo-blind ECFP4 separation `<0.40` wherever historical fingerprints are available.

The inherited multiring rule exempts simple single-ring Murcko keys. Require nonempty multiring scaffolds for a literal scaffold-disjoint claim. If supply fails, report that limitation without silently relaxing the rule.

### 3.2 Text calibration

Keep the pinned BF16 Qwen cut 21 and OLMo-2 cut 24. Freeze $\tau=10$, restoration cap 4, post-header-only routing, and joint FC gain 0.75.

Use one independently calibrated sign contrast per axis. All generic continuation clauses must be compatible with both signs. Use equal continuation token sequences across neutral and signed contexts. Check token boundaries separately on both tokenizers. Exclude calibration label words and discriminative phrase overlaps from the held-out paraphrase templates. Archive full token IDs.

Keep polarity sign and prompt inventory fixed even if Qwen performs poorly. Its calibration-conflict explanation remains a hypothesis.

### 3.3 Geometry and joint scoring

Measure:

1. All six mean-direction principal angles before orthogonalization.
2. Rank-3 local contrast subspaces per axis using calibration-only SVD, with numerical rank recorded.
3. Local absolute cosine and Gram eigenvalues over the actual unmodified held-out token histories.
4. Matched random-direction reference distributions.

Use symmetric Löwdin transport as the primary fixed geometry,

$$Q = V_n (V_n^\top V_n)^{-1/2},$$

followed by restoration of original column norms and the existing clause-routing gates. Log every eigenvalue floor activation. Compare `stack_add`, `stack_cr`, `stack_ortho`, and `stack_cr_ortho` on synthetic inputs.

Run all six clause permutations on synthetic archetypes. On real molecules, assign a balanced primary order and its reverse by scaffold hash. Include a second locked lexical paraphrase family.

Score each joint candidate by the original length-normalized change in log likelihood,

$$s_c(u) = \overline{\log p_u(c)} - \overline{\log p_0(c)}.$$

Also archive raw likelihood winners. The primary quantity is steering-induced preference, distinct from raw generative accuracy.

### 3.4 J1 adjudication

Use the three calibrated molecular outputs as continuous doses. Never construct primary doses from test labels.

For each real molecule compute the base prediction and each one-coordinate negation, keeping everything else unchanged. Define

$$M_{ij} = \Pr[\hat y_j(u^{\mathrm{flip}\,i}) \ne \hat y_j(u)].$$

Require in **each recipient**:

- Synthetic joint accuracy $\ge 85\%$.
- Real exact-eight accuracy $> 65\%$.
- Real pair both-correct $> 50\%$.
- Each real marginal trait accuracy $> 75\%$.
- Every diagonal $M_{ii} \ge 0.75$, every off-diagonal $M_{ij} \le 0.10$.
- Positive paired improvement over molecule-reassigned doses.
- Positive real joint accuracy advantage over the unpatched constant-answer baseline in every clause-order stratum.

Also report the continuous marginal score changes and whether each intervention reaches the intended counterfactual label. Treat the angle targets as geometric diagnostics. Functional selectivity is established by interventions.

### 3.5 Optional 3D vector tare

Include a small molecule-blind feasibility screen only. Use 27 centers from $\{-0.5, 0, 0.5\}^3$, fixed gain 0.85, and eight synthetic corners. Lock one prompt with a short structured but freely generated answer and a strict three-field parser.

Qualification requires 8/8 unambiguous correct corners and the same result on the two fixed gain perturbations 0.75 and 0.95. Select minimum center norm with lexicographic ties. Otherwise record `UNAVAILABLE`.

---

## 4. Track B — Affine simplex taring

Mine fresh Br/Cl/F pairs across `ortho–meta`, `ortho–para`, and `meta–para`. Use 30 calibration pairs and 20 evaluation pairs per halogen × contrast cell, giving 270 calibration pairs and 180 evaluation pairs. Preserve the original calibration-only top-128 spectral extension, paired-difference ridge $\lambda=0.05$, and unit-circle normalization.

### 4.1 Two exact calibration maps

Let $Y \in \mathbb{R}^{3\times 2}$ contain the canonical equilateral vertices and $H_m \in \mathbb{R}^{3\times D}$ the centered hidden calibration triangle at token $m$.

- **Equilateral reference:** $F_m^{\mathrm{eq}} = r_m B_m$, using the existing Procrustes-oriented PCA basis.
- **Affine barycentric map:** $F_m^{\mathrm{aff}} = H_m^\top Y(Y^\top Y)^{-1} = \frac{2}{3} H_m^\top Y$, giving exact interpolation $F_m^{\mathrm{aff}} Y^\top = H_m^\top$.

Use the same neutral keys, routing, temperature and restoration cap for both. Record triangle singular values, condition number, vertex norms and local displacement energies. Include a same-history displacement-norm-matched affine diagnostic to distinguish directional improvement from larger effective patches.

### 4.2 Commit-1a selection

Keep `gen_term_direct` primary. Preserve `gen_spatial_open` as a prespecified exploratory boundary. For each map and recipient:

- Evaluate a $17 \times 17$ grid over $[-2, 2]^2$, plus the original $[-1.5, 1.5]^2$ grid to preserve exact historical coordinates.
- Fix primary $\alpha = 0.75$.
- Restrict centers to $\|t\|_\infty \le 1.1875$, leaving room for synthetic displacement and perturbation.
- Rank candidates by minimum maximum distance to the three observed class regions.
- Evaluate the best eight candidates on all three exact synthetic vertices.
- Require 3/3 correct at the center and at each of the four coordinate perturbations $\pm 0.0625 e_i$.
- Select the smallest-norm qualifying center, then lexicographic order.

### 4.3 J2 and J3

- **J2 — OLMo-2 exact replication:** Preserve the original equilateral tare $(0.5625, -0.1875)$ at gain 0.75 regardless of the new screen. Require: Exact3 $> 85\%$, Both-correct $> 75\%$, each class recall $> 75\%$, paired superiority over untared 0.75, untared 1.00, tare-only, and true partner exchange, and reversed both-correct under partner exchange $> 75\%$.
- **J3 — Qwen affine rescue:** Require affine qualification, Exact3 $> 75\%$, meta recall $> 65\%$, both-correct $> 60\%$, and paired superiority over untared affine and equally screened equilateral calibration. If equilateral fails qualification, use its prespecified highest synthetic-hit center as the comparator and disclose the qualification difference.

Use literal partner exchange as the primary causal control (adding contrast-conditioned calibration swap as a replication diagnostic).

---

## 5. Track C — Interfering living coupling dynamics

### 5.1 Exact proposed physical kernels

Use a fixed calibration cohort across all phases. Only the externally supplied calibration target changes.

- **Polarity kernel:** Stereo-blind heavy-atom graph with bond-order Laplacian $L$ and pinned elemental electronegativity table $\chi$: $q = (I + L)^{-1} L \chi$, $\phi_P = (\|q\|_1, \|q\|_2^2, \|q\|_\infty, q^\top e^{-L/4} q, q^\top e^{-L} q, N^{-1}\|q\|_1)$. Exclude TPSA, LogP, descriptor arrays, donor/acceptor labels and target thresholds from feature extraction.
- **Ring-composition kernel:** On the unique addressed cycle with Laplacian $L_R$ and $z_i = Z_i / 6$: $\phi_C = (\bar z, \overline{z^2}, |R|^{-1} z^\top e^{-L_R/4} z, |R|^{-1} z^\top e^{-L_R} z)$. Include an elementary ring-atom inventory rule as a transparent ceiling control.
- Calibration-only column standardization (dropping constant columns), followed by $K_a(x,x') = \exp(-\|\phi_a(x)-\phi_a(x')\|^2 / (2\,\mathrm{median}_{i<j} d_{ij}^2))$ with positive bandwidth floor.
- **Stereo kernel:** Reuse `NormalBundle_Resolvent` averaged over 4 conformers, $K_S = s s^\top / \mathrm{RMS}_{\mathrm{cal}}(s)^2$.

### 5.2 Living law

Grouped deleted-component PRESS with positive Bessel mobility, fixed ridge $\lambda = 0.05$ for all arms, $x_a > 0$, $\sum_a x_a = 3$, $w_a = x_a / 3$, $K(x) = \sum_a w_a K_a$, $A = K(x) + 0.05 I$, intercept-residualized inverse $P$, $F = -\frac{1}{2}\log((L + 10^{-4}L_{\mathrm{ref}})/L_{\mathrm{ref}}) + \frac{0.02}{3}\sum_a \log x_a$, $c_a = 3 \partial_{x_a} F$, $m_a = x_a I_1(x_a)/I_0(x_a)$, $\mu = (\sum_a m_a c_a)/(\sum_a m_a)$, $\dot x_a = m_a(c_a - \mu)$.

### 5.3 Sequential protocol & Mandatory controls

Phases: 1 = Polarity (entering uniform), 2 = Ring composition (entering phase-1 endpoint), 3 = Cis/trans (entering phase-2 endpoint). $T=128$, 256 nominal / 512 refined midpoint steps, checkpoints $0, 2, 4, 8, 16, 32, 64, 128$.

Mandatory controls: `static_uniform`, `prev_env_frozen`, `kta_static`, `shuffled_clr` (primary uses true calibration labels in final readout to isolate plasticity; also report fully shuffled readout), `direct_single_channel`, `restarted_clr`, `shadow_initial_gradient`. One common calibration-derived scale per trait fixed from uniform reference.

### 5.4 J4 gates

- **J4a (Mechanism):** Exact state handoff, positive amplitudes, budget error $< 10^{-8}$, refined disagreement $< 10^{-2}$, positive within-phase capital change, target channel weight rises $\ge 0.05$, $\|K_T - K_0\|_F / \|K_0\|_F > 0.01$, calibration-only wrong-channel deletion RMS prediction change $\ge 0.01$.
- **J4b (CPU capability):** On each switched phase, lower raw held-out component MSE than `prev_env_frozen`, `static_uniform`, `kta_static`, and `shuffled_clr` (positive mean reduction and significant componentwise win probability).
- **J4c (Joint communication):** Significant paired improvement in joint pair both-correct against `prev_env_frozen` and `static_uniform` on both recipients (holding phase-1 coordinate common for switching comparisons).

---

## 6. Inference and leakage seals

- Independent unit: one scaffold component (including both stereo partners and all template repetitions).
- Absolute gates: one-sided bounded-mean Bernoulli-KL tests; paired binary gates: exact discordant-component binomial tests; CPU precision: exact one-sided component win test (tolerance $10^{-12}$) + positive mean improvement.
- Correspondence: 9,999 deterministic label/dose reassignments within nuisance strata + 4 physical GPU replay checks.
- Multiplicity: Holm-4 ($\alpha = 0.05$); unavailable endpoints set $p_J = 1$.
- Do NOT feed `Blind_2D` (which concatenates `desc_15d`) into the polarity cavity.

## 7. Lean 4 first (`Joint3DClosure.lean`)

1. `regular_simplex_affine_tare_interpolation`
2. `lowdin_permutation_and_distortion`
3. `switched_ridge_interference_exact`
Reuse `Tare3DClosure.lean` phase-ascent theorem; require `-DwarningAsError=true`, `0 sorry`, printed axiom dependencies.

## 8. Execution architecture and runtime

- **Commit-1a:** Screen protocol, production inference engine, neutral atlas inventory, parsers, synthetic calibration, deterministic selection (~6 min target).
- **Commit-2:** Screen receipt hashes, Lean closures, fresh cohorts, exclusion manifest, calibration-only doses, complete analysis/inference scripts, bounded R1/R2 review (~19 min target).
- **Commit-3:** Immutable raw results, independent post-run recomputation, verdicts, negative custody and report (CPU).
- Use cached late-layer execution (`speak3d_gpu.py:189`) and benchmark synthetic batches in Commit-1a before locking Commit-2 workload.

**Stage-1 recommendation — GO with the corrections above.**
