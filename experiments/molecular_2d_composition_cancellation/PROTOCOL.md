# M2D-L13 Protocol · Composition-Cancelled Rotation, Early-Layer Steering, Clause-Local Gauge, and Topological Ring Geometry

**Evidence status target:** `PRELIMINARY / EXPLORATORY` (confirmatory within this locked study; zero neural networks on the molecular or ZeroNN language sides; strictly scaffold-disjoint and connectivity-key-disjoint `L8` → `L9` evaluation).

## 1. Scientific Motivation & Hypotheses Under Test

`M2D-L11` and `M2D-L12` exposed four sharp mechanistic bottlenecks on our mass-matched 2D positional-isomer benchmark (`ortho` / `meta` / `para`, exact formula & mass match `< 2.3e-13 Da`, zero spelling confounds):

1. **Composition interference hypothesis (LLM alignment & live steering):** In `M2D-L11`, `Qwen2.5-7B` linked *ortho/meta/para* to unfamiliar descriptions at three-quarters depth (`last_L21`: `70.00%` centered `L10`, rank `1/6`) and its *own* clean `oracle_familiar` vector at quarter depth (`cut7`) causally steered unfamiliar continuations at `75.00%` (`83.33%` familiar). Yet the rotated molecular vector scored near chance (`49.69%` unfamiliar, `49.67%` familiar) at `cut7`. Inspection of the `L8` reference prompts shows ~80% of tokens recite whole-molecule composition (`"This compound has 29 carbon atoms, 27 hydrogen atoms... It has 7 rings and 4 rotatable bonds."`), and `32D` whole-molecule PCA retains only `24.4%` of the `512D` molecular variance.
2. **Mention-order vs. clause-order invariance in pure-physics ZeroNN (`B1`):** In `M2D-L12`, sequential non-Abelian gauge transport broke the bag-of-words tie forward (`76.0%–90.9%` paired) but flipped symmetrically under reversed clauses (`"absent from B and present at A"`), exposing global mention-order dependence rather than clause-order-invariant local role binding.
3. **Morgan fingerprint ring distortion (`B4`):** In `M2D-L12`, the `512D` Morgan ECFP4/6 molecular manifold placed *meta* and *para* closest (`0.324`) with *ortho* as an outlier (`0.544 / 0.492`), failing the 1D ring metric `d(ortho, para) > max(d(ortho, meta), d(meta, para))`.
4. **Composition-cancelled transfer into pure-physics ZeroNN (`B2`):** Whether cancelling composition and/or using a true 2D topological/effective-resistance ring-metric molecular manifold improves zero-shot unfamiliar-wording transfer into our real pure-physics ZeroNN language manifolds.

## 2. Locked Splits & Strict Leakage Prevention

* **Calibration & anchor split (`L8`, strictly zero `L9` overlap):**
  * `4,095` `L8` single-scaffold reference molecules (`455` per `{F, Cl, Br} × {ortho, meta, para}` cell) from `results/molecular_2d_positions/panel/`.
  * `960` `L8` within-scaffold partner isomer pairs (`192` calibration + `768` test in `L8`, `1,920` molecules) from `results/molecular_2d_positions/panel/`.
  * **Strict separation for `B1-v2`:** `B1-v2` evaluates on `L8`'s `768` test pairs and calibrates strictly on `L8`'s `4,095` single references (never touching any `L8` pair during calibration).
* **Held-out evaluation split (`L9` & `L10`, strictly untouched during all calibration/fitting):**
  * `900` fresh `L9` within-scaffold positional-isomer pairs (`100` per `{2-3, 2-4, 3-4} × {F, Cl, Br}` cell) from `results/molecular_2d_wording/panel/`.
  * All `5,955` molecular scaffolds (`4,095 + 960 + 900`) and all `7,815` connectivity keys (`4,095 + 1,920 + 1,800`) are verified strictly pairwise disjoint before any fit or inference.
  * Unfamiliar wording sets (`L9` 8 primary triplets + `example`, `L10` 15 fresh triplets, and steering continuations `unfamiliar_primary` / `unfamiliar_alt`) never enter any calibration fit and pass strict word-boundary + digit absence checks (`\b(ortho|meta|para)\b` and digits forbidden).
* **Pinned models & atlases:**
  * `M2D-L13A` (GPU): Pinned BF16 `Qwen2.5-7B` (`d149729398`, primary) and `Qwen2.5-1.5B` (`8faed761d4`, scale companion), exact SHA-256 verified safetensors shards.
  * `M2D-L13B` (CPU, `0` NNs / `0` SGD / `0` LLM weights): Manifest-verified `100M` `crosswidth_20261216/text/` Coherence Capital + `O(128)` Procrustes gauge atlases (`100a_chemistry`, `100b_chemistry`, `100a_general`, `100b_general`) built in `M2D-L12`, plus `atlas_v2_1b_multidomain/atlas_manifold_v2.npz` and exact historical `L9` SVD / `L4` weighted-count baselines.

## 3. Part 1 · `M2D-L13A`: Composition-Cancellation Ladder in Frozen LLM Inner Layers

### 3.1 Five Closed-Form Calibration Arms (Zero NNs, Zero Test Access)

All arms map strictly from `L8` molecular coordinates into frozen LLM hidden states (evaluated on `L9` at **primary alignment layer `last_L21`** + diagnostic `last_L14`, and **primary steering cut `cut7`** + diagnostic `cut14`):

1. **`baseline_full_prose_32d`** *(exact `M2D-L11` reproduction control)*: `4,095` `L8` refs (`32D` PCA) → `4,095` reordered full 3-sentence prose (`32D` PCA) via orthogonal Procrustes `Q ∈ O(32)`.
1b. **`matched_full_prose_whitened`** *(matched molecular-whitening control for Arm 2)*: Exact unmodified `4,095` reordered full 3-sentence prose (`32D` PCA), paired with the **identical** regularized whitened `512D` molecular coordinates (`λ_x = 1e-2`) and rectangular Procrustes `Q ∈ R^{512 × 32}` used by Arm 2. Isolates language-side recipe subtraction from molecular-side widening/whitening.
2. **`recipe_subtracted_prose`** *(high-rank contextual composition cancellation)*: For every `L8` ref `i ∈ {1..4095}`, extract both `h_full[i]` (reordered 3-sentence prose) and `h_recipe[i]` (Sentences 2–3 alone: carbon/hydrogen/heteroatom/ring/rotatable-bond counts, zero position word). Center `h_recipe_c = h_recipe - mean(h_recipe)`, take its top `32` PCs strictly on `L8`, solve regularized linear projection (`λ = 1e-2`) of `(h_full - mean(h_full))` onto those `32` recipe PCs, and form the native-mean-preserving residual `h_resid = h_full - h_hat_recipe`. Map full `512D` `ref_live` (with fixed regularization whitening `Σ_X^{-1/2}` at `λ_x = 1e-2` selected strictly on `L8`) into the `32D` principal subspace of `h_resid` via closed-form rectangular orthogonal Procrustes `Q ∈ R^{512 × 32}` (`Q^T Q = I_32`). Preserves `4,095` distinct contextual LLM states without collapsing target text to 3 strings.
3. **`stripped_pos_prose_9`** *(language-side recipe stripped, rank-8 `{F, Cl, Br} × {ortho, meta, para}`)*: Strip Sentences 2–3 completely (`"The {element} atom is {pos} to the other substituent on a benzene ring."`, plus `STEERING_SUFFIX` for steering). Target hidden states span an exact `8D` centered subspace (`basis_8`, mean `mu_9`, radius `r_9`). Map whitened `512D` `L8` `ref_live` into `basis_8` via closed-form rectangular orthogonal Procrustes `Q ∈ R^{512 × 8}` (`Q^T Q = I_8`).
4. **`stripped_pos_only_3`** *(clean rank-2 familiar position plane)*: Target hidden states are the 3 familiar position prompts (`"The halogen is present at the {ortho/meta/para} position."`, plus `STEERING_SUFFIX` for steering — identical to `oracle_familiar`'s 3 prompts in `M2D-L11`), spanning an exact `2D` plane (`basis_2`, mean `mu_3`, radius `r_3`). Map whitened `512D` `L8` `ref_live` into `basis_2` via closed-form rectangular orthogonal Procrustes `Q ∈ R^{512 × 2}` (`Q^T Q = I_2`).
   * *Explicit epistemic disclosure:* Because `basis_2` has rank 2, `stripped_pos_only_3` and `pair_diff_l8_960` act as **pure-geometry bridges onto the LLM's familiar `ortho/meta/para` subspace**, testing end-to-end zero-text transfer through that channel rather than high-rank contextual alignment (which is tested separately by `recipe_subtracted_prose`).
5. **`pair_diff_l8_960`** *(exact within-scaffold composition cancellation on `960` `L8` partner pairs)*: Uses **only** the `960` `L8` partner-isomer differences `ΔX_L8 = X_0 - X_1 ∈ R^{960 × 512}` (where scaffold, formula, and exact mass cancel identically, `Δmass = 0.0 Da`) paired with `ΔY_L8 = Y_3[pos_0] - Y_3[pos_1] ∈ R^{960 × 2}` via regularized closed-form ridge/orthogonal map `M_diff = (ΔX^T ΔX / n + λ_d I)^{-1} (ΔX^T ΔY / n)` (`λ_d = 5e-2`, fixed from `L8`-only calibration check; plus pure unregularized rectangular Procrustes `Q_diff ∈ R^{512 × 2}` diagnostic). Evaluated at test time on:
   * **(a) Single unseen `L9` molecules** (`x_i - μ_L8`, **zero partner access at test time**, used for both `L21` alignment and `cut7` blank-prompt live steering), and
   * **(b) Unseen `L9` pair differences** (`Δx = x_0 - x_1`, alignment upper bound).

### 3.2 Readouts, Matched Controls, and Parity Requirements

* **Alignment readout (`L21` primary, `L14` diag):**
  * **Primary (`native_cos`):** Score each single query's predicted direction in native `R^D` (`d_hat = unit(u_hat @ basis_y.T)`) directly against unit-normalized candidate sentences `unit(h_A) - unit(h_B)`. Strictly single-sentence (no triplet mean peeking) and free of template-offset norm distortion.
  * **Secondary (`proj_hist`):** Exact `M2D-L11` projected-coordinate readout divided by the full centered probe norm `||h_probe - mu_y||` for direct apples-to-apples continuity.
* **Causal steering readout (`cut7` primary, `cut14` diag):**
  * Exact `M2D-L11` `NEUTRAL_PREFIX` (`"A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry: the two substituents sit on"`), patching the final prefix token after block `cut`, with mandatory parity checks (`noop = 0.0`, `prefix = 0.0`, `before = 0.0`, `head = 0.0`, `zero_change > 0`) before any scoring.
  * Decode predicted 2D/8D/32D direction onto the exact target shell `(mu_y, basis_y, r_y)` matching `oracle_familiar`.
  * Primary endpoint: **prior-calibrated mean log-probability per token** (`lp(patched) - lp(unpatched)`) on `unfamiliar_primary` (and secondary `unfamiliar_alt` + `familiar_control` positive check), reporting both **individual** and **paired assignment** accuracies and whole-pair stratified bootstrap 95% CIs (`9,999` draws).
* **Matched controls (applied to primary arms in both alignment and steering):**
  * `fixed_query` (query-only freezing: live calibration fit evaluated on `512D` static-edge queries, matching `M2D-L11/L9` sensitivity convention) AND `static_full` (end-to-end static `dK/dt = 0` calibration AND evaluation on `ref_fixed` / `l8p_fixed` → `q_fixed`),
  * `topo_live` & `topo_static_full` (new pure-physics 2D topological + resistance-distance Coherence Capital manifold: living `CLR` vs end-to-end static),
  * `desc_15d` (standardized 15D RDKit descriptors),
  * `shuffle` (`999` within-element permutations for alignment; `4` within-element shuffles or random pair-sign flips for steering),
  * `swap` (exact contrast-specific label swap `2↔3`, `2↔4`, `3↔4` in calibration — must reverse below `50%`).

### 3.3 Pre-Registered `M2D-L13A` Gates (`Qwen2.5-7B` Primary)

Every gate enforces **BOTH individual AND paired assignment** endpoints, **all three contrasts (`2-3`, `2-4`, `3-4`) > `50%`**, beating `baseline_full_prose_32d`, `shuffle`, and `desc_15d`, and reversing strictly `< 50%` under `swap`. Additionally, `recipe_subtracted_prose` (`Gate A1` and `Gate C1`) must beat **`matched_full_prose_whitened`** (isolating language-side composition cancellation from molecular whitening):

* **Gate A1 (`L21` High-Rank Contextual Alignment — `recipe_subtracted_prose`):** On `L9` 8 unfamiliar wording sets (`native_cos`), individual & paired 95% CI lower bounds > `50%`, all 3 contrasts > `50%`, beats `baseline_full_prose_32d` AND `matched_full_prose_whitened` (CI > 0), beats `shuffle` (`p_perm ≤ 0.01`), beats `desc_15d` (CI > 0), `swap` individual & paired < `50%`.
* **Gate A2 (`L21` Pure-Position Single-Molecule Alignment — `pair_diff_l8_960` primary; `stripped_pos_only_3` co-reported):** Same strict criteria on `L9` 8 unfamiliar wording sets (`native_cos`), beating `baseline_full_prose_32d`, `matched_full_prose_whitened`, and `desc_15d`, with `p_perm ≤ 0.01` over `999` calibration permutations.
* **Gate C1 (`cut7` High-Rank Live Causal Steering — `recipe_subtracted_prose`):** On `unfamiliar_primary` (prior-calibrated), individual & paired 95% CI lower bounds > `50%`, all 3 contrasts > `50%`, beats `baseline_full_prose_32d` AND `matched_full_prose_whitened` (CI > 0), beats `shuffle_mean` (CI > 0), beats `desc_15d` (CI > 0), `swap` individual & paired < `50%`.
* **Gate C2 (`cut7` Pure-Position Single-Molecule Live Causal Steering — `pair_diff_l8_960` primary; `stripped_pos_only_3` co-reported):** Same strict criteria on `unfamiliar_primary` (beating `baseline_full_prose_32d`, `matched_full_prose_whitened`, `shuffle_mean`, and `desc_15d`, plus confirmed > `50%` individual & paired on `unfamiliar_alt`).

---

## 4. Part 2 · `M2D-L13B`: Pure-Physics ZeroNN (`0` NNs, `0` SGD, `0` LLM Weights)

### 4.1 Pure-Physics 2D Topological & Effective-Resistance Molecular Manifold (`build_topo_manifold.py`)

Constructed strictly from SMILES 2D bond graphs (zero 3D conformers, zero neural networks, zero text) via RDKit graph connectivity:
1. `AtomPair` 2048-bit topological distance fingerprint (Tanimoto similarity `T_ap`),
2. Halogen-to-all shortest-path bond-distance histogram (`12` bins, standardized strictly on `L8` `4,095` anchors, Gaussian RBF similarity `S_path`),
3. Exact graph-Laplacian effective-resistance + shortest-path moments (`10D`, standardized strictly on `L8` `4,095` anchors, Gaussian RBF similarity `S_resist`).
* Combined pure-physics similarity: `K_topo = 0.50 * T_ap + 0.30 * S_path + 0.20 * S_resist` (`k = 25` symmetrized top neighbors, degree-normalized).
* **Living lattice vs. static baseline:** Anchors (`4,095` `L8` refs) settle into `256D` via Euclidean L-BFGS-B on row-normalized spherical coordinates maximizing knob-free Coherence Capital (verifying monotone endpoint capital gain and zero anchor drift). Queries (`960` `L8` pairs + `900` `L9` pairs) are inductively inserted into the frozen anchor bath (`0.0` anchor drift) both statically (`mol_topo_fixed`, `dK/dt = 0`) and under `8` living `CLR` edge-plasticity steps (`mol_topo_live`, `dK/dt ≠ 0`, logging exact `clr_motion`).
* **Gate B4-v2 (1D Ring Metric on `900` Held-Out `L9` Pairs):** Recomputed strictly offline from archived raw `.npz` arrays: `mol_topo_live` satisfies `d(ortho, para) > max(d(ortho, meta), d(meta, para))` on **BOTH** centroid cosine distance AND mean within-scaffold pair Euclidean distance, AND reaches `> 90%` direct `L8`-fit paired isomer discrimination on `L9`.

### 4.2 Clause-Order-Invariant Non-Abelian Gauge (`B1-v2` on `768` Held-Out `L8` Test Pairs)

Using the cached `100M` chemistry Coherence Capital + `O(128)` Procrustes gauge atlases (`100a_chemistry`, `100b_chemistry`, pooled across both draws):
* Split at clause/punctuation boundaries (`and`, `,`, `;`, `.`, `?`, `!`). Within each clause, compute the local pairwise covariant gauge field (`window = 3`):
  `v_f += (sif[i] * sif[j] / d) * (R_fwd[i] @ W_in[j])`, `v_b += (sif[i] * sif[j] / d) * (R_bwd[j] @ U_out[i])`.
* We evaluate **two cleanly separated variants** plus matched controls:
  1. **`clause_local_pairwise`** *(zero negation word list — purely unsupervised gauge operators)*,
  2. **`clause_local_pairwise_signed_neg`** *(explicit `Z_2` negation reflection `-1` on clauses containing standard English negation tokens `absent / not / without / no / lacking / neither`, strictly disclosed as an explicit `Z_2` negation operator)*,
  3. Controls: `old_svd_bow`, `cc_fiber_bundle` (sequential `M2D-L12` baseline), `clause_local_pairwise_permuted` (`R_perm`, unsigned), `clause_local_pairwise_abelian` (`R_ab`, unsigned), **`clause_local_pairwise_permuted_signed_neg`** (`R_perm` + explicit `-1` negation, exact matched permuted control for the signed arm!), and **`clause_bow_signed_neg`** (commutative BOW + explicit `-1` negation, isolating what `-1` contributes vs. non-Abelian gauge operators!).
* **Gate B1-v2 (evaluated separately for unsupervised `clause_local_pairwise` and explicit-negation `clause_local_pairwise_signed_neg`):**
  * `cos("the cat chased the dog", "the dog chased the cat") < 0.99` (strictly non-commutative within clauses; `clause_bow_signed_neg` fails this with `1.00000`),
  * **BOTH** Forward AND Reversed individual AND paired 95% CI lower bounds **> `50%`** on the `768` held-out `L8` pairs,
  * Paired difference 95% CI **> `0`** against actual `old_svd_bow` on BOTH Forward and Reversed (both individual and paired endpoints),
  * Paired difference 95% CI **> `0`** against its **matched permuted operator control** (`clause_local_pairwise_permuted` for unsigned; `clause_local_pairwise_permuted_signed_neg` for signed) on BOTH Forward and Reversed (both individual and paired endpoints). For the signed arm, paired differences against `clause_bow_signed_neg` are also reported explicitly to isolate operator lift beyond `-1` negation alone.

### 4.3 Composition-Cancelled Rotation into Pure-Physics ZeroNN (`B2-v2` on `900` Held-Out `L9` Pairs)

Applies the exact same composition-cancellation ladder (`baseline_full_prose_32d`, `matched_full_prose_whitened`, `recipe_subtracted_prose`, `stripped_pos_prose_9`, `stripped_pos_only_3`, `pair_diff_l8_960`) across our true ZeroNN manifolds (`cc_fiber_bundle`, `cc_procrustes_gauge_relax`, `clause_local_pairwise`, `1b_cc_ordered_uv_phase`), crossed with both `512D live/fixed_query/static_full` and `mol_topo_live/topo_static_full` + `desc_15d` + `swap` + `999` synchronized pooled within-element permutations. Because additive `old_svd_bow` on the 9 template sentences has intrinsic centered rank 5 (`< 8` after row normalization), `old_svd_bow` omits only the rank-8 `stripped_pos_prose_9` arm while running `baseline_full_prose_32d`, `matched_full_prose_whitened`, `recipe_subtracted_prose`, `stripped_pos_only_3`, and `pair_diff_l8_960`.
* **Gate B2-v2 (evaluated separately for `recipe_subtracted_prose` and `pair_diff_l8_960` on primary `cc_procrustes_gauge_relax` & `cc_fiber_bundle`):** `L9` unfamiliar individual & paired 95% CIs > `50%`, all 3 contrasts > `50%`, beats `baseline_full_prose_32d`, **`matched_full_prose_whitened`**, `old_svd_bow`, and `desc_15d`, reverses `< 50%` under `swap`, synchronized pooled `p_perm ≤ 0.01`.

## 5. Provenance & Determinism

* Clean Git `HEAD` verified before preparation and execution.
* All raw GPU and CPU arrays archived alongside SHA-256 receipts (`receipts.sha256`).
* Independent re-execution of `analyze.py` offline from `raw/` must reproduce `summary.json` byte-for-byte.
