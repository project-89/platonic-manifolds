# M2D-L11 · Rotating 2D Positional Isomers Into Frozen LLM Inner Layers

## Story Emerging from the Data (Pre-Registered Hypothesis)

Our earlier positional-isomer experiments (`M2D-L8`, `M2D-L9`, `M2D-L10`) showed that
a pure-physics 2D molecular manifold separates exact-mass positional isomers cleanly
and rotates accurately onto taught chemical labels (*ortho*, *meta*, *para*), yet
failed to transfer to unfamiliar everyday descriptions (*adjacent*, *separated*,
*opposite*). Inspection of the code showed that `M2D-L4..L10` paired the molecular
Coherence Capital manifold with a static five-token SVD bag-of-words text table,
which could not connect *ortho* to *adjacent* even with molecules removed.

Here we test the frozen-LLM half of the Platonic Manifold program on the **exact same
mass-matched, zero-spelling-confound positional isomers**: if we calibrate an
orthogonal rotation strictly between 2D molecular graphs and frozen `Qwen2.5-7B`
inner layers using *ortho / meta / para* descriptions alone, does that frozen
rotation (1) match unseen molecules to **unfamiliar wording** in hidden space,
(2) **causally steer** the frozen LLM's output probabilities toward unfamiliar
descriptions when injected into a blank neutral prompt, and (3) **reverse** when
the *ortho / meta / para* calibration labels are exchanged?

## Technical Details & Locked Protocol

**HYPOTHESIS · M2D-L11** · Locked prior to any GPU execution or test scoring.
All empirical results will be reported as **PRELIMINARY / EXPLORATORY** until
replicated across independent model families.

### 1. Sealed Data Splits & Zero-Leakage Guarantee

* **Calibration references (4,095 molecules):** Exact locked `M2D-L8` reference set
  (`positions_20261216/panel/references.json`, 455 per halogen × site cell across
  `{F, Cl, Br} × {2 (ortho), 3 (meta), 4 (para)}`). Reference prose uses ONLY
  the exact L8 factual sentences (composition + *ortho / meta / para* position),
  reordered so the position statement is final (verifying identical sentence set
  with zero added/removed words; original order logged as a diagnostic).
  No unfamiliar wording (`adjacent`, `separated`, `opposite`, `L9`, `L10`) ever
  enters calibration.
* **Held-out test panel (900 fresh pairs = 1,800 molecules):** Exact locked `M2D-L9`
  panel (`wording_20261217/panel/pairs.json`, 100 per halogen × contrast cell across
  `{F, Cl, Br} × {2-3, 2-4, 3-4}`). Verified strictly disjoint in multiring scaffolds
  and InChIKey connectivity blocks from all 4,095 `L8` references and all 960 `L8`
  pairs. Formula and atom inventory match exactly within every pair (mass discrepancy
  `< 2.3e-13 Da`). Test molecules supply ONLY their locked 512D 2D Coherence Capital
  coordinates (`live`, `fixed`) and 15 scalar descriptors (`desc`) — zero names,
  zero text, zero SMILES enter the molecular input.
* **Frozen LLMs (pinned revisions & SHA-256 shard verification from `models.json`):**
  * **Primary recipient:** `Qwen/Qwen2.5-7B` (`d149729398750b98c0af14eb82c78cfe92750796`,
    28 layers, `hidden_size = 3584`, BF16).
  * **Secondary scale companion:** `Qwen/Qwen2.5-1.5B` (`8faed761d45a263340a0528343f099c05c9a4323`,
    28 layers, `hidden_size = 1536`, BF16).
* **Locked layers:** Both models have 28 layers.
  * **Primary representation & steering layer:** `cut = 14` (50% depth — semantic
    integration complete with 14 transformer blocks remaining downstream).
  * **Pre-specified depth diagnostics:** `cut = 7` (25% depth, matching `I5`/`E6 v4`)
    and `cut = 21` (75% depth; representation only).
  * **Token pooling:** Last-token hidden state is primary (avoiding the verified
    `164×–185×` Qwen2.5 token-0 attention sink); sink-stripped mean pooling
    (tokens `1..L-1`, unit-normalized before averaging) is logged as a diagnostic.

### 2. Three Pre-Registered Parts & Acceptance Gates

#### Part A · LLM Text-Only Diagnostic Ruler (Exact `M2D-L10` Panel)
* **Input:** All 83 locked `M2D-L10` sentences (`familiar`, 15 fresh triplets `a1..c5`,
  8 `L9` triplets, `example`, `control`, `bare`, `binary`). Zero molecules, zero
  rotations.
* **Primary metric:** Exact `M2D-L10` direct individual cosine accuracy over the
  15 fresh triplets (`90` directional comparisons per model; ties within `1e-10`
  earn `0.5`) at `L14`, alongside frame-centered cosine, paired assignment, all 6
  global label permutations (`O M P .. P M O`), and the 1D ring-metric order check
  `d(ortho, para) > max(d(ortho, meta), d(meta, para))`.
* **Gate A (Ruler Check):** In `Qwen2.5-7B` at `L14`, the intended mapping `O M P`
  exceeds `50%` on every label (`ortho`, `meta`, `para`) and ranks strictly 1st of 6
  global mappings on centered cosine (and we report raw uncentered cosine side by
  side without hiding either).

#### Part B · Zero-Shot Molecular → LLM Inner-Layer Alignment (900 Fresh `L9` Pairs)
* **Fit (strictly on 4,095 `L8` refs):** Center molecular coordinates (`live`, `fixed`)
  and fit `k = 32` PCA + row-unit-normalize; center LLM hidden states at `L14` and
  fit `k = 32` PCA + row-unit-normalize; fit orthogonal Procrustes `Q in O(32)`.
  Project test candidate sentences via exact `L9` rule `b / ||y - mu_y||_2`.
  For the `desc` control (15 scalar descriptors, 14 constant within isomer pairs),
  fit rank-matched `k_desc` PCA (dropping zero-variance dims) and Procrustes into
  the leading `k_desc` LLM reference axes.
* **Primary endpoint (`H_B1`):** Individual choice accuracy of `live` molecular
  vectors on the **8 `L9` fresh unfamiliar triplets** (`14,400` decisions across
  900 pairs) at `Qwen2.5-7B L14`, with familiar labels (`ortho / meta / para`) as
  positive control, plus `L10` 15 fresh triplets and `example` (*adjacent / separated
  / opposite*) as secondary unfamiliar probes.
* **Controls:**
  1. `999` within-element reference-shuffle permutations (`p_perm`, Monte Carlo
     one-sided upper tail, floor `0.001`).
  2. **Causal label-swap counterfactual (`swap`):** Exchange *ortho*↔*meta*,
     *ortho*↔*para*, and *meta*↔*para* inside the 4,095 calibration sentences (same
     molecular graphs!), re-extract LLM states, refit `Q_swap`, and score each
     contrast on its exact swapped fit.
  3. `fixed` (frozen molecular query edges projected through the live-reference
     rotation, matching historical `L9` to isolate query-edge sensitivity rather
     than comparing against an independently calibrated frozen system) and `desc`
     (15 scalar descriptors).
  4. **1D ring-metric geometry check:** Check whether the 3 predicted molecular site
     centroids in LLM space satisfy `d(2, 4) > max(d(2, 3), d(3, 4))`.
* **Gate B (Transfer & Causal Reversal):** `live` unfamiliar individual accuracy on
  `L9` 8 triplets exceeds `50%` with stratified 95% bootstrap CI strictly `> 50%`,
  clears all 3 site contrasts (`2-3`, `2-4`, `3-4`) `> 50%`, achieves `p_perm <= 0.01`,
  beats `desc` (paired CI `> 0`), AND `swap` reverses individual accuracy strictly
  below `50%` (95% CI `< 50%`, `live - swap` CI `> 0`).

#### Part C · Live Causal Steering Into Frozen `Qwen2.5-7B` Unfamiliar Wording
* **Calibration prompt (4,095 `L8` refs):**
  `reordered_prose + "\nRelative ring geometry: the two substituents sit on"`
  Capture residual stream immediately after layer `cut` (`cut = 14` primary; `cut = 7`
  diagnostic) at the final token (`"on"`). Fit `k = 32` centered PCA `(mu_y, basis_y)`
  and projected mean radius `r_proj = mean(||(H_ref - mu_y) @ basis_y||_2)` strictly
  on the 4,095 calibration states.
* **Patch reconstruction:** For any predicted 32D unit vector `u_hat`, reconstruct
  `h_patch = mu_y + r_proj * (u_hat @ basis_y.T)` in `d_model` and inject it ONLY
  at the final token of the blank neutral prefix after layer `cut`:
  `"A disubstituted benzene ring carries a halogen atom and one other substituent.\nRelative ring geometry: the two substituents sit on"`
* **Mandatory parity self-check before any scoring:** Verify `noop == 0.0`,
  `prefix == 0.0`, `before == 0.0`, `zero_change > 0.0`, and `head == 0.0` (exact
  `ladder.py` causal-injection invariant).
* **Candidate continuations (scored by exact FP32 mean log-probability per token):**
  * `unfamiliar_primary`: `" adjacent carbons on the ring."` / `" carbons separated by one ring carbon."` / `" opposite carbons across the ring."`
  * `unfamiliar_alt`: `" neighboring ring carbons that share a bond."` / `" ring carbons with one carbon between them."` / `" ring carbons directly across from each other."`
  * `familiar_control`: `" the ortho sites."` / `" the meta sites."` / `" the para sites."`
* **Arms run through identical forward passes on all 900 `L9` pairs (1,800 unseen molecules):**
  `live`, `fixed`, `desc`, `shuffle_0..3` (4 independent within-element shuffled
  calibration rotations), `swap` (contrast-specific *ortho / meta / para* label-swapped
  calibration rotations), `unpatched` (must tie at exact `50.0%`), and `oracle_familiar`
  (32D-reconstructed LLM state from `"The halogen is present at the [true_label] position.\nRelative ring geometry: the two substituents sit on"`, upper bound).
* **Primary steering endpoints (`H_C1`, `H_C2`):** Pooled across `unfamiliar_primary`
  and `unfamiliar_alt` at `Qwen2.5-7B cut = 14`:
  1. **Prior-calibrated individual accuracy:** `delta_lp(true) > delta_lp(rival)`,
     where `delta_lp(c) = lp_patched(c) - lp_unpatched(c)` removes the constant
     neutral-prompt length/frequency prior using zero test-molecule information.
  2. **Forced paired assignment accuracy:** `(lp_mol1(c1) - lp_mol1(c2)) + (lp_mol2(c2) - lp_mol2(c1)) > 0`
     (exact algebraic cancellation of unpatched priors).
  Raw uncalibrated individual accuracy, both-right, same-choice, and mean `delta_lp`
  margin are reported alongside.
* **Gate C (Causal Steering):** At `Qwen2.5-7B cut = 14`, BOTH prior-calibrated
  individual accuracy and forced paired assignment for `live` must independently
  satisfy every condition: exceed `50%` (stratified 95% CI strictly `> 50%`),
  exceed the mean of all 4 `shuffle` fits (paired CI `> 0`), exceed `desc`
  (paired CI `> 0`), clear all 3 site contrasts (`2-3`, `2-4`, `3-4`) `> 50%`,
  AND reverse strictly below `50%` under `swap` (95% CI `< 50%`, `live - swap`
  paired CI `> 0`).

### 3. Uncertainty & Provenance

* Stratified paired bootstrap (`9,999` resamples of whole pairs within the 9
  halogen × contrast cells, seed `892101`), averaging repeated wordings within pair
  first so repeated phrasings never inflate `N = 900`.
* All raw per-molecule margins, log-probabilities, SHA-256 receipts, model revisions,
  parity checks, and analysis scripts are archived permanently in
  `results/molecular_2d_llm_positions/`.
