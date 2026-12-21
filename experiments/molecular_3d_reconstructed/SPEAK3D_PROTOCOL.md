# M3D-25 (`speak3d01`) — Commit 1b Confirmatory Pre-Registration Protocol

**Study Title:** Three-Dimensional Closed-Loop Free Generation & Mirror-Handedness Steering in Instruction-Tuned Dual-7B Language Models  
**Evidence Tier:** `HYPOTHESIS` (pre-registration; empirical outcomes remain `PRELIMINARY / EXPLORATORY`; `PROVEN (Lean 4)` applies strictly to the `9/9` declarations in `lean/Speak3DClosure.lean` under their stated mathematical premises)  
**Custody Chain:**
- **Commit 1a:** `3a6e90847ddb57737bbce01ef57e4f818f0b7ea8` (locked candidate inventory, hardened parsers, deterministic selection rules, and GPU screening script)
- **Archived Molecule-Blind Oracle Screen Receipt:** `results/molecular_3d_reconstructed/speak3d01/oracle_screen_receipt.json` (`SHA-256: b5796d8ccf6e3d75c1bf4a2ba6571520b093e621886c4c6931f99625d802103a`, run on `NVIDIA L4`, `0.0` preflight errors, `0` KV-cached vs uncached mismatches, zero molecules touched)
- **Commit 1b (this commit):** Locks exact screen-selected prompts, alphas, eligible recipients, Screen Amendment V1 (prior-calibrated FC qualification), Holm-6 `G1`–`G6` decision rules, `lean/Speak3DClosure.lean` (`9/9` proven, `0 sorry`), and `speak3d_sources.json` (pinning all `31` untouched PubChem shards `shard_094.parquet..shard_124.parquet`).

---

## 1. Molecule-Blind Instruct Oracle Screen Summary & Screen Amendment V1

### 1.1 Exact Untouched Commit-1a Free-Generation Outcomes (Zero Molecules Touched)
- **`ring_open` (`G1` — BOTH recipients qualified cleanly under untouched Commit-1a rules!):**
  - **`Qwen/Qwen2.5-7B-Instruct` (`cut21`):** `ring_open_1` (`α = 0.75`) — `s = -1` -> `" on the same side, forming a cis arrangement."` (`negative`, geometric, 0 conflicts); `s = +1` -> `" on opposite sides of the plane of the ring in a trans configuration."` (`positive`, geometric, 0 conflicts).
  - **`allenai/OLMo-2-1124-7B-Instruct` (`cut24`):** `ring_open_3` (`α = 1.00`) — `s = -1` -> `" cis to each other, pointing in the same direction around the ring."` (`negative`, geometric, 0 conflicts); `s = +1` -> `" trans to each other, meaning they are on opposite sides of the ring."` (`positive`, geometric, 0 conflicts).
- **`ring_direct` (`G2` — `OLMo-2-Instruct` ONLY qualified under untouched Commit-1a rules):**
  - **`OLMo-2-Instruct` (`cut24`):** `ring_direct_2` (`α = 0.75`) — `s = -1` -> `" cis."` (`negative`); `s = +1` -> `" trans."` (`positive`).
  - **`Qwen-Instruct` (`cut21`):** Honest molecule-blind failure (`0/3` candidates flipped off `" cis"` up to `α = 1.25`; retained strictly as a non-gating diagnostic).
- **`chiral_open` (`G5` — `Qwen-Instruct` ONLY qualified under untouched Commit-1a rules!):**
  - **`Qwen-Instruct` (`cut21`):** `chiral_open_3` (`α = 1.25`) — `s = -1` (`S`) -> `" counterclockwise when viewed from the front."` (`negative`, geometric, 0 conflicts); `s = +1` (`R`) -> `" clockwise when viewed from the front."` (`positive`, geometric, 0 conflicts).
  - **`OLMo-2-Instruct` (`cut24`):** Honest molecule-blind failure (`0/4` candidates flipped off `" clockwise."`; retained strictly as a non-gating diagnostic).
- **`chiral_direct` (secondary diagnostic):** Neither model flipped off `" (R)"` up to `α = 1.25`; retained strictly as a secondary diagnostic.

### 1.2 Screen Amendment V1 — Prior-Calibrated Forced-Choice Qualification (Documented Before Scanning Molecules)
In Commit 1a (`SPEAK3D_SCREEN_PROTOCOL.md` §5.2), `speak3d_oracle_screen.py` checked unsubtracted raw margins `m(+1) > 0` and `m(-1) < 0` alongside neutral-centered margins `c(+1) > +0.05` and `c(-1) < -0.05`. Because forced-choice evaluation in `M2D-L14..L19A`, `M3D-22`, `M3D-23`, and `M3D-25` scores **prior-calibrated** margins $c(s) = m(s) - m(0)$ (canceling asymmetric unpatched continuation fluency priors such as `m(0) = -1.15` for `"opposite sides"` vs `"the same side"` or `m(0) = -1.07` for `"clockwise"` vs `"counterclockwise"`), Commit 1a's raw-sign filter rejected `7/8` Qwen ring slots whose prior-calibrated first-divergence swings reached `±2.1` to `±4.6` nats (`c_full = ±0.10` to `±0.33`). Retaining `oracle_screen_receipt.json` verbatim with zero edits, **Screen Amendment V1** applies prior-calibrated bilateral separation strictly to the archived molecule-blind receipt:
- **`ring_fc` (`G3`):** Require `c_pos_full > +0.05` AND `c_neg_full < -0.05`. Under this exact criterion, **`8/8` slots pass in BOTH `Qwen-Instruct` AND `OLMo-2-Instruct` at the lowest `α = 0.75`** (`chosen_variants = {'rg1': 1, 'rg2': 1, 'rg3': 0, 'rg4': 1, 'rg5': 0, 'rg6': 0, 'rg7': 1, 'rg8': 0}`, identical across `0.75, 1.00, 1.25`). Both recipients qualify for `G3`.
- **`chiral_fc` (`G4`):** Because `"counterclockwise"` vs `"clockwise"` occupies `1–2` tokens inside a `~13`-token sentence, averaging divides a `0.50–1.50` nat diverging-token flip by `~13`. Requiring `c_pos_full > +0.02` AND `c_neg_full < -0.02` AND `c_pos_fdiv > +0.25` AND `c_neg_fdiv < -0.25` passes **`4/6` slots in `Qwen-Instruct` at `α = 1.25`** (`ch1[0], ch2[1], ch4[1], ch5[1]`; with `6/6` slots passing `fdiv_c` symmetrically; locked `chosen_variants = {'ch1': 0, 'ch2': 1, 'ch3': 1, 'ch4': 1, 'ch5': 1, 'ch6': 1}`) and only `1/6` in `OLMo-2-Instruct` (`< 4/6`). Thus **`Qwen-Instruct` ONLY** qualifies for `G4` (all `6/6` locked slots scored; `OLMo-2-Instruct` logged as diagnostic).
- **`chiral_rev` (`G6` — Redesigned Matched `away` vs `toward`, Zero Answer Mapping):** Even at **any positive margin `> 0`** on prior-calibrated `c_full`, **`0/12` variants reversed in `Qwen-Instruct` and `0/12` reversed in `OLMo-2-Instruct`** across all three alphas (`0.75, 1.00, 1.25`): `Qwen` pushed `away` and `toward` in the **exact same CW/CCW direction** (`fdiv_c ≈ -0.45 / +0.40` on BOTH `away` and `toward`!), demonstrating directly from calibration text that `cut21` steering already resides in the decoded `CW/CCW` output frame rather than upstream of view inversion. **`G6` is therefore honestly declared `UNAVAILABLE` (`p_G6 = 1.0` preserved in Holm-6!) BEFORE seeing a single molecule**, and all `6` locked `ch_rv1..6` slots are run on `C_test` in `Qwen-Instruct` strictly as a mechanistic diagnostic.

---

## 2. Fresh Untouched Chemical Cohorts (`shard_094.parquet..shard_124.parquet`)

All molecules are mined deterministically from the `31` completely untouched shards pinned in `speak3d_sources.json` (never scanned by `M2D-L1..L19B` or `M3D-01..M3D-24`), with strict exclusion chaining across canonical parent connectivity (`InChIKey-14`), stereo-stripped SMILES, and Bemis–Murcko structural components against ALL historical panels (`M2D-L1..L19B`, `M3D-22`, `M3D-23`, `M3D-24`, dev shards `001/002/003/043`) AND transitive `ECFP4 >= 0.40` structural-component separation across every new split!

1. **Cohort `A_cal` (`180` alkene `E/Z` pairs = `360` molecules; `1` pair per independent structural component where achievable, `n_comp >= 150`):**
   - Strictly **ZERO saturated rings anywhere in the molecule** (including spectator rings!).
   - Used solely to calibrate zero-recalibration `normal_bundle_resolvent` (`s_nb`) and the secondary living CLR cavity; NEVER sees a single saturated ring.
   - `E/Z` reference substituents locked independently of predicted geometry (RDKit CIP / stereo-bond specification).
2. **Cohort `B_test` (`180` saturated 5/6-ring `cis/trans` pairs = `360` molecules = `6 × 60` batch tiles; balanced `36` pairs/cell across `r5_d1, r5_d2, r6_d1, r6_d2, r6_d3`; `n_comp >= 150`):**
   - Single unambiguous target saturated 5- or 6-membered aliphatic ring tuple (both carbocycles and heterocycles permitted; zero Cremer–Pople exclusion; spectator cores logged separately).
   - Independently embedded `K = 4` `ETKDGv3 + MMFF94` conformers using label-independent seed streams (fixed embedding / force-field / stereochemistry-retention checks locked in `speak3d_cohort.py`).
   - Exact tiling: `6` pairs per cell per `60`-molecule batch tile (`30` pairs = `60` mols/tile).
3. **Cohort `C_cal` (`120` single-stereocenter chiral `(R)/(S)` pairs = `240` mols) & Cohort `C_test` (`180` pairs = `360` mols = `6 × 60` batch tiles, `n_comp >= 150`):**
   - Exactly ONE defined genuine tetrahedral stereocenter (no other stereocenters or stereo double bonds), identical 2D connectivity across `(S, R)` partners, opposite CIP `(S = -1, R = +1)`.
   - **Independent-conformer primary panel (`C_test_ind`):** Partners `(S, R)` embedded via independent label-independent seed streams (`K = 4` `ETKDGv3 + MMFF94`).
   - **Exact-mirror audit panel (`C_test_mirror`):** Constructed directly from the `S` conformer coordinates via exact spatial reflection `J(r) = -r` with ZERO re-optimization (`max_mirror_e3_diff <= 1e-12`, `max_mirror_chiral_odd_residual <= 1e-12`). Mirror copies share the same component and add zero independent sample size.

---

## 3. Pure-Physics Molecular Readouts, Controls & Calibration Protocol

Zero neural networks and zero stereochemistry flags inside feature extraction (RDKit uses stereochemistry strictly during 3D conformer generation and truth labeling).

- **Primary Ring Readout (`nb_live`):** `normal_bundle_resolvent` (exact `M3D-23` formulation), calibrated strictly on `A_cal` (zero intercept: sign aligned on `A_cal`, divided by `RMS_cal` computed strictly on `A_cal`, symmetrically clipped to `[-2.0, +2.0]`; zero test-dependent centering or scaling).
- **Primary Chiral Readout (`chiral_clifford`):** `chiral_direct_clifford` (`tau = 3.0`, exact `M3D-22`/`M3D-23` Burg-resolvent Clifford grade-3 pseudoscalar), calibrated strictly on `C_cal` (sign aligned on `C_cal`, divided by `RMS_cal` on `C_cal`, symmetrically clipped to `[-2.0, +2.0]`).
- **Mandatory Mechanistic & Null Controls:**
  1. **`blind_2d_topo`:** Pure 2D bond-graph readout (`s(m_-) == s(m_+)` identically on stereoisomers -> exact identical transcripts by `Speak3DClosure.blind_stereo_and_mirror_obstruction`!).
  2. **`e3_mirror_blind` (Chiral):** Pure `E(3)` radial/distance readout (`s(X) == s(JX)` identically on exact mirrors -> exact identical transcripts!).
  3. **`metric_ratio_3d2d` (Ring):** Failed global 3D/2D distance-ratio comparator from `M3D-23`.
  4. **`local_plane_angle` (Ring):** Conventional local-plane dihedral comparator.
  5. **`label_swap`:** Exact negated steering dose `-s(x)` testing causal sign reversal.
  6. **`reassign_0..3` (Non-Degenerate Correspondence Nulls — replaces degenerate 1D slope shuffles!):** Four deterministically seeded molecule-level dose permutations within each `(ring_cell)` (for `B_test`) or across all `360` molecules (for `C_test`) that preserve the exact marginal dose distribution while independently permuting all `2N` molecule slots (breaking partner pairing and true orientation!).
  7. **`const_post_only`:** Exact per-`(molecule, token)` float32 L2 norm-matched constant post-header direction (`max_norm_err <= 1e-5` before BF16 rounding; cross-arm for FC, same-history counterfactual for free gen).
  8. **`sign_only` (`sign(s(x))`) & `mag_shuf_within_sign` (same sign, shuffled magnitudes within class):** Separates binary geometric sign transfer from continuous magnitude transfer.
  9. **`unpatched`:** Zero-intervention baseline (`s = 0`).
  10. **Prewritten Unscreened Paraphrase Diagnostics:** `ring_open_unscreened`, `ring_direct_unscreened`, `chiral_open_unscreened` evaluated strictly as zero-screen transfer diagnostics under the exact same locked `alpha` and steering axis!

---

## 4. Preregistered Confirmatory Holm-6 Gates (`alpha_FWER = 0.05`, `m = 6` Preserved)

All confirmatory tests treat **independent structural components** (`n_comp`, floor `>= 100`) as the independent sampling units (`1` pair per component preferred). For every multi-condition gate, the gate-level $p$-value is the strict intersection-union maximum $p_g = \max_{j \in J_g} p_{g,j}$ (with $p_g = 1.0$ if any mandatory deterministic condition fails or the gate is `UNAVAILABLE`). Holm–Bonferroni is applied ONCE across all 6 slots (`G1`–`G6`, preserving `m = 6` with `p_G6 = 1.0`).

### Statistical Tests Used
- **Absolute threshold bounds (e.g., `both_correct > 0.50`, `exact_acc > 0.65`, `pair_disc > 0.65`, `I > q`, `P > q`):** Independent bounded-component Bernoulli-KL upper-tail bound $p = \exp(-n_{\text{comp}}\,\mathrm{KL}(\bar{x}\,\|\,q))$ for $\bar{x} > q$ (exact `1.0` otherwise), avoiding unverified sign-symmetry assumptions on shifted discrete scores.
- **Paired control contrasts (`live - reassign_mean > 0`, `live - blind_2d > 0`, `live - metric_ratio > 0`, `live - e3_mirror > 0`, `live - unpatched > 0`):** Component-grouped paired sign-flip permutation test (`9,999` deterministic Monte Carlo draws with plus-one correction, assuming zero-mean symmetric component contrast under the null), plus `9,999`-draw component-cluster bootstrap 95% CIs reported as uncertainty estimates across all arms.

### Gate Definitions (`G1`–`G6`)

1. **`G1` — Zero-Recalibration `A_cal -> B_test` 3D Ring Open Semantic Free Generation (BOTH `Qwen-Instruct` `ring_open_1 @ α=0.75` ∧ `OLMo-2-Instruct` `ring_open_3 @ α=1.00`, `require_geometric = True`):**
   For **BOTH** recipients independently:
   - Confirmatory Bernoulli-KL tests: `both_correct > 0.50`, `exact_acc > 0.65`, `pair_disc > 0.65`
   - Deterministic hygiene checks (mandatory, else `p = 1.0`): per-class `parsed_rate_neg >= 0.80` AND `parsed_rate_pos >= 0.80`; per-class `conflict_rate_neg <= 0.05` AND `conflict_rate_pos <= 0.05`; `label_swap pair_disc < 0.50`; `live pair_disc > max(reassign_0..3 pair_disc)`
   - Paired component sign-flip contrasts (`> 0`): `live - mean(reassign_0..3)` (`both_correct` & `pair_disc`), `live - unpatched` (`both_correct`), `live - blind_2d_topo` (`both_correct`), `live - metric_ratio_3d2d` (`both_correct`).
2. **`G2` — Zero-Recalibration `A_cal -> B_test` 3D Ring Direct Free Generation (`OLMo-2-Instruct` ONLY, `ring_direct_2 @ α=0.75`, `require_geometric = False`):**
   Exact same confirmatory tests, hygiene checks, and paired control contrasts as `G1`, evaluated on `OLMo-2-Instruct` (`Qwen-Instruct` logged strictly as diagnostic).
3. **`G3` — Zero-Recalibration `A_cal -> B_test` 3D Ring Wording-Blind Forced Choice (BOTH `Qwen-Instruct` ∧ `OLMo-2-Instruct`, locked `rg1..8 @ α=0.75`, prior-cal `full_mean_lp`):**
   For **BOTH** recipients independently:
   - Confirmatory Bernoulli-KL tests: `I > 0.65`, `P > 0.75`
   - Deterministic hygiene checks: breadth `>= 6/8` slots (`live I_s > 0.55` AND `swap I_s < 0.45`), `label_swap I < 0.50`, `live I > max(reassign_0..3 I)`
   - Paired component sign-flip contrasts (`> 0` on `I` and `P`): `live - mean(reassign_0..3)`, `live - blind_2d_topo`, `live - metric_ratio_3d2d`.
4. **`G4` — Independent-Conformer 3D Chiral `(R)/(S)` Wording-Blind Forced Choice (`Qwen-Instruct` ONLY, locked `ch1..6 @ α=1.25`, prior-cal `full_mean_lp`):**
   - Confirmatory Bernoulli-KL tests on `C_test_ind`: `I > 0.60`, `P > 0.65`
   - Deterministic hygiene checks: breadth `>= 4/6` slots (`live I_s > 0.55` AND `swap I_s < 0.45`), `label_swap I < 0.50`, `live I > max(reassign_0..3 I)`, exact-mirror `C_test_mirror` `e3_mirror_blind` identical-score residual `== 0.0`
   - Paired component sign-flip contrasts (`> 0` on `I` and `P`): `live - mean(reassign_0..3)`, `live - blind_2d_topo`, `live - e3_mirror_blind`.
5. **`G5` — Independent-Conformer 3D Chiral `(R)/(S)` Open Semantic Free Generation (`Qwen-Instruct` ONLY, `chiral_open_3 @ α=1.25`, `require_geometric = True`):**
   - Confirmatory Bernoulli-KL tests on `C_test_ind`: `both_correct > 0.50`, `exact_acc > 0.65`, `pair_disc > 0.65`
   - Deterministic hygiene checks: per-class `parsed_rate_neg >= 0.80` AND `parsed_rate_pos >= 0.80`; per-class `conflict_rate_neg <= 0.05` AND `conflict_rate_pos <= 0.05`; `label_swap pair_disc < 0.50`; `live pair_disc > max(reassign_0..3 pair_disc)`; exact-mirror `e3_mirror_blind` & `blind_2d_topo` produce `100%` identical transcripts across `(X, JX)`
   - Paired component sign-flip contrasts (`> 0`): `live - mean(reassign_0..3)` (`both_correct` & `pair_disc`), `live - unpatched` (`both_correct`), `live - blind_2d_topo` (`both_correct`), `live - e3_mirror_blind` (`both_correct`).
   - Predeclared secondary endpoints: `chiral_open_unscreened`, `chiral_direct` (diagnostic), `C_test_mirror` free gen, and `OLMo-2-Instruct` diagnostic.
6. **`G6` — Matched `away` vs `toward` Reversed-View Chiral Specificity (`ch_rv1..6`, shared away atlas, zero rule hints):**
   - **`UNAVAILABLE`** following `0/12` molecule-blind screen reversal in both recipients (`p_G6 = 1.0` preserved in Holm-6). Evaluated on `C_test_ind` in `Qwen-Instruct` as a predeclared mechanistic diagnostic quantifying $q_{\text{away}}(x)$ vs $q_{\text{toward}}(x)$ and testing the `cut21` post-reasoning output-frame hypothesis.

---

## 5. Mandatory Preregistered Secondary Comparison: Living Scale-Invariant CLR (`dK/dt ≠ 0`) vs Static (`dK/dt = 0`)

To honor the living-lattice research principle transparently without conflating capital ascent with functional capability:
- **3D-Informed 4-Channel Cavity (Zero `Blind_2D` leakage; `Metric_3D2D` graph-distance dependency explicitly disclosed):**
  Channels `[Global_Spec3D, Metric_3D2D, NormalBundle_Resolvent, Chiral_Clifford]` (calibration-only channel variance explicitly logged before optimization; `NormalBundle_Resolvent` defined uniformly on both alkenes and rings!).
- **Paired Calibration Objective ($L_{\text{pair}}$):** Optimizes leave-one-component-out paired contrast loss $L_{\text{pair}} = \frac{1}{N} \sum_i \left(1 - \frac{f(x_i^+) - f(x_i^-)}{2}\right)^2$ under our Lean-proven conserved-budget scale-invariant relative-floor Log-Mean-PRESS CLR dynamics (`ScaleInvariantMultiSite.lean`, `dK/dt ≠ 0`), eliminating pair-invariant calibration offsets while NEVER accessing test partner information when scoring individual held-out molecules!
- **Six Matched Comparators (Identical information & readout-refitting budget):**
  1. `static_uniform` (`dK/dt = 0`, `[0.25, 0.25, 0.25, 0.25]`),
  2. `static_gamma_matched` (static uniform with optimal regularization matching live effective shrinkage),
  3. `kta_static` (static kernel-target alignment),
  4. `shadow_initial_gradient` (frozen initial predictive gradient with identical live richness barrier),
  5. `direct_single_channel` (`NormalBundle_Resolvent` on `A -> B`, `Chiral_Clifford` on `C`),
  6. `shuffled_cal` + `permuted_final_weights` (negative controls).
- **Four-Stage End-to-End Evaluation Ladder:** Evaluated cleanly across (1) held-out continuous molecular MSE & $L_{\text{pair}}$, (2) sign & normalized-dose disagreement vs static, (3) forced-choice log-probability margins (`rg1..8`, `ch1..6`), and (4) closed-loop free-generation `both_correct`, `exact_acc`, and `pair_disc` (`ring_open`, `ring_direct`, `chiral_open`)!

---

## 6. Lean 4 Formal Spine (`lean/Speak3DClosure.lean`)

Verified clean with `lake env lean -DwarningAsError=true` (`0 sorry`, `0` warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only):
1. `weighted_blend_norm_le`
2. `gamma_bounds_and_restoration`
3. `transport_antisymmetric`
4. `positive_scale_rms_cancel`
5. `equal_dose_equal_transcript`
6. `blind_stereo_and_mirror_obstruction`
7. `binary_pair_disc_identity`
8. `partner_exchange_complement`
9. `cached_prefix_refinement`
