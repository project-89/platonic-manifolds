<!-- Archived verbatim Cold Adversarial Audit R1 (Claude Opus 5.5, effort=xhigh) -->
<!-- Date: 2026-12-13 | Target: Paper 09 + Lean 4 Edges 1-27 + 12 Pinned Receipts -->

# Paper 09 R1 audit: Cold Adversarial Referee report

I changed nothing in any repository. The only builds I ran were 6 Lean modules from `foundation@main`, compiled in the scratchpad against the existing oleans. Their logs and the axiom sweep are in `<referee_scratchpad>/lean09/`.

## What the data show

The numbers are almost all copied correctly. I checked about 250 table cells against the 12 pinned receipts, and nearly all of them match. The problems are elsewhere:

- **Two Lean misstatements.** The paper's core rule is "Lean first", but it states two of its laws incorrectly:
  - **Edge 23d:** the perplexity bound as the paper writes it is false in general. The theorem Lean proves is weaker.
  - **Edge 22:** the paper reverses the geometry behind the parity "cure". `reproduce.py` then checks the wrong operator.
- **Missing controls.** Several headline gains disappear when compared with controls that sit in the receipts but not in the paper:
  - **Edge 22:** the "cure" does not beat the no-gauge baseline (p_Holm = 1.0).
  - **Edge 25:** a simple anchor-centroid method without CLR beats the anchor-gated CLR.
  - **Living CLR (K8):** the "living" CLR equals a control with `dK/dt = 0`.
  - **K10c:** the "4-modality" prior performs the same as the PhysioNet-only prior. The frozen LLM verbalizers show no significant brain steering, and the "attractor wall" also appears with the BOS-primed Qwen.
- **Simulations presented like live results.** The closed-loop headlines (94.2% / 97.7%, 24/24) are offline Monte Carlo resamplings of one person's 46–60 Muse windows. The abstract does not say so.

The receipts are sound and the paper is fixable, so the verdict is a major revision.

---

## Verdict: **`REVISE`** (major)

## Summary of counts: **`2 P0 (Blocking) · 12 P1 (Important) · 8 P2 (Polish)`**

File prefixes used below:
- `MS` = [`MANUSCRIPT.md`](platonic-manifolds/papers/09_zero_nn_closed_loop_eeg_language_diffusion/MANUSCRIPT.md)
- `RD` = [`README.md`](platonic-manifolds/papers/09_zero_nn_closed_loop_eeg_language_diffusion/README.md)
- `RP` = [`reproduce.py`](platonic-manifolds/papers/09_zero_nn_closed_loop_eeg_language_diffusion/reproduce.py)
- `EXP` = `platonic-manifolds/experiments/zero_nn_eeg_manifold/`
- Lean files are read with `git show main:Foundation/Rung0_Substrate/<M>.lean`.

---

## P0: blocking

### P0-1. Edge 23d is stated in a form that is false in general

- **Where:** `MS` L51, L123–124, L22 ("exact Edge 23d perplexity scaling"), L248 ("Every verbalizer obeys PPL(q) ≤ e^κ PPL(p)"), and `RD` L21.
- **What Lean proves:** `autoregressive_sequence_kl_budget_perplexity_ceiling` in `ZeroNNFiberGaugeFluencyLaws.lean` (L1323ff) proves `exp(mean CE(q_t,p_t)) ≤ exp(mean H(q_t)) · e^κ`. The bound is relative to the entropy of **q**, not PPL(p). The module's own docstring warns that "H(q_t) … can exceed H(p_t) if energy flattens a sharp prior".
- **Counterexample (a fiber-gauge tilt Lean allows):**
  - Take p = (0.99, 0.01) and E = (0, 1). With β = ln 99 this gives q = (0.5, 0.5) and κ = KL = 1.614.
  - Then PPL_CE(q, p) = **10.05**, which is greater than e^κ·PPL(p) = **5.31**.
  - The true Lean bound, e^κ·exp(H(q)) = 10.05, holds with equality.
- **Knock-on effects:**
  - K10c's `within_edge23d_bound` checks the false ratio form (k4 vs severed).
  - K7's `edge23d_step_budget_ceiling_winning` equals the realized value exactly, so it is an identity, not a test.
  - `RP` L99–106 only checks the definitional identity CE = H + KL.
- **Fix:**
  - Restate 23c and 23d exactly as Lean has them.
  - Delete "exact … scaling" wording. The empirical ratio check is an observation, not the theorem.
  - Rename the K10c/K7 flags or add the H(q)-based check.

### P0-2. The paper reverses the Edge 22 mechanism, and `reproduce.py` checks the wrong operator

- **What the paper says:** `MS` L96: "an improper bilateral hemisphere swap P_LR ∈ O(4)∖SO(4) (det P_LR = −1) exchanges the chiral sectors."
- **What Lean proves:** `ZeroNNAsymmetricBrainLanguageLaws.lean` L33–39 and L1058–1077 (`bilateral_swap_in_so4_annihilates_chiral_energies`):
  - P_LR = (0↔3)(1↔2) has **det = +1**, so P_LR ∈ **SO(4)**.
  - It *preserves* E_L, E_R and χ.
  - Only the single-pair swap R_12 (det −1) exchanges su(2)_L ↔ su(2)_R.
- **What the reproducer does:** `RP` L44–75 hard-codes `P_LR = diag(−1,1,1,1)`, a single-axis reflection, and labels it as the Edge 22 P_LR.
- **Fix:**
  - Rewrite L94–97 and the abstract item 3 rationale. The bilateral swap is proper, so every SO(4)-invariant feature is blind. The cure comes from P_LR-odd currents `(Ω_03, Ω_12, Ω_01² − Ω_23²)`.
  - Make `RP` use the (0↔3)(1↔2) permutation matrix. It should verify that E_L, E_R and χ are invariant and that the odd currents flip.

---

## P1: important

### P1-1. Simulated and Monte Carlo results are not labeled outside §6

- **The issue:**
  - Every K10/K10b CLR commit/precision metric is an offline resampling of fixed N = 1 Muse pools (n = 46/56/60 windows). This includes 94.2% / 97.7%, the white-noise rates and 24/24.
  - The receipt itself says so: `mc_simulator_conditional_wilcoxon_holm6_given_fixed_pools`: "NOT N=600 independent EEG trials". Part C `protocol_disclosure`: "p-values are conditional on the fixed N=1 Muse 2 empirical window pools."
  - No live closed-loop session has been run (§7 confirms this).
- **Where it goes unlabeled:**
  - Abstract item 4 (`MS` L22) places "94.2% … 97.7%" and "24/24 … p_Holm2 = 0.0040" next to the real-window McNemar and N = 20 inference without any simulation label. L24 only points to §6.
  - The §5.1 and §5.2 tables carry no label.
  - The `paper.json` summary has no label either.
- **Fix:** tag every affected abstract sentence, table and `paper.json` line `[HYBRID / MC SIMULATION, N=1 pools]`. State that Part C p-values are simulator-conditional, not inferential.

### P1-2. Edges 1–11 are mapped to the wrong modules, and some described laws do not exist

- **Module ranges:**
  - `ZeroNNBCIFailureEdgeTheorems` covers **Edges 1–6** ("Six Failure-Edge Theorem Families"). The paper says 1–7.
  - `ZeroNNBCISpeechAndCouplingLaws` covers **Edges 7–11**. The paper says 8–11.
- **Edge labels:**
  - Dual-Gram zero-label recovery is **Edge 7a/7b**. Edge 8 is hub-discounting specificity and the smooth SNR gate.
  - "Edge 9d cold-bath thermal interference wall" does not exist. Edge 9 has 9a–9c, and no Rung-0 module contains "cold bath".
  - "Stationary-forgetting Sherman–Morrison & PR Coherence-Capital bounds" are not in this module (Sherman–Morrison lives in `CausalBurgShermanMorrison.lean`). Edge 11 is the ordered-trajectory dominance law.
- **Where:** `MS` L19, L47–48, L83 and `RD` L16.
- **Fix:** take the edge labels and law descriptions straight from the module headers.

### P1-3. The "152 formal theorems/lemmas" count uses no consistent rule

- **Public statement counts per module:** 35 / 16 (+2 private) / **36** (18 theorems + 18 lemmas) / 22 / 4 (+30 private) / 5 (+9 private) / 4 (+36 private) / **41** (4 theorems + 37 lemmas) / 7 (+10 private).
- **How the paper gets 152:**
  - For Edges 12–17 it counts **theorems only** (18 of 36 public statements).
  - For Edge 26 it counts **37 public helper lemmas**.
  - The 69 + 83 split inherits the same mix.
- **What a consistent rule gives:**
  - **170** public statements. I verified all 170 independently.
  - 103 if you count only declarations written as `theorem`.
  - 257 if you include private helpers.
- **Where:** `MS` L7, L17, L41, L56; `RD` L6; `paper.json`; `references.bib`.
- **Fix:** pick one rule, say what it is, and recount.

### P1-4. The audit trail is overstated

- **The count:**
  - `audits/` has **40** `.md` files plus one `.stderr.log`.
  - 3 of the `.md` files are briefs, not reports.
  - `OPUS55_ADVERSARIAL_AUDIT_EEG_BCI_2026-12-03.md` is self-declared incomplete: "The F2/F4 … check is still running".
  - That leaves **37 reports, not "41"** (`MS` L8, `RD` L7).
- **Missing audits:**
  - The **K10c pilot has no audit** (`grep -ril k10c audits/` → none), yet Pillar IV.3 claims `MEASURED (Audited)`.
  - Paper 09 itself has no audit.
- **Overstated verdict:** Edges 1–7 "PASS (R3)" (`MS` L47) leaves out what Opus R3 actually said: "PASS WITH MINOR CAVEATS (conditional)… Five P1 fixes are required before the ledger … are cited outside the repo." No closure audit exists.
- **Fix:** correct the count, label K10c as unaudited, and quote the conditional verdict.

### P1-5. Some headline numbers are not in the pinned receipts

- **Edge 8 (really 7b) zero-label numbers:**
  - The paper credits J1 (`MS` L19, L83; `RD` L16) with **70.02% (z = 7.76) and 67.51% (z = 10.13)**. These come from the **unpinned** `results_pilot_k3_unified_conv_causal_living_mind.json` (`raw_stage3_continuous_check`, conv256, 94,251 voxels).
  - J1's own 8-story results are UTS02 **0.7417** (z 7.565) and UTS03 **0.660** (z 8.425) for sync-to-frozen; double-rigid gives 0.7102 and 0.7199.
  - J1's shifted negative control (0.5109) is never reported.
- **F4c z and p:**
  - The F4c receipt gives z = **12.238**. The manuscript's 12.26 is J1's 12.257.
  - The manuscript's p = 0.0002 is F4c's floor; J1's floor is 0.0005.
- **Other unpinned numbers:**
  - The H2 v3 sensor-scaling values (0.626/0.688/0.617/0.655/0.545, `MS` L90).
  - The Broderick passive null (2-way 0.500, N400 r 0.004, L265).
- **Fix:** pin K3, H2 v3 and H2b, or quote J1's own values.

### P1-6. The Edge 22 "cure" is overstated, and the outcomes that went the wrong way are omitted

- **What the K6 Holm family shows:**
  - parity_split vs **scale_inv_base_no_gauge**: **p_Holm = 1.0** (0.5874 vs 0.5829). The "cure" only recovers what adding the gauge features lost.
  - EO/EC parity_split vs L2: **p_Holm = 0.963**. So "further improving EO/EC" (L97) is unsupported.
- **Values blanked or left out of the table (`MS` L105–106):**
  - The Rest/MI column shows "—", but the receipt has **0.7287** and **0.7438**, both below L2's 0.7474.
  - Fists/Feet, which is not in the table, *drops* from 0.5598 to **0.5108**.
  - Even-only L/R is **0.4511** (6/20 above chance). That is systematically below chance, not "blind".
- **Fix:** add the vs-baseline test, the Rest/MI values and the Fists/Feet task, and reword the abstract item 3 "cures".

### P1-7. The Kunz result is oversold, the negative control is hidden, and the "published" baseline is not published

- **The improvement over I2 is not significant.** K6 PoE vs I2 gives Wilcoxon p = **0.1048** and McNemar p = **0.0625**. The paper still calls it a "new zero-NN state of the art" (`MS` L66, L77) and reports −2.70 pp with no test.
- **The negative-control row is misreported** (`MS` L73):
  - The paper shows "—" and "Null collapse".
  - The receipt has WER **0.7346** and **QA4 38/100, p = 0.0027**, which is above chance. The QA metric is largely carried by the articulatory decoder.
- **"Published Neural Ref: RuxyTrace"** (`MS` L74–75, `RD` L15) is an untracked in-house Qwen2.5-7B-Instruct pipeline: `EXP/cache/ruxytrace/is5_summary.json`, not in git and not cited.
  - "Outperforming" holds only on WER. The neural references score higher on QA (62 and 68 vs 54).
  - Their QA is LLM-scored, which is a different metric.
  - "Millions" of weights understates 7B.
- **Fix:** report the paired tests and the full negative-control row, relabel RuxyTrace as "in-house neural reference (unpublished)", and drop "outperforming" from the abstract.

### P1-8. The K10c verbalizer claims go beyond what the receipt supports

1. **"467.5 → 111.1 → 78.9/58.6, −29%…−47%"** compares self-scored expected CE PPL. Each LM scores itself with its own tokenizer, so the rows are not comparable. The −47% figure also mixes κ = 1 with κ = 2. Use a common external scorer, as K7's `ext_mkn4_ppl` did.
2. **Frozen LLMs show no significant brain steering against their own severed control:** GPT-2 p_Holm3 = 0.65; Qwen BOS 0.48 (κ = 2) and 0.59 (κ = 1). The paper does not say that lower perplexity came with null semantic steering.
3. **"Wave 14A remains the strongest … strictly superior"** (L249) is not supported:
   - Wave 14A vs Qwen gives p_Holm4 = 0.456.
   - The highest 2-way in all of K10c is **GPT-2 ZeroShot k0 at 0.6667**.
4. **The attractor wall is attributed to the wrong configuration:**
   - The gallery shows **BOS-primed Qwen** also emitting "I am trying to create a function in Python…" (gallery L45, L51, L115, L121).
   - BOS vs no-BOS gives p_Holm4 = **1.0** (median diff −0.0009).
5. **The "monotone progression" is cherry-picked:**
   - GPT-2 goes 0.5435 → 0.5815 → 0.6667 → 0.6014.
   - Qwen κ = 1 goes 0.5163 → 0.5000 → 0.5254 → 0.5924.

### P1-9. Credit given to "4-modality" and "living lattice" is not supported by the controls

- **Broderick adds nothing:**
  - Zero-shot, phys-only gives p_bal 0.7955 / AUC 0.8619; fused gives 0.7937 / 0.8620.
  - At k = 2 (static), phys-only AUC is 0.8528 vs 0.8496 fused.
- **Kunz is inert by design:** "benchmark slot ONLY — never leaks".
- **Broderick is only n = 2, and one is a flagged subject.** The modality uses sub-001 and sub-002. Sub-001 is the subject the K8 forensic audit flagged.
- **The "living" contrast is not a coupling contrast:**
  - "dK/dt ≠ 0 vs frozen dK/dt = 0" (L222) is really adaptive mean-centering against a fixed threshold.
  - The static control's AUC (**0.9584**) is higher than the living arm's (0.9416).
  - The static control ran on 1 stream order; the living arm ran on 20.
  - In K8, `CausalMeanEMA` (mean |dK/dt| = **0.0**) reaches the same **0.9044** as the CLR.
- **Fix:** add the ablations and rename the mechanism.

### P1-10. K9 leaves out a simpler baseline that wins, and calls null results "recovery"

- **A simpler method wins under 150° drift:** `PureAnchorCentroid_k2` (no CLR) beats AnchorGated CLR k2.
  - 64ch: **0.8861 vs 0.8718**, 2 wins / 10 losses, p = 0.012 raw, 0.096 Holm.
  - 4ch: 0.7762 vs 0.7695.
  - It is absent from the `MS` L159–164 table.
- **Clean dwell shows no gain over frozen:** AnchorGated vs Frozen gives p_Holm = **1.0** at both montages.
- **Part C "restores … 0.5543–0.5727"** (L168) is not significant:
  - vs severed: p = **0.101**.
  - vs frozen-drifted: p = **0.224**.
  - The 0.5727 value comes from the **WordAnchor** arm, not the A-optimal sentence anchors.
- **"Drifted garbage (516.2 PPL)"** (L167) misreads the metric. The oracle undrifted ceiling scores 628.77. Expected CE PPL measures distance from the prior, not output quality.

### P1-11. The paper is not ready for preprint on references and figures

- Only **1 of 11** bib keys is cited (`sharpe2026paper08`).
- There is no References section and there are **zero figures**.
- Missing citations: PhysioNet (Goldberger 2000), WikiText-103, Holm, Wilcoxon/McNemar, Umeyama/Procrustes, Muse 2/LSL, RuxyTrace.
- The status line still reads "Ready to Polish for Preprint" (L5).

### P1-12. `paper.json` fails the v1 contract, and the evidence tiers are inconsistent

- **Validator result:** `validatePaper()` fails on `schema_version must be 1`.
- **Missing fields (14):** `schema_version, version, evidence_tiers, repo, subpath, license, plain_hook, abstract, contributors, lean_theorems, reproducer, receipts, audits, honest_negatives`.
- **Other schema problems:**
  - `status` is free text.
  - `lean_modules` lists modules instead of declaration IDs.
  - "HYBRID SIMULATION (Disclosed)" and "FALSIFIED / NULL" are **not** in the validator's `TIERS` list.
- **Tier inconsistencies:**
  - §1.1 is headed "Six-Tier", says "four" tiers, and lists five (L30–39).
  - The protocol registry classifies Paper 09 as `PROVEN + PRELIMINARY / EXPLORATORY` and claims "12/12 SHA-256 receipts verified", which is not true (see P2-1).
- The held slug is a deliberate owner hold, not a defect.

---

## P2: polish

**P2-1. `reproduce.py` checks much less than §8 says**

- It computes SHA-256 prefixes but **never compares them** to pinned values. No pins exist anywhere.
- I2, F4c, J1, L1 and L2 are loaded with **zero assertions**.
- Edges 24 and 25 are claimed (`MS` L285, `RP` L8) but **not checked**.
- The Edge 27a check (L110–112) is arithmetic `0.5x − 0.5x = 0`.
- The Edge 27b check is a fixed, trivially true instance, and the prior's size is never asserted.
- Keep the fix minimal: full SHA-256 values in `receipts[]`, plus headline-row asserts for the 5 unchecked receipts.

**P2-2. K7 ranges are inconsistent**

- **Range:** the abstract and README say 69.1–72.5% (pooled 71.7–76.6), §3.2 says 70.5–72.5 (73.2–76.6), and §6 says 70.5–76.6. The top of the range needs κ = 3.5 (PPL 100.86), which lies outside the quoted "34.1–54.8" PPL range.
- **"~254 severed":** K7's severed value is **196.37**; 254 comes from K9/K10c.
- **Lexical overlap:** severed `stem5_f1` is **0.0683**, higher than every steered arm, so lexical overlap is at or below the no-brain floor.
- **2-fiber ablation:** it matches the 128-fiber version (PPL 52.32 vs 54.77; 33.28 vs 34.14; semantics not significant) and is omitted.
- **Syntax glitches:** "eliminates syntax glitches" vs baseline gives p_Holm = 1.0 (only 3 of 66 segments differ).

**P2-3. K10 table and text slips**

- The shuffled p_bal is shown as `0.4886` on 3 rows (L188–190). The receipt has **0.517** (r = 4) and **0.502** (r = 8); 0.4886 is the r = 8 white-noise value.
- The raw leak "0.1740" is the r = 8 value; r = 4 is **0.1913**.
- The "3.2% / 0.0%" white-noise figures in §5.1 are K10b values; K10's own are 1.17% / 0.33%.
- The real-Muse single-word negative is omitted: p_bal 0.55, precision 0.071.
- "Never commits" (L178) contradicts the measured 1–3% false commits. Edge 27c is mean-field only, per its own HARD BOUNDARY.

**P2-4. Small numeric and statistical fixes**

- Edge 13 gain range "+2.69 to +9.31 dB": the receipt range is 1.23–9.32 dB.
- K8 offsets "+5.2 s": the maximum is 5.27 s.
- L2 80.4% leaves out the +21.4% start-order asymmetry its audit flagged.
- Burg 20/20 is shown for EO→EC only; EC→EO is 16/20.
- 128ch super-resolution comes from one subject (sub-001).
- Qwen uses **70 + 1 fibers**, not 128 (L236).
- "12.1 base PPL" is a severed self-CE value; the English prose base PPL is 15.94.
- "Median p across 20 orders" is not a valid p-value; report perm0 p = 0.0063 or the fraction below 0.05.
- For r = 8 "again 4/4", 2 of the 4 endpoints are rank-independent and give identical p-values (0.0175, 0.00067).
- N = 20 effect sizes are tiny and unreported: EO/EC AUC median +0.0066, ticks median +0.09.
- K9 B1 reports the best session and arm (session 1, static); the LivingMind arm scored 0.30/0.55 and session 2 scored 0.20/0.45.

**P2-5.** The §5.4 Muse Studio figures are not backed by any pinned receipt: <25 ms, 3.98e-13, 6.6/6.7/8.4 ms, 0/20 false locks, 6/6 tests, condition number 1.0.

**P2-6.** Edge 23c (L122) drops two Lean hypotheses: κ < κ_max with a distinct-energy pair inside a fiber, and optimality only among fiber-marginal-conserving q. Also, "four theorems … at every slot" does not fit 23d, which is a statement about a whole trajectory.

**P2-7. `references.bib` fixes**

- The `kunz2025inner` second author "Chaofei Abramovich" looks garbled. The published second author is, I believe, Benyamin Abramovich Krasa; check against the DOI.
- That entry has no volume, pages or DOI.
- `radford2019gpt2` is an `@article` with no journal; use `@techreport` or `@misc`.

**P2-8.** The tier wording and terms used inside the tables are loose. Examples: "Breakthrough" (L126), "decisively" (L223), "proves both sides" (L192). Use calibrated language.

---

## Verified claims checklist (independently confirmed)

**Reproducer and prior artifact**
- ✅ `python3 reproduce.py` passes in **0.087 s** from a clean tree.
- ✅ The prior is **102.8 KB**, SHA-256 prefix `0911e27d659084b1`, has `zero_muse2_data_baked_in = True`, and V4 orthonormality error is 1.3e-15.
- ✅ All 12 receipts and the prior/gallery are git-tracked.

**Lean**
- ✅ All 9 modules are on `foundation@main`.
- ✅ The 6 main-only modules compiled fresh from `git show main:` with Lean v4.31.0-rc1: **exit 0, no warnings**. The 3 earlier modules are byte-identical to the built worktree.
- ✅ **0 `sorry`/`admit`** (the word appears only in docstrings) and **0 `axiom`** declarations.
- ✅ My independent `#print axioms` over **all 170 public theorem/lemma declarations** gives exactly `[propext, Classical.choice, Quot.sound]` every time.
- ✅ The cited names exist: `bilateral_parity_odd_lateralization_currents_in_so4`, Edge 24a–d, 25a–d, 26a–d (`clr_crystallization_latch_false_commit_suppression_and_advance`) and 27a–c.

**Receipt numbers that match exactly**
- **K6 / I2:** Kunz table rows, I2 included (WER 0.4619/0.4889/0.5135; F1; exact 21 (20/98); within-1 42; QA 54/74; p 5.59e-10; LM PPL 11.11/16.64/15.26/233.28), and the derangement null 0.2434/0.492.
- **F4c:** 75.86 / 52.47 / 31.18 and tr_ccos 0.1462.
- **L1:** R² chain 0.1253 → 0.2373 → 0.2478 → 0.2598 (p 0.0319/0.0164, r 0.5039); Edge 13 0.092%; super-resolution 0.369 → 0.584 → 0.770 → 0.858; wPLI 0.8898; DPI min p_Holm 0.584.
- **L2:** 0.7755 → 0.8801, 80.4%, 0.9603 vs 0.8053, Burg 20/20 AUROC 0.835 p 1e-6, L/R 0.5829 → 0.5039.
- **K6 Part C:** every non-blank cell, plus Holm 0.00171 / 0.0028 / 0.01716.
- **K7:** all 6 rows × 6 columns, and N = 198 = 3 × 66.
- **K8:** 0.8178 → 0.8978 / 0.9044 ± 0.008, and the forensic offsets.
- **K9 Part A:** all 16 cells; plus cond 639.9/2713.4, 254.6/516.2 PPL and B1 values.
- **K10:** main Muse and PhysioNet rows, including ticks 9.88/9.84 and precision 0.7591/0.7831.
- **K10b:** every table row; ΔAUC +0.160 [0.053, 0.287] with 99.5% > 0; McNemar median 0.0391 (8.05 vs 1.25); N = 20 Holm-4 p-values 0.00118 / 0.0175 / 0.00118 / 0.00067 (r = 8 all ≤ 0.0175); Part C 18/24 → 22/24 → 24/24, 9.25 ticks, −2.125 [1.04, 3.17], p_Holm2 0.0040; prior invariants 0.0 / 1.956e-11 / 4.663e-15; 1,120 windows; 48 anchors.
- **K10c:** all 6 table rows, KV-cache error 5.66e-5, 15,291/16,174 = 94.54%, and the −29%/−47% arithmetic.

**Disclosures that are correct**
- ✅ GPT-2 and Qwen are consistently described as quarantined frozen `dK/dt = 0` harnesses, and the receipt confirms `zero_torch_or_transformers_imported = true`.
- ✅ The hybrid label is present in §4.1(3), the §5.2 Part C heading, §6(1) and the README row 6 caveat.
- ✅ N = 1 Muse and n = 24 K10c are disclosed in §6(4), and p_Holm4 ≥ 0.456 matches 0.4558.
- ✅ No absolute or home-directory paths leak into the paper directory.
