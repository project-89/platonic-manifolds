Track B is fully audited and the draft findings are saved to the plan file. I'm now waiting on the background agent's Track A / Paper 4 / hygiene sweep before I write the final report.

# CONV-014 Referee Report (zero_nn v0.5.0)

I audited all three repos read-only: no files were edited and no benchmark was re-run. I went through Track B line by line myself. A read-only helper agent swept Track A, Paper 4 and hygiene; I re-checked its important claims by hand, and items I did not re-check are marked *(agent only)*. The full report is also saved in the plan file.

## 1. Verdict: **CONDITIONAL PASS — 0 P0 / 2 P1 / 12 P2**

- **Data and statistics are clean.** I found no leakage, no wrong number and no statistical error.
- **Track B matches its frozen data.** Every headline in the findings matches the results JSON, and the Holm adjustments recompute exactly.
- **Hashes verify.** All 9 recorded Track B SHA-256 hashes match the files on disk.
- **Both P1s are about framing and provenance,** not the data.

## 2. Findings

### P1-1 — The Tier-2 comparators in B2-(ii) score at or below chance, and no document says so
- **Chance levels:** chance for Joint In-Sentence is 16.7% on `test_d1` (3-way × 2-way) and 12.5% on `test_d2` (4-way × 2-way).
- **`test_d2` comparators:** flat 10.0%, abelian 12.5%, BOW 10.8%. Their MatSubj scores (20.0 / 24.2 / 18.3%) are below the 25% chance level.
- **`test_d1` comparators:** abelian 17.1% and BOW 20.8% are about at chance. The only comparator clearly above chance is flat (27.5%), and that is the one contrast that fails (p_holm6 = 0.078).
- **Consequence:** "5/6 PASS" is largely NPD measured against chance. The finding that NPD beats chance (30% vs 12.5% on depth 2) still stands.
- **Affected text:** `FINDINGS_TRACK_B:58-60, 168-187, 247` (in both repos) and `MANUSCRIPT.md:278`.
- **Fix:** add a chance column to the Tier-2 table and one sentence saying the comparators are at chance.

### P1-2 — The top-level indices headline an auditor-computed MKN-4 baseline that has no receipt
- **Where:** `CL README.md:14`, `PM README.md:86` and ledger lines 34/174/178 all say "beating … true recursive MKN-4 82.14 → 76.51 (20/0)".
- **What the primary documents say:** the Track A findings (`:67, 120, 154`) and the manuscript (`:256, :313`) correctly label 82.14 as post-hoc and computed by the Opus R1 auditor.
- **No receipt exists:** 82.14 is in no results JSON, and no recursive MKN-4 code exists. `generate_figures.py:53` hardcodes it.
- **What was actually preregistered:** the H12 20/0 win is against the non-standard 4-gram baseline at 85.65.
- **Fix:** relabel 82.14 as post-hoc in the indices, and either commit the auditor's script and output or drop the number.

### P2 (minor)
1. **B1 DOF labels are counted inconsistently.**
   - The O(4)^4 arm is 24 continuous + 4 binary (`bench:816`); the O56 oracle is 24 continuous + 8 binary.
   - Continuous DOF is equal (24) in all three arms, so calling O56 "Higher-DOF" (prereg `:83`) rests only on sign bits.
   - The oracles actually carry more shared parameters (P_in, P_out and Q, `bench:343-349`), so this favours the oracle and doesn't hurt the headline.
2. **The B2-(i) Holm-8 family was narrowed without disclosure.**
   - The prereg (`:113`) implies 16 contrasts. The code tests the fiber-bundle arm on Role-100 only and the NPD arm on Nested-60 only (`bench:2703-2710`).
   - Findings `:55` cites the fiber-bundle arm's Nested-60 scores, which were never tested.
3. **B3 contrast 3 uses the forward-tuned shift (η=0.2) for a bidirectional metric** (`bench:2327`). This is the weaker comparator, so it favours the hero. It's shown in the table but missing from the deviation list.
4. **B3 counts the same items twice.**
   - The 80 sentence-level "bidirectional" values are 40 sentence frames × 2 directions, but the bootstrap treats them as 80 independent units.
   - At word level, forward and reverse are exactly equal for any symmetric reflection (the JSON shows fwd = rev = −0.008000). No verdict changes.
5. **The cluster-purity labels are arbitrary.**
   - `bench:1362` labels function tokens by `2 + (tid % 4)`. I checked the GPT-2 token IDs: `" the"` (262) and `" that"` (326) both get label 4.
   - So the 90.0% purity figure is slightly inflated.
6. **Two preregistration deviations are undisclosed.**
   - The prereg (`:117`) puts the 60 nested pairs in the Tier-2 test set, but Tier 2 never evaluates them.
   - The identity and BOW arms get fitted orthogonal readouts instead of the preregistered bare R = I.
7. **`FINDINGS_TRACK_B:257` says the artifacts are "currently untracked in git".** That is no longer true: they are tracked at wayfaring commit 0ebd8d19e. There is still no pre-run commit proving the preregistration came first; the bench file was last modified 42 s before the run.
8. **"Closure" wording outruns the findings.**
   - `PM README:96` says "Closes R2-P1-1" and ledger `:180` says the same. Findings `:51` says B1 does not overturn that result.
   - The "Compositional Algebra Closure" titles sit next to the B2-(i) 0/4 + 0/8 and the B3 4/8 nulls.
9. **"PROVEN (Lean 4)" labels on CONV-014 / Paper 4** (`PROGRAM_MAP:20`, `PM README:86`) contradict `MANUSCRIPT.md:326`, which says the B1 identities are not Lean theorems.
10. **`PM README:86` credits 614.41 → 504.24 to "Procrustes gauge transport".** 504.24 is the fiber bundle plus relaxation. The same row drops the "token-tied linear recurrence" scope for B1.
11. **Library and reproducer drift.**
    - The `fiber_bundle_lm.py:11-12` docstring names functions that don't exist.
    - *(agent only)* `reproduce.py` asserts only the positive headlines, not the nulls or the B3 split.
    - *(agent only)* The Lean node count in `PM README:92,138` is stale (2,545).
12. **Audit-file and ledger hygiene** *(agent only; ledger line numbers confirmed).*
    - Committed audit files start with a CLI sign-in banner.
    - The wayfaring `FABLE_AUDIT_FIBER_BUNDLE_50K_LM_R1` file contains only a usage-limit message.
    - Ledger `:176` (the "parity on all 15,727 transitions" claim) and `:183` ("4/4 byte-identical") are misworded.

## 3. Track B audit

**B1 is correct within its stated scope.**
- I re-derived the B1-a and B1-b interaction identities and checked them against the oracle's forward pass (`bench:429-434`). The tie rule plus the maximum difference of ≤ 4.9e-14 produces exactly 50.00% / 16.67% / 50.00%.
- The Adam learning rate, step count and lack of convergence cannot affect the chance-locked metrics, because the theorem holds for any parameters.
- No hidden DOF helps the hero arms.
- Every JSON value matches the findings, as does the Wilcoxon result (2/2²⁰ × 6 = 1.144e-5).

**B2-(i)**
- λ* was selected on validation data only (it sits at the top edge of the grid, which is disclosed).
- The nulls are reported honestly: the G12 MRR result is a near-significant *loss*, with CI [−0.061, −0.010].
- The +30 pp fiber-bundle-plus-identity result is labelled exploratory everywhere I checked, including Paper 4.

**B2-(ii)**
- Train and test nouns and verbs are verified disjoint (`track_b_probes.py:66-69`).
- Operators are indexed by cluster, not by word, and the clusters are fitted only on calibration tokens. Depth-2 templates never appear in calibration.
- I found no leakage.
- The 30.0 / 10.0 / 12.5 / 10.8 figures and all six Holm-adjusted p-values recompute exactly.

**B3**
- The 4.33e-16 double-negation error holds by construction (R² = I), so it tells us nothing about language.
- I re-derived the formula behind the involutory reflection, and it is correct.
- Contrast 8 checks out: 0.023271 − (−0.001006) = 0.024277, with permutation p 0.0003 → Holm 0.0015.
- The R = I column equals the negated comparator for contrasts 1–7, so the token-deletion disclosure is correct.
- The word-level ≤ 1e-14 gate failed as coded (1.002e-07). This is disclosed, and the float32 explanation is consistent.

**Preregistration**
- The pass rule (p < 0.05, CI lower bound > 0, Δ > 0) is applied correctly everywhere.
- Seven deviations are disclosed. Three are not (P2-2, P2-3, P2-6).

## 4. Track A, Paper 4 and the cross-repo checks

- **Track A** *(agent; I spot-checked the key items)*:
  - Row t uses only tokens ≤ t, and the context resets at article boundaries.
  - Counts come from train only, and nothing is updated during scoring.
  - Every arm normalizes over the full 50,257-token vocabulary.
  - The exact Wilcoxon and Holm-12 reproduce all 12 p-values.
  - The 20 test chunks are article-disjoint; 15/15 hashes match; pytest passes 43/43; `reproduce.py` exits 0.
  - Paper 4 Tables 7 and 8 match the JSONs.
- **Hygiene:**
  - There are no `<local-home>/` paths in platonic-manifolds.
  - None of the three commits contains cache/`.npz`/`.pt` files.
  - The three protected modules are unchanged since f1182af.
  - The platonic-manifolds copy of the Track B findings differs from the wayfaring one only by redacted (now dead) links. The Track B JSON is byte-identical.

## 5. Strengths and what a hostile referee would attack next

**Strengths**
- Unusually candid null reporting.
- The R = I token-deletion control.
- Exact algebraic invariants.
- Full hash provenance, a results JSON left untouched, and CPU-only isolation.

**Likely attacks**
1. **B1 is a theorem presented as an experiment.**
   - A 20/0/0 Wilcoxon against an arm that is identically 50% has no empirical content.
   - Single-step anchors already identify each operator, so "held-out pairs" and "zero-shot triples" generalize trivially.
   - Per-step normalization breaks the lock, so B1 constrains no composer this program actually uses.
2. **The B2-(ii) result is NPD against chance,** and the gain sits mainly in MatSubj. That is consistent with simply deleting the clause nouns rather than with the R_super operator. It needs a span-deletion-only arm and a flat baseline that also gets two state vectors.
3. **The +30 pp fiber-bundle-plus-identity lift may be an artifact of unit-normalizing a tiny order residual.** It needs a residual-scale control before it is preregistered.
4. **The λ criterion all but guarantees the top grid edge,** because its product term rises almost monotonically with λ.
5. **B3 contrast 8 shows selectivity without efficacy.** R_not distorts polar words more than neutral ones, but it does not move them toward their antonyms (Δ = −0.008 out of sample).
6. **The bootstraps ignore clustering** by noun/template (Tier 2) and by sentence frame (B3).
7. **Nothing anchors provenance:** there is no pre-run commit for the preregistration, and no receipt for 82.14.
