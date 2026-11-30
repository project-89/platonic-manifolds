# Paper 4 (v1.0.0) Adversarial Audit Report

## Verdict: **CONDITIONAL PASS**

There are no P0s. Every headline result, table value, Holm contrast, preregistration hash and live invariant I checked holds against the JSONs. Six P1s need fixing before this becomes a clean PASS: one wrong number, two misattributions, one claim about p-values for tests that were never run, one Lean claim with no receipt, and a figure script that hardcodes more numbers than the README admits.

I modified nothing in any repository. The only file I wrote is the session plan file.

## Severity Table

| P0 | P1 | P2 |
|:-:|:-:|:-:|
| **0** | **6** | **19** |

## Independent Verification Table

| Check | Result |
|---|---|
| `reproduce.py` (run with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../..`) | ✅ Exit 0. 6/6 invariants and 7/7 SHA-256 + headline checks pass in 0.14 s (about 2 s wall time including imports). |
| `pytest -p no:cacheprovider -q` | ✅ 43 passed in 2.50 s |
| Numbers in the manuscript and README vs the 7 JSONs, Findings and audits | ✅ About 1,240 values checked by three parallel read-only passes, with spot re-checks by me. All tables (1–8) match cell by cell. All Holm-6, -7, -8, -10 and -12 contrasts match. |
| Preregistration SHA-256, hashed in memory | ✅ `d43bc69b4c23…` and `0e8c7feb588e…` match both the files and the JSONs |
| Lean receipt `lean4_coherence_capital_lohe_verification.txt` | ✅ 19 theorems (2 rooted + 17 math), `f24a8f7b4`, 2,431 nodes, 0 sorry, `[propext, Classical.choice, Quot.sound]`, all 8 cited theorem names present |
| Wave 12 Lean (`0ac350751`, 2,551 nodes) | ❌ No receipt anywhere in the repo (P1-5) |
| Figure provenance: regenerated in memory and compared to the committed files | ✅ Fig 3 and Fig 4 are pixel-identical. ⚠️ Fig 1 and Fig 2 have identical text (56/56 and 69/69 labels) but different layout (heights 1763→1739 px and 1827→1822 px). All 8 files exist and the PNGs are 300 DPI. |
| Machine-path leak scan for the string `'/' + 'Users/'` (`.md`, `.py`, `.svg`, `.png`) | ✅ 0 hits. SVG metadata contains only the date and the Matplotlib version. |
| Track A Holm labels | ✅ H6 is vs the random-sphere null (−13.71) and H7 is vs static CC (−13.16). The body text is correct; the Table 7 cell order is reversed (P2). |
| Track B Holm-8 split | ✅ Contrasts 1, 4, 5 and 8 pass. Contrast 8 is the one attributable to the reflection (1/8). Contrasts 1, 4 and 5 pass only because the "not" token is deleted (3/8, also achieved by R = I). Contrasts 2, 3, 6 and 7 are nulls (4/8). |
| `tests/test_fiber_bundle_lm.py` wording at MANUSCRIPT:270 | ✅ Accurate: `b_t` rows 0–3 are bit-exact, target NLL rows 0–2 are bit-exact, and a fixed-rotation stand-in is used. The test file's own comments overclaim (P2). |
| Zero-LLM-tuning claim | ✅ Pillar 3 `alpha_sent` is locked on the LM validation set. B2-(i) λ\* is selected on a WikiText val split with no LLM involved. |

## P1 Findings

**P1-1: Nearest-neighbour cosines attributed to the wrong arm.** `MANUSCRIPT.md:113`
- The sentence is about `CC_dirJW_p1.0`, but `king → throne 0.835, kings 0.801, prince 0.788` and `gravity → gravitational 0.849, orbital 0.795` are the `CC_dirJW_p0.5` values (`part1_nearest_neighbors.CC_dirJW_p0.5`).
- The p1.0 values are 0.8138, 0.7838, 0.7665 and 0.8273, 0.7662.
- **Fix:** either write "(`CC_dirJW_p0.5`: king → throne 0.835 …)" or substitute the p1.0 values.

**P1-2: The Fable R2 commuting witness comes from a different seed set and had extra help.** `MANUSCRIPT.md:175, 178, 186`; `generate_figures.py:529–548`
- The 93.43% (min 86.36%) result was measured on the Round-2 seeds 42611–42630, decoding over all 32 nouns (`audits/FABLE_AUDIT_ORGAN4_PROCRUSTES_50K_R2_2026-11-29.md:60, 75`).
- Fig 3A draws it on top of the fresh-seed (42711–42730) abelian bar at 12.35%, as if the two were comparable.
- Line 178 also drops Fable's own caveat that the family was found "with generator knowledge and gradient search".
- **Fix:** label it "Fable R2 witness (seeds 42611–42630; found with generator knowledge + gradient search)" in the caption, the Table 4 footnote, line 178 and the figure annotation.

**P1-3: P-values claimed for comparisons that were never tested.** `MANUSCRIPT.md:227`
- The text says "`p_holm10 = 1.0` against all non-BOW comparators".
- The Holm-10 family (`pillar4_compositional_probes.paired_contrasts`) only tests Procrustes against identity, abelian and ridge_raw (G12), and against identity (Q14).
- There is no test against `cc_ordered_uv_unif`, `cc_ridge_linear_unit_rot` or `cc_permuted_gauge_null`.
- **Fix:** "`p_holm10 = 1.0` against the tested non-BOW comparators (identity, Abelian, Ridge-raw)".

**P1-4: The "97.6% NLL" share is wrong; it should be 98.0%.** `MANUSCRIPT.md:259, 268`; `generate_figures.py:791`
- `0.1446 / 0.1481` divides an overall-NLL difference (0.144565) by a chunk-mean difference (H5 = 0.148114).
- On one consistent definition the share is 0.144565 / 0.147537 = **98.0%**, and the chunk-mean basis gives 97.99%, so both agree.
- The error was inherited from Opus R1's Notes (line 116) and the Findings (line 70).
- **Fix:** replace "`97.6%` NLL (`0.1446 / 0.1481`)" with "`98.0%` NLL (`0.1446 / 0.1475`)" in all three places.

**P1-5: The Wave 12 Lean claims have no receipt.** `MANUSCRIPT.md:9, 123, 324` ("Spine verified"); `README.md:14`
- The text claims `0 sorry` and `2,551` nodes for `ChiralStrategyAndGaugeComposition.lean @ 0ac350751`.
- No `lean4_*` receipt exists for it. Fable R2 (`:40`) and R3 (`:49`) both state "I did not build the Lean file".
- **Fix:** either archive a `#print axioms` / `gen_views` receipt like the Coherence Capital one, or change the §6.2 Audit cell to "Not independently built (Fable R2/R3)". Also qualify "0 sorry" on lines 9 and 22 as receipted for `CoherenceCapitalPlatonicLohe.lean` only.

**P1-6: `generate_figures.py` hardcodes empirical callouts beyond the permitted references.**
- The permitted post-hoc constants are 93.43/86.36, 513.14 and 82.14. The script also hardcodes these strings:
  - `:272` "-4.60 pp"
  - `:371` "-17.4" and `:373` "-76.6"
  - `:388–389` "1.91e-5" and "3.2×–5.5×"
  - `:426` "0 / 80"
  - `:731` "2.29e-5", "37%" and "63%"
  - `:791–792` "98.1%", "97.6%" (the wrong value from P1-4), "-0.26", "19/0/1", "1.89e-4", "12/12", and the post-hoc **"+0.100 / +0.091"**
  - `:843–844` "6/6", "1.14e-5", and the post-hoc Fable R1 **"99.9%" / "62.0%"**
  - `:897–898` "30.0% vs 10.0/12.5/10.8%", "0.0006", "0.0% D2 (0.8% D1)"
- This makes the claim in `README.md:43` and `generate_figures.py:8` false ("load … numerical callout values directly from … JSON").
- **Fix:** compute these values from `preregistered_contrasts_12`, `paired_contrasts_20chunks`, `part_b1…paired_contrasts_holm6` and the `tier2` keys. Move the remaining post-hoc audit constants (+0.100/+0.091, 99.9/62.0) into named `POSTHOC_AUDIT_*` constants with a source comment. Reword README:43 accordingly.

## P2 Findings

1. **`MANUSCRIPT.md:114`:** "`5.3×` faster (`18.34 s` vs `134.06 s` build …)". 5.3× is the per-word ratio (1.523 / 0.288). The build-time ratio is 7.3×. **Fix:** "5.3× faster per word (0.288 vs 1.523 ms); build 18.34 vs 134.06 s".
2. **`MANUSCRIPT.md:15`:** "`1,004/1,004` non-timing JSON values". 1,004 is the total leaf count, of which 32 are timings, leaving 972 non-timing. **Fix:** "all 1,004 JSON leaves (972 non-timing)".
3. **`MANUSCRIPT.md:82`:** "400 accepted steps … 100% of runs" is wrong for `coherence_capital_burg_b1_a1`, which has 300 steps and no `final_rel_grad`. `stop_reason` appears only in the Findings. **Fix:** scope it to the five `p=*` arms.
4. **`MANUSCRIPT.md:113`:** `p_holm10 = 0.2024` belongs to the +1.00 pp T10 contrast, whose delta is not printed. The +0.25/−0.35 pp values and `‖M‖_F ≈ 6,493` appear only in the Findings. **Fix:** print +1.00 pp and tag the Findings-only values.
5. **`MANUSCRIPT.md:27` vs `:206`:** the abstract range "−10.0 to −25.8 pp" leaves out `cc_mean` (−30.50/−32.00), which the body counts as an "operator family". **Fix:** say "non-BOW operator families" in the abstract, or widen the range to −32.0.
6. **`MANUSCRIPT.md:310`** (Ledger row 8): "`597.04` sweeps 10 continuous arms 20/20". The Holm-tested sweep is for 614.41. Relax wins per chunk but only one contrast is receipted. **Fix:** cite 614.41 (9 Holm contrasts) plus relax vs gauge.
7. **`MANUSCRIPT.md:159`:** the heading "All 10 Holm Contrasts" reads as if gauge wins all 10. **Fix:** "9 gauge-vs-comparator + 1 relax-vs-gauge".
8. **`MANUSCRIPT.md:132, 270`:** the parity figures ≤1.194e-7 and ≤2.317e-7 are mean-NLL differences. The per-token maxima are 3.49e-6 and 3.56e-6. **Fix:** label them "mean-NLL parity".
9. **`MANUSCRIPT.md:134`:** the grid-edge list leaves out the `lam_ridge_fixed = 0.05` bottom edge. "~704.6" is Fable R2's estimated OLS bound, not a measured value. **Fix:** add the edge and attribute the bound.
10. **`MANUSCRIPT.md:159`:** the Frobenius norms 3.91/10.53/16.27 are from the UW bank only; in the WW bank, `ridge_fixed` is 8.80, below 11.31. **Fix:** name the bank.
11. **`MANUSCRIPT.md:262`:** the cell "H6/H7: −13.71/−13.16" is ordered opposite to the row label `static_cc / rand_null`, and MRR is shown as "0.372" at 3 dp (actual 0.3717/0.3721). **Fix:** write "H7/H6: −13.16/−13.71" and "0.3717/0.3721".
12. **`MANUSCRIPT.md:293`:** `p_holm8 = 0.333` belongs to the forward-tuned abelian shift (−0.001855), not to the bidirectional −0.000662 shown next to it (which has no Holm test). **Fix:** cite the matching arm.
13. **`MANUSCRIPT.md:114`:** "`1.19e-8`" is the c = 1e-3 value only. **Fix:** "≤ 1.19e-8".
14. **`MANUSCRIPT.md:59`:** says the identities are "verified live in reproduce.py". In fact:
    - KKT τ\*(p) and the c ∈ [1e-170, 1e160] overflow safety are tested only in `tests/test_coherence_capital.py:275, 377`.
    - `reproduce.py:146–171`'s Nyström fixed-point check is a pure-NumPy algebraic tautology. It never calls `zero_nn` and does not test maximality.
    - `reproduce.py:303` `z_sup_same == 0.0` is trivially true.
    - `reproduce.py:257` checks the ridge solver's own defining equation.
    - **Fix:** rephrase line 59, and label these checks as closed-form consistency checks.
15. **Post-hoc audit-only values have no JSON record:** 513.14, 82.14, ΔNLL 0.0716/0.0419, +3.68, the τ>1 deltas, +0.100/+0.091, 35,702 rows, 99.9%/62.0%, 0.9838 and "10:04Z". They are internally consistent but cannot be reproduced from the repo. **Fix:** archive a post-hoc receipt JSON.
16. **Reproducibility of the committed state:** HEAD is v0.4.2, while `zero_nn/fiber_bundle_lm.py` and `tests/test_fiber_bundle_lm.py` are untracked and `pyproject.toml` / `__init__.py` (v0.5.0) are uncommitted. The paper's "`zero_nn v0.5.0`" claim only holds for the working tree. **Fix:** commit these files before release.
17. **`figures/fig1*.png`, `fig2*.png`:** these are not pixel-reproducible from the current script (layout drift only; labels identical). **Fix:** regenerate them.
18. **`audits/OPUS_AUDIT_PAPER4_v1_2026-11-30.md`:** this is a 211-byte stub containing a CLI sign-in warning, not an audit. **Fix:** delete it or replace it; do not commit it as an audit record.
19. **Minor wording:**
    - `tests/test_fiber_bundle_lm.py:54, 60` comments overclaim a "full Gibbs row" check.
    - `MANUSCRIPT.md:26` and `:138` call the 107.86 model "KN-3" in one place and "Tri-KN2" in the other.
    - In abstract item 2, the insertion sentence follows `CC_dirJW_p1.0`, but Part 1B uses p0.5.
    - `dim/n_pos ≈ 1.09` (`:86`) and Qwen 34.25% raw (`:115`) come from the Findings only; the 34.25% source is outside this repo.

## Epistemic-Rigor Checks (Required Check 4)

| Item | Status |
|---|---|
| (a) Lean theorems vs test-verified identities | ✅ The separation is clean for Coherence Capital (§2.1, §6.2). ❌ Wave 12 is unreceipted (P1-5). |
| (b) Pillar 1: R2-P1-1 93.43% witness, −1.73 pp outer-role deficit | ✅ −1.73 pp, 2/1/17 and p = 6.599e-4 are disclosed. ⚠️ The witness's seed set and generator-knowledge caveat are missing (P1-2). |
| (c) Pillar 2: ρ = 0 scope and grid edges | ✅ The ρ = 0 / "not a commutator effect" scope is explicit. ⚠️ One grid edge is omitted (P2-9). |
| (d) Pillar 3: retrieval negative, Procrustes-relative order contrasts | ✅ Correct, and "relative to `cc_procrustes_gauge`" is stated. ⚠️ Abstract range (P2-5). |
| (e) Pillar 4: Holm-10 null, 56.7–80.0% shift-removed negation range | ✅ The range is recomputed exactly. ❌ The "all non-BOW" overreach (P1-3). |
| (f) Track A: H2/H3 split, H12 vs true MKN-4, chunk-0 scope, grid edges, test wording | ✅ −5.29/−8.90 (37/63%), −9.14 vs −5.63, chunk-0 scoping, grid edges and test wording are all accurate. ❌ The 97.6% figure (P1-4). |
| (g) Track B: B1, B2-(i), B2-(ii), B3 caveats | ✅ B1 exceptions (99.9% / 62.0%) are disclosed. The B2-(i) exploratory caveats and the B2-(ii) 3-bank / no-span-deletion / 40-way caveats are present. B3's 1/8 + 3/8 (R = I) + 4/8 split is exact, and the transfer null is honestly scoped. |

**To reach PASS:** fix the six P1 items above. All are text, label or figure-script edits; none changes a headline result or verdict. Rerun `reproduce.py` and regenerate the figures afterwards.
