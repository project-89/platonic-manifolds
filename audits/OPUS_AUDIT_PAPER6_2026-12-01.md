# Claude Opus 5.5 Multi-Round Adversarial Referee Audit — Paper 6 (`v1.0.0 → v1.2.0`)

**Final Status:** **PASS (`0 P0 / 0 P1 / 0 P2`)** — All Round-1 (`1 P0 / 7 P1 / 14 P2`), Round-2 (`0 P0 / 1 P1 / 7 P2`), and Round-3 sign-off condition (`README.md:9` `19.7% → 22.1%`) verified closed.

---

## Part I — Round-3 Final Sign-Off Audit (`v1.2.0`, Verbatim)

# Round-3 Final Adversarial Audit — Paper 6 (Cross-Company Organ Harvesting & Stage S3 Living Mind Transplant, v1.2.0)
**Auditor:** Claude Opus 5.5 · **Date:** 2026-12-01 · **Mode:** Read-Only Round-3 Final Sign-Off Audit

## Overall Verdict: CONDITIONAL PASS

All 8 Round-2 findings are closed. `reproduce.py` passes end to end, and the text files and PNG metadata contain no personal information or machine paths. One new P2 sits outside the R2 items: a mispaired number in `README.md`. Fixing that one number turns this into a full **PASS** with no re-audit needed.

### Severity Table

| Severity | Count | Items |
|---|---|---|
| **P0** | 0 | — |
| **P1** | 0 | R2-P1-1 closed |
| **P2** | 1 (new, not from R2) | **R3-P2-1:** `README.md:9` (Fig 3B caption) pairs the deep `H3b` score `77.5%` with the **all-depth** No-Push value `19.7%`. The deep `d = 2, 3` No-Push value is **`22.1%`**, as given in `MANUSCRIPT.md:32`, `:283`, `:313` and in the Fig 3B panel ("77.5% vs 22.1% (No-Push) / 15.4% (Ab.)"). The `15.4%` Abelian value next to it is correctly the deep one, so the sentence mixes two definitions. **Fix:** change `19.7%` to `22.1%`. |
| Nits (non-blocking) | 4 | See below |

### R2 → R3 Closure Table

| # | R2 ID | Requirement | R3 Evidence | Status |
|---|---|---|---|---|
| 1 | **R2-P1-1** | §2.2: "deeper inside" removed; criterion (1) and $V_f \cap \mathbf{1}^\perp$ stated accurately; gains labeled `MEASURED` with no estimated $\|B\|/A$ or $c_{\max}$ | No match for "deeper inside" anywhere in the paper. `MANUSCRIPT.md:104` points to the trace-dominance criterion (1) and limits the norm reduction to $V_f \cap \mathbf{1}^\perp$. It says outright that neither $\|B_{\mathrm{rival}}\|/A$ nor $c_{\max}$ is estimated, and labels `+10.0 to +18.3 pp` **`MEASURED`**. The decoding margin $\sqrt{(1-c_{\max})/2}$ (line 99) is correctly half the minimum separation. The cited train errors match the JSON: Gemma S3 acc `0.6361` → error `0.364`, D4 `0.6983` → error `0.302`, the lowest train error among the 3 donors in both sectors. | ✅ CLOSED |
| 2 | R2-P2-1 | $\eta < 1 - 1/\lvert S\rvert$ (0.833 / 0.875 / 0.923) | `:341` (§4.4) gives $a = 1 - \eta\lvert S\rvert/(\lvert S\rvert-1)$ and all three limits. `:359` (§5.3) gives the S3 and D4 limits. I re-derived $(1-\eta)P + \tfrac{\eta}{\lvert S\rvert-1}(J-P) = P(aI + bJ)$ and it holds. | ✅ CLOSED |
| 3 | R2-P2-2 | "11 non-redundant contrasts" | `:27` and Table 9 row 7 (`:371`) read "`11` non-redundant contrasts + `1` saturated composite". "statistically independent" has 0 matches. | ✅ CLOSED |
| 4 | R2-P2-3 | "Resolution" removed from the §4 heading | The `:207` heading has no "Resolution". 0 matches in `MANUSCRIPT.md` and `README.md`. | ✅ CLOSED |
| 5 | R2-P2-4 | Accurate `sorted`/`max` description plus a full-file AST audit | Line 257 (`max(donors, key=…)`) and line 305 (`sorted(sym_set, key=repr)`) of `zero_nn/living_mind_organ_transplant.py` match the text exactly. Both sit inside `harvest_soft_gated_multimodel_bundle`, which runs from `def` at line 188 to the next `def` at line 389. `d433_body.py` has exactly 1,612 lines (`wc -l`). `reproduce.py:104-118` parses the whole file with read-only `ast.parse`; live result: **PASS, 4/4 required methods, 0 violations**. | ✅ CLOSED |
| 6 | R2-P2-5 | "by construction" only for lazy-identity; "assigned (measured)" for the rest | `:351` (§5.1) and Table 9 row 8 (`:372`) both make this split correctly: constant-collapse (`COH 0.0018–0.0045`), Qwen3-0.6B, and Phi-4-mini on $S_3$ are "assigned (measured)". | ✅ CLOSED |
| 7 | R2-P2-6 | 4 hardcoded figure strings now computed | `generate_figures.py:623` `f"({active_calls} active!)"`; `:854-857` Fig 3 footnote built from `POSTHOC_*` constants plus a computed `wta_net_pp`; `:989` `{n_f4_pass}/{n_f4_tot}`; `:220` `Aff₁₃={top5_d2_min:.0f}%`. All four render correctly in the regenerated SVGs and PNGs, which are timestamped 22:14 against the script's 22:11. | ✅ CLOSED |
| 8 | R2-P2-7 | Cosmetics | **Ticks:** every percentage axis stops at 100 and Fig 2A stops at 1.0 (`:461`). The axes that go past 100 are Fig 2C2 (call counts, 0–160) and Fig 4C (log-scale clause counts); neither is a percentage. **RMS:** `:121` reads "$1/\sqrt{64} = 0.125$; expected overlap $0$". **Timer:** `:386`, `README.md:21/27` and the `reproduce.py:8` docstring all read "~0.09 s internal / ~1.0 s end-to-end". | ✅ CLOSED |

### Non-Blocking Nits
- **N1 (§2.2, `:104`):** "reduces … strictly on $V_f \cap \mathbf{1}^\perp$" is accurate, but "strictly" can be misread as strict inequality. It would help to say explicitly that along the permutation-invariant centroid, $\|B_{\mathrm{rival}}|_{V_f}\|_2 \ge \sum_c \tilde w_c \eta_c$. Decorrelation cannot lower that floor, so the full-norm bound (2) can only show the decorrelation benefit once restricted to the complement.
- **N2 (§2.2 / Abstract):** "best single donor" is used in two senses in one sentence. For $\eta$ it means lowest train error (Gemma). For the `+18.33 pp` S3 gain in `EXP-NEXT-15` it means best test accuracy (Qwen3-4B, 33.33%). One clarifying word would fix this.
- **N3 (`generate_figures.py:380`):** the Fig 1 footnote still hardcodes `"(34/145 D1, 53/124 D3)"` instead of formatting it from `POSTHOC_FINDINGS_D15_*`. The values currently match the constants.
- **N4 (`generate_figures.py:448, :510, :710`; `:125, :223`):** the verdict labels "H2a & H2b IUT PASS", "H2c PASS" and "H2a/b/c PASS" are string literals rather than read from the JSON pass flags. They are correct against the frozen receipts. Two code comments still say "Resolution"; they are not rendered.

### Verification Receipt
- **Command:** `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. .venv/bin/python papers/06_cross_company_stage_s3_transplant/reproduce.py` → **exit 0**: "ALL 4 ANALYTICAL INVARIANT SUITES + 3/3 FROZEN JSON AUDITS PASSED IN 0.09s!" (0.71 s end to end).
- **Suite [1]:** single donors `[0, 6, 0]/18` → pooled `18/18`; Byzantine weights `0.0/0.0`; orth `5.49e-15`; symmetric $\|U-I\|_2$ `2.22e-16`; 3-cycle `0.6987 ≤ 1.3333`.
- **Suite [2]:** SO(64) orth `7.13e-15`, |det−1| `4.22e-15`, leak `0.0`.
- **Suite [3]:** cross-slot cos `0.500000`, leakage `0.0`, WTA AST 0 violations, full `d433_body.py` AST PASS (1,612 lines).
- **Suite [4]:** clean COH `0.9932`, collapse COH `0.0000`, SM telescoping error `3.55e-15`.
- **SHA-256 prefixes:** `59446d4c7eba`, `d38dcf144145`, `a36a06ad198d`, all with headline assertions PASS.
- **Provenance note:** the installed `zero_nn` reports `v0.12.0` from the uncommitted working tree. That is consistent with the documented `>= 0.11.0`, and the receipts are pinned to `2eb1ee9`.
- **Leak scan:** 0 hits for home-directory paths, the local username, or email addresses across the `.md`, `.py` and `.svg` files and the `strings` output of all 4 PNGs. `reproduce.py` resolves every path relative to the repository.
- **Figures:** visually checked all 4 PNGs. Every computed callout agrees with the manuscript (e.g., `75.00% (99.3% of static)`, `net -0.56 pp`, `3/3 Holm-3 PASS`, `45 (0 active!)`, `Aff₁₃=100%`).
- **Read-only:** no files were created, changed or deleted. Bytecode writing was off for every Python run.

**Sign-off condition:** change `19.7%` to `22.1%` in `README.md:9`. Once that is done, R3 counts as **PASS (0 P0 / 0 P1 / 0 P2)** and the commit pin with `zero_nn v0.12.0` and `EXP-NEXT-17` can go ahead.

---

## Part II — Round-2 Adversarial Audit (`v1.1.0`, Verbatim)

# Round-2 Adversarial Audit — Paper 6 (Cross-Company Organ Harvesting & Stage S3 Living Mind Transplant, v1.1.0)
**Auditor:** Claude Opus 5.5 · **Date:** 2026-12-01 · **Mode:** Read-Only Round-2 Adversarial Referee Audit

## Overall Verdict: CONDITIONAL PASS

All 22 Round-1 items are closed. Twenty are fully closed and two are closed with small residuals (P2-5 needs a commit pin at release; P2-6 left four hardcoded strings). The P0 rewrite of §2.2 is mathematically correct: I re-derived the bound and stress-tested it numerically, and it holds.

One new P1 remains. The sentence in §2.2 that links the bound to the empirical pooling gains is false in the paper's own worked model. Seven new P2s are wording, tier-labelling and figure-script items. Two of the new items correct mistakes in my own R1 report (see the note after the closure table).

| Severity | Open after R2 | What it covers |
|---|---:|---|
| **P0** | **0** | — |
| **P1** | **1** | R2-P1-1: the "decorrelation shrinks ‖B‖/A deeper inside the decoding margin" mechanism claim |
| **P2** | **7** | Noise-threshold misstatement; "statistically independent"; leftover heading; inaccurate `sorted` claim; "provably"; leftover figure literals; cosmetics |

**Scope and read-only compliance**
- The R1 report was not on disk. I recovered its full text (1 P0, 7 P1, 14 P2) from the Round-1 session record.
- Python ran only as `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python`.
- `git status --porcelain` was identical before and after.
- One scratch `git status` snapshot went to the system temp directory, outside the repository.
- `generate_figures.py` was inspected but not run, because it writes files.

---

## Independent Verification (R2)

| # | Check | Result |
|---|---|---|
| 1 | `reproduce.py` | ✅ Exit 0. All 4 analytical suites pass and 3/3 SHA locks match (`59446d4c7eba`, `d38dcf144145`, `a36a06ad198d`). The script's own timer reads 0.09 s; end-to-end wall time is about 1.0 s. No ML modules loaded. |
| 2 | Synthetic rescue | ✅ Single donors `[0, 6, 0]/18`, pooled `18/18`. Byzantine weights exactly 0.0. orth 5.5e-15, assoc 4.0e-16. |
| 3 | §2.2 counterexample (S₃ regular rep, A = 0.6, Δ = 0.4·3-cycle) | ✅ Recomputed independently: ‖U−I‖_F = 1.3973, ‖U−I‖₂ = 0.6987, bound 1.3333. |
| 4 | §2.2 bound ‖U−I‖₂ ≤ 2‖Δ‖₂/A | ✅ Derivation correct: Weyl gives ‖H−A·I‖₂ ≤ ‖Δ‖₂, and A(U−I) = Δ − U(H−A·I). Over 20,000 random draws (r = 2–24, ‖Δ‖ < A) the largest ratio to the bound was 0.548. The bound is valid but loose by about 2×. |
| 5 | Decoding-margin condition | ✅ Correct and sufficient: ‖ŷ−y*‖ < d_min/2 = √((1−c_max)/2) by the triangle inequality, and max-cosine equals nearest-neighbour on the unit sphere. It is not necessary: the 3-cycle case decodes exactly (0.699 < 0.707) although the bound (1.333) does not certify it. |
| 6 | Trace-dominance condition (1) and η_crit algebra | ✅ Recomputed under the stated trace-orthogonality assumption. η_crit = 0.5000, 0.7500, 0.6714, 0.6180. |
| 7 | `d433_body.py` (1,612 lines, `sha256:56193cd21d89214a`) | ✅ AST scan of the whole file finds 0 forbidden calls. The transitive self-method closure of the 3 audited methods (8 methods, plus `metric_pullback.apply_unit`) is also clean. |
| 8 | Time-cell slots | ✅ Bench lines 1452–1458 assign a per-fold counter, giving distinct slots 0..8 to the 9 test problems. |
| 9 | Gate arithmetic | ✅ 0.45 × 0.7194 = 0.3237. Margins 0.0176 and 0.0061 check out. Heatmap weights equal √COH. |
| 10 | Figure 4C shares | ✅ 75,663/76,800 = 98.52% and 302,859/307,200 = 98.59%. |
| 11 | Family 3 Holm values and H3c affine identity | ✅ H3c equals (H3a + 1)/2 exactly: 0.5986 and 0.5778. Holm gives 1.14e-05 for all three. |
| 12 | FINDINGS provenance tags | ✅ `results/FINDINGS_EXP_NEXT_15_*` contains 34/145, 53/124, 28/60 and 1.54e-02. `results/FINDINGS_EXP_NEXT_16_*` contains 176/180, pid 160323 and 0.0039. |
| 13 | PII and path scan of all 12 files (MD, PY, 4 PNG tEXt chunks, 4 SVG `dc:` blocks) | ✅ 0 absolute paths, usernames or emails. Front-matter authorship is intended. |
| 14 | Visual review of the 4 PNGs | ✅ Every plotted value agrees with the tables and receipts. No clipping. The R1 layout fixes are visible. |

---

## R1 → R2 Closure Table

| R1 ID | Issue | R2 Status | Evidence |
|---|---|---|---|
| **P0-1** | False "‖B‖ < A ⇒ polar = I" claim; missing cross terms | ✅ **CLOSED** | §2.2 (`MANUSCRIPT.md:92–99`) now: symmetric case gives exact recovery; non-symmetric case has a counterexample, the 2‖Δ‖/A bound and the decoding margin; trace-orthogonality is stated in (1). Checks 3–6 confirm. New issue R2-P1-1 concerns the sentence that applies this, not the bound itself. |
| **P1-1** | η = ½ "cliff-breaking" claim never shown on real donors | ✅ CLOSED | η_crit is labelled a "stylized pairwise heuristic / hypothesis" (`:101–103`). Synthetic super-critical and empirical sub-critical results are separated in the Abstract (`:25`, `:30`), Introduction (`:45`), §2.2 and ledger row 2. ρ_err is now called a proxy. Gemma η values (0.364/0.302 and 0.363/0.436) match Tables 2 and 3. |
| **P1-2** | H3c is an affine copy of H3a | ✅ CLOSED | Disclosed at `:19`, `:27`, `:234`, the Table 4 footnote, `:320`, ledger row 7 and Fig 3C. The missing Fam 3 per-fold arrays are disclosed. "Statistically independent" wording remains (R2-P2-2). |
| **P1-3** | "Resolves the Phase Duality" rests on a non-significant result | ✅ CLOSED (one residual) | p = 0.0525, 10/6/4 W/T/L and "matches or exceeds" appear everywhere. The §4 heading still says "Resolution" (R2-P2-3). |
| **P1-4** | Overbroad provenance statement | ✅ CLOSED | `:14` and `:18` amended. Inline `[FINDINGS_EXP_NEXT_1x v1.1.0]` tags verified against the FINDINGS files (check 12). |
| **P1-5** | Pilot unpinned, unaudited, selected after seeing test results | ✅ CLOSED | §4.1 grading box, ledger row 4, Table 10 "no commit pin", and Fig 3C labels "Exploratory Pilot" and "unpinned". |
| **P1-6** | Noisy-Ear text misapplies the ½ cliff | ✅ CLOSED (new error in replacement text) | The "half-way to the cliff" sentence is gone and coherent-rival noise is listed as future work (`:341`, `:359`). The replacement "recoverable for all η < 1" is wrong (R2-P2-1). |
| **P1-7** | "Matches the 810-call mosaic verbatim" | ✅ CLOSED | "Overall accuracy" plus per-domain values at `:29`, `:51`, `:183`, `:196` and in the README. |
| P2-1 | `det R` should be `sgn(det R)` | ✅ CLOSED | `:119–120` |
| P2-2 | `op_pr_delta` naming | ✅ CLOSED | Table 2 caption |
| P2-3 | Loops below the stated threshold | ✅ CLOSED | `:75`, `:183`, `:195` |
| P2-4 | "2²⁰" Wilcoxon wording | ✅ CLOSED | "Ties-dropped … 2^m" at `:146`, `:163`, `:251` |
| P2-5 | Runtime claim and version pin | ✅ CLOSED (needs pin at release) | Banner logs installed v0.12.0 plus the frozen v0.10.0/v0.11.0 commits; floor is `>= 0.11.0`. The only diff against `HEAD` in `zero_nn` is the version bump and the `goc_battery_and_mouth` import, so all 11 imported functions are byte-identical to committed v0.11.0. Paper 6 itself is still untracked (`?? papers/06_…`), so pin it at commit. |
| P2-6 | Hardcoded figure strings | ✅ CLOSED (four residuals) | Most strings are now computed from JSON or from the declared `POSTHOC_FINDINGS_*` constants. Four remain (R2-P2-6). |
| P2-7 | Cosine shown as a percentage | ✅ CLOSED | Fig 2A axis "(0–1)", values 0.868/0.506 |
| P2-8 | Fig 1A labels | ✅ CLOSED | 1-decimal labels (disclosed in the caption), clearer title, "cos." removed |
| P2-9 | Fig 3 layout | ✅ CLOSED | 75.56% static line visible and labelled; Panel C splits Confirmatory and Pilot |
| P2-10 | "Exact uniform chance" | ✅ CLOSED | `:277` gives 10/20/20% per domain |
| P2-11 | Knife-edge Phi-4 exclusion | ✅ CLOSED (as a disclosure) | `:258` and ledger row 5 give both margins. No sweep over gate constants, which is acceptable for a preprint. |
| P2-12 | Time-cell slot reuse | ✅ CLOSED | `:121` slots 0..8; bench verified (check 8) |
| P2-13 | WTA wording and AST coverage | ✅ CLOSED | Wording fixed (`:301`). AST now covers `query_recall`, `_integrate_c0_ode` and `_physical_mouth_readout`; the whole-file claim is true (check 7). A new inaccuracy in the sibling claim is R2-P2-4. |
| P2-14 | Attacker realism and OOV | ✅ CLOSED | `:256–257` and `:351` (by-construction H1b, degenerate-only suite); 118/180 OOV now stated in the text |

**Corrections to my own R1 report:**
- R1 said `d433_body.py` "contains 11 argmax uses elsewhere". All 11 are mentions in comments or docstrings; there are 0 calls. The manuscript's whole-file claim is correct.
- R1's suggested P1-6 wording ("isotropic … recoverable for all η < 1") was itself wrong. The authors adopted it, and it is now R2-P2-1.

---

## Remaining P1

**R2-P1-1: the claim that decorrelation shrinks ‖B‖/A "deeper inside the decoding margin" is false in the paper's own model** (`MANUSCRIPT.md:104`)
- **Quote:** "…cross-company pooling nonetheless outperforms the best single donor … via error-decorrelated variance reduction (shrinking ‖B_rival|V_f‖₂ / A_true deeper inside the decoding margin)."
- **Why it fails on the orthonormal fiber.** On the orthonormal regular-representation fiber that §2.2 uses for its own counterexample:
  - Every permutation rival E_c fixes the all-ones (centroid) direction.
  - Therefore ‖B|V‖₂ = Σ w̃_c η_c = 1 − A_true exactly, however decorrelated the rivals are.
  - Measured with the synthetic rivals from `reproduce.py`, ‖B|V‖₂ is 0.364 for one rival and still 0.364 for three distinct rivals.
  - 2‖B‖/A = 1.145 in both cases, well above the 0.707 margin.
  - So the operator-norm bound cannot register decorrelation at all.
- **What happens on a centred fiber.** Decorrelation only helps on the complement of the all-ones direction (‖B‖₂ falls from 0.364 to 0.243). With these rivals that brings the bound to 0.763, just under a centred simplex's margin of 0.775. That depends on an assumption §2.2 never states.
- **"Deeper inside" is unsupported.** It asserts that the real pooled sectors lie inside the margin, but no one has estimated this. Inside the margin, 1-step transport is exactly recovered. The pooled test accuracies (S₃ 60.00%, D₄ 66.67%) measure multi-step 6-way decoding, so they cannot confirm that.
- **The bound does not explain the synthetic rescue either.** There ‖B|V‖ = 0.55 > A = 0.45, so the bound's precondition ‖Δ‖ < A fails.
- **Fix (text only, no number changes):**
  - Delete "deeper inside the decoding margin".
  - Say decorrelation acts through the trace-dominance criterion (1): the rival-alignment term falls from η to η(1 + (N−1)ρ)/N.
  - For the operator-norm route, state that it only helps on V_f ∩ 1^⊥, where R* and the rivals disagree.
  - State that neither ‖B‖/A nor c_max is estimated for real donors, and keep the "+10.0 to +18.3 pp" gains labelled as `MEASURED`, with no mechanism claimed as proven.

## Remaining P2

1. **Wrong recovery threshold for uniform wrong-state noise** (`:341`, `:359`). Uniform wrong-state noise does not have mean-zero error (E ≠ 0). Its expected moment is P(aI + b·11ᵀ) with a = 1 − η|S|/(|S|−1), so exact polar recovery holds only for η < 1 − 1/|S|. I confirmed the thresholds numerically: 0.833 for S₃, 0.875 for D₄, 0.923 for Aff₁₃. η = 0.25 is far inside these limits, so no result changes. Replace "for all η < 1" with "for all η < 1 − 1/|S|".
2. **"11 statistically independent hypothesis passes"** (`:19`, `:27`, `:234`, `:251`, `:320`). The contrasts share arms:
   - `soft8` fold accuracies are identical to `soft4`, and both feed H1a–H1c.
   - H2a–H2c share the primary arm.
   - H4a and H4c share the ungated arm.

   They are non-redundant contrasts, not statistically independent tests. Say "11 non-redundant contrasts".
3. **Leftover "Resolution" in the §4 heading** (`:207`). This is the last trace of P1-3. Rename it, for example "Soft Coherence-Gated Pooling".
4. **Inaccurate `sorted` claim in §6.1** (`:389`). The text says `sorted` appears once in `living_mind_organ_transplant.py`, "for deterministic donor-name iteration". In fact:
   - Line 305 sorts the state vocabulary (`sorted(sym_set, key=repr)`), not donor names.
   - Line 257 uses `max(donors, key=…)`, the disguised-argmax pattern the audit forbids, to pick the top-COH donor. The text omits this.

   Both are offline, label-free harvesting steps outside recall and WTA, so the zero-argmax claim for the WTA path still holds. Correct the sentence. Also consider having `reproduce.py` AST-audit the whole `d433_body.py` file: the WTA ring also calls `present_and_learn`, which the three-method audit does not cover.
5. **"Provably" mixes evidence tiers** (`:351`). Only lazy-identity zeroing is provable by construction (g_spatial = 0). Constant collapse gets COH of 0.0018–0.0045 and is zeroed by the threshold. The Qwen3-0.6B and Phi-4-on-S₃ exclusions are measured outcomes, and the second sits on a 0.0176 knife-edge the paper itself discloses. Replace "provably" with "assigned (measured)" for those cases.
6. **Four hardcoded strings remain in `generate_figures.py`** (P2-6 residual). All are currently true:
   - Lines 605–607 still key the "(0 active!)" note on row position `yi == 4`.
   - Line 831's footnote hardcodes "176/180 … margin 0.0039–0.0260, net −0.56 pp" instead of using the `POSTHOC_FINDINGS_D16_*` constants.
   - Line 958 prints "ALL 3 Holm-3 PASS" without checking the verdicts.
   - Line 210's title hardcodes "Aff₁₃=100%".
7. **Cosmetic nits:**
   - Accuracy and cosine axes run to 120–160% (Figs 1A/B, 3C, 4A/B) and to 1.3 (Fig 2A).
   - "Expected overlap O(1/√64) = 0.125" (`:121`) describes the RMS overlap; the expected overlap is 0.
   - "< 0.5 s" refers to the script's internal timer (0.09 s); end-to-end wall time is about 1.0 s.

---

**Conditions for PASS:**
- Rewrite the `:104` parenthetical (R2-P1-1).
- Correct the η < 1 − 1/|S| threshold (R2-P2-1).
- Commit Paper 6 together with the `zero_nn` version bump, and record the commit `reproduce.py` was verified against.

The remaining P2s are recommended polish. No reported number, table, figure value or receipt needs to change.

---

## Part III — Round-1 Adversarial Audit (`v1.0.0`, Verbatim)

# Adversarial Audit — Paper 6 (Cross-Company Organ Harvesting & Stage S3 Living Mind Transplant, v1.0.0)
**Auditor:** Claude Opus 5.5 · **Date:** 2026-12-01 · **Mode:** Read-Only Adversarial Referee Audit

## Overall Verdict: CONDITIONAL PASS

Every number I checked in Tables 1–10 matches the frozen receipts. The SHA locks match, the Holm-3 corrections recompute with 0 mismatches, and `reproduce.py` passes. One statement in the §2.2 derivation is mathematically false, and seven claims are overstated or not independent. None of these changes a reported number, but all of them must be fixed in the text before release.

**Scope notes**
- The receipt named in the brief, `results/stage_s3_living_mind_organ_transplant_results.json`, does not exist. The paper consistently and correctly uses `results/stage_s3_living_mind_transplant_pilot.json`, and that is the file I audited.
- Nothing was modified. `git status` is identical before and after, no `__pycache__` was created, and `generate_figures.py` was inspected but not run because it writes files.

| Severity | Count | What it covers |
|---|---:|---|
| **P0** | **1** | False "sufficient condition ⇒ polar factor = I" claim in §2.2 |
| **P1** | **7** | The η = ½ "cliff-breaking" law is never shown on real donors; H3c is redundant with H3a; the "Phase Duality resolved" claim rests on a non-significant comparison; overbroad provenance claim; unaudited pilot; noise-model framing; "verbatim" overclaim |
| **P2** | **14** | Notation, naming, figure literals and layout, wording, sensitivity disclosures |

---

## Independent Verification Checklist

| # | Check | Result |
|---|---|---|
| 1 | SHA-256 of the 3 receipts (`59446d4c7ebadde1`, `d38dcf1441450546`, `a36a06ad198d8f88`) | ✅ match the 12-hex and 16-hex prefixes |
| 2 | Table 10 locks: prereg `5bd5bfca…`, collector `a98586b4…`, bench `c5522e5a…`, transplant `3e9e51c3…`, problems `f88ecec0…`, traces `8d0cae11`/`e3be568b`/`47468985` | ✅ (the `qwen3_06b` trace prefix was cut off in my output and is not verified) |
| 3 | `d433_body.py` SHA on disk equals `56193cd21d89214a` | ✅ |
| 4 | Pinned commits `c21d5599bb2f` and `2eb1ee929c33` exist; `git_dirty == False` in both receipts | ✅ |
| 5 | Table 1, all 12 rows: means, diffs, 95% CIs, W/T/L, `p_raw`, `p_holm` | ✅ |
| 6 | Table 2, all 36 cells: 1-step accuracy, COH, holonomy defect, PR | ✅ |
| 7 | Table 3: train 1-step, parse/truncation, EM and MC6 by domain; wall times sum to 3,769.49 s | ✅ |
| 8 | Tables 4–8, including all 12 CIs | ✅ |
| 9 | Holm-3 recomputed from `p_raw` for all 24 hypotheses | ✅ 0 mismatches |
| 10 | Exact Wilcoxon recomputed from `fold_accs`: H1a 4.578e-05, H1b 1.907e-06, H1c 0.033203 (= 272/8192), H2b 1.907e-06 | ✅ |
| 11 | Gate thresholds θ = 0.3000 / 0.4464 / 0.3237; weights w = √COH; all 4 Byzantine donors and Qwen3-0.6B at exactly w = 0 | ✅ |
| 12 | Global invariants: orthogonality 1.0231e-14, det 1.1324e-14, Noether 1.7764e-15, commutator 5.6891e-15 | ✅ |
| 13 | Pilot pillars 1–4 (73.33%, 520 races, 75/15, 75,663 filler steps, 660,152 B = 644.68 KB) | ✅ (step-shuffled W/T/L not re-inspected) |
| 14 | The 4/180 WTA flip claim at fold level | ⚠️ Partial. Fam 2 minus Fam 1 per fold = −1/9 (fold 2), +1/9 (fold 4), −1/9 (fold 16), net −1/180. The wrong→wrong flip and the problem ids are not in any receipt. |
| 15 | η_crit arithmetic: 0.5000, 0.7500, 0.6713, 0.6179 | ✅ algebra correct (derivation flagged as P0/P1) |
| 16 | Embedding is a group homomorphism into SO(64); G^op is invariant under conjugation; time-cell inner product 0.50 | ✅ |
| 17 | Polar sufficient condition in §2.2 | ❌ counterexample (P0-1) |
| 18 | `reproduce.py` | ✅ exit 0, 0.20 s, 3/3 receipts PASS, 0 ML modules loaded, single donors [0, 6, 0]/18 vs pooled 18/18 |
| 19 | `generate_figures.py` | ✅ relative paths only; ⚠️ hardcoded literals (P2-6) |
| 20 | Visual check of `fig1`–`fig4` PNGs | ✅ no clipping; values agree with the tables; P2 polish items |
| 21 | Path/PII scan of all 12 files (MD, PY, SVG `dc:` metadata, PNG tEXt) | ✅ 0 absolute paths, usernames or emails (front-matter authorship is intended) |
| 22 | Zero-ML guard | ✅ none of torch, mlx, transformers, jax, tensorflow or sklearn loaded after `import zero_nn` |

---

## P0 Findings

**P0-1 — §2.2's "sufficient spectral guarantee" is false as stated** (`MANUSCRIPT.md:91`, and its use at `:89–96`)
- **Quote:** "‖B_rival|V‖op < A_true … ensures A I_r + R*ᵀB|V is strictly positive definite so its polar factor is I_r (and hence R̂_pool|V = R*|V)".
- **Why it fails:** the polar factor of N = A·I + X equals I only when N is symmetric positive definite. In general R*ᵀB is not symmetric.
- **Counterexample in the paper's own S₃ setting:** take the regular representation, A = 0.6, and B = 0.4·P where P is a free 3-cycle. Then ‖B‖ = 0.4 < A, but ‖polar(N) − I‖_F = **1.397**. Argmax decoding happens to survive. A simpler case: ‖polar(I + 0.3J) − I‖ = 0.411 for the 2-D rotation generator J.
- **Second problem:** the "R* beats every rival Q" inequality on line 90 drops the cross terms ⟨R*, E_c⟩ and ⟨Q, R*⟩. It only holds when the rivals are trace-orthogonal to R*, as in free (regular) actions.
- **Fix:**
  - Restrict the exact statement to the case where R*ᵀB|V is symmetric.
  - Otherwise state that the polar factor lies in a neighbourhood of I controlled by ‖B‖/A, plus an explicit decoding-margin condition.
  - Add the orthogonality assumption to line 90.
- **Impact:** no reported number changes.

## P1 Findings

**P1-1 — The "breaking the η = ½ cliff" law is never shown on real donors** (`:28–29`, `:44`, `:93–96`, `:166–168`, `:266`)
- η_crit is derived from a single pairwise comparison, Q = E_k. It is a heuristic, not a law.
- In every real sector, the best gated-in donor is already below the cliff (train 1-step error η < 0.5):

  | Experiment | S₃ best donor η | D₄ best donor η |
  |---|---|---|
  | EXP-NEXT-15 | Gemma 0.364 | Gemma 0.302 |
  | EXP-NEXT-16 | Gemma 0.363 (Qwen3-4B 0.459) | Gemma 0.436 |

- The pooled gains are therefore consistent with ordinary variance reduction. Rescue above η = ½ is shown only synthetically, in `reproduce.py`.
- A 1-step error rate is not a coherent-rival rate. The claim that ρ_err "coincides with the empirical wrong-state agreement" (line 93) is asserted, not derived.
- **Fix:** label η_crit as HYPOTHESIS. Reword the Abstract and Introduction to "synthetically demonstrated; empirically, pooling exceeds the best single donor by +10.0 to +18.3 pp in sub-critical sectors."

**P1-2 — H3c is an exact affine transform of H3a, so "12/12" counts one result twice** (`:236`, `:304`, `:31`)
- The joint score equals (outer accuracy + distractor survival) / 2, and survival is 1.0 in every arm:
  - 0.925 = (0.85 + 1)/2
  - 0.5986 = (0.1972 + 1)/2
  - 0.5778 = (0.1556 + 1)/2
- W/T/L (19/0/1) and `p_raw` (3.81e-06) are identical to H3a.
- The Fam 3 receipt also has no per-fold arrays, so H3a–H3c cannot be re-tested from the receipt.
- **Fix:** disclose that H3c is not independent when survival saturates. Add Fam 3 per-fold arrays to future receipts.

**P1-3 — "Soft gating resolves the Phase Duality" rests on a non-significant comparison** (`:29`, `:52`, `:265–266`)
- Recomputed soft4 vs `sharp_fused_p4`: **10/6/4, exact Wilcoxon p = 0.0525** (uncorrected, descriptive). D₄ accuracy is identical (66.67% for both), so the whole +6.11 pp comes from S₃.
- The other half of the claim is strongly supported: vs `raw_equal_pool_4model`, p = 4.9e-04.
- **Fix:** report p = 0.052 explicitly. Say soft gating "matches or exceeds" sharp weighting rather than "resolves".

**P1-4 — The provenance statement is overbroad** (`:14`)
- **Quote:** "Every empirical claim … derives strictly from three frozen archival receipts … and their … audit reports".
- These numbers appear in **no** receipt; they come from the `FINDINGS_*` documents:
  - 34/145 and 53/124 decorrelation counts
  - post-hoc +10.56 pp (11/5/4, p = 1.54e-02) and +17.78 to +27.22 pp (p ≤ 1.37e-04)
  - 28/60 order-invariant sequences, Gemma `flip_v` 53.8%, 6/8 modal states
  - 176/180 WTA match, the 4 flips, pids 160313/160323/160391/160445, margins 0.0039–0.0260
  - recall cosine min/max 0.9999999999999998 / 1.0000000000000004
- `audits/` contains **no pilot audit report**.
- **Fix:** amend line 14 to "three receipts plus audited `FINDINGS_EXP_NEXT_15`/`_16` v1.1.0", and tag the values sourced from FINDINGS.

**P1-5 — The Stage S3 pilot is unpinned, unaudited, and tests an arm selected after seeing the test results** (`:201–207`, `:390`)
- The pilot receipt has no `git_head`, `git_dirty` or `zero_nn_version` field.
- Pillar 1 tests the `equal_pool` arm, which was chosen *after* it won on the same seed = 15000 test set (the H3c refutation).
- It then reports uncorrected p-values (p ≤ 1.91e-05 vs the LLMs, 19/1/0 vs Abelian).
- **Fix:** grade the pilot `PRELIMINARY / EXPLORATORY`, disclose the selection-on-test, and add "unaudited, no commit pin" to Table 10.

**P1-6 — The noisy-Ear framing misapplies the cliff** (`:330`)
- **Quote:** "25% action corruption — half-way to the Wave 17-B single-donor cliff".
- The bench (`bench_exp_next_16_stage_s3_confirmatory.py`, around line 1137) draws a **uniformly random wrong state**. That is isotropic noise, which §2.2 itself says is recoverable for all η < 1. The ½ cliff applies only to coherent rival operators.
- **Fix:** remove or reframe the sentence. Optionally list a coherent-rival noise test as future work.

**P1-7 — "Matches the 810-call mosaic verbatim" is factually overstated** (`:28`, `:50`, `:175`, `:188`)
- Only the overall accuracy coincides (113/180). Per domain the results differ:

  | Domain | Routed-270 | Mosaic-810 |
  |---|---|---|
  | D1 | 31.67% | 33.33% |
  | D3 | 56.67% | 55.00% |

- **Fix:** "matches the 810-call mosaic's overall accuracy".

## P2 Findings

1. **Embedding formula** (`:111`): the text writes `R ⊕ [det R]`, but the code uses `sign(det R)` (`zero_nn/living_mind_organ_transplant.py:79`). The orthogonality identity holds only with the sign. Write sgn(det R).
2. **`op_pr_delta` naming** (`:179`, `:185`): the JSON key holds PR itself (lazy identity = 1.0; maximum 3.92 ≤ M = 4), not a delta. Rename it, or caption it "PR(G^op)".
3. **Loop threshold** (`:73`): the text says loops are included when |L| ≥ 3, but the receipt has `h2b_min_loops_bot3 = 2`. Disclose that H2b's bottom cells include 2-loop cells.
4. **"Exact two-sided 2²⁰ Wilcoxon"** (`:138`): with ties the enumeration is 2^(nonzero folds), e.g. 2¹⁵ for 10/5/5 and 2¹⁹ for 19/1/0. The values are correct under ties-dropped ranking; fix the wording.
5. **Reproducer claims** (`:374`): the text says "< 0.1 s"; I measured 0.20 s. The banner prints `zero_nn v0.12.0`, an uncommitted working-tree bump that adds `goc_battery_and_mouth`, while the paper claims v0.10.0–v0.11.0. Pin the commit that `reproduce.py` is tested against.
6. **Hardcoded figure strings** in `generate_figures.py`. All are currently true, but they contradict the README's "loaded directly from JSON". Compute them from the JSON instead:
   - lines 551–552: "(18/0/2", "(14/4/2"
   - line 497: "20/0/0 wins across ALL 3"
   - line 611: "(0 active!)", keyed on the row position `yi == 4`
   - line 688: "cos=1.000000"
   - line 881: "H1a/b/c ALL 20/0/0"
   - line 936: "(20/0/0)"
   - line 211: "D2=100% Top-5"
   - lines 266 and 939: "3/3 PASS" and "ALL 3 Holm-3 PASS"
7. **Cosine shown as a percentage**: Fig 2A y-axis ("Closure Cosine (%)", `generate_figures.py:449`) and caption (`:175`, "86.8% vs. 50.6%"). Use the raw cosine (0.868 vs 0.506).
8. **Fig 1A labels**:
   - The title "D2=100% Top-5" is cryptic.
   - S₃/D₄ labels are integer-rounded (52% / 68% vs 51.67 / 68.33 in the text).
   - The abbreviation "cos." for companies reads as "cosine".
9. **Fig 3 layout**: the Panel A annotation box hides the static-argmax line at 75.56%. Panel C mixes four metrics from two experiments on one axis.
10. **"16.67% (exact uniform chance)"** (`:267`): only the aggregate is 1/6. Per domain the scores are 10%, 20% and 20%.
11. **Knife-edge Phi-4-mini excision on S₃** (`:248`): COH 0.3061 vs θ 0.3237 (margin 0.018), and only 0.006 above the absolute floor θ_abs. The S₃ gain hinges on this one exclusion. Report the gate's sensitivity to its constants.
12. **Time-cell slots** (`:113`): there are 16 orthogonal slots but 18 items per fold in Fam 2, so at least 2 slots are reused. The "⟨kᵢ, kⱼ⟩ = 0.50" guarantee covers identical prompts in *distinct* slots only. Clarify how slots are assigned.
13. **WTA claims** (`:291`, `reproduce.py:80–94`):
    - "Prove genuine physical WTA operation" is a non sequitur. Disagreement with argmax does not prove physicality, and a seeded race is deterministic.
    - The AST audit covers only the wrapper. It hands off to the d433 `query_recall` (its body is clean, but `d433_body.py` contains 11 `argmax` uses elsewhere). Make the AST audit cover the functions it calls.
14. **Attacker and weak-donor realism** (`:247`, `:261`):
    - H1b passes by construction once w = 0: the soft4 and soft8 `fold_accs` are identical.
    - The Byzantine suite contains only the two degenerate attack types the gate was designed to catch. Add an adaptive attacker, such as a random bijective permutation operator or a partial-identity donor.
    - The Qwen3-0.6B single-donor score of 15.74% includes 118/180 test OOV. State this in the text, not only in the table column.

---

**Strengths to preserve:** the 9/12 result in EXP-NEXT-15 is reported in full, with the H3a/H4c nulls and the H3c refutation. The 4/180 WTA micro-flips, the single-donor mirror-isomorphism blind spot (§5.1), the discrete-versus-continuous Lie-group scope (§5.2) and the closed-world Ear limit (§5.3) are all disclosed. The No-AI / pure-physics framing is consistent throughout.

**Conditions for PASS:**
- Correct P0-1.
- Apply the P1-1 through P1-7 rewording and labelling (all are text-level).
- Re-run `make site-test` / `reproduce.py` against a pinned commit.
