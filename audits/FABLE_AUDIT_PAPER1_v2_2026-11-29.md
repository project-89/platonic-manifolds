Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 4 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Adversarial Pre-Publication Audit — Paper 1 v2.0.0

## Overall Verdict: CONDITIONAL PASS — 0 P0, 14 P1, 16 P2

Every table cell and figure value that has a raw artifact matches it. The P1s are overclaims, unlabeled statistics, three displayed-math errors, unsupported audit/Lean status claims, and provenance gaps.

The audit was read-only (plan mode), so nothing in either repo was changed and the report is saved only to the plan file. `reproduce.py` passed 3/3 runs in 0.05–0.06 s and `tests/test_zero_nn_invariants.py` passed 10/10. `generate_figures.py` was reviewed statically and its four PNGs inspected, not re-run.

`M<n>` below means `MANUSCRIPT.md` line n. I also used two sources outside your list: the Foundation git tree, and `experiments/zero_nn_platonic_plm/FINDINGS_E6_v4.md`, because no E6 v4 artifact exists in the canonical repo.

## P0 Blockers
None. P1-1 is a hard release gate.

## P1 Must-Fix Findings

**P1-1. The 2,407 Lean total has no receipt, and `CausalBurgShermanMorrison.lean` is not on Foundation `main`.** (M9, M26, M46, M291, M301; `README.md:12`)
- Foundation `main` is `11d395545` at 2,388 nodes (`generated/program_status.md:9`; CONV-010 title and status line).
- The 19-theorem module exists only on `feat/causal-burg-sherman-morrison-lean` (`ac9b8d54d` / `548c8e680`), verified in its own 2,275-node tree.
- 2,407 = 2,388 + 19 is arithmetic, not a build.
- CONV-010 wrongly says the 2,352 unification already included CausalBurgSM; git shows that merge (`4fa967bdd`) was 2,256 + 96.
- Fix: do not substitute the SHA until a receipt shows `gen_views OK — 2407 nodes`, `foundationctl check` PASS at 2,407, and 19/19 axioms on `main`. Then correct CONV-010.

**P1-2. The truncation errors 0.016% / 0.143% / 1.362% are in neither cited source.** (M28, M68)
- `results_analytical_theory_suite.json` does not contain them.
- `reproduce.py` prints 0.009% / 0.087% / 0.927% on its random sphere, and 29.46% at β = 5.
- The three values appear only in the v1 manuscripts.
- Fix: persist the 900-entity computation to a JSON and cite it, or replace with the reproducible values. Disclose the β = 5 error.

**P1-3. The Isotropy–SNR "universal law" is contradicted by the paper's own data.** (M30, M141, M162–168, M317; `generate_figures.py:116–171`)
- The 50.3% point is the older run's unregularized `nystrom_t=0.0` (eigenvalue floor 1e-6).
- The same-benchmark regularized whitening `tikh_nys_t=0.0` (η = 0.05) scores 58.70% combined, inside the 58.5–60.1% plateau, and 65.88% test. Fig 1A omits it.
- In R3D v3.2 that whitened arm is the best solver on both cohorts (46.40% / 34.02%), with Burg at PR 189/192 second.
- "Indexed solely by PR" fails at both ends:
  - `burg a=5` at PR 217.6 scores 57.49%, against 50.3% at PR 218.5.
  - Boltzmann `b5_l1` at PR 24.8 scores 47.4%, against about 40% interpolated on the nematic curve.
- The only nominally significant downturn contrast is p = 0.0495 unadjusted.
- Fix:
  - Delete "universal spectral law", "not an implementation quirk" and "indexed solely by".
  - Say unregularized whitening collapses while η-regularized whitening stays on the plateau and wins on R3D.
  - Plot `tikh_nys_t=0.0` on Fig 1A.
  - Describe Module 21 as a two-zone spiked-model theorem.
  - Change ledger row 7 to "Scoped".

**P1-4. "Local Burg ODE matches closed-form Resolvent" is an accuracy coincidence, not convergence.** (M29, M129; `generate_figures.py:247`)
- The tie is on Cohort B only (45.859% vs 45.874%, 0.015 pp); Cohort A differs by 0.58 pp.
- PR is 188.9 vs 106.6 on B and 188.4 vs 144.3 on A, so the spectra differ.
- Fix: write "ties the Resolvent in accuracy on Cohort B despite a different spectrum", or add a Gram/CKA comparison.

**P1-5. R3D v3.2 p-values are one-sided and unlabeled; one CI claim is false.** (M29, M117–130)
- The JSON field is `p_one_sided_signflip`; 0.0042 is 42 × the 1e-4 permutation floor.
- The V3 > 2D Holm values (0.0238–0.0279) depend on one-sidedness.
- "Positive 95% CIs on every cure" fails for Heat Kernel on Cohort B: CI [−0.02, +6.96], `p_holm42` = 0.29.
- Fix: label "one-sided sign-flip, 10,000 perms, floor" and restrict the CI sentence to Burg, Resolvent and whitened t=0.

**P1-6. Four audit-status claims are not supported by the records.** (M19, M33, M243, M247)
- No Fable empirical audit of R3D v3.2 exists in `audits/`; only the Lean module was audited.
- The overnight Round-2 verdict is "CONDITIONAL PASS — 0 P0, 0 P1, 13 P2"; the manuscript drops "conditional".
- The Opus E6 v4 record is a CONDITIONAL PASS from a session with no file access ("could not check hashes, file timestamps or code"). Hash and inter-query-coupling closure is author-verified in `FINDINGS_E6_v4.md` §2.
- M243 attributes `cos_bs1 = 1.000000` to all four tracks; it is E7-only.
- Fix: state each status exactly.

**P1-7. E6 v4 `p_holm = 0.0002` is mislabeled.** (M33, M252, M257–259)
- `FINDINGS_E6_v4.md:68` gives the PRIMARY pooled p as the raw bootstrap floor, `p = 0.0002`.
- The "Holm-Adjusted p" column mixes raw-floor and Holm values.
- Fix: write `p ≤ 0.0002 (bootstrap floor, single primary endpoint)` and split the column.

**P1-8. The confirmatory raw artifacts are not in the canonical repo, and Fig 4 is entirely hardcoded.** (`generate_figures.py:555–568, 630–636`; `README.md:37`)
- No E6 v4 results or findings file and no `e7_frontier_gpu_results.json` exist under `platonic-manifolds/`.
- `FINDINGS_E7.md` links are dead `file://experiments/...` paths.
- The E6 values in Fig 4 are never cross-checked, while the README says figures read "strictly from `../../results/*.json`".
- Fix: ship the E6 v4 and E7 result JSONs plus `FINDINGS_E6_v4.md`, and load Fig 4 from them.

**P1-9. Math: the mean term is off by a factor of N.** (M53, M57 vs M59)
- F as written gives a gradient of −(γ_m/N)·z̄, but the flow shows −γ_m·z̄.
- Fix: use −(γ_m N/2)‖z̄‖² in F and −(γ_m/2N)·1ᵀX1 in the square completion, matching `zero_nn/nematic_lohe.py:101,110`.

**P1-10. Math: the Sherman–Morrison telescoping formula is false under the manuscript's own indexing.** (M218–223)
- M218 defines S_t as including z_t, so z_tᵀS_t⁻¹z_t equals q_t/(1+q_t), not q_t.
- Fix: define S_t := ε₀I + Σ_{τ<t} z_τz_τᵀ, P_t = S_t⁻¹, u_t = P_t z_t, P_{t+1} = P_t − u_t u_tᵀ/(1+q_t).

**P1-11. Math: "Higham's convex Nearest Low-Rank Correlation Matrix … trap-free … unique global" is wrong as stated.** (M14, M60)
- The problem is convex over the full elliptope; the rank-D sphere factorization is non-convex.
- Fix: say "Burer–Monteiro factorization of the convex NCM; empirically reaches the convex optimum (CKA 0.9991)", or state the rank condition.

**P1-12. §6 reports depth selectively.** (M32, M214–215)
- At m=16, D=32, the γ=8 running-sum nematic falls from 88.5% at S=16 to 21.5% at S=32.
- γ=4 falls to 39.5%, and the Huber arms to 22.5–31.5%.
- The findings doc shows this; the manuscript's "constructive deepening" does not.
- Fix: add the S=32 numbers.

**P1-13. `reproduce.py` step [7] is a vacuous "audit".** (`reproduce.py:294–316`; M330)
- It checks only that each file exists and parses; a missing file prints `[--]` and the success banner still appears.
- Fix: pin SHA-256 hashes and assert headline values (for example 0.6861, 0.5724, 0.0222, 0.45859), or reword to "confirms presence".

**P1-14. Living-world law 2 omits the non-significant test.** (M195, M205, M318)
- The relation-cluster `p_holm9` for Burg tracked vs frozen is 0.1086, omitted while the relation p is quoted for law 1.
- "Strictly preferable" is contradicted by the auto-γ tie (+0.16 pp, p = 1.00).
- Fix: report both p-values and write "Burg-specific, about −1 pp".

## P2 Optional Polish Notes

**Terminology and math wording**
1. "Cumulant expansion" is a second-order moment/Taylor truncation.
2. The "Huber" filter λ/(λ+ε) is the Tikhonov/Wiener filter.
3. (1+s²/σ²)² amplifies the squared noise-to-signal functional `ncNoiseToSignal`, not "noise-subspace variance" (M30, M165).
4. At M168, r switches from rank to correlation; "< 1/r²" reads as nonsense.
5. Tr(K₊) should be Θ(N), and the scaling is not Lean-proven ("proving why", M29). "Scales linearly" rests on two points from different cohorts (M128).
6. M101 says "Adding quantum entropy"; it should be "Replacing by".
7. "Five full-rank families" conflicts with §3.2, where Nyström and trace-matched Lohe keep a hard cutoff.

**Selective or loose numbers**
8. The uniformity match (−3.727 vs −3.704) holds only at γ=20; auto-γ gives −3.87 and Nyström −3.90.
9. Rounding:
   - "0.01 pp" is 0.015 pp.
   - +7.36 should be +7.37 (Heat B, Resolvent A).
   - The cell-ratio minimum is 1.04×, not 1.06×.
   - `FINDINGS_E6_v4.md` has CI lower bound 18.49 at line 68 and 18.45 at line 117.
10. M196's Δ sign is reversed for the row it sits in.
11. "2,066 base nodes" (M295) is a stale branch total and does not reconcile with 2,407.
12. The Boltzmann sweep stops at PR 68; "Falsified" should be "not observed in tested grid".

**Undisclosed caveats**
13. Lohe 5-LLM arms are `train_converged: false`.
14. cos 0.9977 is from n=25.
15. The E7c 79 drugs were gated on ≥4/5 baseline recall.
16. The 65.0% figure compares a 3-draw mean to a single draw.
17. 50.02%, 34.09% and 57.23% are audit-side values not in any JSON.

**Code and release hygiene**
18. `reproduce.py`: the C4 check is hand arithmetic rather than a library call; "full-rank" is asserted only by PR ordering; the symmetric-case equality is printed but not asserted.
19. `generate_figures.py`: many annotation strings are hardcoded (lines 154, 164, 178, 247, 338–340, 361–365, 445); the E7 token check is substring-only and returns silently if the file is missing.
20. Paper files are uncommitted; `figures/` and `generate_figures.py` are untracked.

## Verified Audit Checklist

| Section | Result |
|---|---|
| §2 InfoNCE identity, Gram r, timings, uniformity | Identity correct and JSON-exact; truncation numbers orphaned (P1-2); mean term (P1-9) |
| §3.1–3.3 water-filling, Fiedler, Nyström t=1/2, Schatten-p, Heat Kernel, Burg, Jordan–Wielandt bound | All derivations re-derived and correct; Schatten caveat present |
| §3.4 R3D v3.2 table (28 cells, PR, WF_PR, ΔE, ECFP4) | All match JSON; P1-4, P1-5 |
| §4 Pareto tables (60+ cells, CIs, p, val-selection) | All match JSON; P1-3 |
| §5.1 online insertion | All match |
| §5.2 5-seed ablation, Holm-9, Regime B | All match; P1-14 |
| §6 causal prefix, SM invariants, MQAR, speed law | All match; P1-10, P1-12 |
| §7 E6 v4 | All match `FINDINGS_E6_v4.md`; P1-7, P1-8 |
| §7 E7a / E7b / E7c | All match `FINDINGS_E7.md`, including H-E7c.2, classcent, E7a null, H-E7b.1 fail |
| §8 Lean counts 38 / 19 / 26 / 8 / 5 | Confirmed by logs and source; all cited theorem names exist |
| §8 Lean total 2,407 | Not verified; main is 2,388 (P1-1) |
| §9 ledger: P0-1, P0-2, small-ridge Burg | Present and exact; rows 7 and 10 overclaim |
| No "Opus-Certified"; answer-class scope | Clean; audit-status precision (P1-6) |
| `reproduce.py` | Non-vacuous for invariants 1–6; step [7] vacuous (P1-13) |
| `generate_figures.py`, Figs 1–3 | Data-driven and match JSON; Fig 1A omits one arm |
| Fig 4 | Values correct but hardcoded (P1-8) |
| `<home>/` path leaks (md, py, svg, png) | None |


---

# Round-2 Remediation Verification Audit — Paper 1 v2.0.0

Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 4 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Round-2 Remediation Verification — Paper 1 v2.0.0

## Verdict: CONDITIONAL PASS — 0 P0, 0 P1, 8 P2

All 14 Round-1 P1s are closed in the four paper files, and I found no new P0 or P1. The conditions are repo-level coordinator items outside the Paper-1 agent's ownership, listed at the end.

The audit was read-only (plan mode), so nothing in either repo was changed. I did not re-run `lake build`, `foundationctl check` or `generate_figures.py`. Figures 2–3 and the test suite were not re-inspected.

## P1 status

| ID | Status | Evidence |
|---|---|---|
| P1-1 | CLOSED | Foundation `main` = HEAD = `1a48860a995e…`, and `307a84a17` is an ancestor. The module's SHA-256 `6031cd0c…` matches the receipt both on disk and in the `main` blob. The module has 19 theorems and 0 `sorry`; `program_status.md` says 2407. The receipt shows `gen_views OK — 2407 nodes`, `PROGRAM CHECK PASS … 2407 Lean nodes` and 19/19 standard axioms. |
| P1-2 | CLOSED | 0.009% / 0.087% / 0.927% match `reproduce.py` output exactly; the 29.460% error at β = 5 is disclosed. |
| P1-3 | CLOSED | "Universal law", "implementation quirk" and "indexed solely" are gone. `tikh_nys_t=0.0` (58.70% / 65.88%, PR 205.16) is in the table, the text and Fig 1A. Ledger row 7 reads "Scoped". |
| P1-4 | CLOSED | Now "ties in balanced accuracy on Cohort B within 0.015 pp despite higher PR"; the Cohort A gap of +0.58 pp is stated. |
| P1-5 | CLOSED | P-values are labelled one-sided, 10,000 permutations, with the floor. The CI sentence is restricted to Burg, Resolvent and whitened t=0; Heat Kernel B (CI [−0.02, +6.96], 0.2912) matches the JSON. |
| P1-6 | CLOSED | All four statuses now match the audit records: E6 v4 conditional pass without file access, E7 conditional pass with 11 P1s, overnight "CONDITIONAL PASS — 0 P0, 0 P1, 13 P2", and no Fable empirical audit of R3D v3.2. `cos_bs1` is scoped to E7a–c. |
| P1-7 | CLOSED | Raw-bootstrap and Holm columns are split and match `FINDINGS_E6_v4.md`. The "two-sided" label is confirmed by `eval_e6_v4_gpu.py:225–228`. |
| P1-8 | CLOSED in paper scope | Fig 4 parses E7a/b/c from `../../audits/FINDINGS_E7.md` and fails loudly if it is missing. I ran both parsers in isolation and every value matches the manuscript. E6 bars are read from `MANUSCRIPT.md` §7.1. README and manuscript disclose the provenance and no longer claim Fig 4 loads from `results/*.json`. |
| P1-9 | CLOSED | F, the square completion and the gradient are now consistent, and match `zero_nn/nematic_lohe.py:101–112`. |
| P1-10 | CLOSED | S_t is now the prior accumulator (τ < t); the recursion and the telescoping sum are correct. |
| P1-11 | CLOSED, with a P2 residue | The Burer–Monteiro framing is correct; the new rank-condition parenthetical is imprecise (P2 #1). |
| P1-12 | CLOSED | The S = 32 degradation is reported (88.5% → 21.5% / 39.5%; Huber 22.5–31.5%) and matches the JSON. |
| P1-13 | CLOSED | Step [7] pins 12-hex SHA-256 prefixes and asserts headline values on all 9 JSONs. It passed 9/9 on 3/3 runs in 0.05 s, and a missing file now raises unless `--allow-missing-artifacts` is passed. |
| P1-14 | CLOSED | Both p-values are reported (0.0336 objects, 0.1086 relations, ns). The wording is "Burg-specific", and the auto-γ tie is stated. |

## Round-1 P2 items
Of the 20 listed, 17 are closed, 2 are partial (items 5 and 19) and 1 is open (item 20, uncommitted files).

## Open P2 (paper scope)
1. **Burer–Monteiro parenthetical (M63).** "Non-convex in Z when D(D+1)/2 ≤ N, provably benign for D(D+1)/2 > N" is wrong on the first half: the factorization is non-convex at every D. As I recall, the cited Boumal et al. 2016 guarantee covers generic linear-cost SDPs, not the quadratic NCM objective; check the paper before rewording.
2. **"All callouts computed dynamically" is overstated** (`README.md:38`, `generate_figures.py:8–9`). Still hardcoded: "75–81% gap", "0 drift", "~1.3–1.4×" and "Gate 0 = 0.0e+00" in Figs 2–3, plus Fig 4's p-values, "+0.69%", sample sizes and PASS/FAIL labels.
3. **The E6 "cross-check" is a read, not a check.** `_parse_e6_from_manuscript` sources the bars from the manuscript and silently falls back to hardcoded values if the manuscript is missing (lines 652–654).
4. **"Squarely inside the plateau" for `tikh_nys_t=0.0`.** Combined 58.70% is 0.16 pp above the band floor, and test 65.88% is below the 66.55% test floor. Both numbers are disclosed.
5. **Tr(K₊) = Θ(N) still rests on two cohorts.** The N = 900 world graph (45.39) sits below Cohort A (48.67 at n ≈ 809).
6. **Runtime wording.** The `reproduce.py` docstring says "< 4 seconds"; README and manuscript say "< 1 second".
7. **Paper files are still uncommitted**; `figures/` and `generate_figures.py` are untracked.
8. **Cosmetic.** In Fig 4A an arrow overlaps the 0.87% label; Fig 1A's plateau label prints 66.5% for 66.55%.

## Regressions and leaks
- **Regressions:** none at P0/P1 level. The only new defect from remediation is P2 #1.
- **`<home>/` leaks:** zero across md, py, svg and png in the paper directory, and zero in the receipt.
- **Figures:** all eight files were regenerated at 11:53:40, after the last script and manuscript edits. I inspected the Fig 1 and Fig 4 PNGs.
- **Ownership:** `results/` is untouched. In `audits/`, only the Lean receipt is modified, as expected for P1-1.

## Coordinator follow-ups (not counted)
- **Foundation `main` is unpushed.** It is 32 commits ahead of `origin/main`, so `1a48860a9` is not publicly resolvable yet. The working tree also has an uncommitted Module 22 import, so `main` will move past 2,407 soon; keep the manuscript pinned to the SHA.
- **Root `platonic-manifolds/README.md` is stale.** It still cites 2,256 nodes at `796c3cd51` and 2,275 on the feature branch, and its Paper 1 row still says "universal 1-D Pareto collapse", the claim P1-3 removed.
- **CONV-010 is uncorrected.** `CONVERGENCE_LEDGER.md` still says 2,388 at `11d395545` and that the 2,352 unification included CausalBurgShermanMorrison.
- **Raw E6/E7 artifacts are still not shipped.** No E6 v4 or E7 result JSONs and no `FINDINGS_E6_v4.md` exist in the canonical repo, though the manuscript cites the latter. `audits/FINDINGS_E7.md` has 6 dead `file://` links.
- **The audit record has stray CLI text.** Lines 1 and 162 of `FABLE_AUDIT_PAPER1_v2_2026-11-29.md` contain a captured sign-in warning; it says the login ends between 2026-12-03 and 2026-12-06.

This report is also saved to the plan file; I left three scratch outputs in `/tmp/_r2_repro_*.txt`.

---

# Round-3 Adversarial Verification Audit — Paper 1 `v2.1.0` (Focused Zero-Chemistry Split)

# Round-3 Verification Audit — Paper 1 `v2.1.0`

## Verdict: CONDITIONAL PASS

**P0: 0, P1: 2, P2: 12**

Every number in the Abstract, §§2–5, §7 and §8 matches its source, and all 14 Round-1 P1s remain closed. The two P1s are both in the figures: leftover Paper 2/3 figures in the folder, and an unlabelled synthetic panel in Figure 3B.

The audit was read-only. I ran `reproduce.py` without bytecode writes and exercised the figure parsers with matplotlib stubbed out. I did not re-run `lake build` or `generate_figures.py`.

## P1 (must fix)

1. **Stale living-world, causal Sherman–Morrison and `E7c` figures sit in `figures/`.** Six unreferenced files from the 12:00 `v2.0.0` run remain:
   - `fig2_living_world_frozen_bath_vs_eigh.{png,svg}`
   - `fig3_causal_huber_sherman_morrison_limit.{png,svg}` (SVG text contains "Sherman", "Huber")
   - `fig4_e6_e7_steering_and_symmetry.{png,svg}` (SVG text contains "E7c")

   `figures/` is untracked, so a `git add` would ship them. This breaks the zero-creep criterion and the README's "3 figures" claim. Fix: delete the six files.

2. **Figure 3B is an undisclosed synthetic panel with mismatched quantities** (`generate_figures.py:578-659`; `MANUSCRIPT.md:174`, `:209`; `README.md:36`).
   - **Synthetic data:** the panel uses a seed-7 toy graph (N=120, D=32). The caption, §6.4 and the README never say so. Its μ_F = 0.409 and γ_Nys = 11.5 differ from the §3.1 world-graph values (0.12028, 45.39).
   - **Axis clip:** `set_ylim(0, 36.5)` at line 659 cuts the water-filling curve. 15 of 160 points exceed it, with a maximum PR of 55.99.
   - **Mixed domains:** the curve uses the full N=120 spectrum, while the three "full-rank cure" lines are D=32 embeddings capped at 32. Past γ_Nys the "hard-cutoff" curve exceeds every "full-rank" line.
   - **Tautological marker:** the "Nyström t=1/2 match" point is the same curve evaluated at γ_Nys (PR 29.42). The actual `solve_nystrom(t=0.5, D=32)` gives 26.38.
   - **Convention conflict:** the figure's γ_Nys includes the stationary mode (11.54); the library's `water_filling_diagnostics` drops it (10.54).

   Fix: label the panel as synthetic, use one spectrum convention, truncate to top-D or open the y-axis, and plot the real Nyström PR.

## P2

1. **γ_Nys convention** (`MANUSCRIPT.md:80`, `:82`; `zero_nn/burg_resolvent.py:76-79`). The text defines Tr(K₊) = Σ_{λ>0} λ with λ₀ in the indexing, but the code drops the stationary mode (λ₀ = 1.0). So `45.39` and `~335` are non-trivial-spectrum values; with λ₀ they would be 46.39 and 336. μ_F = λ₀ − λ₁ keeps the mode. One clause fixes it.
2. **Figure 2B denominators** (`generate_figures.py:341`, `:411`). Null (c) bars are the n=384 subset; PRIMARY bars are the full 438. Null (c) looks higher on 3/5 LLMs, while the matched PRIMARY-sub values are higher on 5/5 (33.85 / 31.25 / 31.25 / 23.18 / 19.27).
3. **`E6 v4` pooled table** (`MANUSCRIPT.md:153`). The quant row pairs a lift against Null (b) (`+16.12 pp`) with the raw p of PRIMARY − quant (`0.8281`). Rows `:149`, `:150` and `:155` label p as "≤ 0.0002 (floor)", but `FINDINGS_E6_v4.md` gives only CIs for those arms.
4. **§6.1 pre-norm wording** (`MANUSCRIPT.md:197-198`). The text describes a pre-norm block, then cites `normalize(x + h·F(x))`, which normalizes after the add. `NormalizedResidualRetraction.lean:10-11` explicitly disclaims modelling generic LayerNorm. Also "v ↦" should be "x ↦".
5. **§6.2 "peaks"** (`MANUSCRIPT.md:203`). "Causal alignment peaks" at 21–29% depth and the layer-role sentences read as measurements, but Paper 1 reports no layer sweep. "Four architectures and tokenizers" for five models is unsupported.
6. **§6.4 heading** (`MANUSCRIPT.md:208-209`). It says real LLMs sit at `PR ≈ 72–199`; the measured values are 72.35 and 102.25, and 199 belongs to an analytical operator. "Bounded on both sides by Lean 4 theorems" applies model theorems to real LLMs.
7. **§4.3 attribution** (`MANUSCRIPT.md:128`, `:130`). "Explain this quantitatively" overstates: no model parameter is fit to the world graph. Module 18 is credited with "eroding semantic SNR" but contains no SNR statement; that is Module 21.
8. **Audit scope in the thesis box** (`MANUSCRIPT.md:17`). "Five-LLM Pareto sweeps … audited by Claude Fable 5.2" is too broad. The Round-2 audit covers only `results_pareto_burg_resolvent_5llm.json`; no audit record covers `results_boltzmann_nematic_pareto.json` (§4.1) or `results_analytical_theory_suite.json` (§2.3).
9. **Unsourced number** (`MANUSCRIPT.md:35`). "`47.5%` vs. `2.4%`" for `E1–E5` has no source in the canonical repo or the listed ground truth.
10. **No reference list.** Huh 2024, Wang & Isola 2020 and Boumal 2016 are cited in text (`MANUSCRIPT.md:35`, `:58`, `:61`) with no bibliography; Higham, Lohe and CounterFact are uncited.
11. **Provenance not externally resolvable** (`MANUSCRIPT.md:9`, `:220`, `:252`; `README.md:10-11`).
    - `1a48860a9` is not on Foundation `origin/main` (which is at `7412fcd46`, 2,127 nodes); local `main` has moved to `eecd7b8bb` (2,412 nodes).
    - Paper `v2.1.0`, `zero_nn 0.4.0` and the 2,407 receipt edit are uncommitted; `HEAD` still holds `v2.0.0`, `0.3.0` and 2,275.
    - The spectral receipt is pinned to `796c3cd5` (2,256 nodes).
    - §7 names `lean4_causal_burg_sm_verification.txt` outside §9, a letter-of-the-law hygiene nit.
12. **Minor wording.**
    - "SHA-256 checksums" (`MANUSCRIPT.md:250`) are 12-hex prefixes (`reproduce.py:186-204`).
    - `T_iso_all_5_families` (`MANUSCRIPT.md:101`) is `inductive_isolation_gate.all_5_families_pass` in the JSON.
    - Figure annotation strings are hard-coded (`generate_figures.py:380-385`, `:499`, `:523`, `:548`).

## Verified clean

1. **Focus and split.** 5,480 words. No chemistry or dynamics terms in the `.md` or `.py` files outside §9 and the README companion list.
2. **§6 fencing.** The section is unmistakably marked `HYPOTHESIS / INTERPRETIVE DISCUSSION`. The three Lean modules are cited as single-state discrete identities with an explicit "NOT … continuous Lohe ODE" boundary, matching the Lean headers.
3. **Numbers.**
   - Every §4.2 table cell, the plateau (`66.55%–68.61%`, product sphere `68.51%`, `tikh_nys_t=0.0`), the `E6 v4` pooled and per-LLM tables, the `E7b` table and the `E7a` null match their sources.
   - `CKA = 0.9991`, the truncation errors and the timings match.
   - Lean at `1a48860a9`: node counts are 26 / 38 (2 rooted + 36 mathematics) / 8 / 5, every cited theorem name exists, there is 0 `sorry`, and `program_status.md` shows 2407. `307a84a17` is an ancestor.
4. **Code and leaks.**
   - `reproduce.py` passes in 0.02 s; all three SHA prefixes match, the assertions are non-vacuous, and a missing file raises.
   - `zero_nn 0.4.0` is live in the working tree.
   - The figure parsers raise on a miss with no silent fallback, and parsed values match their sources.
   - No `<home>/`, `file://` or username strings appear in any md, py, svg or png in the folder.
5. **No regression.** All 14 Round-1 P1s remain closed; the R3D and dynamics items were removed by the split.

The same report is saved at `<home>/.claude/plans/you-are-an-adversarial-snoopy-tome-of-b20ffec1-206a-49d7-9c0c-340d44cc63b5.md`.

---

# Round-4 Verification Confirmation — Paper 1 `v2.1.0` (Post P1-2 & P2 Remediation)

All checks are done; here is the Round-4 confirmation report. Nothing was modified. I did not re-run `generate_figures.py` because it would overwrite the figures, so I recomputed Panel B's numbers in memory and inspected the existing 13:06 PNGs.

## Verdict on v2.1.0 authored deliverables: **PASS**

| Severity | Count |
|---|---|
| P0 | 0 |
| P1 | 0 |
| P2 | 2 (cosmetic, non-blocking) |

## 1. Round-3 P1-2 (Figure 3B): closed

- **Synthetic labelling:** present in the panel title ("Synthetic Graph, N=120"), the `MANUSCRIPT.md` Figure 3 caption, §6.4, §9 item 2, and `README.md` (figure list and regeneration note).
- **One convention:** all five operators are evaluated on the same full 120-eigenvalue spectrum, including λ₀ = 1.
- **Recomputed values match the figure legend:**

| Quantity | Value |
|---|---|
| μ_F | 0.409 |
| γ_Nys = Tr(K₊) | 11.54 (52 positive modes) |
| Water-filling PR at γ_Nys | 29.418 |
| Exact K₊ PR | 29.418 |
| Heat Kernel β=2 | 79.8 |
| Burg α=1.25 | 107.8 (τ = 1.319 > λ₀) |
| Laplacian Resolvent δ=1 | 117.3 |
| `solve_nystrom` S^{D-1} marker (D=64) | 31.7 |

- **No clipping:** `max(wf_prs)` = 55.99 against `ylim(0, 165)`; the curve is monotone and every cure line is under 120.
- **Non-tautological check:** the K₊ PR comes directly from `max(ev, 0)`, while the water-filling value comes from the threshold search, which lands on τ = −6.8e-17. The two agree to below 1e-12. The S^{D-1} marker is a real `zero_nn.solve_nystrom` call and is labelled separately.
- **Fiedler collapse:** the assert (rank 1, PR = 1 at 0.9 μ_F) holds.

## 2. Round-3 P2 closures: all 12 closed

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | γ_Nys non-trivial vs full spectrum | Closed | §3.1 states 45.39 non-trivial (top-256 partial 44.25, ~335 modes) and 46.39 / 336 including λ₀; the JSON has 45.3886, 44.2489, 335, μ_F 0.12028, WF_PR 32.59, rank 64 |
| 2 | Figure 2B matched bars | Closed | Four bars per LLM (n=438 pair, n=384 pair), 2-decimal labels, values match the §5.1 table |
| 3 | E6 v4 pooled table | Closed | Separate "Lift Raw p" (`CI > 0`) and "Holm Contrast vs. PRIMARY" columns |
| 4 | §6.1 scope | Closed | `x ↦ normalize(x + h·F(x))`, scoped to post-add Euclidean normalization, not LayerNorm or pre-norm |
| 5 | §6.2 layers and framing | Closed | Canonical layers listed, "chosen from upstream layer sweeps outside this paper", framed as a hypothesis |
| 6 | §6.4 | Closed | Heading reads `PR ≈ 72–102`; "analogous to" the formal models |
| 7 | §4.3 | Closed | "Mechanistic spectral model"; M21 (trade-off) and M18 (diagonal ceiling) attributed separately |
| 8 | Thesis box audit scope | Closed | Per-track auditor, verdict and filesystem-tool caveat stated |
| 9 | Unsourced E1–E5 `47.5%` | Closed | Zero occurrences |
| 10 | References | Closed | Seven entries, all cited in the text |
| 11 | Receipt labels | Closed | The spectral receipt carries `796c3cd5…`; the unified receipt carries `1a48860a9…`, 2407 nodes, `307a84a17`, 2356 proven |
| 12 | Hash and gate wording | Closed | "12-hex SHA-256 prefixes" matches the 12-character pins in `reproduce.py`; `inductive_isolation_gate.all_5_families_pass` is `true` with 0.0 drifts |

## 3. Regressions, creep, reproduce, leaks

- **`reproduce.py`:** passes all 4 invariants and 3/3 JSON audits in 0.02 s under `python3.11` with `zero_nn` 0.4.0. The bare `python` on this machine is Xcode's 3.9 with an x86_64 NumPy and cannot import it; that is an environment issue, not a deliverable defect.
- **§4.2 table:** all eleven solver rows match the JSON exactly (PR, val, T1, T10, MRR, comb).
- **E7b rows:** the manuscript and Figure 3A match `FINDINGS_E7.md`.
- **Chemistry/dynamics creep:** none outside §9 and the README companion-paper list; the only other hits are the "zero-chemistry" self-descriptions.
- **`<home>/` leaks:** zero in the four source files, the three new SVGs, and the PNG strings.

## P2 nits (non-blocking)

1. **Figure 2B:** the Null (c) value labels sit against the neighbouring taller "matched sub" bar (for example Falcon's 31.25). They are legible but tight.
2. **Figure 3B:** the cure hyperparameters (Burg α=1.25, Heat β=2, Resolvent δ=1) appear only in the legend and code; the caption does not state them.

## Coordinator Hand-Off (Legacy v2.0.0 Files and git)

Not counted against the authored deliverables.

- **Six legacy figures to remove or archive before `git add`:** all six are still in `figures/` (timestamps 12:00): `fig2_living_world_frozen_bath_vs_eigh.{png,svg}`, `fig3_causal_huber_sherman_morrison_limit.{png,svg}`, `fig4_e6_e7_steering_and_symmetry.{png,svg}`. The whole `figures/` directory is untracked, so a blanket `git add figures/` would commit them.
- **The commit must include more than the paper directory.** HEAD is `zero_nn v0.3.0`, and these are still uncommitted:
  - `zero_nn/__init__.py` and `pyproject.toml` (the 0.4.0 bump the paper cites).
  - `zero_nn/living_manifold.py` (untracked, and imported by `__init__.py`, so a clean checkout without it fails at import).
  - `audits/lean4_causal_burg_sm_verification.txt` (modified; this is the `1a48860a9` receipt the manuscript cites).
  - `generate_figures.py` (untracked).
