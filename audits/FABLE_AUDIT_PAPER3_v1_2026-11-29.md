# Paper 3 Audit: "Dynamics on the Platonic Sphere"

## Executive Summary

**Overall verdict: CONDITIONAL PASS — 0 P0, 11 P1, 17 P2.**

- **What holds:** every table cell in Tables 1–7 matches the five raw JSONs, all five SHA-256 prefixes are correct, and the Lean provenance (19 theorems, file hash, pin, counts) is accurate. `reproduce.py` passes and there are zero `<home>/` leaks.
- **What does not:** the P1s are prose and derived-number errors, one abstract-level chemistry leak, a headline speed factor that is not in any pinned JSON, a figure callout that contradicts its own bars, two notation inconsistencies, and a verifier that never asserts the library's force output.
- **Not done:** I did not run `generate_figures.py` (it writes files and the session is in plan mode); I reviewed its code and viewed the three committed PNGs instead. No files were edited. A fix list is saved at `~/.claude/plans/you-are-conducting-a-fancy-gosling-of-4d6e3f91-51e1-4501-b9c8-51e7a9cdb60e.md`.

## P0 — Critical

None.

## P1 — Important (11)

**P1-1. Chemistry leaks into the abstract via "7/8 folds".** `MANUSCRIPT.md:25`
- The abstract calls the OOD study "4-domain" and then reports "modest excess adaptation on `7/8` folds". The 8 folds are 4 world-graph plus 4 ChEMBL drug folds.
- Line 14 says the drug holdout is noted "solely" in §5.2, yet it also appears at line 258 and in falsified item (6) at line 275 (`0.8626` vs. `0.6253`).
- Fix: write "`4/4` world-graph folds" in the abstract, and either drop the drug numbers from line 275 or reword line 14.

**P1-2. The headline "~1.3–1.4× faster" is not in any pinned artifact.** `MANUSCRIPT.md:24, 180, 269, 275`
- The number comes from a prior audit's own interleaved timing (`audits/FABLE_AUDIT_OVERNIGHT_EMPIRICAL_R2_2026-11-29.md:45`); no raw data is archived and `reproduce.py` does not check it.
- `results_causal_sherman_morrison_burg.json` gives per-tier median Huber/nematic ratios of 1.33 / 1.15 / 1.19 (cells 1.04–1.75).
- Only line 180 attributes it ("interleaved audit"); the abstract, rulebook and falsified list state it bare.
- Fix: attribute it everywhere, or lead with the JSON-derivable ratios.

**P1-3. Figure 2B callout is hardcoded and contradicts its bars.** `generate_figures.py:396-400`
- The callout says nematic is faster "at every tier (~1.3–1.4×)". The bars drawn beside it are 1.2 s vs. 1.6 s, 3.4 s vs. 3.9 s and 7.7 s vs. 9.1 s, i.e. 1.33×, 1.15× and 1.19×.
- Other callouts are also hardcoded: line 226 (`59.65%`), 400 (`4.1–5.7×`), 503 (`5/5 LLMs`), 181 (`C = 118`), 306 (`/128`). These values are correct but not read from JSON.
- This falsifies `README.md:36` and the docstring at `generate_figures.py:7-8` ("every … statistical callout directly from JSON").
- Fix: compute the callouts from JSON, or correct the README claim, then regenerate.

**P1-4. "Cell ratios `1.06–1.75×`" does not reproduce from Table 4.** `MANUSCRIPT.md:180`
- Minimum is 3.55 / 3.41 = 1.04 (m=32, ε₀=40). The 1.06 was inherited from the findings doc, which divided 1-decimal values (3.6 / 3.4).
- Fix: "`1.04–1.75×`".

**P1-5. Regime B range is wrong.** `MANUSCRIPT.md:131`
- The text says blending over s ∈ [0.20, 0.40] lifts all stable arms to "`61.34%–61.65%`".
- The manuscript's own Table 3 row for s=0.40 shows 60.60 / 60.51 / 61.05 / 60.95. The true range is 60.51%–61.65%.
- The qualitative claim (all above 59.65%) holds.

**P1-6. `P_t` binding is inconsistent between §2.1 and §4.1.** `MANUSCRIPT.md:157`, `README.md:24`
- §2.1 (lines 46-48) defines `P_t := S_t⁻¹` as the strictly prior precision (τ < t), matching Lean's `causalGramSum ε₀ z t`.
- §4.1 then reports `‖P_t z_t − u_t/(1+q_t)‖`. Under §2.1, `P_t z_t = u_t` exactly; the identity holds for the posterior `P_{t+1}`.
- The slip comes from the code docstring's inclusive convention (`zero_nn/causal_nematic.py:88-90`).
- Fix: write `P_{t+1} z_t` (or `P_{≤t} z_t`, as §2.2 already does).

**P1-7. Factor-of-2 inconsistency on "Kalman information gain".** `MANUSCRIPT.md:60` vs. `:157`
- Line 60 correctly says ½·I_t is the Kalman mutual information.
- Line 157 reports "`total_kalman_info_gain = 46.4582 nats`", which the harness computes as Σ log(1+q_t) = Σ I_t.
- Fix: relabel as total log-det gain; the Kalman MI is 23.2291 nats.

**P1-8. Protocol misattribution for top-k leverage.** `MANUSCRIPT.md:236`
- The sentence opens "Under labeled-only B2 …" and ends with top-k leverage trailing by "`8.39–11.90 pp` … (`p_holm15 ≤ 0.0055`)". Those are B1 numbers.
- The B2 values are 6.55–13.76 pp, and one B2 contrast is not significant (N=128 ridge, `p_holm15 = 0.0630`).
- Fix: split the sentence and label the protocol.

**P1-9. Table 7 drops the baseline that wins a fold, then bolds SM.** `MANUSCRIPT.md:252`
- On `D5_products` the JSON has `raw_knn_degree_novelty = 0.6676`, above SM's bolded `0.6461`. The findings doc bolds 0.6676.
- The same omitted baseline also beats SM on `D2_countries` (0.6428 vs. 0.5892).
- The macro conclusion is unaffected (its macro is 0.5880).
- Fix: add the column, or unbold and footnote.

**P1-10. A previously required disclosure was dropped.** `MANUSCRIPT.md:117, 127, 275`
- The reverse control (−0.96 pp) compares tracked-Burg + stale rows against a Resolvent stale baseline, which is not like-for-like.
- The prior audit (R2-7) and the findings doc give the like-for-like figure: −1.30 pp, CI [−1.70, −0.85], against a frozen-Burg stale baseline of 50.02%.
- The direction is unchanged, but the manuscript's "mirrored" framing understates the cost.

**P1-11. `reproduce.py` never asserts the library's force output.** `reproduce.py:123, 142-159, 228-236`
- `F_sm` is computed at line 123 and never used.
- The Resolvent≡Huber duality check uses a hand-built dense inverse; the large-ridge limit is checked only on scalar eigenvalues; the OOD check (4b) is pure NumPy.
- So "verifying all dynamical invariants live via `zero_nn`" (`MANUSCRIPT.md:277`, `README.md:23`) is overstated for the sign and scale of `causal_sherman_morrison_resolvent_force`.
- I ran the missing check myself and the library is correct: tangent-projected Huber force matches `−γ/(t+1)·ε₀·G(G+ε₀I)⁻¹z_t` to 6e-16–2e-13 for ε₀ ∈ {0.5, 20, 240}, and converges to `causal_prefix_nematic_force` (2.5e-6 at ε₀ = 1e6).
- Fix: add those two assertions and route 4b through `score_surprise`.

## P2 — Minor (17)

1. `MANUSCRIPT.md:23, 126` — 57.24 − 49.68 = 7.56, reported as +7.55 (the cluster test uses mean 0.4969). Add a rounding note.
2. `:23, 267` — the +7.55 pp result is paired with `0.156–0.206 ms/item`, which comes from a different benchmark (the engine gate). Say so.
3. `:270` — `eps_0>=60` is the library default, not a tested value; the sweep grid is 20/40/80/120/240.
4. `:25, 272, 275` — `I_0` is never defined; under §2.1 it would mean the first item's gain. Define the static score explicitly.
5. `:67` — "projects onto T_z S as −…" is missing Π on the right-hand side.
6. `:73, 75, 22` — two scope gaps on the Lean bullets:
   - "crossing-eigenvalue rotations … scramble R₀" is not formalized but sits inside a Lean-verified bullet.
   - The SU(2) bridge is S³-only with a frozen P and K row-symmetric at i₀; the abstract mentions it without those qualifiers.
7. `:76` — Module 17:
   - "additive margins collapse under positive rescaling" paraphrases a narrower theorem: ranking inversion in the overlapping regime for 0 < c < c₀.
   - The module has no hash or commit in the paper, and the cited log's `#print axioms` covers only the 19 CausalBurgSM theorems.
8. `:257` — "wins decisively on `D3_cities`" omits that SM vs. 10-NN on D3 is not Holm-significant (`p_holm12 = 0.3113`).
9. `:237`, `generate_figures.py:596` — "Predictive Law" and "Mechanistic Scaling Law" for a Spearman over 12 non-independent method means (three near-identical SM variants); p = 1e-6 is nominal.
10. `:194, 218` — the manuscript does not say that seeds randomize the greedy start index, which is why a deterministic algorithm has a ± SD.
11. `:57, 190` — the stated complexity ignores the exact refresh every 64 steps (`zero_nn/living_manifold.py:546-547`), which adds ⌊k/64⌋·N·D². Harmless at D = 64.
12. `reproduce.py`:
   - Gate 0 checks 2 of 4 cells (lines 310-311).
   - The N=128 p-value check covers only the FPS contrast (line 322).
   - The Loewner check is a tautology on one probe (lines 112-116).
   - "Exact SHA-256 digests" (line 9) is a 12-hex prefix.
   - Headline values such as +7.55, −0.95/0.0336, 0.1562, 0.8881, 0.6181/0.4446 are not asserted.
13. `:14` — the overnight empirical audit verdict was "CONDITIONAL PASS — 0 P0, 0 P1, 13 P2"; the manuscript says "passed".
14. `:277` — the benchmark harnesses that wrote the JSONs are not in the canonical repo. State that the JSONs are frozen artifacts.
15. Release state:
   - The paper directory and `results_living_manifold_surprise_5llm.json` are untracked, and the repo HEAD commit is "zero_nn v0.3.0".
   - `CITATION.cff` says 0.1.0.
   - Foundation `main` is now at `eecd7b8bb` (2,412 nodes); the pin `1a48860a9` is still an ancestor with a byte-identical file.
16. Figures:
   - Fig 1A value labels on the top four bars cross the refit line.
   - Two arms share one blue (`generate_figures.py:127-128`).
   - Fig 1B says "pure K_wd" for a blend (line 226).
   - A "+" sign is hardcoded at line 184.
17. `:176` — Table 4 timings are single-shot and noisy (m=48 nematic γ=4 at 6.71 s beats attractive-only at 8.13 s). Label them as such.

## Verification Matrix

| Target | Checked | Result |
|---|---|---|
| `results_online_insertion_bench.json` | §3.1 values; sha `79205b0545f8` | All match; molecular block not cited |
| `results_adiabatic_ablation_5seed.json` | Table 1 (12 rows), Table 2 (9 contrasts, obj + rel Holm-9), 75% / 80–81% / +11.56 arithmetic; sha `4cd166071c86` | All match; P2-1 rounding |
| `results_adiabatic_gauge_tracking_5llm.json` | Table 3 (7 rows × 8), 14.09 pp, CKA and frame_cos; sha `bc09c8ff5860` | Table matches; P1-5 prose range |
| `results_causal_sherman_morrison_burg.json` | §4.1 invariants, depth-64 PR, Table 4 (10 × 3 × 3), ranges; sha `7af7fae56cfc` | All cells match; P1-4, P1-7 |
| `results_living_manifold_surprise_5llm.json` | Engine gate, Table 5, Table 6 (20 contrasts), 16 significant, 5/5 LLMs, Spearman ×5 recomputed, Table 7, DiD, A3; sha `a084d56668e8` | All cells match; P1-1, P1-8, P1-9 |
| Findings docs (v2.2.0, v2.1.0) | Versions, hyperparameters, perm/bootstrap counts, conditioning caveat | Match; 1.06 inherited; R2-7 dropped |
| Lean log + `CausalBurgShermanMorrison.lean` | 1,528 lines, sha `6031cd0c…`, 19 theorems (7/4/5/3; 1 `.rooted`), 0 sorry, commits, node counts, all cited signatures | Match; duality sign and 1/ε factor, Loewner, telescoping (τ < t), `.rooted` bridge confirmed |
| `ScaleInvariantActiveProbingLaws.lean` | 11 theorems, three cited names and signatures | Match; P2-7 |
| `zero_nn/` | Version 0.4.0, all cited API names and modes, Huber scaling `γε₀²/(t+1)`, strictly-prior gains | Match; P2-11 |
| `reproduce.py` | Ran twice with `-B` | Exit 0, 5/5 JSON audits, well under 3 s; P1-11, P2-12 |
| `generate_figures.py` + figures | Every JSON key resolves; relative paths only; PNGs viewed; 300 DPI | Keys correct; P1-3; not re-run |
| Leak scan | `<home>/`, home and username tokens across all 10 files incl. SVG XML and PNG text chunks | 0 hits; SVGs are valid UTF-8 XML with text as paths |


---

## Round-2 Adversarial Verification Audit (v1.0.1)

### Overall Round-2 Verdict

**CONDITIONAL PASS — 0 P0, 1 P1, 5 P2.**

- **Round-1 P1s:** 10 of 11 are cleanly closed. P1-8 is not: its rewrite fixed the protocol attribution but introduced a wrong Holm p-value bound in the same sentence.
- **Round-1 P2s:** 16 of 17 are closed. P2-15 (release state) remains open.
- **New issues:** no new P0, no new P1 beyond the P1-8 regression, and 4 new P2s.
- **`reproduce.py`:** exit code 0 on two consecutive runs (Python 3.11.2, NumPy 2.3.5) and again on a second NumPy build (2.3.4), with 5/5 JSON audits passing and all five SHA-256 prefixes matching.
- **Path leaks:** zero `<home>/`, home or username hits across all 10 files (`.md`, `.py`, `.svg`, `.png`), including PNG text chunks and SVG metadata.
- **One condition for a clean PASS:** correct `MANUSCRIPT.md:236` (details under P1-8).

### P1 Closure Table

| ID | Status | Evidence |
|---|---|---|
| P1-1 | CLOSED | Abstract (`:25`) now says "`4/4` world-graph folds". Line 14 now says the drug holdout appears in §5.2 and §6, which matches `:257-258` and `:275`. |
| P1-2 | CLOSED | All four sites (`:24, 180, 269, 275`) lead with `1.33× / 1.15× / 1.19×` from the pinned JSON and attribute `1.30–1.42×` to the prior interleaved audit. I recomputed the medians (1.60 / 3.93 / 9.14 s over 1.20 / 3.41 / 7.71 s) and confirmed `1.30–1.42×` at `FABLE_AUDIT_OVERNIGHT_EMPIRICAL_R2:45`. |
| P1-3 | CLOSED | `generate_figures.py:370-372, 416-418` computes the Fig 2B callout from JSON, and the committed PNG shows `1.33× / 1.15× / 1.19×` and `4.1–5.7×`. The other formerly hardcoded numbers (`59.65%`, `5/5 LLMs`, `C = 118`, `/128`, the `+` sign) are now computed as well. |
| P1-4 | CLOSED | `:180` reads "`1.04–1.75×`", matching 3.55/3.41 and 2.10/1.20. |
| P1-5 | CLOSED | `:131` reads "`60.51%–61.65%`". The JSON range over s = 0.20, 0.30, 0.40 for the five stable arms is exactly 60.51–61.65. |
| P1-6 | CLOSED | `:157` and `README.md:24` use `P_{t+1} z_t = u_t/(1+q_t)`, `:67` says "inclusive pull `P_{t+1} z_t`", and `:48` states the indexing convention. |
| P1-7 | CLOSED | `:157` now reads "total log-det gain ΣI_t = 46.4582 nats, corresponding to 23.2291 nats" of Kalman mutual information, consistent with `:60`. |
| P1-8 | **OPEN (regression)** | The sentence is split by protocol and both ranges are right (B1 `8.39–11.90 pp`, all `p_holm15 ≤ 0.0055`; B2 `6.55–13.76 pp`). The new B2 bound is wrong: it says "all `p_holm15 ≤ 0.0040` except `N = 128` ridge", but `N128_sm_eps1_vs_lev_spec_topk_det` has `p_holm_15 = 0.0259`. The 0.0040 bound fits that contrast's unadjusted p (0.0037). Fix: "all `p_holm15 ≤ 0.0259` except `N = 128` ridge (`0.0630`, ns)". The contrast stays significant, so no conclusion changes. |
| P1-9 | CLOSED | Table 7 has a `RawDeg` column (0.6428 / 0.5953 / 0.4464 / 0.6676, macro 0.5880) and bolds 0.6676 on `D5_products`. Every bolded cell is now the true per-row maximum over all 8 static scores in the JSON, including the two not shown. |
| P1-10 | CLOSED | The like-for-like figure (`-1.30 pp`, CI `[-1.70, -0.85]`, baseline `50.02%`) is in the Table 2 footnote, `:127` and `:275`, attributed to R2-7. It matches the prior audit at line 86. |
| P1-11 | CLOSED | `reproduce.py:145-173` asserts the library's Huber force against the exact tangent-projected formula for ε₀ ∈ {0.5, 20, 240} and against `causal_prefix_nematic_force` at ε₀ = 1e6; measured 7.56e-13 and 2.11e-06. The OOD check at `:246-254` now routes through `score_surprise(..., use_initial_precision=True)`. |

### Round-1 P2 Status

- **Closed (16):** P2-1 through P2-14, P2-16 and P2-17.
  - P2-12 (verifier coverage): Gate 0 checks all 4 cells, all four N=128 contrasts are asserted, the Loewner check uses 8 probes against a dense inverse, and the missing headline values are asserted.
  - P2-16 (figures): bar labels clear the refit line, the two arms no longer share a colour, and Fig 1B says "`K_wd`-dominated blends".
  - P2-7 (Module 17): the paraphrase is narrowed, the commit is stated, and the axioms-log scope note is added. The file has 11 theorems and is byte-identical at the pin and at HEAD.
- **Open (1):** P2-15, release state.
  - The paper directory, `zero_nn/living_manifold.py` and `results_living_manifold_surprise_5llm.json` are still untracked.
  - Repo HEAD is still "zero_nn v0.3.0".
  - `CITATION.cff` still says 0.1.0.
  - The Foundation pin `1a48860a9` is still an ancestor of `main` (`eecd7b8bb`, 2,412 nodes), with the Lean file hash `6031cd0c…`, 1,528 lines and 19 theorems unchanged.

### Newly Found Issues

No new P0. The only P1 is the P1-8 regression above. New P2s:

1. **Thin tolerance on the new force assertion** (`reproduce.py:172`, `README.md:25`). The absolute `1e-12` bound is met at 7.56e-13 for ε₀ = 240. Across 200 random seeds the maximum was 8.2e-13, so it passes here but could fail on another BLAS. Relax to `1e-10`.
2. **`P_0` has two meanings** (`MANUSCRIPT.md:48` vs. `:25, 245, 272`). §2.1 gives `S_0 = ε₀I`, while the abstract, §5.2 and §6 use `P_0` for the anchor-only precision. Line 48 discloses this; a distinct symbol would remove the ambiguity.
3. **The speed ratios are not machine-checked** (`reproduce.py:346-348`). Only the three nematic times are asserted, not the Huber medians or the `1.33 / 1.15 / 1.19` ratios.
4. **Cosmetic leftovers.**
   - `reproduce.py:248` leaves `U_id` unused, and the comment at `:247` says an atlas is fit when nothing is refit.
   - `generate_figures.py:191, 231-238, 545` still hardcodes a few qualitative labels ("rel ns", the `s ≥ 0.60` threshold and shading, "sweeps ALL 4 baselines"). All are correct against the JSON today.

### Verification Notes

- **Numbers rechecked against the five JSONs:** Tables 1–7 in full, every prose number changed in v1.0.1, the 16 significant Holm-20 contrasts, the per-LLM wins (5/5 at N = 64 and N = 128), all four DiD values and the drug-holdout figures. The only mismatch is the P1-8 bound.
- **Figures:** I viewed all three PNGs; every callout matches the JSON, they are 300 DPI, and they were written after the last script edit. An in-memory re-render under Matplotlib 3.10.7 gave canvases about 1% different in height, so I could not confirm pixel identity. I did not run `generate_figures.py` to disk.
- **Interpreter:** in this shell the bare `python` in the README command is aliased to the system Python 3.9, whose NumPy is an x86 build and fails on import. That is a local environment issue; the script passes under `python3`, with or without `PYTHONPATH`.
- **Edits:** no paper files were edited. The fix list is saved at `~/.claude/plans/you-are-conducting-a-silly-wolf-of-9cea92bc-b323-41d0-ab0d-3ffa4087871c.md`.


---

## Round-3 Final Verification Audit (v1.0.2)

### Overall Round-3 Verdict

**PASS — 0 P0, 0 P1, 3 P2.**

P1-8 is closed and all four Round-2 P2s are closed on the scope you named. The three remaining P2s are cosmetic or release-state items, and none affects a claim.

### Verification Table

| ID | Status | Evidence |
|---|---|---|
| P1-8 (B2 Holm-15 bound, `MANUSCRIPT.md:236`) | **CLOSED** | The sentence now reads "all `p_holm15 ≤ 0.0259` except `N = 128` ridge, `p_holm15 = 0.0630`, ns". In `object_cluster_tests_b2_secondary_topk_holm15` the six `N = 64, 128` contrasts are 0.0015 / 0.0036 / 0.0022 / 0.0015 / 0.0259 / 0.062995, so the bound and the exception are both exact. The ranges also match: B2 `6.55–13.76 pp`, B1 `8.39–11.90 pp` with max `p_holm15` 0.0055. |
| R2-P2-1 (`1e-10` tolerance) | **CLOSED** | `reproduce.py:172` asserts `max_lib_duality_err < 1e-10`, and `README.md:25` says `< 1e-10`. Measured error is 7.56e-13, about 130× inside the bound. |
| R2-P2-2 (distinct precision symbols) | **CLOSED** | `:48` defines `S_0^anc`, `P_anc := (S_0^anc)^{-1}` and `P_{t-1}^stream` with `P_0^stream = P_anc`. `:25` and `:245` use `P_anc`, and `:258` uses `P_{t-1}^stream`. No bare `P_0` is left in `MANUSCRIPT.md` or `README.md`; `S_0 = ε₀I` at `:47` is now unambiguous. |
| R2-P2-3 (speed-ratio assertions) | **CLOSED** | `reproduce.py:348-362` asserts the Huber median over ε ∈ {20, 40, 80, 120, 240} divided by the nematic time, for all three sizes. I recomputed these from the JSON: 1.60/1.20, 3.93/3.41 and 9.14/7.71, giving 1.33× / 1.15× / 1.19× with zero difference from the asserted values. Those five arms are all the Huber arms in each block. |
| R2-P2-4 (`U_id` / comment cleanup) | **CLOSED** (named scope) | `U_id` is gone from `reproduce.py`, and the comment at `:247` now describes leading versus trailing singular directions of the fitted atlas, with no refit claim. The other half of that Round-2 item is unchanged; see the first remaining P2. |

### Remaining P2s

1. **Hardcoded figure labels (residual from R2-P2-4).** `generate_figures.py:191, 235, 545` still hardcodes "rel ns", the `s ≥ 0.60` threshold and "sweeps ALL 4 baselines". I did not recheck these against the JSON this round; Round 2 found them correct.
2. **Stale version string (new).** `generate_figures.py:3` docstring still says `v1.0.1`, while the manuscript front-matter, README and `reproduce.py` all say `1.0.2`. It is not rendered into any figure.
3. **Release state (P2-15, carried).** The paper directory and `results_living_manifold_surprise_5llm.json` are still untracked, and the `zero_nn` 0.4.0 bump is uncommitted. HEAD is still "zero_nn v0.3.0" and `CITATION.cff:11` still says `0.1.0`.

### Runtime & Leak Check

- **`reproduce.py`:** exit 0 on two consecutive runs (Python 3.11.2, NumPy 2.3.5, SciPy 1.17.0), with identical output apart from timing. All four invariant blocks passed, 5/5 JSON audits passed, and all five SHA-256 prefixes matched.
- **Path leaks:** zero `<home>/`, home-directory, username or email hits across all 10 files in the paper directory (text and binary scan, PNG and SVG included), and zero in the verifier's output.
- **Regressions:** none at P0 or P1. This rests on targeted checks of the v1.0.2 edits (line 236, the symbol sites, the new assertions, README tolerances, version strings), not a full re-audit of every table. The figures were written at 13:17, after the last `generate_figures.py` edit at 13:16.
- **Edits:** no paper files were edited and this section is not yet appended to the audit file, because the session is in plan mode. The remaining fix list is saved at `~/.claude/plans/you-are-conducting-a-atomic-gizmo-of-088ab54e-95d9-4311-a6c3-e69e42367bf8.md`.
