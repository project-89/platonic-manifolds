# Paper 4 (v1.0.1): Round-2 Verification Audit

**Scope:** `papers/04_coherence_capital_gauge_atlas/` (`MANUSCRIPT.md`, `README.md`, `reproduce.py`, `generate_figures.py`, and `figures/fig1..4.{png,svg}`), checked against the 7 frozen JSON receipts in `results/` and the Lean receipt `audits/lean4_coherence_capital_lohe_verification.txt`.
**Baseline:** Round-1 report `audits/OPUS_AUDIT_PAPER4_v1_2026-11-30.md` (CONDITIONAL PASS: 0 P0, 6 P1, 19 P2).
**Repository changes:** none. I regenerated the figures only in memory and in a throwaway directory under `/tmp`, which I deleted afterwards.

---

## 1. Executive Verdict: **PASS**

| P0 | P1 | P2 |
|:-:|:-:|:-:|
| **0** | **0** | **5**: 3 inside the paper directory (all cosmetic or hygiene), plus 2 outside it that are informational or deferred |

- **All six Round-1 P1s are closed.** I checked each one against the JSON receipts and the Lean receipt, with exact line numbers.
- **All 16 in-scope Round-1 P2s are closed** (P2-1 to P2-14, P2-17, P2-19). One sub-item of P2-19 lives in `tests/` and is carried forward under the deferred library/test scope.
- **`reproduce.py` passes.** It exits 0, all 6 live invariants pass (including the new 64-sample maximality check), and all 7 JSON audits pass, in 0.12 s.
- **`pytest` passes 43/43**, and there are zero local path leaks.
- **All 8 committed figure files are reproducible from the current `generate_figures.py`.** The PNGs are byte-identical and the SVGs are identical apart from the date and random IDs, using the same environment that made them (matplotlib 3.10.7, default macOS backend).
- **No regressions** in tables, numbers, prose or reproduction instructions.

**One caveat on P1-6:** the "zero overlap or clipping" visual criterion is not strictly met. Figure 3 has four small label collisions (R2-P2-1). Every label is still legible and no data is misrepresented, so I rate this P2. If zero overlap is a hard gate, it needs a short fix in `make_fig3()`.

---

## 2. P1 Closure Matrix

| ID | Round-1 defect | v1.0.1 evidence (file:line) | JSON / receipt check | Status |
|---|---|---|---|---|
| **P1-1** | Nearest-neighbour cosines for `CC_dirJW_p0.5` were attributed to `CC_dirJW_p1.0` | `MANUSCRIPT.md:113` now gives both arms separately. `CC_dirJW_p0.5`: king → throne 0.835, kings 0.801, prince 0.788; gravity → gravitational 0.849, orbital 0.795. `CC_dirJW_p1.0`: king → throne 0.814, kings 0.784, prince 0.767; gravity → gravitational 0.827, orbital 0.766. | `part1_nearest_neighbors`: the p0.5 arm has 0.8348 / 0.8008 / 0.7884 and 0.8487 / 0.7951; the p1.0 arm has 0.8138 / 0.7838 / 0.7665 and 0.8273 / 0.7662. All ten round correctly. | ✅ CLOSED |
| **P1-2** | Fable R2 witness was shown without its seed set and without the generator-knowledge caveat | The full scope (seeds 42611..42630, all 32 nouns decoded, found with generator knowledge + gradient search) now appears in: the Abstract (`:26`), the Table 4 † footnote (`:175`), §3.3 (`:178`), the Fig 3 caption (`:186`), Ledger row 7 (`:309`), `README.md:9`, the `generate_figures.py:40–45` constants, and the Fig 3A legend and annotation (`generate_figures.py:563, 567–569`). The fresh-seed 12.35% bar is explicitly labelled "fixed heur. Q only". | The 93.43 / 86.36 constants are declared as `POSTHOC_AUDIT_FABLE_R2_WITNESS_*` with a source comment pointing to the Fable R2 audit, lines 60 and 75. | ✅ CLOSED |
| **P1-3** | `p_holm10 = 1.0` was claimed against all non-BOW comparators | `MANUSCRIPT.md:227` now reads "against the tested non-BOW comparators (`cc_identity_recurrent`, `cc_abelian_gauge`, `cc_ridge_linear_raw` on G12; `cc_identity_recurrent` on Q14)". | The `pillar4_compositional_probes.paired_contrasts` family has exactly 10 contrasts. The non-BOW ones are G12 raw/SR vs identity, abelian and ridge_raw, plus Q14 SR vs identity; all have `p_holm10 = 1.0`. The vs-mean values are 0.36596, 1.0 and 0.793719, matching the printed 0.366 / 1.0 / 0.794. | ✅ CLOSED |
| **P1-4** | NLL base share was 97.6%, computed from mixed definitions | Table 7 (`:259`) says "98.1% PPL / 98.0% NLL". §5.1 (`:268`) says "98.0% of overall NLL: 0.1446 / 0.1475 nats; 97.99% on chunk-mean NLL". Ledger row 11 (`:313`) and Fig 4A2 (computed at `generate_figures.py:793–794`) agree. A grep for `97.6` and `0.1481` finds nothing in the paper directory. | Overall: (4.599822 − 4.455257) / (4.599822 − 4.452285) = 0.144565 / 0.147537 = **97.99%**. Chunk-mean: **97.99%**. PPL: 13.39 / 13.65 = **98.10%**. | ✅ CLOSED |
| **P1-5** | Wave 12 Lean claims had no receipt | "0 sorry" now appears only alongside `CoherenceCapitalPlatonicLohe.lean @ f24a8f7b4` (`:9, :22, :58, :326`; `README.md:13`). `ChiralStrategyAndGaugeComposition.lean @ 0ac350751` is described as "cited from upstream CONV-013, not independently built in this repo" (`:9, :22, :123`). The §6.2 Audit cell (`:324`) and `README.md:14` say "Not independently built/receipted in this repo". | The receipt lists commit `f24a8f7b4f43…`, 2,431 nodes, "no sorry", and 19 theorems (2 .rooted + 17 .mathematics) on `[propext, Classical.choice, Quot.sound]`. All 8 cited theorem names appear in it. No receipt in `audits/` mentions `0ac350751`. | ✅ CLOSED |
| **P1-6** | `generate_figures.py` hardcoded values that could be computed from the JSONs | Every Round-1 hardcode is now computed from the JSONs. Examples: −4.60 pp at `:272`; −17.37 and −76.61 at `:347–348`; 1.91e-5 at `:349`; 3.2×–5.5× at `:344–345`; 0/80 at `:432`; 2.29e-5, 37% and 63% at `:757–766`; 98.1% / 98.0% at `:793–794`; H8 −0.26 (19/0/1, 1.89e-4) at `:795, 842`; 12/12 at `:796`; 6/6 and 1.14e-5 at `:891–892`; 30.0 / 10.0 / 12.5 / 10.8 and 0.0006 at `:947–955`; 0.0% D2 / 0.8% D1 at `:956–957`. The 9 post-hoc values are explicit `POSTHOC_AUDIT_*` constants with source comments (`:37–58`). The docstring (`:7–11`) and `README.md:43` were reworded to match. | All 4 PNGs regenerate byte-identically and all 4 SVGs match (§4). The remaining tallies ("20/20", "20/0/0", "3/3") are correct against the JSONs but still literals (R2-P2-3). The visual sub-criterion is partly unmet (R2-P2-1). | ✅ CLOSED (two residual P2 nits) |

---

## 3. P2 Closure Matrix (in-scope items)

| ID | Remediation (file:line) | Verified against | Status |
|---|---|---|---|
| P2-1 | `:114` now says "5.3× faster per word (0.288 vs 1.523 ms/word; atlas build 18.34 s vs 134.06 s)" | `part1b`: `ms_per_word` 1.523, `svd_foldin_ms_per_word` 0.288, builds 134.06 and 18.34 | ✅ |
| P2-2 | `:15` now says "all 1,004 JSON leaves [972 non-timing]" | My leaf count: 1,004 leaves, of which 32 are timings | ✅ |
| P2-3 | Table 1 caption (`:82`) scopes 400 steps to the five `p=*` arms and gives 300 for Burg. `stop_reason` is tagged as coming from the Findings. | `final_rel_grad` values are 0.001449–0.008903; Burg has no `final_rel_grad`; the Findings (`:241`) give `max_steps` | ✅ |
| P2-4 | `:113` prints "+1.00 pp T10 p_holm10 = 0.2024". The +0.25 / −0.35 pp values and ‖M‖_F are tagged as Findings-only. | `CC_sym_p0.5_vs_fixed_gmatched_top10`: delta 0.01, `p_holm10` 0.202398. The −0.90 pp vs G3 also has 0.202398. | ✅ |
| P2-5 | Abstract (`:27`) now says "other non-BOW operator families" | Consistent with `:206` | ✅ |
| P2-6 | Ledger row 8 (`:310`) says "614.41 sweeps 9 continuous comparators + 597.04 beats 614.41 (20/20)" | `paired_contrasts_20chunks`: 10 contrasts, all with `wins_a_better` = 20 | ✅ |
| P2-7 | Heading at `:159` says "9 Gauge-vs-Comparator + 1 Relax-vs-Gauge"; the abstract (`:26`) matches | — | ✅ |
| P2-8 | `:132` and `:270` say "mean-NLL parity" and add max token diff ≤ 3.489e-6 and ≤ 3.559e-6 | Mean diffs: 1.194e-7 and 2.317e-7. Max token diffs: 3.489e-6 and 3.559e-6. | ✅ |
| P2-9 | `:134` adds the `lam_ridge_fixed = 0.05` edge (704.62 vs 704.66) and attributes ~704.6 to the Findings estimate | Val sweeps: 0.05 gives 704.62, 0.2 gives 704.66 | ✅ |
| P2-10 | `:159` says "in the `UW` next-token bank" | Findings `:116`: 16.2663 / 10.5334 / 3.9107, all in the UW bank | ✅ |
| P2-11 | `:262` says "H7/H6: −13.16 / −13.71" and MRR "0.3717/0.3721" | H7 = −13.16 (static), H6 = −13.71 (random null) | ✅ |
| P2-12 | `:293` ties `p_holm8 = 0.333` to the forward-tuned arm (−0.001855); bidirectional −0.000662 is marked "untested in Holm-8" | `sent_bidir_vs_abelian_shift`: delta 0.00113 = −0.000725 − (−0.001855), `p_holm8` 0.333168 | ✅ |
| P2-13 | `:114` says "≤ 1.19e-8 (1.19e-8 at 10⁻³, 1.13e-8 at 10³)" | 1.1923e-8 and 1.1267e-8 | ✅ |
| P2-14 | `:59` rescopes which checks are in `reproduce.py` versus the tests. `reproduce.py:159–167` adds a sampled spectrahedron maximality check: max over 64 random feasible PSD matrices is 4.86, below C½(G\*) = 82.82. | Runs live. Note that this is a sampled sanity check, not a proof, and the manuscript calls it a "consistency" check, which is accurate. | ✅ |
| P2-17 | All 8 figures regenerated | Byte-identical PNGs and normalized-identical SVGs (§4) | ✅ |
| P2-19 | "KN-3" is now used consistently (`:26, :40, :138, :268`; `README.md:8`). Abstract item 2 attributes insertion to `CC_dirJW_p0.5` (`:25`). `dim/n_pos ≈ 1.09` is tagged as coming from the Findings (`:86`), and the 34.25% figure is tagged as the preserved v1.0.0 dev receipt (`:115`). | The comment overclaim in `tests/test_fiber_bundle_lm.py:53–54, 60` ("full hybrid Gibbs log-probability row") is unchanged; see R2-P2-4. | ✅ (paper scope) |

**Deferred, not treated as blockers (per instruction):** the uncommitted git state and the library/test files outside the paper directory. The numbering differs slightly between your brief and my Round-1 report:
- Round-1 **P2-16** was the commit/working-tree reproducibility item.
- Round-1 **P2-15** was "post-hoc audit values have no JSON record". This is now partly mitigated by the declared `POSTHOC_AUDIT_*` constants with audit-file sources, but no post-hoc receipt JSON is archived yet.

I treated both as deferred to the main thread.

---

## 4. Execution Verification Logs

### 4.1 `reproduce.py`

Run inside `papers/04_coherence_capital_gauge_atlas/` with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../.. python3 reproduce.py`:
```
PAPER 4 (v1.0.1) — COHERENCE CAPITAL & GAUGE ATLAS VERIFIER (zero_nn v0.5.0)
[1] 10^6x max|dZ|=1.28e-15 | rel|d(gamma/c)|=3.23e-16 | Virial err=4.55e-15
    |C_1/2(G*) - N||K_+||_F|=5.68e-14 (max64_rand=4.86 < 82.82) | |gamma_auto(G*) - Tr(K_+)|=7.11e-15
[2] Monotone=True (logC 4.538 -> 8.521) | 10^6x max|dZ|=1.67e-15 | fwd>rev=1.000
    anchor_drift=0.0e+00 | inter_query_drift=0.0e+00 | isolated_zero=True
[3] tr(R^T M): Procrustes=139.813 > Abelian=23.270 > max30_rand=13.844 | orth_err=5.68e-15
    det(R_neg)=-1.0, ||[R_a,R_b]||_F=7.31e-15 | Ridge normal_res=7.56e-15
[4] ||h_folded - h_flat||_2=2.45e-15 | max R_super orth_err=1.56e-14 | span_del diff=3.716
[5] n_energy_increases=0 | grad_norm 0.1624 -> 0.000315 | moved=1.0000
[6] future_leak=0.0e+00 | article_reset_leak=0.0e+00 | MKN3/4 sum_err=1.11e-16/0.00e+00 | Gibbs norm err=1.11e-16
[7] [PASS] x7  (sha256 e59d2079a799, 3be9eb9a7b90, fd9cd6c9878d, 1efab4d786f0, 3164dc720492, b634ba08b756, 4bc46958d1c8)
ALL 6 ANALYTICAL INVARIANTS + 7/7 FROZEN JSON AUDITS PASSED IN 0.12s!   EXIT=0
```

### 4.2 `pytest`

Run from the repo root with `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m pytest -p no:cacheprovider -q`:
```
...........................................  [100%]
43 passed in 1.61s
```

### 4.3 Path-leak scan

- Searching `papers/04_coherence_capital_gauge_atlas/` (all files, including PNG and SVG bytes) for `Users/` finds **0 hits**.
- Searching the paper directory, `results/*.json`, the Lean receipt, `tests/test_fiber_bundle_lm.py` and `zero_nn/fiber_bundle_lm.py` for the local username finds **0 hits**.

### 4.4 Independent JSON cross-checks (beyond the `reproduce.py` asserts)

- **CONV-012 Holm-10:** 0.005 / 0.035984 / 0.047475 / 0.202398 match the printed 0.0050 / 0.0360 / 0.0475 / 0.2024.
- **CONV-013 Pillar 2:** all 10 contrasts have 20 wins and `p_holm10 = 1.907e-5`; the deltas are −177.34, −140.79, −183.40, −221.01, −89.04, −93.00, −118.27, −76.61, −97.17 and −17.37.
- **CONV-014A Holm-12:** H1–H12 deltas, win/tie/loss counts and `p_holm12` values match Table 7 and §5.1 exactly. H8 is 19/0/1 at 1.888e-4; H10 and H11 are 14/0/6 at 1.278e-2.
- **CONV-014B B3 Holm-8:** the 1/8 + 3/8 + 4/8 split, `p_holm8 = 0.0015` and 0.0008 are confirmed.

### 4.5 Figure provenance

Matplotlib 3.10.7 made the committed figures, according to their SVG metadata. I ran `python generate_figures.py` from a scratch copy whose `results/` was symlinked to the real one:

| File | PNG with default backend (macosx) | SVG (ignoring date + random IDs) |
|---|---|---|
| fig1 | **byte-identical** | identical |
| fig2 | **byte-identical** | identical |
| fig3 | **byte-identical** | identical |
| fig4 | **byte-identical** | identical |

With `MPLBACKEND=Agg` (headless or CI), fig3 and fig4 are still byte-identical. Fig1 and fig2, however, change height: 1763 → 1739 px and 1827 → 1822 px. The text labels are identical (56/56 and 70/70); only the `tight_layout` positions shift (R2-P2-2).

So the Round-1 "layout drift" was a backend artifact, not stale figures. All 4 PNGs are 300 DPI.

---

## 5. Visual Inspection of the Four Committed PNGs

- **Fig 1** (4438×1763): no text overlap or clipping. Panel A's callouts, legend and text boxes are clear of the lines. The Panel B inset box sits below the bars. One minor point: at c = 10⁻³ the fixed-γ=45.4 triangle (58.56%) is hidden under the fixed-γ=10 ✕ marker (58.76%). That is data coincidence, not a label collision; the 58.56% label is coloured for the γ=45.4 series.
- **Fig 2** (4500×1827): clean. The KN-3 and KN2 labels are clear. The Holm-10 summary box starts to the right of the KN2 line. In Panel B, the legend clears the chunk-3 peak (0.44) and the inset clears the static-CC series, with its x-label just above the chunk-17 point (0.297). No clipping.
- **Fig 3** (4554×1640): four small collisions (R2-P2-1):
  1. In Panel A, the tip of the "Honest outer-role trade-off" arrow lands on the "87.2%" bar label. It targets y = m + 4.8, which is where the label sits.
  2. The "50.2%" label (span-deletion, outer polarity) is wider than its bar. It touches the neighbouring navy bar, and its "%" is partly covered by the grey flat-unfolded bar, which is drawn later at the same zorder 3.
  3. The "39.7%" label (span-deletion, joint-all) overlaps the right edge of the navy bar.
  4. In Panel B1, the "Mean BOW" label sits on the 50% dotted chance line.

  Everything else is clean: the Fable witness annotation box and diamond are inside the axes, the legend clears the bars, and none of the Panel B label leader lines overlap. All labels remain legible.
- **Fig 4** (4618×2984): clean. A1 and A2 bars, labels and summary boxes have no overlap. The B1 scope box sits below the tick labels. The B2 joint labels (10.0 / 12.5 / 10.0 / 10.8%) sit next to each other without overlapping. No clipping.

---

## 6. Residual Findings (all P2)

| ID | Where | Issue | Suggested fix |
|---|---|---|---|
| **R2-P2-1** | `generate_figures.py:529–542, 583–592, 643–667` (Fig 3) | The four label collisions listed in §5. This misses the strict "zero overlap" criterion in P1-6. | Add `zorder=6` to the bar-value texts, offset the outer-role arrow `xy` below the label (for example `m + sd + 0.5` with the label moved), shrink or offset the span-deletion labels, and nudge the "Mean BOW" y-offset (for example `(7, 6)`). Then regenerate. |
| **R2-P2-2** | `generate_figures.py:26–28` | Fig 1 and Fig 2 are only byte-reproducible with the macOS default backend. Under Agg (Linux, CI) the heights change by 24 px and 5 px. | Call `mpl.use("Agg")` before importing pyplot and regenerate, or document the environment (matplotlib 3.10.7, default backend) in `README.md`. |
| **R2-P2-3** | `generate_figures.py:455, 726, 770, 896, 961` | The tallies "After 6 steps", "6 st", "20/20 chunks", "20/0/0" and "3/3" are still literals. All are correct against the JSONs. | Compute them from `relax_steps`, `wins_a_better` / `ties` / `losses_b_better`, and the count of `p_holm6 < 0.05`. |
| **R2-P2-4** (outside paper dir; deferred with the library/test scope) | `tests/test_fiber_bundle_lm.py:53–54, 60` | The comments still claim a "full hybrid Gibbs log-probability row" check. The asserts actually test `b_t` rows 0–3 and target NLL rows 0–2. (`MANUSCRIPT.md:270` already describes this correctly.) | Reword the comments when the tests are committed. |
| **R2-P2-5** (informational) | `audits/OPUS_AUDIT_PAPER4_v1_2026-11-30.md:1–5` | The Round-1 report now has its full content, but starts with leftover session lines, including a CLI sign-in-expiry warning. | Trim those lines before committing it as an audit record. |

---

## 7. Final Sign-Off

Paper 4 v1.0.1 **PASSES** Round-2 verification with 0 P0, 0 P1 and 5 P2.

- All six Round-1 P1 defects are closed and checked against the 7 frozen JSON receipts and the Lean receipt.
- Every in-scope P2 is closed.
- `reproduce.py` exits 0 with 6/6 invariants and 7/7 JSON audits, `pytest` passes 43/43, and there are no path leaks.
- All 8 figure files are reproducible from the current script in their original environment.
- None of the residual P2s affects a number, claim, table or conclusion. R2-P2-1 (Fig 3 label collisions) is the one to fix before release if strict zero-overlap figures are a requirement. The deferred items (committing the working tree and the library/test files outside the paper directory, and archiving a post-hoc receipt) remain with the main thread.
