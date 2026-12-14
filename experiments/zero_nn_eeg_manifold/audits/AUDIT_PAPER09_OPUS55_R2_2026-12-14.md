<!-- Archived verbatim Cold Adversarial Audit R2 (Claude Opus 5.5, effort=high) -->
<!-- Date: 2026-12-14 | Target: Paper 09 Fix Verification at platonic-manifolds@0a790f3 -->

# R2 verification: Paper 09 at `platonic-manifolds@0a790f3`

## What the data show

Every R1 blocker is fixed. The two Lean misstatements are corrected:
- **Edge 23d** is now stated relative to the tilted entropy H(q). The `p = (0.99, 0.01)` counterexample is shown in the manuscript and checked in `reproduce.py`.
- **Edge 22** now says what Lean proves: the bilateral swap P_LR = (0↔3)(1↔2) has det = +1, so it lies in SO(4) and leaves E_L, E_R and χ unchanged. The reproducer now checks that exact matrix against the improper R₁₂.

The controls that R1 found missing are now in the text, tables and `paper.json`, and their numbers match the receipts. The story has changed as a result. The real wins are Wave 14A semantic steering, Edge 23 fluency through the frozen skeleton, and the cross-human fMRI sync. Several claimed mechanisms turn out to be something simpler or a tie:
- the Edge 22 "cure" only recovers what the gauge features lost (p_Holm = 1.0 vs the no-gauge baseline);
- the "living" gain in K8/K10b is adaptive mean-centering, not changing couplings;
- PhysioNet alone carries all of the prior's transfer gain;
- the frozen LLM verbalizers show no significant brain steering.

The closed-loop 94.2% / 24/24 results are now labelled as offline Monte Carlo on one person's recordings wherever they appear. All remaining issues are wording or bookkeeping slips. None reaches the physics, Lean statements, controls or leakage seals. Under the 2-round cap, red-teaming should stop here.

## Verdict: **`PASS WITH MINOR NOTES`**: `0 P0 · 0 P1 · 6 P2` (all P2 are new and non-blocking)

**What I ran:**
- **Reproducer:** `reproduce.py` passes in 0.118 s. It checks exact 64-character SHA-256 digests and headline values on all 15 receipts, plus the size and hash of the prior (105,300 B).
- **Schema validator:** `validatePaper()` passes with only the slug substituted, including the byte-level SHA check of all 16 receipts and both audit paths. With the real slug it fails only on the intended hold.
- **Lean names:** all 36 cited names exist on `foundation@main`.
- **Lean counts:** recounted from source as 103 `theorem` and 170 public `theorem`/`lemma` declarations (69/87 for Edges 1–17, 34/83 for Edges 18–27). These match the manuscript table row by row.
- **Receipts:** about 150 newly added cells checked against the raw JSON (K6, J1, K3, H2 v3, K7, K9, K10, K10b, K10c). All match except the slips listed below.

## Status of each R1 item

| ID | Status | Evidence |
|---|---|---|
| P0-1 | **CLOSED** | §3.1 item 4 restates `autoregressive_sequence_kl_budget_perplexity_ceiling`, matching the Lean conjunct at L1335–1337 (bound relative to H(q_t)). The counterexample appears in the manuscript and `reproduce.py` checks it: 10.0504 > 5.3146, and the Lean bound holds with equality. The "exact scaling" wording and the K7/K10c flag citations are gone. The K10c script now checks the H(q) form at L559; the frozen receipt still holds the old flag, which is disclosed, and a rerun is pending. |
| P0-2 | **CLOSED** | Manuscript L106 and the abstract give P_LR as proper (det = +1) and invariant, and say only an improper swap such as R₁₂ exchanges the chiral sectors. This matches `bilateral_swap_in_so4_annihilates_chiral_energies` (L1068) and the odd-currents theorem (L1174). In `reproduce.py`, at L80–131, P_LR and R₁₂ are the correct permutation matrices: invariance error 0.0, odd-current flip error 0.0, R₁₂ swap error 0.0. |
| P1-1 | **CLOSED** | The `[HYBRID / MC SIMULATION, N=1 pools]` tag now appears in abstract item 4, the §5 disclosure box, the §5.1/§5.2/§5.3 headings, the README rows 6–7, the `paper.json` abstract and `honest_negatives`. "Simulator-conditional" is attached to every Part C p-value. |
| P1-2 | **CLOSED** | The module table maps Edges 1–6 and 7–11 correctly. Edge 7a/7b is Dual-Gram, Edge 8 is hub-discounting plus the SNR gate, Edge 11 is ordered-trajectory dominance, and Sherman–Morrison is credited to `CausalBurgShermanMorrison.lean`. No "Edge 9d" or "cold bath" remains. |
| P1-3 | **CLOSED** | Two explicit counting rules (A: 103, B: 170) are used consistently in the manuscript, README, `paper.json` and bib. Both reproduce exactly from `git show main:`. |
| P1-4 | **PARTIAL → P2** | K10c and Paper 09 R1 audits are now archived and disclosed (K10c R1 is `REVISE`). The Edges 1–6 conditional R3 verdict is quoted at L61. Only the count is still off (see N-1). |
| P1-5 | **CLOSED** | K3, H2 v3 and H2b are now pinned with full SHA and asserted. J1's own 74.17 / 66.00 (z 7.565 / 8.425), double-rigid values and shifted-control values (51.09 / 51.18) are reported. F4c z = 12.238 / p 0.0002 and J1 z = 12.257 / p 0.0005 are kept separate. All verified in the receipts. |
| P1-6 | **CLOSED** | The table now has all 4 tasks and 6 arms (every cell matches K6 Part C), the 1.0 vs no-gauge result, EO/EC p = 0.963, the Fists/Feet drop to 0.5108, and the even-only 0.4511 (6/20). The abstract no longer says "cures". |
| P1-7 | **CLOSED** | Wilcoxon p = 0.1048 and McNemar p = 0.0625 (19/7, 6/1) are reported. The negative-control row (0.7346, 38/100, p = 2.75e-3) matches. RuxyTrace is relabelled as an unpublished in-house ~7B reference, the higher QA is disclosed, and "outperforming" is gone from the abstract. |
| P1-8 | **CLOSED** | Cross-tokenizer caveat added; the −29%/−47% claim removed; p_Holm3 = 0.6517 / 0.4800 / 0.5944; Wave 14A vs Qwen p = 0.4558; GPT-2 k0 = 0.6667; non-monotone progressions; attractor shown under BOS too (p = 1.0, median −0.0009). All match the K10c receipt. |
| P1-9 | **CLOSED** | PhysioNet-only ablation reported (0.8619 / 0.7955 and k = 2: 0.8528 vs 0.8496). Broderick n = 2 with flagged sub-001 disclosed; Kunz slot marked inert. Mechanism renamed to adaptive causal mean-centering. Static control AUC 0.9584 with 1 order vs 20 disclosed. K8 `CausalMeanEMA` tie at 0.9044 disclosed. |
| P1-10 | **CLOSED** | `PureAnchorCentroid_k2` is in the table (0.8861 / 0.7762, 2 wins / 10 losses, p 0.012 / 0.096). Clean-dwell p_Holm = 1.0 reported. Part C non-significance and the 628.77 oracle caveat added. Minor attribution slip in N-4. |
| P1-11 | **CLOSED** | All 18 bib keys are cited and all appear in a new References section, with no orphans. The status line says "no generated figures yet" (figures deferred and disclosed). |
| P1-12 | **CLOSED** | `schema_version: 1` with every v1 field present; all tiers are in `TIERS`; the 19 validated declaration IDs are in the portal snapshot; full validation passes. The Six-Tier list in §1.1 is now consistent (6 tiers listed). No stale "12/12" registry claim remains. |
| P2-1 | **CLOSED** | Full SHA for all 15 receipts plus the prior, with assertions on every receipt. The Edge 24/25 checks are present but trivial scalar arithmetic; acceptable as the ALGEBRAIC IDENTITY tier. |
| P2-2 | **CLOSED** (small residue in N-3) | Abstract, README and §3.2 ranges agree. The 2-fiber ablation, severed 196.37, stem5 below severed, and glitch p_Holm = 1.0 are all added. |
| P2-3 | **CLOSED** | Shuffled 0.517 / 0.502, raw leak 0.1913 / 0.1740, K10 white noise 1.17% / 0.33%, single-word null 0.55 / 0.071, and "~0–3%" in place of "never commits" all match K10. |
| P2-4 | **CLOSED** (one slip, N-2) | +1.23–9.32 dB, 5.27 s, Burg 16/20 EC→EO, sub-001 n = 1, 70 + 1 fibers, 15.94 vs 12.11, perm0 p = 0.0063, rank-independent r = 8 note, effect sizes +0.0066 / +0.09, and K9 B1 for all sessions and arms are all correct. |
| P2-5 | **CLOSED** | §5.4 is explicitly scoped as an exploratory software prototype, "not a pinned empirical human study". |
| P2-6 | **CLOSED** | 23c now states 0 < κ < κ_max, the distinct-energy pair, and optimality only among fiber-marginal-conserving q, matching Lean L1121–1137. The per-slot vs trajectory labels are fixed. |
| P2-7 | **CLOSED** | Kunz entry has "Abramovich Krasa, Benyamin", volume 188(17), pp. 4658–4673.e17 and its DOI. `radford2019gpt2` is now `@misc`. |
| P2-8 | **CLOSED** | "Breakthrough", "decisively", "proves both sides", "strictly superior" and "state of the art" no longer appear. One leftover "Cures" is in README row 5 (N-5). |

## New findings (all P2, none blocking)

- **N-1: audit count is off by one.** The manuscript (L8) and README (L7) say 39 completed reports. The folder has 42 `.md` files; minus 3 briefs and minus the self-declared incomplete `OPUS55_ADVERSARIAL_AUDIT_EEG_BCI_2026-12-03.md` ("F2/F4 … still running"), that leaves **38**.
- **N-2: the L2 "+21.4%" asymmetry is paired with the wrong numbers.** The L2 audit's +21.4 pp gap is the running-center arm, 0.7857 vs 0.5714. The manuscript (abstract item 3 and L103) pairs it with the EMA-tracker values 71.4% / 60.7%, which differ by 10.7 pp.
- **N-3: K7 leftovers.**
  - §6(6) gives "69.1%–76.6%", which mixes the κ = 1 mean with the κ = 3.5 pooled value.
  - "stem5_f1 ≤ 0.052" conflicts with the κ = 1 beam arms (0.0599 / 0.0608). Those are still below the severed 0.0683, so the conclusion holds.
  - The 2-fiber row leaves blank two cells that the receipt has: pooled 0.7734 (higher than 128-fiber's 0.7324) and glitch rate 0.0253 (vs 0.0051).
- **N-4: K9 Part C p-values belong to one arm.** "Neither is significant (p = 0.101 / 0.224)" uses SentenceAnchor's tests. WordAnchor has only a test against frozen-drifted (p = 0.2335) and none against severed. The conclusion is unchanged.
- **N-5: README row 5 wording.** It credits the `CausalMeanEMA` tie to "K9"; it belongs to K8. It also still says "Cures" dwell erasure, although clean-dwell vs frozen gives p_Holm = 1.0.
- **N-6: portal manifest housekeeping before the hold is lifted.**
  - The 17 Edge 18–27 declaration IDs sit in a non-standard key, `lean_theorems_edges_18_27_foundation_main`. `validatePaper` neither checks nor renders that key, because the pinned `lean_foundation.json` snapshot (`b107e4a`) does not contain them yet. All 17 exist on `foundation@main`. Before un-holding: bump the foundation pin, run `make site-all`, and move them into `lean_theorems`.
  - `paper.json` says `status: "preprint"` while the manuscript says "Working Draft". The validator requires the former, and the hold makes this harmless for now.
  - The `paper.json` abstract puts the `[HYBRID]` tag before the real-window McNemar sentence. That over-labels a real result, which is the conservative direction.

I edited nothing in any repository. The only files I created are the receipt dumps and the validator probe in `<referee_scratchpad>/`. The physics, math and Lean content showed no new defects, so the commit can be locked after the P2 text fixes, with no R3 needed.
