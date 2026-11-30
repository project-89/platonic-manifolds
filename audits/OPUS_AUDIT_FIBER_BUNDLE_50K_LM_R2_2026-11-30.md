Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 3 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Track A (CONV-014) Round-2 Audit: Fiber-Bundle 50K Hybrid LM (`zero_nn v0.5.0`)

**Verdict: PASS. P0 = 0, P1 = 0, P2 = 1** (what is left of P2-3), plus 3 minor nits.

The P1 is closed. Four of the five P2s are closed. One P2 is only partly closed: the Findings say the new unit test checks more than it does. This is a wording and test-coverage gap only. Round 1 had already ruled out leakage with its own checks (rows 9–11), so no number or verdict changes.

I edited no repository file. All Python ran with `PYTHONDONTWRITEBYTECODE=1` on the project `.venv` interpreter, and pytest ran with `-p no:cacheprovider`.

## Checks I ran

| # | Check | Result |
|---|---|---|
| 1 | Re-hashed all 15 provenance SHA-256 digests (8 in the results JSON, 7 in the calibration JSON) | **15/15 match.** Both JSONs were last modified before Round 1 (01:35 and 01:53 local time, which is 08:35Z and 08:53Z), so neither has been touched since the run. |
| 2 | Full platonic-manifolds pytest suite | **43/43 pass** |
| 3 | `<local-home>/` path leaks in platonic-manifolds | **0** |
| 4 | Recomputed every new number in the Findings | 518.43 − 513.14 = 5.29 · 513.14 − 504.24 = 8.90 · 5.29 / 14.19 = 37% · 85.65 − 82.14 = 3.51 · 82.14 − 76.51 = 5.63 · 0.0419 / 0.1135 = 37% · 85.82 − 82.14 = 3.68 · 597.04 − 504.24 = 92.80. All correct. |
| 5 | New grid-edge disclosures against the calibration JSON sweeps | All match. That covers the λ/SIF values (103.83 / 103.74, with the SIF band 104.22–104.79), the probe β = 3.0 sitting at the grid floor in all 30 cells, MKN-3 joint base β = 4 at the floor, uncentered base β = 0.5 and random-sphere β = 0.25 at the floor, τ at the top edge, and the MKN-4 joint optimum (76.54 / 76.94 / 77.52) at the floor on both axes. |

## Disposition table

| ID | Status | Evidence |
|---|---|---|
| **P1-1** (MKN-4 comparator) | **CLOSED** | The non-standard label appears at :33, :66, :82, :121 and :154. The post-hoc 82.14 PPL reference row is at :120 and is marked post-hoc. H12 is restated as −9.14 PPL against the non-standard baseline and −5.63 PPL (ΔNLL 0.0716, 20/0/0) against the true MKN-4 at :66–67 and :154. The "ties MKN-4" sentence now says +3.68 PPL, 9/0/11, p = 0.52, and the follow-up preregistration is deferred to future work. Round 1's "20/0/20" was a typo; the Findings' "20/0/0" is the only reading consistent with p = 1.9e-6. |
| **P2-1** (H3 attribution) | **CLOSED** | H3 is framed as "renorm + re-β + relax" (:54, :104). The 513.14 PPL control row was added (:105). The split is shown as −5.29 / −8.90 (:145). |
| **P2-2** (grid edges) | **CLOSED** | Items (a)–(e) are all disclosed (:89–93). τ = 1.0 has moved from the interior list to the edge list (:92). The stale calibrate-script comment is disclosed in the Findings instead of edited, which keeps the script hash valid. A new item 6 adds the MKN-4 corner optimum and the missing MKN-4 base-only arm; both are accurate. |
| **P2-3** (causality scope) | **PARTIAL → 1 residual P2** | "First 5 steps" is disclosed (:160) and matches run log line 3. The test now mutates the whole suffix of article 1 and checks `b_t` bit-exactly. But the remaining coverage is narrower than the Findings say; see the residual P2 below. |
| **P2-4** (test-split provenance) | **CLOSED** | :34 says "first evaluation of these arms on a test split previously scored in CONV-013" and cites 107.86 PPL and 277,498 transitions. :37 says "SHA-256 recorded in calibration receipt prior to test run", and the timestamps 08:35:23Z → 08:36:33Z check out. |
| **P2-5** (H2 mechanism) | **CLOSED** | The "collapse" claim is gone. :53 now reads "the centered base helps; the uncentered base is not useful at any swept β ≥ 0.5" and discloses the β floor. :144 adds the β = 0.5 floor note. |

## Open items

**Residual P2 (from P2-3): the Findings overstate what the new test checks.**
- **Where:** `FINDINGS…md:160` and `test_fiber_bundle_lm.py:60–69`.
- **Problem 1: no full-row check.** :160 says the test verifies bitwise equality of "the full hybrid log-probability distribution row". It does not.
  - `score_gibbs_fiber_bundle_cpu64` (`fiber_bundle_lm.py:559`) returns only the per-row NLL of the target. It never returns the row.
  - The test compares `nll[:3]`, so row 3 is excluded. Row 3 is the one whose target is the mutated token, which is exactly the case a full-row check exists to cover.
- **Problem 2: the `f_t` check is a stand-in.**
  - The test computes `f_t` itself as `U_sem[p1] @ R_op`, using one fixed random rotation.
  - The real fiber is U_out[w_{t−1}] R_{w_t}, whose rotation depends on the current token.
  - Because `p1` for rows 0–3 cannot change under this mutation, the test's `f_t` check passes by construction.
- **Fix (pick one):**
  - Reword :160 to "bit-exact `b_t` on all pre-mutation rows, plus bit-exact target NLL on rows whose target is unchanged, using a test-built fiber stand-in".
  - Or have the scorer optionally return the log-probability rows, then compare full rows 0–3 using a fiber whose rotation depends on the current token.
  - The first option touches only the Findings, so neither provenance hash changes. The second edits `fiber_bundle_lm.py`, which is hashed in both JSONs; that would break 2 of the 15 digests.

**Nits (not counted):**
- **N1:** The normalization audit at :162–163 still says bare "MKN-4" for the non-standard arm. Add "(non-std)" so the relabel really is everywhere.
- **N2:** Two sentences overstate what Round 1 checked, and Round 1 checked both on chunk 0 only.
  - :57 says "confirming zero temperature confound". :92 already scopes it correctly to chunk 0.
  - :64 says "confirming genuine … generalization". Round 1 said only that the evidence "points to" topical prediction.
- **N3:** The tie claim at :67 could add the chunk split from Round 1 (+0.17 PPL, 15/0/5).

The preregistration and Findings are still not committed to git. Round 1 recommended committing the preregistration before future runs; that is a process item, not a document defect.

Nothing reaches P0 or P1. Plan mode was on and no plan-approval tool was available, so this report is the deliverable. A compact copy is in the plan file at `~/.claude/plans/you-are-performing-round-bubbly-aho-of-7fe406be-f177-42df-9e10-b8736d3a6be6.md`.

The R2 stub `OPUS_AUDIT_FIBER_BUNDLE_50K_LM_R2_2026-11-30.md` contains only usage-limit error text, and the Fable R1 stub contains only Fable-limit error text. I left both untouched.
