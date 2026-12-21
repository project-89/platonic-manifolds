# M3D-24 (`multisite01`) — Independent Pre-Run Audit Round 2 (`MULTISITE_REVIEW_R2.md`)

- **Reviewer:** Codex / `gpt-6.3-astra` (`reasoningEffort: xhigh`, read-only, strictly outcome-blind)
- **Thread:** `[Astra Pre-Run Independent Audit R2 for M3D-24 (multisite01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A97f33f52-8429-4041-a49d-786a0060de18%3Adelegate-task%3Am3d24-astra-prerun-audit-r2-001)`
- **Verdict:** **`PASS TO LOCK COMMIT 2`** (`0 P0` / `0 P1` blockers; zero locked predictive outcomes evaluated)

## R1 Fix Verification Summary

| Finding | Status | Independent Verification |
|---|---|---|
| `P0-1` | `PASS` | Consumes Commit-1 `sealed_dual7b_pins` schema (`4/4` matching digests, valid custody lookups). |
| `P0-2` | `PASS` | Synthetic zero-dose scoring reproduced `(I, P, R, F) = (0.5, 0.5, 0.0, 0.0)` for both prompt families. |
| `P0-3` | `PASS` | Exact R1 `frozen_total` fixture (`T=128, steps=256`) terminated cleanly at `t = 48.18596365825397` (`min_amp = 1.0000000000003896e-10`, `max_budget_err = 3.33e-15`, `max_cond = 2.6364e11`, `boundary_exit = True`, `interior_valid = True`, `certified = False`). Incomplete/absent checkpoint dicts return `complete = False`. |
| `P1-1` | `PASS` | Full `256/512` refinement enabled across all `48/48` required sham draws (`16` G1 + `32` G2; max switching `dIntLoss = 2.79e-7 <= 1e-5`). Strict uniform amplitude (`1e-10`), budget (`1e-11`), and projected-block conditioning (`1e12`) restored across live & shadow paths. `run_refinement = False` returns `certified = False`. |
| `P1-2` | `PASS` | All `48` calibration-label permutations preserved component blocks and variances while randomizing active-axis assignment and within-pair orientation. |
| `P1-3` | `PASS` | Independent chirality-aware graph matching confirmed `7/60` calibration and `11/119` test enantiomers (`[71, 74, 91, 103, 105, 106, 108, 110, 111, 114, 117]`). All `8` G5 arms retain aggregate + genuine-diastereomer (`108`) vs enantiomer (`11`) breakdowns. |
| `P1-4` | `PASS` | Calibration conditional leave-one-component-out readout RMS accurately named and disclosed (explicit refits agreed within `1.20e-14`). |
| `P1-5` | `PASS` | Sign-flip validity explicitly conditioned on symmetry/exchangeability of shifted component contrasts around `threshold_delta`. |

## Non-Blocking Notes & Custody Receipts

- `P2-1` (resolved): Pair-only reflection scope documented (`14/14` stored reflected sides had exact `0.0` residual).
- `P2-2` (acknowledged): Lean guarantees remain conditional on stated premises; G4 positive-margin rate duplicates localization success for 2 sites.
- `P2-3` (resolved): `multisite_view.py` explicitly distinguishes `AC (zero-recal)` from `RC (diagnostic)` in the G5 table.
- `P2-4` (resolved in Commit 2): `results/molecular_3d_reconstructed/multisite01/cohort_bundle.npz` explicitly force-added to Commit 2 via `git add -f`.
- One non-blocking caveat noted: `multisite_physics.py` also marks subdivision exhaustion as `boundary_exit` (no reproduced false boundary acceptance observed).
- Verified `15/15` Commit-1 inputs (`9fe9a236255aa5b8abb7e415aea987fa14beb8f03036b668168e065c630b04c3`), `7/7` unit tests under `-B` and `-B -O`, `0` workstation path leaks across candidate files, `cohort_lock.json` (`2b5af750d5abca0839665ac76dc840908965f31eda93a7ca54404a13da856563`), and all `739` `cohort_bundle.npz` members (`e0e048d7a2e5a854b1ccca287b37472ac7f5402981ca6367dae75ad216875ca8`).
