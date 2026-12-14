# Pre-Run Adversarial Audit — Round 2 (R2, Verbatim)

- **Reviewer:** `codex / gpt-6.3-astra` (`reasoningEffort: high`, read-only verification)
- **Audited Pre-Run Bundle SHA-256:** `15f9a1591303fa5a6b204ede9622688c332f50f54fd8bf5df04d1b0a3231ea22`
- **Audited Dry-Run Receipt SHA-256:** `b014b813396afa0ed5933208486dc1718900de42e3bfb184542df63256c6726e`

---

## Story Emerging from the Audit

The revised instrument isolates temporal order while holding stimulus counts fixed, and the frozen controls now remain frozen throughout sensing. The Gaussian experiments measure empirical discrimination, while Family 3 separately exercises the deterministic geometric conditions required by Lean. All six dry worlds reproduced exactly in both Python modes, with no new blocking defect in the registered experiment. **R2 disposition: GO** for Commit #1 and subsequent clean-HEAD `--confirmatory` execution.

**Evidence tier:** PRELIMINARY / EXPLORATORY — bounded pre-run verification.

## R1 remediation verification

All references are relative to `wt-living-zeronn/`.

- **Sensor** — `zero_nn/hypothesis_directed_sensor.py`
- **Driver** — `experiments/hypothesis_directed_v17/exp_hypothesis_directed_v17.py`
- **Tests** — `tests/test_hypothesis_directed_sensor.py`
- **Prereg** — `experiments/hypothesis_directed_v17/PREREGISTRATION_HYPOTHESIS_DIRECTED_V17.md`

| Finding | Status | Verification evidence |
|---|---|---|
| P1.1 Frozen controls | **CLOSED** | Driver:715–739,1059–1086. Sensor:372–381,418–435. Instrumented replay recorded zero K/A drift across **6,276 static steps**, including 4,212 measurement steps. Tests:477–505. |
| P1.2 Temporal reversal | **CLOSED** | Driver:708–747. Equal `3u+3v` reversed blocks and middle-only permutations preserve prefix and bridge. Maximum dry precision difference `3.9053e-16`, below `1e-13`. |
| P1.3 Split custody | **CLOSED** | Driver:377–453,1033–1049,1272,1324. Independently reproduced document selection without confirmatory physics. Evaluation, bridge and OOV overlaps all zero. **66** unique seeds and **104** unique sentences. |
| P1.4 Radius semantics | **CLOSED** for registered experiment | Sensor:463–469,508–546. Driver:808–826,961–982. Prereg:25–27. Combined online RMS radius `0.60191694` per hypothesis. All 146 instrumented Gaussian selections returned a negative certified-margin flag. See API note below. |
| P1.5 Nonvacuous H6 | **CLOSED** | Sensor:1177–1237. Driver:1340–1417. Both dry worlds passed quiet overlap, active separation, midpoint witness, bounded perturbation recovery and contact rejection. **22** ideal tangent sites checked with zero violation. |
| P1.6 Default RNG | **CLOSED** | Sensor:371,417,477,977. Fresh generators for independent noisy calls. Tests:346–370 verify within-read noncancellation, cross-call independence and explicit-seed reproducibility. |
| P2.1 RNG namespaces | **CLOSED** | Driver:797–806,1095–1102. Distinct per-regime namespaces with offsets below the 10,000 separation. |
| P2.2 Quiet budget | **CLOSED** | Sensor:805–810. Tests:521–527 reject a two-step budget for a four-step quiet observation. |
| P2.3 Bank membership | **CLOSED** | Sensor:1002–1022. Tests:529–542 demonstrate non-escalated OOV abstention. |
| P2.4 Receipt custody | **CLOSED** | Driver:1757–1768. Matching-clean-HEAD source and split rechecks implemented. Independent recomputation matched the supplied bundle and disjointness audit. |
| P2.5 Chiral attribution | **CLOSED** | Driver:912–927,1079–1082,1218–1221. Prereg:78 narrows H4 appropriately and reports symmetric-live, chiral-off diagnostics. |

## Non-blocking API clarification

The registered Gaussian accuracy endpoints are sound. One qualification remains for downstream Core Track D3 callers.

Sensor:609–610,701 evaluates `certified_separable_by_lean_bound` geometrically without consulting `radius_semantics`. On actual dry-world sensors using `sigma_cache = sigma_test = 0.002`, both worlds produced positive margin flags, although three of four live observations fell outside both RMS balls.

The geometric separation calculation is correct for the specified balls. Gaussian observations have no guaranteed membership in them. Downstream callers should preserve that distinction when interpreting `require_certified_margin=True`. This does not invalidate the registered empirical endpoints or deterministic H6 audit.

## Execution and custody

| Check | Result |
|---|---|
| Normal pytest | **8 passed** |
| Optimized pytest | **8 passed**, expected optimization warning |
| Normal and optimized receipt verification | **Verified** |
| In-memory dry replay | **6/6 byte-exact in each mode** |
| Independent Wilcoxon enumeration | **12/12 matched** |
| Independent Holm arithmetic | **Matched** |
| AnchorRecovery | **548 eligible pairs**, zero violation |
| ProbeSeparation ideal tangent | **22 sites**, zero violation |
| ChiralSurvival | **Both worlds passed**, zero field-bound violation |
| H1–H4 and Holm decisions | `NOT_EVALUATED`, as required |
| H5–H6 | **Both passed** |
| v15/v16 tracked changes | **None** |
| Workstation path leaks | **0 across 19 scanned files** |
| Confirmatory execution | **Never invoked** |
| Repository writes | **None** |

The verifier correctly reported `source_bundle_rechecked=false` because the pre-lock worktree contains uncommitted v17 files. Independent source hashing, geometry reconstruction and corpus verification all matched.

**ZeroNN HEAD**  
`b0cb065472df746459bf1c963d114af1ad53f1fa`

**Lean reference HEAD**  
`0397adac0610501c812d05c7a8c7ae380e59af6d`

**Dry receipt SHA-256**  
`b014b813396afa0ed5933208486dc1718900de42e3bfb184542df63256c6726e`

**Pre-run bundle SHA-256**  
`15f9a1591303fa5a6b204ede9622688c332f50f54fd8bf5df04d1b0a3231ea22`

## Final disposition

**GO — 0 P0, 0 blocking P1, all 11 R1 findings closed for the registered experiment.**

Proceed with the pre-run lock and clean-HEAD confirmatory execution. No further pre-run review round is warranted.
