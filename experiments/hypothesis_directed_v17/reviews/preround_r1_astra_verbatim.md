# Pre-Run Adversarial Audit — Round 1 (R1, Verbatim)

- **Reviewer:** `codex / gpt-6.3-astra` (`reasoningEffort: high`, read-only cold-start)
- **Audited Pre-Run Bundle SHA-256:** `a4503389ce413bf902eb61914063424511645a60b6d274e107c5a72bfba51f5d`
- **Audited Dry-Run Receipt SHA-256:** `765edd2066f3c3fc1fe77c45f3284da3c3d8ce1e5021f971f6b5d972bf0e5938`

---

## Story Emerging from the Audit

The hypothesis-directed sensor genuinely selects probes from cached external observations, and the dry-run results reproduce exactly in both Python execution modes. The principal scientific problem is that the purported frozen controls resume coupling plasticity during sensing, while the temporal-order experiment also changes stimulus counts. The audit additionally uncovered cross-split prose reuse and a mismatch between the Gaussian noise model and the claimed Lean-certified error balls. **R1 disposition: HOLD** pending correction of the reachable scientific defects below.

**Evidence tier:** PRELIMINARY / EXPLORATORY — cold-start pre-run audit.

All citations below are relative to `wt-living-zeronn/`, except the explicitly identified sibling Lean references. For brevity:

- **Sensor** — `zero_nn/hypothesis_directed_sensor.py`
- **Driver** — `experiments/hypothesis_directed_v17/exp_hypothesis_directed_v17.py`
- **Prereg** — `experiments/hypothesis_directed_v17/PREREGISTRATION_HYPOTHESIS_DIRECTED_V17.md`
- **Tests** — `tests/test_hypothesis_directed_sensor.py`
- **Physics** — `zero_nn/living_perturbation_sensor.py`
- **Lean** — `wt-organism-bridge/lean/`

## P0 — Critical blockers

**None identified.** No evidence of private-state ranking, parent mutation, falsified receipt data, or incorrect primary statistical arithmetic.

## P1 — Scientific blockers

### P1.1 — Frozen controls resume living plasticity during capture and testing

**C06, C09 · H3, H4**

**Citations:** Driver:605–617, 768–781, 900–922, 952–957, 1043–1046; Sensor:375, 419–427; Physics:1135–1136, 1577–1618; Prereg:28,69,74.

The static histories disable coupling updates during formation and consolidation. Their configuration still has `living_k=True` and `living_a=True`. Every external measurement subsequently uses `update_couplings=True`, including all four propagation steps.

I reproduced this on actual dry-run static clones using their selected probes.

| Dry world | Condition | ‖ΔK‖F | ‖ΔA‖F |
|---|---|---:|---:|
| 970100 | F1 online | 0.255079 | 0.000125914 |
| 970101 | F1 online | 0.335074 | 0.000176033 |
| 970200 | F2 symmetric, visit 0 | 0.232495 | 0.000248818 |

The corresponding F1 endpoint differences against genuinely frozen propagation were `0.024923` and `0.031179`. The effect reaches the measured observable.

The static history also disables `P_hist` updates and fast/slow trace evolution, introducing additional differences beyond the advertised coupling intervention.

**Required correction:** Keep static twins frozen throughout formation, consolidation, cache capture and live probing. Match the history-precision and trace treatment unless explicitly preregistering a broader ablation. Add a regression test measuring clone coupling invariance across the complete four-step read.

### P1.2 — Family 1 cannot isolate temporal order from stimulus counts

**C07 · H3**

**Citations:** Driver:580–585,602–603,619–625,760–766; Physics:1515–1529,1619–1628; Prereg:67–69.

The competing localized histories are:

- `H_i = [u,v,u,v,u]` — three `u`, two `v`.
- `H_j = [v,u,v,u,v]` — two `u`, three `v`.

Both are palindromes. Neither is the temporal reversal of the other. Their unequal exposure counts produce distinct order-independent precision matrices, which directly influence endogenous dynamics.

On both dry worlds, I measured `‖P_hist_i − P_hist_j‖F = 0.0952332365`.

The shuffled null additionally permutes the shared prefix and trailing bridge independently, changing recent stimulation as well as the proposed temporal signal. It then compares those altered histories against the original caches.

**Required correction:** Use two histories with identical stimulus multiplicities and distinct order. Preserve the identical prefix and bridge during the permutation intervention. Alternatively, narrow H3 to general history discrimination and remove its temporal-order causal interpretation.

### P1.3 — Dry-run and confirmatory prose selections overlap

**H4, H5 · Split custody**

**Citations:** Driver:213–252,329–373,886–898,1148–1150; Prereg:34–49.

The disjointness function checks uniqueness of the corpus declarations. It does not check which sentences are sampled by each execution split.

I reproduced the document-index selection independently, without executing any confirmatory physics.

| Corpus | Distinct dry selections | Also selected by confirmatory seeds |
|---|---:|---:|
| Family 2 evaluation sentences | 7 | 7 |
| Chronicle bridges | 2 | 2 |
| Heraldry passages | 2 | 2 |

The `all_disjoint=True` receipt therefore establishes seed and declaration uniqueness but does not establish the claimed sentence-level separation across execution splits.

**Required correction:** Reserve separate dry and confirmatory evaluation passages, including bridge and OOV passages where sentence disjointness is claimed. Validate the actual split assignments. If shared stimuli are intentional, explicitly preregister generalization across fresh worlds with a fixed corpus and withdraw the stronger sentence-disjointness claim.

### P1.4 — Gaussian RMS radii do not establish the advertised Lean certificates

**H1, H2, H6 · Mathematical interpretation**

**Citations:** Sensor:489–501,567–581,694–719,1117–1157; Driver:783–793,818–842,1165–1168; Prereg:21,61,64–65,87–89; Lean `ProbeSeparation.lean:25–27,45–46,79–82,103–108,128–136`.

The default radius is

\[
\epsilon=\sigma_{\rm cache}\sqrt{2ND}.
\]

This is the RMS magnitude of a single Gaussian endpoint difference. It is neither a deterministic upper bound nor the combined cache-to-test uncertainty. Gaussian noise has unbounded support.

For independent cache and live observations, the RMS discrepancy from the cached contrast is

\[
\sqrt{2ND(\sigma_{\rm cache}^2+\sigma_{\rm test}^2)}.
\]

At Family 1 online noise, the implemented per-hypothesis radius is `0.048`, while this discrepancy scale is approximately `0.602`.

I replayed all four corresponding dry trials:

| World | True-hypothesis distance | Implemented radius | Certified separable |
|---|---:|---:|---|
| 970100, i | 0.631781 | 0.048 | Yes |
| 970100, j | 0.585111 | 0.048 | Yes |
| 970101, i | 0.581040 | 0.048 | Yes |
| 970101, j | 0.624762 | 0.048 | Yes |

**All four live observations fell outside both purported certified balls.** The nearest-distance accuracy remains a legitimate empirical endpoint. The worst-case certification interpretation does not follow.

Family 1b's corruption intervention itself is implemented honestly. Its net-margin advantage would establish the usefulness of noise-aware selection under the chosen intervention, without establishing deterministic Lean certification for Gaussian observations.

**Required correction:** Distinguish empirical RMS-based ranking from deterministic bounded-error certification. Either use explicitly bounded errors for the certified experiment or report Gaussian coverage with an explicit probability model and combined cache/test uncertainty.

### P1.5 — The H6 ProbeSeparation audit does not exercise the full claimed theorem

**Citations:** Sensor:1107–1165; Driver:1095–1100,1165–1168,1198–1204; Lean `ProbeSeparation.lean:79–82,128–136`; Tests:143–209.

The `probe_resolution_iff_consistent` result only checks numerical agreement between the stored gap/margin and their recomputation. It never evaluates the conjunction of quiet overlap and strict active separation required by `ProbeResolves`.

The illuminated audit checks a valid intermediate geometric inequality using reconstructed ideal tangent drives. It does not check the theorem's quiet-overlap premise, sufficient margin premise, or actual finite-step contrast equality with those ideal drives.

The two real Family 3 dry worlds demonstrate the coverage problem:

| World | Quiet gap | Combined quiet radius | Resolution audit reported |
|---|---:|---:|---|
| 970300 | 0.0190374 | 0 | Consistent |
| 970301 | 0.0301669 | 0 | Consistent |

Neither satisfies the quiet-overlap premise. Both receive a successful triple-bound verdict.

The existing `12/25` witness and equality-boundary unit tests are useful and passed. The production audit needs corresponding nonvacuous exercising of the registered premises.

**Required correction:** Report the intermediate tangent inequality separately, explicitly evaluate the full quiet/active predicate, and include admissible positive and contact-boundary cases in H6. Do not interpret an ideal tangent calculation as verification of a nonlinear finite-step response without establishing the required equality or an appropriate error bound.

### P1.6 — Default RNG reuse cancels noise across separate cache and test calls

**Core Track D3 API**

**Citations:** Sensor:366,409,458,944–953; Tests:340–356; Prereg:25–27.

The implementation correctly advances one RNG across endpoints *within* each read. However, every separate top-level noisy call with `noise_rng=None` initializes another `default_rng(0)`.

I captured both dry-world profiles at `sigma=0.025` using the default RNG, then called the public bank-selection API with the same noise setting. The true-profile quiet distance was exactly `0.0` on both worlds. The wrong-profile distances reproduced the clean gaps exactly.

This is reachable ordinary API behavior. The benchmark's explicitly seeded within-regime reads avoid this particular cancellation.

**Required correction:** Require an advancing caller-owned RNG for noisy operations or supply a genuinely fresh default generator. Add a cache-to-live independence test in addition to the existing within-read noncancellation test.

## P2 — Non-blocking findings

| Finding | Evidence and recommended clarification |
|---|---|
| Cross-regime RNG reuse | Driver:937–957,979–1002. Symmetric `m4` shortlist test and online `m4` cache both use `seed*2000+320+k`. Other offsets collide similarly. Use independent regime namespaces. The within-regime comparisons remain independently seeded. |
| Quiet budget API can overspend | Sensor:756–785. `target_steps=2`, `quiet_steps=4` executes four steps. Reject impossible budgets or define the rounding behavior explicitly. All registered `quiet_steps=1` cases match. |
| Bank-level membership bypass | Sensor:963–984. With `require_ball_membership=True` and `quiet_ambiguity_margin_floor=0`, dry OOV world `970300` returns `s_i` without escalation despite both quiet radii being zero and both distances positive. H5's tested pairwise route correctly abstains. |
| Receipt verification scope | Driver:1476–1528; Prereg:97. `--verify-receipt` checks the sidecar and evaluation recomputation but does not itself recompute source provenance or the corpus audit. I independently verified both successfully. |
| H4 chiral attribution | Driver:1317–1354,1403–1409. No isolated chiral-off, symmetric-live comparison or primary `m4` versus `m1` contrast exists. A positive H4 establishes directed discrimination under living propagation, without independently identifying a chiral mechanism. |

## Cleared scientific checks

### Observability and mutation

- **External-only ranking:** Sensor:528–600 reads cached contrasts, radii and quiet observables exclusively. Runtime endpoint `.Z` access occurs in the measurement primitives. No ranking access to `.K`, `.A`, `.P_hist` or effective coupling matrices was found.
- **Parent isolation:** Sensor:368–381,411–433 and Physics:1381–1406 implement isolated clone reads and comprehensive state digests. Both dry Family 3 parents remained bit-identical.
- **Family 2:** Driver:976–1063 correctly separates true-conditioned binary testing from end-to-end four-way selection. The binary task explicitly receives the true candidate and its cached closest rival. The bank task uses the actual observed quiet shortlist. C11 correctly compares nine steps against one step, with the matched nine-step quiet comparator reported separately.
- **Family 1b:** Driver:818–860 remeasures the corrupted channel on both hypotheses, charges the corresponding test noise, and recomputes the raw-gap winner after corruption.

### Lean fidelity

- **Anchor stability:** `zero_nn/active_geometric_reader.py:336–409,522–583` matches Lean `AnchorRecovery.lean:44–47` for the accepted illuminated pairs. All **549** dry pairs satisfied the bound with zero positive violation.
- **Chiral covariance:** Sensor:1169–1181,1211–1235 correctly reindexes both bond indices and poses with the inverse permutation and transports the field without an ambient determinant sign. This agrees with Lean `ChiralSurvival.lean:90–94,155–173`.
- **Chiral field margin:** Sensor:1237–1286 correctly includes both pose endpoints and the moving receiving tangent plane, matching Lean `ChiralSurvival.lean:198–211`. Independent dry replay found **22 and 18** positive-margin sites, respectively. Maximum field-bound violation was zero.
- **IEEE-754 contact boundary:** Tests:143–209 correctly rejects the `6/25 + 6/25` contact witness. Sensor:580–581 uses a conservative `1e-12` numerical guard, which should be described as a numerical tolerance rather than exact real-arithmetic equivalence.

### Statistical and preregistration fidelity

Driver:107–113,675–679,931–935,1311–1457 agrees with the registered seed bands, noise levels, contrast directions and hypothesis thresholds.

| Hypothesis | Registered contrasts | Arithmetic audit |
|---|---|---|
| H1 | C01–C04 | Pass |
| H2 | C05 | Pass |
| H3 | C06–C07 | Pass, causal issues above |
| H4 | C08–C12 | Pass, interpretation issues above |
| H5 | Deterministic invariants | Pass on dry pairwise route |
| H6 | Triple-bound audit | ProbeSeparation coverage incomplete |

I independently enumerated all sign assignments for the 12 dry contrasts and reproduced every stored Wilcoxon statistic and unadjusted p-value. An additional **3,905** small difference vectors covering zeros, ties and opposite signs matched the implementation exactly. Independent Holm calculations also matched the implementation, including its running maximum and strict `p_Holm < 0.01` rule.

The dry receipt correctly marks all 12 Holm decisions and H1–H4 as `NOT_EVALUATED`. H5–H6 are evaluated as deterministic integrity checks. Aggregate confirmatory counts remain `NOT_EVALUATED`.

## Execution and custody receipts

| Check | Result |
|---|---|
| Normal pytest | **7 passed** |
| Optimized pytest | **7 passed**, expected pytest optimization warning |
| Normal `--verify-receipt` | **Verified** |
| Optimized `--verify-receipt` | **Verified** |
| In-memory dry-world replay, both modes | **6/6 rows bit-exact in each mode** |
| Independent source bundle and geometry digest | **Match** |
| v15/v16 tracked changes | **None** |
| Workstation path leaks in audited artifacts | **0** |
| Confirmatory execution | **Never invoked** |
| Repository writes | **None** |

**ZeroNN HEAD:** `b0cb065472df746459bf1c963d114af1ad53f1fa`

**Lean reference HEAD:** `0397adac0610501c812d05c7a8c7ae380e59af6d`

**Dry receipt SHA-256:**  
`765edd2066f3c3fc1fe77c45f3284da3c3d8ce1e5021f971f6b5d972bf0e5938`

**Pre-run bundle SHA-256:**  
`a4503389ce413bf902eb61914063424511645a60b6d274e107c5a72bfba51f5d`

## R1 disposition

**HOLD — 0 P0, 6 P1, 5 P2.**

The instrument's external ranking and statistical implementation are sound on the inspected dry worlds. Correct the frozen controls, temporal-order intervention, split custody, error-ball interpretation, theorem coverage and default RNG behavior before locking the confirmatory commit.

R2 should verify those corrections within the bounded review protocol. No expanded receipt anti-forgery machinery is warranted.
