# M3D-26 (`tare3d01`) · Independent Pre-Run R2 Verification Audit (`gpt-6.3-astra`, `xhigh`)

- **Auditor:** Independent Read-Only `codex / gpt-6.3-astra` (`reasoningEffort: xhigh`)
- **Target Commit:** `b1f5033db2e6270ef85c419875ffb9deb8b76754` (Commit 2, parent `ab331707a9d146fd21b2b56df972dd378fceb4e4`)
- **Verdict:** **`0 P0, 0 P1, 1 non-blocking P2 — APPROVE FOR GPU RUN`**
- **Note on Path Normalization:** Recorded verbatim from the independent R2 verification audit with local workstation prefixes normalized to repository-relative paths.

---

## Story Emerging from the Audit

The experiment is ready to test whether correcting the model’s starting bias lets molecular geometry guide its answers, and whether continued adaptation improves performance. The previous blocking defects have been resolved. The analysis now handles replicated molecules correctly, rejects imperfect reassignment matches, and applies consistent comparison rules. The corrected molecular measurements preserve the original experimental inputs. I found a minor reporting omission that does not affect the scientific decision, so I recommend proceeding with the GPU run.

## Technical Details & Verification

**R2 verdict — APPROVE FOR GPU RUN**

Evidence tier — **PRELIMINARY / EXPLORATORY**. Functional superiority remains untested.

- Audited HEAD `b1f5033db2e6270ef85c419875ffb9deb8b76754`
- Verified parent `ab331707a9d146fd21b2b56df972dd378fceb4e4`
- All 15 changed files match committed bytes. `git diff --check` passed.
- **13/13 pytest tests passed** in 3.70 seconds.

### R1 blocking findings

| Finding | Disposition | Independent verification |
|---|---|---|
| P0 — Replica lookup crash | **RESOLVED** | `experiments/molecular_3d_reconstructed/tare3d_analyze.py:495–524` maps `tared_chiral_live` to `tared_live` for transcripts while retaining `chiral_live` for doses. Both replica arms completed the synthetic integration test. |
| P1-1 — Reassignment correspondence | **RESOLVED** | `experiments/molecular_3d_reconstructed/tare3d_analyze.py:290–312` requires exact text **and** token-ID agreement across all four replicates. Independently verified that either a single token mismatch or a single text mismatch forces `p_recipient = 1.0`. |
| P1-2 — MSE inference | **RESOLVED** | `experiments/molecular_3d_reconstructed/tare3d_physics.py:586–619` implements the one-sided non-tied binomial win test with positive observed mean reduction required. All-tied, zero-mean and negative-mean cases return `1.0`. Verified 414 cases against independently calculated binomial tails. Endpoint bootstrap intervals are present. See the reporting note below. |
| P1-3 — Comparator drift | **RESOLVED** | All 45 original dose arrays remain byte-identical. Both new direct-single-channel arrays reproduced exactly. The CPU and speech analyses use the same four mandatory baselines and report all five diagnostic comparators. |
| P1-4 — Wrong-ring puckering | **RESOLVED** | `experiments/molecular_3d_reconstructed/tare3d_cohort.py:77–101` selects the unique stereo-addressed ring. Independent reconstruction confirmed all eight affected molecules and reproduced their corrected measurements. |

### Comparator and GPU handoff verification

`experiments/molecular_3d_reconstructed/TARE3D_AMENDMENT_V1.md:17`, `experiments/molecular_3d_reconstructed/tare3d_gpu.py:127`, and `experiments/molecular_3d_reconstructed/tare3d_analyze.py:688` agree.

**Mandatory controls**

- `prev_env_frozen`
- `static_uniform`
- `static_live_lambda_matched`
- `shuffled_cal`

**Reported diagnostic controls**

- `availability_matched_static`
- `kta_static`
- `direct_single_channel`
- `restarted_living_clr`
- `shadow_initial_gradient`

I exercised both production GPU orchestration paths with simulated model outputs and synthetic held-out features, entirely in memory, through the full analyzer and summary serialization.

| Verification | Result |
|---|---|
| Required CPU comparisons | 8/8 |
| Required speech comparisons | 12/12 |
| Arms per CPU phase | 10/10 |
| Arms per speech endpoint | 10/10 |
| Reassignment rows per recipient | 1,440 |
| Replica arms | 2/2 |
| Missing arm keys or serialization failures | 0 |

This verifies the handoff and analysis structure. Actual CUDA execution and model behavior remain untested.

### Cohort preservation

The archived pre-R1 cohort bundle and lock match the parent commit byte-for-byte.

| Check | Result |
|---|---|
| Cohort memberships and ordering | All 600 pairs unchanged |
| Unchanged cohort arrays | 71/73 byte-identical |
| Changed arrays | Only `B_test__cremer_pople_Q` and `B_test__cremer_pople_abs_cos_theta` |
| Substantive puckering corrections | `[4, 14, 88, 118]` |
| Pair 4 cis amplitude | `0.196533 → 0.359273 Å` |
| Maximum change outside corrected pairs | `2.22 × 10⁻¹⁶` |
| Original dose arrays | 45/45 byte-identical |
| Recomputed outcome-blind doses | 47/47 byte-identical |

The exact four-pair statement holds at the declared `1e-12` numerical tolerance. Additional floating-point rounding differences exist inside the two puckering arrays. Pair 4 is five-membered, so its `abs_cos_theta` remains undefined as expected.

### R1 non-blocking findings

| Finding | Disposition |
|---|---|
| P2-1 — Lean theorem wording | **RESOLVED.** `experiments/molecular_3d_reconstructed/lean/Tare3DClosure.lean:465` explicitly states conditional positivity. Non-documentation Lean content is unchanged. SHA pin verified. |
| P2-2 — Replica and mirror reporting | **RESOLVED.** Separate text and token-ID agreement fields are present. Independently exercised failed identity flags for both blind mirror arms and both mismatch types. |
| P2-3 — T4 contingency | **RESOLVED.** All 18 simulated model/depth/arm partitions summed to exactly `1.0`. Explicit threshold-boundary checks passed. |
| P2-4 — Dose diagnostics and T2 availability | **RESOLVED.** All 12 pre-run diagnostic records contain the requested quantiles and maxima. The post-run signed audit is wired and serialized. T2 shuffled tare is explicitly `UNAVAILABLE`. |

### Remaining non-blocking reporting note

**P2 — Transient-regret confidence intervals.** `experiments/molecular_3d_reconstructed/TARE3D_AMENDMENT_V1.md:15` promises bootstrap confidence intervals for endpoint MSE reduction and integrated transient regret.

`experiments/molecular_3d_reconstructed/tare3d_analyze.py:690–719` supplies endpoint intervals and transient win tests, but omits the transient bootstrap intervals. Report those intervals from the existing per-component integrated errors during post-run reporting. This omission cannot change the confirmatory verdict.

### Custody and SHA-256 receipts

All 25 source pins matched. Both held-out label arrays were excluded during independent dose replay. The complete orientation-blind normalization and switching certificates reproduced exactly.

| Artifact | Verified SHA-256 |
|---|---|
| Lean companion | `2a6fad1f2309f3e30354bdc6eb09d622c642941eb7d6f8ebe27abbc06d2d283c` |
| Source manifest | `8e97900f47ed2626f79d0428254d8c57313a6cb4ea2a9273af323b13c66605bb` |
| Screen receipt | `bbf760788633a3f13b0e86ecb323ba8532813234f744f26ce84812be40508ea8` |
| Cohort bundle | `660ba91dde3e115f59d49d3d31d01982d3e66e1fcfa07c6be114672cfabaf51c` |
| Cohort lock | `30e39f99600707004572aefe8bbcee4b60c55dfc2d38f958c873dd0104946513` |
| Dose bundle | `0e913545e62b8cb5c8c1bdf383843446cdc32d4b17c2541edb779d7966081699` |
| Dose lock | `e4e86170d1c819bd5db86d51b0b58fd60ac9255aae679b698ad40bbc8f7c2662` |

Repository-wide inspection found zero workstation path leaks across 6,951 tracked files. Existing `/Users/` literals occur exclusively in historical hygiene documentation and path-leak assertions.

The audit remained read-only. No repository files were modified, no GPU inference occurred, and no held-out functional outcomes were adjudicated. Lean verification was limited to the documentation diff and source pin under the requested read-only constraints.

**Final disposition — 0 P0, 0 P1, 1 non-blocking P2. APPROVE FOR GPU RUN.**
