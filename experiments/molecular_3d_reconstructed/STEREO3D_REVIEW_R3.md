# M3D-22 (`stereo3d01`) — Pre-Run Independent Adversarial Audit (Round 3 — Hard-Ceiling Final Review)

- **Reviewer:** Independent Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, strictly read-only, zero predictive evaluation)
- **Thread:** [Astra Pre-Run Independent Audit R3 for M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ac34be3b1-fbb1-499d-832d-9f2454305553%3Adelegate-task%3Am3d22-astra-prerun-r3-001)
- **Audited Receipts (Preserved Verbatim in `results/molecular_3d_reconstructed/stereo3d01/r3_superseded_outcome_blind/`):**
  - `cohort_lock.json` SHA-256: `606df64cff7e0cc5eb5db38ed84fe798c1403d94adddcb7564db1b6a078db916`
  - `cohort_bundle.npz` SHA-256: `3c25762a9103b6657176ec50817707d1491e8601a2aeca551112f4c3176fab8f`
  - `exclusion_universe.json.gz` SHA-256: `24d1d47fc28dff5e154685568c328ca6b265c378252f3c30bafa1b49b7bba7d1`
- **Round 3 Verdict:** **`NO-GO`** (single surgical `P0` defect in `_dev_shard_ik14_chunk`; `P0.1` null-InChI fallback, `P1.4`, `P2`, historical exclusions, and structural/symmetry verification all **`PASS`**; Astra confirmed pre-run review has reached its hard ceiling and recommended mechanical verification after applying the surgical fix, with no further pre-run adversarial review round)

---

## Summary of Round 3 Findings

| Finding | R3 Result | Verification |
|---|---|---|
| **P0.1 — Null-InChI fallback** | **PASS** | `shard_003.parquet` fallback counts (`4,178` InChI + `995,508` SMILES fallback + `314` unparseable) independently reproduced; **0** retained crossings. |
| **P0.1 — Complete development standardized-parent exclusion** | **FAIL — P0** | In `experiments/molecular_3d_reconstructed/stereo3d_cohort.py` (`_dev_shard_ik14_chunk`), standardized-parent extraction (`_standardize_parent_ik14`) was nested inside `if not got:`, so valid-InChI salts/mixtures (`got = True`) bypassed parent standardization. This allowed **31** development-shard mixture/salt records matching **29** distinct retained standardized parents across all 7 splits (`6 A_anchor`, `2 A_cal`, `7 A_test`, `2 B_test`, `10 C_anchor`, `1 C_cal`, `1 C_test`; crossing-list SHA-256 `5f7df4dacf9ff25c1e3996c7f549158d6b622c7fe913dd008b11359a5e9a5d57`). |
| **Historical & Structural Verification** | **PASS** | `127,493` historical keys, `78,972` multiring scaffolds, `16,824` flat SMILES (**0** crossings); `11,042,650` pairwise / `7,318,800` cross-split comparisons (`21/21` cross-split ECFP4 maxima reproduced, max `0.397059 < 0.40`); `3,457` connected components (`0` cross-split); `16/16` symmetry audit residuals `== 0.0`. |
| **P1.4 — Pre-stopping exclusions & caps** | **PASS** | Pre-stopping exclusion ordering, single documented candidate-cap set, and `post_scan_excl == {}` assertion verified. |
| **P2 — Diagnostics & regression** | **PASS** | `_score_text_oracle` suffix margins (`mean_suf_margin`, `suf_margin`), `finite256_*` normalized spectral-truncation description, R1/R2 receipt preservation, and zero local-path leaks verified. |

## Required Corrective Action (Outcome-Blind Mechanical Fix Before Commit 2)
1. Preserve R3 outcome-blind receipts verbatim under `results/molecular_3d_reconstructed/stereo3d01/r3_superseded_outcome_blind/`.
2. Move development-shard standardized-parent extraction (`_standardize_parent_ik14`) **outside** `if not got:` in `_dev_shard_ik14_chunk` so every salt/mixture/charged development record across all four development shards (`001, 002, 003, 043`) contributes its standardized-parent `ik14` unconditionally, regardless of whether `inchi` conversion succeeded.
3. Log exact `n_dev_parent_added` counts per development shard in `cohort_lock.json`, document this surgical mechanical correction in `STEREO3D_AMENDMENT_V1.md` §6, regenerate the final outcome-blind cohort, and run an independent mechanical cross-check confirming **0** raw, standardized-parent, flat-SMILES, and multiring-scaffold intersections across all 7 retained splits (`4,700` molecules) against all 4 development shards and all historical exclusions before locking Commit 2.
