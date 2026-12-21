# Experiment R-J3 Independent Post-Run Audit (`POST_RUN_REVIEW.md`)

- **Auditor:** Cold-start read-only Claude Opus 5.5 (`effort: high`)
- **Disposition:** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 1 P1 [interpretive only] / 6 P2`)
- **Action Required:** Claim scoping only — zero code changes and zero reruns needed.
- **Locked Custody Verified:**
  - Execution `PIN`: `daeef7d4fe1b5d9b34d7e28a6f1a7fce6babb828`
  - Immutable `ARCHIVE`: `dcdbe62dbff3295fe6d5a9ee7ed59e7c6beda112` (`ARCHIVE^ == PIN`, adding strictly the 6 files in `results/geometry_of_number/llm_operator_bridge/*`)
  - 18-file `pre_run_bundle_sha256`: `969a147db6f9a30b4b0d3b4bea25a505455a6c11c6e92a33fde18d994550a0de` (`18/18` match)
  - `receipts.sha256`: `5/5 OK` (`raw_results.json`, `summary.json`, `verdict.json`, `raw_arrays.npz`, `manifest.json`)
  - Bit-exact `-B -O` replay: `6/6` artifacts byte-identical (`555.15s`)
  - Lean 4 proof (`PlatonicOperatorBridge.lean`, `24fcc79787397d96ca5a68a871f894a69ff11d6c814eb5759e128bf45a6ef93e`): `13` declarations, `0 sorry`, standard axioms only (`-B` and `-B -O`, Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`)
  - Offline unit tests: `14/14` PASS under both `-B` and `-B -O`
  - Prior locked bundles (`R-J2`, `R-X14`): `100%` untouched (`5/5` receipts OK each)
  - Clean-room re-scorer written independently from `PROTOCOL.md`: **`49/49` exact agreement** (`overall_pass = False`, `2/4` gates, `37/49` checks; `0` max deviation on Gate 4 arm means)
  - Direct independent `.npz` spot-checks on brand-new unseen `falcon3_7b_base` (`AUROC = 0.999421`, `mult-8/7/11/13 = 0.1054/0.1869/0.0812/0.0351`, `L0 = 2.9e-15 -> AUROC 0.5`, RAW `so(16) = 12.700x`, `comm = 4.981x`, `target +0.5088`), `gemma2_9b_base` (`AUROC = 0.664706`, full Gate-3 replay bit-exact), and Gate 4 `OLMo<->Qwen` `random_derange` `rep0` (`<= 4.4e-15` match)

---

## P1 Interpretive Finding (Resolved Strictly by Claim Scoping)

**P1-1 — Gate 2 RAW single-model non-commutativity, `so(16)` rotation collapse, and target hit are spelling-confounded.**
On RAW hidden states (where digit-by-digit models read the final ones-digit token `d0 in Z_10`), `+1` acts as cyclic shift `+1 mod 10` and `x2` acts as multiplication `x2 mod 10`, which already fail to commute purely from last-digit identity. Independent exploratory controls run by the auditor showed:
- A synthetic **last-digit-only fake model + noise** passes every RAW Gate-2 single-model test by a huge margin (`commutator ratio = 166x`, `so(16) ratio = 273x`, `target_diff = +0.937`).
- Applying train-only linear decimal spelling removal (`Q_dec`) to all 6 real LLMs collapses the RAW commutator ratio (`1.85x–4.98x -> 0.87x–1.30x`) and target hit (`+0.053..+0.509 -> -0.030..+0.002`) across all 6 models (only `OLMo-2` retains a `2.52x` `so(16)` ratio, while held-out `+1` prediction survives across all 6 models at `0.57–0.70`).

---

## Six Mandatory Interpretation Guardrails (Adopted Verbatim)

1. **Gate 2 single-model positives are spelling-confounded:** Report the passing RAW commutator ratio (`6/6`), `so(16)` collapse (`6/6`), and digit-by-digit target hit (`4/6`) strictly as *consistent with last-digit / decimal token structure*, NOT as evidence of spelling-independent non-commuting arithmetic operator geometry.
2. **Clean cross-model operator result:** The clean spelling-controlled cross-model operator result is that **`+1` conjugates across all `15/15` pairs even under `DEC2-ORTH` (`Q_dec_pair10` removed, `mean = 0.534`, `p_holm15 = 0.0075`)**, whereas `x2` drops to `4/15` under `DEC2-ORTH` (`mean = 0.334`) and RAW `15/15` conjugation inherits the decimal-spelling confound.
3. **Gate 3 calibration & effect-size scoping (`P2-A` / `P2-B`):** Under `Q_dec_pair10`, `mod 4` removal holds at the effect-size level (`|diff| < 0.005` in all 6 models), while the approximate Freedman–Lane null shows a small shift on `mod 4` (`p <= 0.05` in `5/6` models because the null mean sits around `-0.0046` vs observed `-0.0023`). Large higher-divisor & prime survivors (`Falcon3-7B-Base`: `cop30 AUROC = 0.9994`, `mult-7/8 z ~ 78/61`; `Qwen2.5-7B`: `cop30 AUROC = 0.9968`, `mult-7 +0.352`; `Llama-3.1-8B`: `cop30 AUROC = 0.8834`) are overwhelmingly robust, whereas `OLMo-2` and `Gemma-2-9B` (`cop30 AUROC = 0.6647`, `~2.9–3.0 SD` above null, the deciding 4th model in the `4/6` check) are modest / marginal.
4. **Gate 4 precision (`P2-E`):** Report rival suppression precisely: `live_op_bridge` lowered `rival > 4/r` and raised `K_ratio` on `8/8` `(pair, regime)` cells (`4/4` per regime), passing the pre-registered joint 3-metric rival-cauterization criterion on **`6/8` cells (`3/4` in `mirror` and `3/4` in `random_derange`)**. On held-out cosine, plain `live_point` beat static `procrustes_point` on **`8/8` cells**, while `live_op_bridge` trailed `live_point` on `7/8` cells and `live_conj_only` lost on `8/8` cells (`-0.019 / -0.020`) due to noisy `DEC-ORTH` operators.
5. **Lean 4 scope (`P2-F`):** `PlatonicOperatorBridge.lean` (`PROVEN (Lean 4)`) verifies idealized integer Weyl algebra, orthogonal-projector annihilation, exact `O(D)` two-path & conjugation equivariance, conditional continuous-time `CliffordCLR` ascent, and Holm arithmetic headroom — it proves nothing about neural-network checkpoints or empirical LLM geometry.
6. **Codex R2 non-blocking qualifications stand (`P2-A`, `P2-C`, `P2-D`):** Treat the Gate 3 Freedman–Lane permutation test as an empirically checked approximate randomization test, note that Gate 2's conjugation null fixes operator identity components and partly follows from point alignment, and keep `held_transport_cos` / `p_held_transport_perm` strictly descriptive.
