Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 7 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
## Verdict: **BLOCK**, but the fixes are small (about an hour of work)

Most of the Round-1 items are properly fixed. One P0 has come back in a form the smoke test cannot see. In the production regime, the constrained ICP arm can never accept a step, so H8's primary arm is identical to its comparator. There are also three P1s that should be fixed before extraction starts, not after. The provenance hash covers the whole script, so any later fix would throw away the extraction cache and force a full re-extraction.

This review is based only on the pasted v1.1.0 code and pre-registration. I ran nothing. Points marked **(verify)** depend on the installed `transformers` version.

---

## 1. Round-1 checklist

| ID | Status | Notes |
|---|---|---|
| **P0-1** | **PASS** | `_thin_partial_isometry` is correct. The thin QR factors give R = Qb·u·vtᵀ·Qaᵀ, and `transform` computes x·Qa·R_coreᵀ·Qbᵀ, which is that map. The rank-deficient QR column is dropped by the `rtol` cut. Scale comes from ‖Ap Rᵀ‖, and `r_centered_B` uses projected Bp. The smoke test at N=600, d=4096 is the right one. |
| **P0-2** | **FAIL in production** | See N1 below. The legality gate does depend on R, but at N=128 and D_icp=256 its trust-region test rejects every step whatever the data. Smoke test [5] uses N=24 > D=16, so it never reaches that regime. |
| **P0-3** | **PASS, one minor residual** | The matching is 1-to-1 as base and as donor, and clustering by k is correct for H1, H3, H4, H5, H6 and H8. Residual: 2-cycles (i→j together with j→i) and longer cycles still connect clusters k₁ and k₂ through a shared subject. That is small. Optionally, cluster by permutation cycle instead. |
| **P0-4** | **PARTIAL** | The 9-test Holm family, the H3 non-inferiority margin, `decide()`, the H6 restriction, the ≥3/4 quorum, H7 in hub space, the E4b chains, train-only distractors and the 14 relations all match. Mismatches remain: (a) the pre-registration P1-4 row says **"2-fold cross-fitting (fold_A/fold_B)"**, but the code uses `k_folds=5` and the smoke output says 5-fold. (b) The pre-registration promises strict 4/4 numbers for H2 and H7, but `stats` computes none. They can be recovered from the saved `n_donors_recalled`, so either compute them or mark them as post-hoc derived. |
| **P1-1** | PASS | `norm_answer` handles articles and leading decoration on both sides, and has tests. |
| **P1-2** | **PARTIAL** | The joint `prompt + " " + c` tokenization and its prefix assertion are correct. Coverage is not: `--smoke-tokenizers` checks only 5 hand-picked samples, while extraction asserts over every item and every candidate. One merge such as `".,"`, or a tokenizer that appends EOS, would crash mid-extraction. See N3. |
| **P1-3** | PASS | Three conjunctive checks (rank by lp_subj, rank by subject-lifted PMI, and a lift ≥ 0.5 nats/token). DM verification runs on both val and test. |
| **P1-4** | PASS | The operator-frame alignment is correct: it minimises Σ‖Q L_src − L_ref‖ with L = R Vᵀ / rms, so Q = polar(Σ L_ref L_srcᵀ), applied as `@ Q.T` on row vectors. The C*→B map is fitted on out-of-fold centroids and applied to out-of-sample test centroids, so the two distributions match. D selection uses the same grid for single donors and the hub. One small note: "None" means N−1 for single donors but ≈0.8N−1 for the hub. |
| **P1-5** | PASS | The B-space ensemble is in E1 and E1-DM. |
| **P1-6** | PASS | Disjoint `u_ids_A` and `u_ids_B`, with a loud skip at the gate. |
| **P1-7** | **PARTIAL, acceptable if documented** | Per-fold donor and D* selection use only val data outside the held-out fold. However, `canon_layer[*]`, `ell_B_canon` and E2's `top_donor` for the D/N curves are still chosen on all-domain val data. Add one sentence to the pre-registration saying so. |
| **P1-8** | PASS | Macro-mean of per-recipient AUROC, subject-clustered bootstrap, oracle-direction baseline, plus the val-signed variant. |
| **P1-9** | PASS, but see N2 | Atomic writes, provenance fields and the pinned revision are all in place. **(verify)** that the revision SHA resolves on the Hub. |
| **P1-10** | PASS, minor caveat | The thin SVDs remove the CPU bottleneck, and dynamic cache and eager attention are set. The fallback has one hazard; see N6. |
| **P1-11** | PASS in logic, **(verify)** on 5.x | The fired assertion, the non-identity check and the `plen` guard are all correct. The readback check may fail spuriously on 5.x; see N4. |

---

## 2. New or remaining bugs

**N1 (P0): H8's constrained arm is degenerate whenever D_icp > 136.**
- `base.R` is fitted on 128 paired anchors inside D_icp = min(256, |u_A| − 1). Its rank is r₀ ≤ 128.
- Every R_cand is built as a full-rank U Vᵀ from M = w_p BpᵀAp + w_u XᵀAu, because w_u > 0 even after six halvings.
- So ‖R_cand − R₀‖²_F ≥ D − r₀. The normalised step is ≥ √((D − r₀)/D) = √(128/256) ≈ **0.71**, against a limit of `ICP_STEP_TRUST = 0.25`.
- Every backtrack is rejected and the loop breaks with `steps_accepted = 0`. `csls_constrained` is then exactly `raw128`, so H8's difference is 0 and p = 1. This is the Round-1 P0-2 degeneracy again.
- When it triggers: D_icp = 256 whenever train_shared ≥ 642, which is likely. The gate only binds when r₀ ≥ 0.9375·D, which means D ≤ 136.
- **Fix (pick one and pre-register it):**
  - (a) Set `ICP_D_CAP = ICP_N_PAIRED − 1 = 127`. This is the simplest and cleanest.
  - (b) Measure the trust region only on R_curr's row space, so that the first rank-completion step is exempt.
- **Also add:**
  - a smoke test at N_paired=128, D=256, U≈250 that asserts `steps_accepted > 0` and that the constrained hits differ from `raw128`;
  - a line in `decide()` that flags H8 as `DEGENERATE` if `steps_accepted == 0` for any recipient.

**N2 (P1, operational): the provenance hash covers the whole script.**
- `DONE.json` is checked against `script_sha256()`, so any eval-only fix made after extraction invalidates every extraction cache and re-runs about an hour of GPU work.
- Fix: hash the extraction-relevant source separately and key `DONE.json` and the embedder caches on that. The relevant source is `extract_*`, `locate_subject_last_token`, `match_generation` and its normalisers, the candidate scoring, the relevant config, and `transformers_version`. Keep the full-script hash for the eval block checkpoints.

**N3 (P1): hard assertions that can crash mid-run, and the item set must stay identical across models.**
- `locate_subject_last_token` asserts `offsets[last][1] <= char_end` and `tokenize_candidate_suffix` asserts the prefix. Both run over every item and every train-vocabulary object.
- Fix: in `--stage data` (CPU, tokenizers only), run both checks for all 6 tokenizers over **every** item and every `rel_vocab_train` object.
- Drop any item that fails for **any** model before the split is locked, and log the count. Never drop per model, or the rows stop aligning across models.
- Also assert that no tokenizer appends EOS to the prompt.

**N4 (P1, verify): the readback check may fail on transformers 5.x.**
- Recent versions record `hidden_states` through a capture wrapper on each decoder layer's `forward`. A `register_forward_hook` runs *after* that wrapper, so `hidden_states[ell+1]` would show the **unmodified** output.
- If so, test #3 fails preflight even though the swap itself works.
- Fix: read the value back with a `forward_pre_hook` on `layers[ell+1]` that captures `args[0][0, si]`, rather than from `hidden_states`. Keep `hidden_states` for extraction, where no hook is involved.

**N5 (P1, procedure): `--stage all` does not stop at the power gate.**
- `run_power_gate` only writes flags, and eval goes on to touch test whatever the counts.
- Fix: run `extract → gate`, read `power_gate.json` yourself, then run `eval`. Alternatively, make `all` exit if `train_gate_ok` or `test_gate_ok` is false.
- Decide now, in the pre-registration, what happens if a gate fails: raise `max_per_relation` (this rebuilds everything, which is fine because only pool counts have been seen) or proceed and label the run.

**N6 (P2): the `_greedy_generate` fallback can run a generation without the swap.**
- It catches `ValueError` and retries. If an error were ever raised after prefill, `fired[0]` is already True, so the retry runs **without the swap** and still passes the fired assertion.
- Fix: decide the accepted kwargs once in preflight and call `generate` without try/except. Alternatively, reset `fired[0] = False` before each retry.

**N7 (P2): wrong-subject control falls back to the real donor.**
- When no non-colliding candidate exists, `wrong_ts[p]` stays as `ts[p]`, so the "null" silently becomes the real swap.
- Fix: set those positions to NaN.

**N8 (P2): H2 centroid subset is mismatched with the map it is fed through.**
- `_item_subset_centroid` averages only the recalling donors, sometimes 3, but `mp_c_unif` was fitted on 4-donor out-of-fold centroids. That is a mild distribution shift that works against the centroid.
- Note it as conservative, or fit the map on matching 3-donor centroids.

**N9 (P2): H3 comparison is asymmetric.**
- `hub_all5` uses a D chosen on val retrieval, while the direct arm is maximal-rank with a `global_s` scale correction; the hub decode has no scale correction.
- State this in the pre-registration, or give the direct arm the same val-selected D.

**N10 (note): E4b correlation has fewer independent points than it looks.**
- There are 60 chains but only 10 distinct holonomy values, each repeated 6 times.
- Report it as exploratory with n_eff = 10, or average the drops per triple first.

**N11 (runtime note): H7 bootstrap is slow.**
- `cluster_bootstrap_macro_auroc_diff` runs pure-Python loops over 5,000 resamples × 5 recipients × C, plus a Python midrank AUROC, and is called 3 times. Expect roughly 10–20 minutes of CPU. That is acceptable.

**Checked and correct:**
- E4b chain composition: μ_B round-trips, and `direct_acc` uses the same `D=None` canonical map.
- LORFO/LOTO fold logic: base and donor share a relation, val excludes the held-out fold, the anchor-matched in-domain comparator exists, and skipped folds are NaN.
- `decide()` logic and the H3 margin direction.
- Holm NaN handling.
- Cluster bootstrap: ratio of cluster sums, with NaNs masked.
- `transformers` 5.x calls: `dtype=`, `model.model.layers`, and the tuple-or-tensor output handling.
- Candidate scoring: right padding with explicit position ids.
- Memory: about 7 GB of float32 caches.

---

## 3. Minimal path to GO
1. **N1:** set `ICP_D_CAP = 127`, or use the row-space trust norm. Add the N=128, D=256 smoke test and the degeneracy flag in `decide()`.
2. **N2:** split the extraction hash from the eval hash.
3. **N3:** run the full-coverage tokenizer and localization check in `--stage data` and drop failing items for all models.
4. **N4:** switch the readback to a pre-hook on the next layer.
5. **N5:** run `extract → gate → (look) → eval` as separate stages.
6. **Pre-registration text:** change 2-fold to 5-fold; add the P1-7 layer-selection caveat; describe the H3 D asymmetry; say how the 4/4 subsets are derived.
7. Re-run `--smoke` and `--smoke-tokenizers` on the GPU host, then launch.

After that, I'd sign GO.
