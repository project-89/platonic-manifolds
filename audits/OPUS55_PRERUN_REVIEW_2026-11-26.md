Warning: this sign-in ends between 2026-12-03 and 2026-12-06 (in 7 days at the earliest). Renewing it does not move those dates. Run claude auth login before then, or use claude setup-token for unattended jobs.
# Pre-run audit: Platonic Centroid study (PREREGISTRATION.md and run_platonic_centroid_causal.py)

## Verdict: **BLOCK. Fix the P0 and P1 findings before launch.**

I read the two pasted documents line by line. I ran nothing and changed no files. Three points depend on the installed `transformers` version, and I mark them **(verify)**.

There are four blockers:
- The full-width "Procrustes" fits are rank-deficient. Most confirmatory arms use them.
- The PAS corridor cannot constrain the rotation it is supposed to certify.
- The pooled statistics count the same items five times over.
- The confirmatory family the code tests is not the one the pre-registration names.

The design is fixable. Most fixes are under 20 lines each.

---

## P0: these block launch

### P0-1. Full-width Procrustes is rank-deficient, so the out-of-span part of every test key goes through an arbitrary rotation
**Where:** `fit_procrustes_map(D=None)`, which is used in val layer selection, H1 (single donors and the centroid map to B), the H3 direct arm, the H4/H5 full arm, H6, E5a and E5b.

**Problem:**
- `train_shared` is the training items that all 5 models recall. Realistically it holds about 500–1,100 items, which is less than d (3,072–4,096). The embedder maps (1,024 dims) are similar or worse.
- So `M = Bp.T @ Ap` has rank at most N−1.
- `np.linalg.svd(M, full_matrices=False)` returns singular vectors for the zero singular values, and those vectors are an arbitrary completion chosen by LAPACK.
- `R = U @ Vt` therefore sends the part of each test key that lies outside the training span into an arbitrary set of low-variance directions in B, then scales it by `scale`. That injects off-manifold noise. How much depends on the implementation, not on the science.

**Consequences:**
- H5 ("D* vs full-d") compares D* against a broken estimator. A "full-d wins" or "full-d loses" result cannot be read as evidence about tail dimensions.
- The H3 direct arm (projects onto the null space) and the hub arm (`decode_to` discards out-of-span energy) are processed differently, so that comparison is confounded too.

**Fix:** use a rank-truncated partial isometry and compute it through the thin N×N problem. This also removes the main runtime problem (P1-10).
```python
Qa, Ra = np.linalg.qr(Ap.T); Qb, Rb = np.linalg.qr(Bp.T)      # (d,N),(N,N)
u, s, vt = np.linalg.svd(Rb @ Ra.T)                            # N×N
r = int((s > s[0] * 1e-8).sum())
R = Qb @ u[:, :r] @ vt[:r] @ Qa.T                              # zero on null space
```
- Compute `scale` from `‖Ac Rᵀ‖_F`, not from `‖Ac‖_F`.
- Redefine H5 as "val-selected D* vs maximal rank D = rank(train)" in the pre-registration.
- Add a smoke test at the production ratio (N=600, d=4096) that asserts the result does not depend on the LAPACK completion: perturb the input by 1e-12 and confirm R does not change on test keys.

### P0-2. The PAS corridor is rotation-invariant, so H8's PAS arm is degenerate
**Where:** `fit_semisupervised_lohe_pas`.

**Problem:** after the read-off step, `X = l2_norm_rows(Au @ R_cand.T)`. `Au` has unit rows and `R_cand` is a square orthogonal matrix, so
`‖mean(X)‖ = ‖mean(Au) R_candᵀ‖ = ‖mean(Au)‖`. That number is a constant. The check `abs(pas_rot − pas_ref) ≤ pas_tol` is the same test on every iteration, whatever R is:
- If |PAS(Au) − PAS(Bu)| > 0.03, `R_curr` is never updated, and the output equals raw Procrustes exactly. H8 then has a difference of exactly zero and p = 1.
- If the gap is within 0.03, the corridor never constrains R. "PAS vs unconstrained" then reduces to CSLS targets vs raw nearest-neighbour targets.

**Is the corridor meaningful at all?** On centred, renormalised keys, `‖mean of unit vectors‖` is about O(1/√n) plus a contribution from anisotropy. It is noise-level, not a synchrony order parameter, so a ±0.03 band around it has no physical meaning.

**Additional bugs in the same function:**
1. When the corridor rejects `R_cand`, `X` has already been reset to `Au @ R_cand.T`, so the flow continues from a rotation that was rejected. Revert to `Au @ R_curr.T`.
2. `dt_curr` is halved on every backtrack and never recovers.
3. The energy test always passes, because a step of dt ≤ 1 toward a fixed target always reduces distance. The corridor is therefore the only gate.
4. The `use_corridor=False` arm also switches from CSLS to raw nearest-neighbour targets. That changes two factors at once.

**Honest labelling:** the algorithm is iterative closest point (ICP) with CSLS targets and anchored Procrustes. It is not Lohe dynamics; there is no coupling between oscillators. Label it that way.

**Fix:** pick one of these.
- (a) Drop PAS from H8. Test "CSLS-ICP semi-supervised refinement vs raw N=128 Procrustes", and make target rule (CSLS or NN) and corridor separate factors.
- (b) If a legality constraint is wanted, define one that actually depends on R. For example, bound the mean per-anchor cosine on held-out paired anchors, or bound how far R moves from the base rotation (‖R − R₀‖_F).

Pre-register whichever you choose. The current smoke-test assertion (`ret_lohe24 ≥ ret_raw24 − 0.02`) also passes when the two arms are identical, so it proves nothing.

### P0-3. Pseudo-replication: pooled item-level tests count each pair five times
**Where:** the aggregation for H1, H3, H4, H5, H6 and H8, and `exact_mcnemar_p` on the pooled arrays.

**Problem:**
- All 5 recipients are evaluated on the same `test_pairs_shared`, and the pooled arrays are concatenated as if the rows were independent. Within-item difficulty is shared across recipients, so the bootstrap is anti-conservative by up to about √5 in standard error.
- McNemar on pooled correlated rows is invalid outright.
- `build_swap_pairs` draws donors with replacement, so one donor subject j can serve many base items i, and both (i, j) and (j, i) can appear. That adds a second dependence structure.
- H3 pools 20 donor–recipient arms over the same pairs. That is a 20× reuse.

**Fix:**
1. Pair items by a within-relation derangement, so each subject is a donor at most once, and require `obj(j) ∉ {o_i}`. Alternatively use disjoint matching, where each subject appears in only one pair.
2. Use a cluster bootstrap that resamples the pair index k and carries all 5 recipient rows (and, for H3, all 20 arms) for that pair. For H2 and H7, cluster by subject id.
3. Drop McNemar on pooled data, or run it stratified per recipient: Mantel–Haenszel or per-recipient tests combined with Stouffer's method.

### P0-4. The confirmatory family in the code differs from the pre-registered one
| Pre-registration | Code |
|---|---|
| Holm family {H1…H8}, H3 included | `holm_family` **omits H3** and **splits H6 into H6a and H6b** |
| H3 is non-inferiority: median retention ≥ 0.95 and mean drop ≤ 0.02 | Only a two-sided difference test vs 0. No margin test exists. Ratios with `dir_acc = 0` are silently dropped. |
| H6 retires only if subject-only AND contextualised both fail | Two separate Holm entries. That is a different intersection/union logic. |
| Kill rules (H4: LODO < 50% of within-domain; H6: < 5%; H3: median < 0.90) | Nothing in the code applies them. Only Holm p-values are printed. |
| H6 selects between `bge_large` and `e5_large` | Selection is over all 3 embedders, including `bge_small` |
| H1 reported at both matched ℓ_B* and per-donor optimal ℓ_B | Only matched ℓ_B* enters the statistics |
| Dark memory requires ≥ 3 of 4 donors | Code requires all 4 (`all_donors_ok`) |
| H7 score is the residual in **hub** space, ẑ_B^hub vs C* | Code uses cosine in **B** space |
| D and Lohe hyperparameters are val-selected | `dt`, `K`, `pas_tol`, `anchor_weight` and `steps` are fixed. The pre-registration says `pas_floor`; the code uses a two-sided band. |
| E4b correlates closure with causal A→B→C chain degradation | No chained swap is implemented |
| Candidate vocabulary is train + test | Code uses train + **val** + test |
| "12 relations" | Code has 14. The pre-registration contradicts itself. |

**Fix:**
- Freeze one list and make both documents match it.
- Add a `decide()` function that writes, for each hypothesis, the direction, the one-sided or margin test, and the kill rule, as booleans in the final JSON.
- Implement H3 as a one-sided cluster-bootstrap test: the upper 95% bound of the mean paired drop must be ≤ 0.02, and median retention must be ≥ 0.95 using pooled accuracies.

---

## P1: major confounds and bugs to fix before launch

1. **Answer matching fails on articles and quotes** (`match_generation`).
   - `"The occupation of {} is"` almost always yields " a politician", so P106 recall (and so domain D6) collapses toward zero. "the United States" vs "United States" has the same problem.
   - The failure depends on the model's style, so it manufactures fake "misses". The rank or paraphrase checks then "certify" those as dark memories, which "recover" easily. That contaminates H2 and H7 directly.
   - Fix: normalise both strings by stripping leading quotes and brackets and a leading `^(the|a|an)\s+`. Add smoke tests for " a politician"→"politician" and " the United States"→"United States".

2. **Candidate tokenization is wrong for SentencePiece models** (`dm_rank`).
   - `tokenizer(" " + c, add_special_tokens=False)` on Mistral's Llama-style tokenizer with the legacy dummy prefix produces an extra `▁` token. Every candidate gets a spurious, unnatural first token, and length normalisation then biases toward longer candidates.
   - Fix: tokenize `prompt + " " + c` together, assert `full[:p_len] == prompt_ids`, and take `full[p_len:]` as the candidate tokens. Assert this for all 6 tokenizers in the smoke test.

3. **The rank-#1 check certifies prior guesses as "dark memories".**
   - Ranking among ≤ 50 same-relation objects rewards base-rate answers (English, France, Microsoft, and the like) for subjects the model does not know.
   - Fix: require the true object to beat a subject-ablated prompt. Two options: replace the subject with a neutral placeholder, or require the rank or log-probability margin of o to improve by a pre-registered amount over the placeholder prompt.
   - Report each of the three checks separately.
   - Also run DM verification on **val** misses (it is cheap) so any score direction or threshold is calibrated off-test.

4. **GPA hub overfit and two-stage fitting on the same training data** (`fit_gpa_hub(D_hub=None)`).
   - `d_eff = N−1` keeps every training direction, including pure noise. That is roughly 180k rotation parameters on about 600 points per model.
   - Then `fit_procrustes_map(c_tr_unif, Zb_tr_star)` fits a second stage on the same rows the hub was fit on. The centroid's training coordinates are more aligned than its test coordinates; single donors have no equivalent stage. The bias can go either way and it confounds H1, H2 and H3.
   - Fix: select `D_hub` and the single-donor D from the same val grid, so both get the same selection budget. Alternatively, cross-fit: hub on train fold A, centroid→B map on train fold B.
   - Separately, `ell_B_star` is chosen by mean *single-donor* val accuracy. That biases slightly against the centroid; note it as conservative.

5. **H1 cannot tell "Platonic" alignment from plain ensembling.**
   - The current control `unaligned_avg` slices raw coordinates of different models (`v[:, :min_d]`), which means nothing.
   - Add the control that matters: the **B-space ensemble**, mean_d T_{d→B}(z_d). For linear maps the hub centroid may be nearly equivalent to it. If C* ≈ ensemble, the claim is "ensembling denoises", not "the Platonic hub denoises".
   - Pre-register this as H1's secondary comparator.

6. **E5b's "unpaired" keys are secretly paired.**
   - `u_ids` gives *the same items* to both `Za_all[u_ids]` and `Zb_all[u_ids]`. An exact bijection exists, which makes CSLS or NN matching far easier than real unpaired alignment.
   - Fix: split `u_ids` into disjoint halves, A-only and B-only.
   - Also: `N_lohe = min(128, max(32, len(train_shared)//4))` silently drops below 128 when the pool is under 512. Assert N = 128 or fail loudly.

7. **LODO is not out-of-domain, and its hyperparameters leak across folds.**
   - Each domain is defined by relation, but what gets transferred is the *subject* key. Subjects are persons in P27, P19, P103, P101 and P106, spread across D2/D3/D4/D6, and countries in P36 and P37 (D1/D4). Object types also overlap: cities in D1 and D3, countries in D2 and as D1's subjects.
   - `ell_B_star`, `la_top`, `top_donor` and `d_star_val` are all selected on all-domain val data, including the held-out domain.
   - Fix: either partition by subject entity type (person / place / organisation-product) or rename the claim to "leave-one-relation-family-out".
   - Re-select D* (and ideally layers) per fold using val data without the held-out domain.
   - Compare against an in-domain map fit on the same number of anchors.

8. **H7's baseline direction is arbitrary, so H7 could pass trivially.**
   - `neg_entropy` is assumed to point toward dark memories. If the true relation is the opposite, the baseline AUROC falls below 0.5 and H7 "wins" for free. There are no val labels to set the direction.
   - Fix: either use max(AUC, 1−AUC) for the baselines, giving them an oracle direction (conservative), or set the direction from val DM labels (see item 3).
   - Report per-recipient AUROC and its mean. Pooling scores across recipients mixes their scales.

9. **Caches are reused without checking that they still match the code.**
   - `DONE.json` and `eval_recip_*.json` are reused whenever they exist. After fixing item 1, the old `base_correct` would be reused *silently*.
   - `--stage all` re-downloads CounterFact and overwrites `clean_dataset.json` with no pinned revision. If the hub data changes, item ids stop matching the caches.
   - Writes are not atomic (`write_text`), although the pre-registration says they are.
   - Fix: write a `provenance = {script_sha, config_hash, dataset_sha, hf_revision, transformers_version}` into every DONE and checkpoint file, and refuse to load on mismatch. Write to a tmp file then `os.replace`. Pin `load_dataset(..., revision=<sha>)`.

10. **Runtime traps.**
    - (a) About 110 dense float64 SVDs of a 4096×3584 matrix per recipient, on the VM's CPU while the GPU idles. At roughly 15–40 s each, that is about 0.5–1.2 h per recipient. The thin route in P0-1 brings this to seconds.
    - (b) **(verify)** Gemma-2 uses a HybridCache by default, and recent `generate` can auto-compile the decode steps. A new hook closure for every batch could recompile every batch. Pass `disable_compile=True` (or `cache_implementation="dynamic"`) to `generate`.

11. **The hook sanity check proves too little.**
    - An identity swap gives a difference of 0 whether or not the hook fired.
    - Fix: `assert fired[0]`. Add a *non-identity* test: inject item k's key into item b and assert the logits change; then inject a value v and assert `hidden_states[ell+1][b, si] == v` in the same forward pass.
    - Make the swap hook trigger on the prompt length (`h.shape[1] == plen`) instead of a first-call flag. That stays correct if `generate` ever prefills in chunks.

---

## P2: cleanup and caveats

- **Locating the subject.** `locate_subject_last_token` uses `prompt.find(subject)`, which can match the template text (e.g. a subject such as "The"). Use `template.index("{}")` instead. Add the pre-registered assert that `last_tok < len(ids) − 1`, and assert that the last token does not extend past `char_end` (a punctuation merge such as "Inc.,"). Run this over all items with the **real tokenizers on CPU** as part of the smoke test; the weights are not needed.
- **Position ids.** Extraction runs `model(...)` without `position_ids` on left-padded input, while `generate` builds them from the mask. Under RoPE this is invariant up to bf16 rounding. Pass `position_ids = mask.cumsum(-1) − 1` anyway so the two match.
- **FP16 cache.** Assert `np.isfinite`. Gemma-2 and Qwen-2.5 residuals can have large outliers; consider storing bf16 or fp32 instead.
- **Gemma-2 attention.** Load with `attn_implementation="eager"` so attention logit softcapping is honoured. **(verify)** what the default is in 5.x.
- **Wrong-subject control.** The cyclic shift for `same_rel_wrong` can pick an item with the same object as o_j, which inflates that null. Require `obj ∉ {o_i, o_j}`.
- **LODO skipped domains.** Domains skipped in LODO (`len(tr_dom_out) < 50`) leave zeros in all three hit arrays. Mask them as NaN.
- **`centered_shell` radius.** It uses the full-space `r_centered_B` even when V_B truncates to D. Use the radius of the projection instead.
- **ICL demos.** The fallback for 3-shot demos can append duplicates of demos already chosen. All test items in a relation share the same 3 demos; that is fine, but document it.
- **`top_B_layers`.** It always excludes 0.06, although the comment says "unless it wins". Fix one or the other.
- **H3 framing.** `hub_all5` is refit for each recipient, using recipient-specific donor layers. That is not an O(M) shared hub. Fix one canonical layer per model, or relabel the claim.
- **E4b.** "D1024" is actually `min(1024, N−1)`. The chained causal swap is missing.
- **Defaults and terms.** `max_per_relation` is 600 in the function but 500 on the CLI. "Per-sample shell" means normalisation to one global mean radius; say so.
- **Mean-key null.** Add a mean-key null (inject μ_B) to measure how often o_j comes out of a key with no content. This matters most for relations where one answer is common.
- **Checkpoint granularity.** Recipients are checkpointed only whole, which is hours of work each. Add checkpoints per block (E1, E2, E3, E5).
- **Disk.** About 110 GB of HF downloads. Delete each model's HF cache after use, or confirm the VM disk is at least 150 GB.
- **GPA.** It runs a fixed 8 iterations with no convergence log, and reflections are allowed (that is fine). Log the residual per iteration.

## Verified correct
- Split disjointness and deduplication.
- `answers_collide` pairing.
- Left-pad index shift.
- `hidden_states[ell+1]` ↔ `layers[ell]`. The candidate layers never reach the final layer, which is post-norm.
- The prefill-only `fired` flag under the default `generate`.
- GPA rotation direction (Xᵣ = X Rᵀ), and that `decode_to` inverts `encode_single` up to the span projection, with the correct rms rescaling.
- Leave-recipient-out C* (hub_unif excludes the recipient). Legitimate recipient inclusion in `hub_all5`.
- Train-only ICL demos.
- Holm step-down with running max.
- Exact McNemar.
- Midrank AUROC.
- Consistent PCA charts in `triangle_closure_metrics` (same `tr6` rows, so identical bases).
- Shuffled and random-rotation nulls match the real map's mean and scale.
- Candidate layers map to 8 distinct indices for L = 28, 32 and 42.

## Power (rough, needs checking)
These rest on assumptions I could not check: per-model exact-prefix recall of about 15–60% depending on relation, and a 5-way intersection.

- **H1:** `test_shared` is likely about 250–450, giving roughly 120–400 pairs after derangement. With a per-item SD of the difference around 0.3, the cluster-corrected minimum detectable effect is about 4–6 pp.
- **H2:** dark-memory items (all 4 donors recall, the recipient misses, and the miss is certified) are likely about 10–50 per recipient. The minimum detectable effect is about 10–15 pp, so H2 is likely underpowered.
- **H4/H5:** D6 may be nearly empty until P1-1 is fixed.

**Recommendation:** after extraction, before any test swap, add a pre-registered gate. If `test_shared < 300` or pooled DM < 150, lift `--max-per-relation` (check `split_counts` for where the cap binds) or move H2 to exploratory. Pool sizes only depend on recall, so checking them does not touch the endpoints.

## Compute (single RTX PRO 6000, 95 GiB)
- VRAM is not a constraint. The largest footprint is about 19 GB of weights plus about 2 GB of logits during Gemma candidate scoring.
- **Extraction:** about 5–10 min per LLM, including the download. About 1 h total.
- **Eval:** about 85 val-sized and 70 test-sized swap calls per recipient, roughly 1,100 generate batches, so about 8–15 min of GPU time per recipient.
- **As written,** the CPU SVDs dominate: about **4–7 h end-to-end**, more if the Gemma recompile trap triggers.
- **After the P0-1 thin-SVD fix:** about **1.5–2.5 h**.
- Time one recipient in a dry run before committing.

## Minimal path to launch
1. Fix P0-1 through P0-4 and P1-1 through P1-11.
2. Extend `--smoke`:
   - real-tokenizer localisation and candidate-prefix asserts;
   - the production regime of N < d;
   - a test that the PAS or legality constraint actually binds;
   - the cluster bootstrap on synthetic correlated data;
   - the hook-fires assert with a non-identity check.
3. Bump the pre-registration to v1.1 and make every row of the P0-4 table match.
4. Wipe `/content/platonic_centroid_cache` and pin the dataset revision.
5. Run extraction and the power gate, then eval.
