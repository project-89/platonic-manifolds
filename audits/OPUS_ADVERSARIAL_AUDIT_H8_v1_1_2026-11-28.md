# Referee report: H8 v1.1 live 5-LLM steering and Paper B (R3D v1.1)

**What I did.** I read the seven target files in full, plus everything their claims depend on. That covers the upstream kernel, Lohe and Procrustes code, the v1.0 harness, the preregistration, the v1.1 benchmark and unified-summary JSONs, and `r3d_v1_1_physics.py`. I recomputed by hand: all 15 pooled arm means, the m = 10 Holm table, the recalled-donor means, base reuse across the 189 test pairs, and a Holm-26 sensitivity over the secondary battery. I had no shell in this session, so I could not recompute SHA-256 digests. I verified that the hash chain agrees across files, not that it matches the bytes on disk.

**File legend.** `prepare` = `experiments/r3d_v1_molecular_resonance/prepare_e7c_3d_v1_1_gpu_bundle.py`; `eval` = `…/eval_e7c_3d_v1_1_gpu.py`; `finalize` = `…/finalize_r3d_v1_1_report.py`; `results` = `…/results_e7c_3d_v1_1_gpu.json`; `meta` = `…/cache/e7c_3d_v1_1_gpu_meta.json`; `FINDINGS` = `…/FINDINGS_R3D_v1_1.md`; `PAPER` = `papers/publication/zero_nn_3d_molecular_resonance/PAPER_DRAFT.md`; `prereg` = `…/PREREGISTRATION_R3D_v1.md`.

## 1. Executive verdict: MAJOR REVISIONS

The confirmatory record is sound and the transcription is faithful. I found no leakage, and the scoring, metric and statistics code is correct. The token-position fix works: the positive control is live in 5/5 models. H8 fails robustly, including under the prereg's own control list. The H1–H7 Holm values really are unchanged (4/10 PASS stands), and every H8 number in FINDINGS matches the JSON.

The paper's interpretive layer is not publishable as written. The Abstract and §4 contain:
- one logically invalid inference: that within-class shuffles "prove" the transfer is class-level only;
- three overclaims: "definitive null", "pure 3D physics alone" steering, and "live conformational signal vs GEOM_v2b";
- a citation of an H8 v1.1 audit that is an empty file.

No new GPU run is needed to fix any of this. The fixes are text and disclosures, and every statistical re-check below is CPU-only from the saved per-pair margins.

## 2. Findings

### P0 — none found

What I checked and found clean:
- **Split.** The cluster, ik14, multi-ring-BM and ECFP4 asserts are in place (`prepare:128–143`). `meta` has 623/199/189, with max ECFP4 0.3958 (val) and 0.3934 (test).
- **Zero-NN manifolds are strictly inductive.**
  - Train-only z-score and median bandwidth (`bench_r3d_v1.py:225–241`).
  - Row-wise eval→train kNN and degree normalization (`bench_r3d_v1.py:262–281`).
  - Per-row Lohe query dynamics with train-only `C_tr`/`m_tr` (`build_e6_v4_manifolds.py:174–189`).
- **Procrustes and D\*.** `CenteredShellProcrustes` is fit on `Z[tr]` and `H_tr` only. D\* uses val pairs only (`eval:663–675`), and test is first touched at `eval:678`. The "exact E7c" claim holds: E7c documents `r_centered_B` as the projected-space radius (`run_platonic_centroid_causal.py:688,701–707`).
- **Oracles and diagnostics.**
  - The oracles use train-only `mu_h`, `r_sh` and class centroids, plus the donor's true class by design (`eval:626–647`). They are labeled as oracles and never used for tuning.
  - `recalled_donor` (`eval:563–568`) is descriptive only.
  - `within_class_shuffle_eval` uses test labels, but it only permutes vectors within a class, so it gives no label advantage. It is powerless, not leaky (see P1-1).
- **Scoring and metrics.**
  - In `score_full_sequence_class_logprobs`, the logit offsets, gather, length normalization and right-padding are correct (`eval:298–338`).
  - The suffix prefix-asserts (`eval:137–147`) and the locator asserts (`eval:112–117`) are correct.
  - `compute_metrics` is correct: margin = target − log-mean-exp of the others, and Bal Acc averages over the classes present.
- **Statistics.**
  - The 5-LLM Holm step-down is correct (`eval:751–756`).
  - Taking the max over controls on the test set is conservative for a one-sided superiority test.
- **Single session.** Per-model `elapsed_s` sums to 1838.1 s against a total of 1839.4 s. So the resume path (`eval:496–503`) never ran, and all five models came from the hashed script.

### P1 — must fix before publication

**P1-1. The within-class shuffle cannot tell class-level transfer from drug-specific transfer, so the "proving" / "establishing" claims are invalid.**
`PAPER:32`, `PAPER:110`, `FINDINGS:160` (`finalize:314`).
- **Why it has no power.** The endpoint scores only the donor's class, and bases were drawn at random (`prepare:71`).
  - The shuffle (`prepare:86–94`) swaps a donor's vector for that of a same-class test drug. Each class therefore applies the same multiset of steering vectors to the same multiset of bases; only the random base–vector matching changes.
  - With no base×vector interaction the class sums are identical. With interaction, the expected difference is still zero.
  - So the contrast has power ≈ α against any alternative, including "steering carries drug identity". The observed p ≈ 0.55 / 0.46 is what you would expect under every hypothesis.
- **What these arms actually measure.** They are useful as an empirical noise floor for re-pairing.
  - For 2D, re-pairing alone moved Bal Acc by +1.99 pp (0.1540 → 0.1739) and STEMFREE log-odds by +0.093.
  - For R3D it moved STEMFREE Bal Acc by +3.2 pp.
  - The H8 STEMFREE Δ (−0.162) and the COMB-vs-2D Bal Acc gap (−0.81 pp) are of that order.
- **Further problems.**
  - It is not a derangement: `prepare:84` says "Deranged", but `prepare:90–94` allows fixed points. Expect about one per class with ≥ 4 items, roughly 10–14% of donors.
  - The only item-level evidence in the paper, H7 (offline, item-level endpoint, PASS), points away from "class-level only". The live test is simply silent on the question.
- **Fix.** Delete the claim. To make it properly you need an item-level live endpoint (for example ATC level-4 scoring within level-2, or donor retrieval) plus a cross-class donor-permutation null.

**P1-2. "DEFINITIVE NULL" overclaims a non-significant result.**
`finalize:207–208,309`; `FINDINGS:24,155`; `PAPER:27` ("resolves cleanly … definitive null"), `PAPER:77`, `PAPER:87`, `PAPER:109`.
- **The estimate is imprecise.** Δ = −0.01309 with 95% CI [−0.25725, +0.27166] (`results:142–151`).
  - The normal-approximation SE is ≈ 0.135, so the minimum detectable effect at 80% power (one-sided α = 0.05) is ≈ 0.34 nats.
  - That is about 40% of the entire COMB-vs-RANDOM effect (+0.809).
  - Per-model CIs run as wide as [−0.407, +0.537] (falcon).
- **Nothing licenses "definitive".** No equivalence margin or TOST was specified, and the prereg's own kill rule says "null/inconclusive" (`prereg:71`).
- **The positive control doesn't cover this.** It shows that a 3.76-nat shift is detectable. It says nothing about power for a 0.1–0.3 nat increment.
- **The wording is special-cased.** Only H8 gets it (`finalize:207`); H1–H7 correctly say "NOT SUPPORTED". The same issue applies at lower severity to "H6 refutation" (`PAPER:16`) and "H5 … is null" (`PAPER:27`).

**P1-3. "Pure 3D physics alone" steering cannot be separated from a size+charge null.**
`PAPER:32,35,110`; `FINDINGS:159` (`finalize:313`).
- **The two arms share a block.**
  - `R3D_v1_plusQ` = D1–D5b + `C_charge` (`r3d_v1_1_physics.py:515`).
  - `SIZE_CHARGE_NULL` = `S_2D` + `C_charge` (`prepare:147`).
  - The shared `C_charge` block comes from the 2D SMARTS protonation engine.
- **Live results against size+charge:**
  - `R3D_plusQ` vs `SIZE_CHARGE`: Δ = +0.109, CI [−0.100, +0.336], p = 0.160. 0/5 models are Holm-significant (min `p_holm5` = 0.119), and falcon is negative (−0.219).
  - On STEMFREE the difference is −0.013 (p = 0.535). The paper omits this subset contrast while reporting STEMFREE vs RANDOM (+0.428).
  - `R3D_full` vs `SIZE_CHARGE`: Δ = +0.079, p = 0.256.
- **Conclusion.** Live R3D steering is fully consistent with its size and charge content.
- **The paper also contradicts itself.** It says "pure 3D physics + charge" at `PAPER:99` but "pure 3D physics alone, zero 2D fingerprints" at `PAPER:32,110`.

**P1-4. "Live conformational signal beyond 2D distance matrices (vs GEOM_v2b)" rests on a confounded comparison.**
`PAPER:35` (also `PAPER:32`, `PAPER:110`).
- **The blocks differ.**
  - `GEOM_v2b` is only D1_log + D2 (49-D) computed on exact-1-2/1-3 plus topological distances (`r3d_v1_1_physics.py:391–393`).
  - `R3D_v1_plusQ` adds D3, D4, D5a, D5b and `C_charge` (119-D).
- **So this is not H2b.** H2b compares the same blocks after size residualization. The live +0.349 gap (p = 0.016, uncorrected) can come from the ESP, multipole and charge blocks.
- **It is also unadjusted.** It is not size-residualized, and it would not survive any family correction (Holm-26 adjusted p ≈ 0.18).
- **Fix.** Drop the live clause, or add a live `R3D_D1D2` vs `GEOM_v2b` arm.

**P1-5. The paper cites an audit that does not exist yet.**
- `OPUS_ADVERSARIAL_AUDIT_H8_v1_1_2026-11-28.md` is an empty file.
- Even so, `PAPER:134` says the v0, v1.0, v1.1 and H8 v1.1 audits are "archived verbatim under `experiments/r3d_v1_molecular_resonance/`". The frontmatter also asserts `status: opus_audited_v1_1_complete_with_live_5llm_h8_v1_1` (`PAPER:5`).
- The v0 audit actually lives in `experiments/r3d_zero_nn_electron_density/`.
- Calling author-commissioned model audits "independent" (`PAPER:16,134`) overstates what they are.

**P1-6. The secondary steering battery is labeled and framed as if it were confirmatory.**
- **Governance.** `prereg:13` requires out-of-family contrasts to be "explicitly labelled exploratory". Instead:
  - FINDINGS calls them "Crucial Secondary Finding … IS REAL" (`FINDINGS:156`).
  - The paper tags them exploratory but places them under "Confirmed Scoped Findings" (`PAPER:29`), says they "prove" the result (`PAPER:32`), and repeats "causally steer all 5/5 LLMs" in the summary with no qualifier (`PAPER:35`).
- **Multiplicity.** The battery is 26 pooled plus 25 per-model contrasts, all uncorrected (`eval:821–855`). Under Holm-26 on the pooled set, 8 survive:
  - the six vs-SHAM contrasts;
  - COMB vs RANDOM (adjusted 0.008);
  - R3D_plusQ vs RANDOM (adjusted 0.042, within about one Monte Carlo SE of 0.05).
- **What does not survive.** 2D vs RANDOM (0.094), COMB vs SIZE_CHARGE (0.078), 2D vs SIZE_CHARGE (0.23), R3D_plusQ vs GEOM_v2b (0.18), and every STEMFREE contrast.
- **vs-SHAM contrasts are inflated.** RANDOM itself beats SHAM by +0.575 nats, because patching erases the base drug (base-class log-odds fall from +0.969 to −0.580).
- **"5/5 LLMs" is not five independent replications.** All five readouts share the same 189 pairs and the same Z vectors.
- **What the data robustly support (exploratory).** The Zero-NN vectors push the readout toward the donor's class well above chance: Bal Acc 13–15% vs 3.7% chance and 2.2% random. COMB also beats SIZE_CHARGE at an uncorrected p = 0.005.

### P2 — should fix

- **P2-1. The bootstrap ignores base reuse.**
  - Bases are drawn with replacement (`prepare:69–71`). The 189 pairs use only 119 distinct bases, 122/189 pairs share a base, and bases 64, 171 and 857 are each used 4×.
  - `cluster_paired_bootstrap` clusters on donor clusters only (`eval:409–416`), so CIs, especially vs SHAM, are likely too narrow.
  - Use a two-way bootstrap (donor cluster × base cluster) on the saved margins.
  - The pooled CIs also condition on these five fixed models; say so explicitly.
- **P2-2. Prereg deviations for H8 are undisclosed.**
  - (a) `STEMFREE_v2` (`prereg:71`) became `v3` (`prepare:185`). No document mentions it.
  - (b) The control family grew from the prereg's 6 to 8 (`eval:705–714`), adding `COMB_f3` and `Z_2D_within_class_shuf`. The latter is new relative to v1.0 (`eval_e7c_3d_gpu.py:487–495`) and became the H8 comparator. Under the prereg's own list the best control is `Z_2D_only` (taking "within-class shuffled" = R3D, as v1.0 did), giving Δ −0.004, p = 0.520. H8 fails under either reading; say so.
  - (c) The G6 rule requires 5/5 positive AND ≥ 4/5 Holm-significant (`eval:820`); the prereg says "≥ 4/5 with matching sign".
  - (d) The pooled p is what enters the m = 10 family (`finalize:110–118`); the prereg does not specify this.
- **P2-3. v1.0 → v1.1 is a new experiment, not a re-scoring.**
  - It has a new cohort (1,012 → 1,011) and a new split procedure. v1.0 permuted then ran SGKF without shuffling (`prepare_e7c_3d_gpu_bundle.py:83–86`); v1.1 runs SGKF with `shuffle=True` (`prepare:121`).
  - That means new pairs, a new control, and (per the authors) a changed Procrustes. "Resolves from inconclusive" (`PAPER:27`) wrongly implies continuity.
  - "Zero forking-path distortion" (`PAPER:89`, `FINDINGS:38`) describes the outcome, not the procedure. Any v1.1 H8 p below ≈ 0.0083 would have moved H3 to Holm rank 6 (adjusted p 0.0475) and flipped it to PASS.
  - `PAPER:43` also omits the v1.1 physics, protonation and cohort changes that FINDINGS discloses.
- **P2-4. RANDOM is an isotropic null.**
  - The unit-Gaussian Z (`prepare:177–178`) maps to roughly isotropic directions in H-PCA coordinates. That puts it off the anisotropic H manifold that real Z inherit through Procrustes.
  - So vs-RANDOM log-odds mix class content with how on-manifold the vector is.
  - Add a cross-class donor-permutation null, which keeps the marginal distribution, and lead with Bal Acc vs the 1/27 chance level.
- **P2-5. Recalled-donor numbers are confounded by class composition.**
  - Zero-NN arms never see the donor's name, so the subset mostly selects easy classes. For llama, SHAM log-odds are −0.33 on the recalled subset vs −1.92 overall (`results:987` vs `results:980`).
  - The subsets also differ by model (117/86/99/135/74 donors).
  - The inline "27.51% / 21.40% on recalled donors" (`PAPER:32`) needs the matched baselines alongside: RANDOM 3.59%, SHAM 1.60%.
- **P2-6. Instrument and environment provenance is thin.**
  - The Gemma hook-sanity max error is 0.2393 against a 0.25 gate (`results:13179`). That gate uses only 3 pairs (`eval:552–557`), and both gates run on test rather than val pairs (`eval:552,657`).
  - The JSON records no torch/transformers/CUDA/GPU versions and no `attn_implementation`, which is unset at `eval:531–533`; Gemma-2 soft-capping can depend on the attention backend. "Blackwell G4" (`PAPER:89`) is not recorded anywhere.
  - `n_not_penult` is printed but not saved (`eval:524`). The eval hash is taken at the end of the run (`eval:797`), and per-model entries carry no script hash.
- **P2-7. The Unsloth mirrors are not flagged where it matters.**
  - The abstract (`PAPER:22`) names "Llama-3.1-8B" and "Gemma-2-9B", but the weights came from `unsloth/*` re-uploads (`eval:59,61`).
  - Nothing checks weight hashes against the official repos. Say so, and add license attributions.
- **P2-8. Archive gaps.**
  - `.gitignore:4` excludes `cache/*.npz`, so the H8 bundle (`7e5171…`) and spectra (`c11a36…`) are not in version control.
  - That makes "all … archived" (`PAPER:134`) inaccurate.
  - Deposit the artifacts, or document a regeneration path with pinned versions and expected hashes.
- **P2-9. Descriptions do not match the code.**
  - "collision-free … deranged pairs" (`prepare:10–11`): the bases are drawn with replacement.
  - "single rigid rotation R ∈ O(D\*)" (`PAPER:32`): the map is actually two train-fit PCA bases, two means, a projected radius and a per-model D\*, plus R. It is fit to the LLM's own train hidden states.
  - "real donor H@subj_idx" (`PAPER:94`): the vector is shell-renormalized (`eval:628`).
  - STEMFREE is described as a control for name leakage, but for Zero-NN arms the donor's name never enters the prompt. It is a structurally atypical subgroup, not a name-leakage control.
- **P2-10. Numeric and cosmetic errors:**

| Location | As written | JSON / truth | Fix |
|---|---|---|---|
| `PAPER:32` | R3D_plusQ "5/5 `p_holm5` ≤ 0.023" | max 0.023198 (`results:621,654`) | "≤ 0.0232" |
| `PAPER:110` | STEMFREE "(+0.7141 / +0.6447, p ≤ 0.010)" | 0.010399 / 0.007699 (`results:362,482`) | "p = 0.0104 / 0.0077" |
| `PAPER:77` | H8 CI "[−0.2573, …]" | −0.25725; FINDINGS prints −0.2572 | match FINDINGS |
| `PAPER:89` | "train/val/test … all 27/27 classes" | val has 26/27 (`meta:17`) | "test 27/27; val 26/27" |
| `PAPER:110` | shuffles "perform identically" | Bal Acc 0.1739 vs 0.1540 | "not significantly different" |
| `FINDINGS:31`, `finalize:224` | "all 13 module hashes" | 15 entries in the summary JSON | "15" |
| `FINDINGS:38` | "exact SHAs locked in §8" | §8 prints 12-char prefixes | "full SHAs in results JSON" |
| several | "p = 0.0001" | Monte Carlo floor 1/10001 | "p ≤ 1e-4 (MC floor)" |
| `PAPER:91–106` | omits `Z_COMB_2D_plus_f3` (an H8 control) | −1.0963 / 0.1033 | add the row |
| `results` | `pooled_arm_*` vs `secondary_pooled` differ in the 5th dp (−0.9616 vs −0.96161) | first averages rounded per-model means (`eval:715–718`) | compute from raw margins |

## 3. Numeric fidelity and provenance audit

| Item | Result |
|---|---|
| 15/15 pooled log-odds = mean of the five per-model values (e.g. COMB −0.965646, SHAM −2.349728, ORACLE_CLASS 1.413226) | ✓ |
| Pooled Bal Acc spot checks (SHAM, ORACLE_CLASS, COMB, 2D, R3D_plusQ, SIZE_CHARGE, RANDOM) | ✓ |
| Positive-control lift per model: 3.45 / 2.24 / 5.74 / 2.37 / 5.02 nats (all > 0.30) | ✓ |
| FINDINGS §8 per-model table (50 cells) and pooled table, including recalled-donor means | ✓ |
| PAPER §4 table (14 arms × 6 columns) | ✓ |
| H8 pooled, STEMFREE and per-model results; counts 2 / 0 / 0; G6 = false | ✓ |
| Secondary numbers in FINDINGS/PAPER | ✓ except the two "≤" bounds above |
| H1–H7 vs bench JSON; Holm m = 10 recomputed (.00999, .0108, .0184, .0196, .056994, .063495, .077592, .925407 ×3); 4/10 PASS | ✓ |
| H8 is the largest raw p in both v1.0 (0.716928) and v1.1 (0.533647), so H1–H7 adjusted p-values are unchanged | ✓ (true; see P2-3 on framing) |
| v1.0 figures: ORACLE −2.21013 vs SHAM −2.26296 (+0.053); Bal Acc 0.0170 vs 0.0157; v1.0 H1 0.0256, H2a 0.086994 | ✓ |
| Commit SHAs: all five 12-char prefixes match the 40-char SHAs in JSON; none unresolved | ✓ |
| SHA-256 values for bundle, cohort, spectra, prereg, physics, protonation, prepare and eval agree across meta, results, bench, summary and FINDINGS | ✓ internally; **not recomputed against disk**. Run `shasum -a 256` on these and on the results JSON (summary lists `70d1a24e…`) as the final gate. |

## 4. Minimal surgical edits

1. **Verdict wording.**
   - `finalize:207–208,309`: replace "FAIL (DEFINITIVE NULL…)" with "FAIL (NOT SUPPORTED; positive control live in 5/5 LLMs; 95% CI [−0.257, +0.272] nats does not exclude increments ≲ 0.3 nats)". Then regenerate FINDINGS.
   - `PAPER:27,77,87,109`: apply the same wording.
   - `PAPER:16`: "H6 refutation" → "H6 non-support".
2. **Within-class shuffle sentences** (`PAPER:32,110`; `finalize:314`). Replace with: "Within-class shuffles do not differ significantly from unshuffled vectors (2D Δ = −0.009, p = 0.551; R3D Δ = +0.006, p = 0.464). Because the endpoint scores only the donor's class and bases are randomly assigned, these arms preserve each class's set of steering vectors and cannot detect drug-specific transfer; they calibrate the re-pairing noise floor (≈ 2 pp Bal Acc)."
3. **R3D sentence** (`PAPER:32,110`; `finalize:313`). Replace with: "`Z_R3D_v1_plusQ` (D1–D5b + `C_charge`) exceeds RANDOM (+0.567, p = 0.0022) but not `SIZE_CHARGE_NULL` (+0.109, p = 0.160; STEMFREE −0.013, p = 0.535; 0/5 LLMs Holm-significant); its live steering is not attributable to 3D-specific physics." Remove "Remarkably" and "zero 2D fingerprints".
4. **`PAPER:35` summary sentence.**
   - Delete "and live in LLMs vs. GEOM_v2b".
   - "causally steer all 5/5 7B–9B LLMs" → "(exploratory) shift each tested LLM's class readout toward the donor's class well above chance".
   - "complete, honest empirical boundary" → "an empirical boundary".
   - "faithfully approximate quantum DFT fields" → "approximate DFT fields on 4/5 pre-registered metrics (N = 36, n_atoms ≤ 42)".
5. **Exploratory labeling.**
   - Relabel `FINDINGS:156` / `finalize:310` as "Exploratory (outside the m = 10 family; uncorrected)".
   - Move `PAPER:32` out from under "Confirmed Scoped Findings" and replace "proves" with "suggests".
   - Add a one-line Holm-26 sensitivity note.
6. **Audit provenance** (`PAPER:5,134,16`).
   - Remove "H8 v1.1" from the list of archived audits until that file has content, and correct the v0 path.
   - Change "independent" to "AI-assisted (Claude Opus), commissioned by the author".
   - Change the status line so it no longer reads "complete".
7. **Deviation table** (`finalize` §2). Add rows for:
   - STEMFREE v2 → v3;
   - the expanded control family, with the prereg-list robustness check (Δ −0.004, p = 0.520);
   - the G6 operationalization and the pooled p in the family;
   - the H8 v1.1 new cohort, split and pairs;
   - the counterfactual "a v1.1 H8 p < 0.0083 would have flipped H3", replacing "zero forking-path distortion".
8. **Model naming.** `PAPER:22`: "Llama-3.1-8B (unsloth mirror)" and "Gemma-2-9B (unsloth mirror)", plus a sentence stating that weight equivalence was not independently verified.
9. **Apply the P2-10 numeric fixes.**
10. **Recommended CPU-only re-analyses** (from saved margins; not needed for the verdict):
    - a two-way donor × base bootstrap;
    - Holm or BH over the secondary battery;
    - TOST at a pre-stated margin.
11. **Recommended GPU additions** (only if the exploratory claims are kept):
    - a cross-class donor-permutation null;
    - an item-level endpoint;
    - a projected-geometry oracle.
