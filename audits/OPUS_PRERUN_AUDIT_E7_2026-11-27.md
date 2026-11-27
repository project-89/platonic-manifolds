Tool output wasn't coming back for my dependency reads, so I've written the audit from the pasted files. Checks that depend on E6 helper internals are marked **[UNVERIFIED-DEP]**.


<invoke name="Write">
<parameter name="file_path"><local-path-redacted>>
<parameter name="content"># E7 Pre-Run Adversarial Audit — PREREGISTRATION_E7 v1.0.0

## Context
This is a pre-GPU referee audit of `PREREGISTRATION_E7.md`, `build_e7_frozen_artifacts.py`, `eval_e7_frontier_gpu.py` and `e7_frozen_provenance.json`.

**Scope limit.** I audited from the pasted file contents. My tool reads of the E6 dependency modules (`run_platonic_centroid_causal.py`, `build_e6_v4_manifolds.py`, `run_e6_step0_forensics.py`) returned no visible output this session. Items marked **[UNVERIFIED-DEP]** need someone to read those helpers before the run.

---

## P0 — must fix before GPU

### P0-1 The E7a quantizer controls are strawmen
- **(a) Wrong rows quantized.** `Z_q_p27 = C_p27[argmax(Z_g20_n @ C_p27.T)]` is applied to all 3,304 rows, not just persons.
  - That includes about 685 non-person train rows, which get assigned to a person-country centroid.
  - Each quantizer arm then fits its own Procrustes map on 900 train pairs, about 76% of which pair a city or film H with something like a "France centroid".
  - So the control's map is degraded, not just its donor information.
- **(b) Wrong comparison.** A single-attribute quantizer carries only one attribute by construction.
  - Beating it on the conjunctive endpoint P(flip both) is therefore near-automatic.
  - It does not answer E6 v4's open question (PRIMARY ≈ Z_quant).
- **Fix:**
  - Pass the quantized donor through PRIMARY's own map, so only the donor vector differs: `vq = mp_prim.transform(rescale_to_primary_norm(Zq[donor_v4]), "centered_shell")`.
  - Add a class-level joint quantizer: `Z_quant_joint = l2(C_p27[a27] + C_p106[a106])`, transformed through the same map. Add it to the PASS gate.
  - Allow the wording "beyond class quantization" only if PRIMARY beats `Z_quant_joint`.
  - Run the confirmatory quantizer comparisons only on pairs where the donor's country is among the 16 centroids and the occupation among the 22. Report coverage.

### P0-2 Check whether the tested answers are in the features [UNVERIFIED-DEP]
- E6's "fail-closed" design excluded the relation that E6 probed for each entity.
- If the P106 and/or P27 claims of persons survive as feature tokens in `Z_L3_fc`, then E7a's flips may just be the donor's answer being transported. If only one of the two survives, the two attributes are not comparable.
- **Fix:**
  - Assert, for every E7a record, that no P27 or P106 value (QID or label) is in its L3_fc feature set.
  - If either is present, rebuild a manifold that excludes both and make it PRIMARY, or rescope the claim to "a knowledge-graph embedding that contains these attribute edges".
  - Add a zero-LLM leak meter for E7a, as E7c already has: kNN10 from train persons on `Z_g20`, predicting fresh country and occupation, with majority baselines.

### P0-3 `OCC_SYNONYMS` has cross-class collisions
- **Literal duplicate:** `"minister"` appears in both `politician` and `priest`.
- **Substring rule** (`len(kw)>=5 and kw in tl`) creates further collisions:

| Keyword | Spurious matches |
|---|---|
| physicist | astrophysicist (astronomer) |
| writer | screenwriter, songwriter |
| actor | contractor, benefactor |
| artist | recording artist, martial artist |
| director | managing / music / art director |
| general | generally, general practitioner |
| officer | police officer, chief executive officer |
| editor | creditor |
| minister | administer |
| cleric | clerical |
| medical | biomedical |
| doctor | doctoral |
| justice | social justice |

- **Fix:**
  - Use whole-word matching: `re.search(rf"(?<![a-z-]){re.escape(kw)}(s|es)?(?![a-z])", tl)`.
  - Remove `minister` from `priest`.
  - Remove the bare ambiguous keywords: general, officer, president, justice, medical, editor, performer, artist. Make `director` the phrases `("film director", "filmmaker")`.
  - Add a pre-run unit test: no keyword of class A may word-match any keyword of class B.
- **Hypernym pairs** (musician ⊃ pianist/violinist/guitarist/singer/composer; writer ⊃ poet/playwright/screenwriter) produce "generic fallback" false flips.
  - Add an `OCC_GROUP` map and require the donor's group ≠ the base's group. This mirrors the E7c superclass idea.

### P0-4 `PHARMA_SYNONYMS` has cross-class chemical-scaffold terms and negation hits
- There are no literal duplicates, but several terms name a chemical scaffold rather than a pharmacological class, and the scaffold spans classes:

| Term (listed class) | Drugs of another class with this scaffold |
|---|---|
| phenothiazine (antipsychotic) | promethazine — antihistamine, R06AD |
| benzodiazepine (anxiolytic) | clonazepam, clobazam — anticonvulsant, N03AE |
| barbiturate (anesthetic) | phenobarbital, primidone — anticonvulsant, N03AA |
| sulfonamide (antibiotic) | furosemide, HCTZ, acetazolamide |
| tranquilizer (anxiolytic) | "major tranquilizer" = antipsychotic |

- **Negation substrings** also score hits: "non-opioid", "antidiuretic" and "non-antibiotic" match opioid, diuretic and antibiotic.
- This is worst for E7c: Z_mol is built from structure, so steering toward a scaffold word is scored as a class hit, sometimes for the wrong class.
- **Fix:**
  - Drop those 4 scaffold terms and `tranquilizer`.
  - Use whole-word matching (same regex as P0-3).
  - Reject matches preceded by `non-`, `non ` or `anti` when that prefix is not part of the keyword.
  - Apply the same disjointness unit test.

### P0-5 The E7a P106 prompt leaks the article
- `"{} worked professionally as a"` forces "a".
- That suppresses recall and donor flips for vowel-initial occupations: actor, architect, economist, astronomer, anthropologist.
- This is the same a/an hazard already fixed for E7c.
- **Fix:** use `"{} worked professionally as"` (still subject-first) and raise `max_new_tokens` from 6 to 8. Rebuild `e7a_multi_attr_dataset.json`.

### P0-6 Stale caches would be silently reused
- `DONE.json` and `e7_eval_{m}.json` are reused without any hash check.
- The cached `bc6`, `ok7a_*` and `bc7c` arrays depend on the synonym tables, which P0-3 and P0-4 change.
- The artifacts will also be re-frozen after these fixes.
- **Fix:**
  - Write `{"artifact_sha": p7, "harness_sha": sha256_file(__file__)}` into every cache file.
  - On a cache hit, assert equality; otherwise recompute.
  - Delete the existing `e7/cache/*` and `e7/smoke/*`.

### P0-7 Locked wording contains false statements
- **"2D/3D molecular structure"**: every E7c feature is 2D (ECFP, MACCS, 2D descriptors; no conformers). Change to "2D molecular graph".
- **"Compositional" (E7a title and wording)**: the test transfers one donor's vector. Combining country from donor A with occupation from donor B is never tested. Rename to "single-donor multi-attribute steering".
- **"independent factual attributes"**: country and occupation are correlated. Change to "two distinct attributes".

### P0-8 Decision rules are not implemented, and the tests ignore direction
- No PASS flag is computed for H-E7a.1, H-E7b.1 or H-E7c.2.
- Holm is applied to two-sided p-values, so a significant *negative* effect would count as "significant".
- When `valid_k` is empty, the partial-null comparisons are silently dropped from the Holm family. The all-must-pass gate then passes vacuously.
- **Fix:**
  - Compute each PASS as `p_holm < 0.05 and ci95[0] > 0 and diff > 0`.
  - A missing component gets p = 1.0 and PASS = False.
  - For H-E7c.1, count a recipient only if McNemar p < 0.01 *and* `acc_te > acc_nb`.
  - Freeze the Holm families per track in advance:
    - E7a: {full, partial_c, partial_o, Q27, Q106, Q_joint, name}
    - E7b: {N32, N64}
    - E7c-H2: {name_ALL, name_ZERO_INN, nullB_NOVEL}
  - Fix the prereg text: it calls this family "secondary endpoints", but it contains E7a's primary components.

---

## P1 — should fix before GPU

### P1-1 The "Zero-INN-Stem" subset still contains name stems
- `INN_LEAK_STEMS` misses most stems used by the 12 classes, while including irrelevant ones (statin, pril, sartan, mab and others):

| Class group | Missing stems |
|---|---|
| CNS | -oxetine, -triptyline, -ipramine, -apine, -peridol, -idone, -azine, -spirone |
| Anticonvulsant | -tiracetam, -toin |
| Anticoagulant | -xaban, -gatran, -grel, -arin |
| Antibiotic | -penem, -micin |
| Antihistamine | -tadine, -astine, -izine |
| NSAID | -coxib, -metacin |
| Anesthetic | -flurane |
| Opioid | -fentanil, -codone, -orphine |

- This fits the leak meter: name-only kNN still gets 45.7% on this subset against a 11.7% majority baseline.
- **Fix:**
  - Add `has_inn_stem_v2` from a pre-registered, class-specific stem list. No re-split is needed.
  - Add an empirical subset `name_knn10_wrong`: test donors whose class the name-only kNN gets wrong.
  - Use v2 for H-E7c.2, and call the subset "listed-stem-free".

### P1-2 E7c has structural twins across splits
- Deduplication is by name only, and Morgan/MACCS fingerprints ignore stereochemistry.
- Enantiomer/racemate pairs (escitalopram/citalopram, levofloxacin/ofloxacin, levocetirizine/cetirizine) therefore have K ≈ 1 to a train twin.
- **Fix:** either group the split by the InChIKey connectivity block (first 14 characters), or flag `has_train_twin` (top-1 ECFP4 ≥ 0.9 or same InChIKey-14) and exclude those from the confirmatory subsets.

### P1-3 The novel-scaffold subset is weak
- An empty (acyclic) Murcko scaffold automatically gets `novel=True`.
- Exact Murcko SMILES counts a single-atom ring change as "novel".
- **Fix:**
  - Treat an empty scaffold as novel only if no train molecule is acyclic.
  - Use generic Murcko scaffolds and require top-1 ECFP4 similarity to train < 0.4.
  - Report the median top-1 similarity for the subset.

### P1-4 Controls get less tuning than PRIMARY
- E7c's name and quantizer controls are run at the γ\* selected for lohe, not at their own best γ.
- E7a uses `Z_CTRL_name_lohe_g10` against a g20 PRIMARY.
- **Fix:**
  - Select each control's γ by its own validation accuracy, and report the matched-γ result as secondary.
  - For E7a, use a g20 name manifold if one exists; otherwise declare the mismatch.

### P1-5 `Z_mol_quant` is a cluster quantizer, not a class quantizer [UNVERIFIED-DEP]
- It is built with unsupervised k-means (`fit_apply_domain_kmeans_quantizer` over a single domain).
- **Fix:**
  - Add `Z_mol_classcent`: nearest of the 12 train class centroids in Z_mol space.
  - Define "≈" with an equivalence margin, e.g. CI within ±0.05.
  - Add allowed wording for the ">" and "<" outcomes too.

### P1-6 E7a has no ceiling arm
- Add `ORACLE_donor_hidden`: inject the donor's own `H7a_subj`, shell-normalized, on both prompts.
- This is needed to interpret a low conjunctive rate.

### P1-7 E7a partial nulls tell you little on the conjunction
- Partial null 1 cannot flip occupation, so its conjunctive rate is ≈ 0 automatically.
- **Fix:**
  - Add marginal endpoints:
    - P106: PRIMARY > PN1 (occupation specificity)
    - P27: PRIMARY > PN2 (country specificity)
    - P27: PRIMARY ≈ PN1 (positive control)
  - Build null candidates with `*_all` disjointness rather than primary values only.
  - Log how often the fallbacks fire.

### P1-8 E7a scores against the donor's primary value only
- Wikidata's ordering of P27/P106 values is arbitrary.
- **Fix:**
  - Score against `donor.*_all − base.*_all`.
  - Require base and donor to be disjoint on all values, not just primary.

### P1-9 The E7a map is fit on mixed templates
- `H6_tr_for_7a` mixes E6 primary-template states with subject-first states.
- So the centered-shell μ_B and r_cB do not match the injection site, which sits near BOS.
- **Fix:**
  - Fit on the 215 train persons' `H7a_subj` instead, with D tuned on the 52 validation persons, or report both fits.
  - Assert that the subject-token H from P106 prompts matches the one from P27 prompts (cos ≥ 0.9999).
  - Change "bit-exact" to "identical under causal masking".

### P1-10 E7b issues
- **Not provably the E6 cohort.** The pair pool is recomputed from new generations. Assert the pairs equal the frozen E6 v4 list of 438.
- **H-E7b.1 is near-automatic.** `raw` at N_anc ∈ {16, 32} with D = 64 is rank-deficient. Add a `raw_Dmatched` arm with D = min(64, N_anc − 1).
- **Anchor variance is ignored.** There is one anchor draw per N_anc. Use ≥ 3 nested draws, or limit the wording to "this draw".
- **"Unpaired" overstates it.** It is the same 900 entities with correspondence hidden; say so. Disclose if `use_legality` uses domain labels [UNVERIFIED-DEP].
- **GW path reuses a supervised fit.** It calls `fit_procrustes_map(Z_tr, H_tr)` for PCA bases. Assert the map carries no paired fields other than R [UNVERIFIED-DEP].
- **Undefined criterion.** Define "near Null (b)" (e.g. net-lift CI upper bound < 0.05). Change "demonstrating" to "consistent with".
- **Bad anchors.** Exclude anchors with `tv6 = False` (the fallback-index rows).

### P1-11 The injection hook is not the one that was verified [UNVERIFIED-DEP]
- The harness's `_hook` is not the hook that `verify_hook_mechanics` checks.
- It patches only the prefill pass. If `_greedy_generate` does not use the KV cache, tokens 2..k are generated without the injection.
- **Fix:**
  - Assert `use_cache=True`.
  - Sanity-check the harness hook directly: self-injection should reproduce the base answer, and donor-H injection should give the donor answer on 5 items.

### P1-12 Low power and no "inconclusive" outcome
- After recall gating, the subsets may have only about 20–40 pairs.
- **Fix:**
  - Add an INCONCLUSIVE outcome when the CI spans both 0 and ±0.10, and require at least 30 pairs per confirmatory subset.
  - Write the coded gating thresholds into the prereg: test pool 5/5 if ≥ 50 else ≥ 4/5; validation ≥ 3/5.

### P1-13 Hash locking and tuning disclosure
- Hard-code the prereg SHA-256 values in the harness; checking against the sibling provenance JSON alone can be fooled by regenerating both files.
- Record RDKit and numpy versions in the provenance.
- Disclose whether the coupling weights (0.45/0.25/0.20/0.10), k = 25 and the class map were fixed before the test leak-meter numbers were seen. If not, label them exploratory.

### P1-14 "Fresh" needs scoping
- The E7a persons and E7b pairs are the E6 v4 test set, which has already been evaluated once.
- State that "fresh" means never used for Z or Procrustes training, not never evaluated.

---

## P2 — minor notes
- **Bootstrap naming.** The bootstrap resamples pairs only, with recipients fixed. Call it a "pair-cluster bootstrap", not hierarchical.
- **Tie-breaking.** `max(g_cands)` resolves ties to g4; state this.
- **E7c Null (b) superclass.** Three superclasses have only two classes, so a same-superclass, different-class null is often impossible and the code falls back to any class. Report the true same-superclass fraction.
- **E7b Null (b) fallback.** When no candidate exists, the null becomes the donor itself; log how often.
- **Country matching [UNVERIFIED-DEP].** Check that `match_generation` uses word boundaries, given Niger/Nigeria, Guinea, Sudan/South Sudan, Dominica, Oman ⊂ Romania and Mali ⊂ Somalia.
- **E7a selection.** Records whose first P27 value is longer than 2 words are dropped instead of trying the next value. Disclose the selection bias.
- **Opioid anesthetics.** The anesthetic class includes N01AH drugs (remifentanil, sufentanil, alfentanil), which an LLM calls opioids. Consider excluding them.
- **Unused or undeclared pieces.** `paraphrase_template` is never used. The `L0_unred_g10` arm is not in the prereg; label it exploratory.
- **Sinkhorn stability.** Sinkhorn at ε = 0.02 in the non-log domain can misbehave. Assert T is finite.
- **RDKit API.** `GetMorganFingerprintAsBitVect` is deprecated; pin the RDKit version.

---

## Verdict: **BLOCK**
This becomes CONDITIONAL CLEAR once all of the following are done:
- P0-1 through P0-8 are fixed.
- The artifacts are rebuilt and re-hashed, and prereg v1.1 is re-locked.
- The [UNVERIFIED-DEP] items are checked.
- The smoke test passes.

## Re-freeze order / verification
1. **Builder:** P0-1 quantizers, P0-5 prompt, P1-1/2/3 flags. Rebuild and record the new hashes.
2. **Harness:** P0-3/4/6/8 and the P1 items. Hash it.
3. **Prereg v1.1:** new hash table and the corrected wording.
4. **Wipe caches:** `e7/cache/*` and `e7/smoke/*`.
5. **Unit tests:** synonym disjointness, and the no-P27/P106-in-features assertion.
6. **Smoke test:** `--smoke-test` on llama3_8b. Hook sanity: self-injection gives the base answer, and the donor-hidden oracle gives a high flip rate.
7. **Manual check:** read 20 decoded texts per arm to sanity-check the scoring.
8. **Full 5-LLM run.**
</parameter>
</invoke>
<invoke name="ExitPlanMode">
</invoke>
