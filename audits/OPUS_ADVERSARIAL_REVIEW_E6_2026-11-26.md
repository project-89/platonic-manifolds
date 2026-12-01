
<invoke name="Write">
<parameter name="file_path">~/.claude/plans/you-are-a-ruthless-bright-simon-of-025d6bba-d1dc-464c-91d4-03aae44c5c57.md</parameter>
<parameter name="content"># E6 adversarial referee audit: v2 live GPU + v3 nuclear/inductive (2026-11-26)

## Context

E6 claims that zero-NN world-graph manifolds (redacted Wikidata + Wikipedia coupling → spectral / "nematic Lohe" embeddings), mapped into 7–9B LLMs by one train-fit orthogonal Procrustes map, causally steer factual recall and unlock dark memories. The v3 script adds nuclear redaction and an inductive pipeline. This audit tries to break both, classifies every finding P0/P1/P2, gives verdicts, and specifies the exact remediation and the live GPU run required before any headline claim.

## Evidence basis (read this first)

- **Audited line by line:** the pasted `PREREGISTRATION_E6.md`, `build_zero_nn_manifolds.py`, `build_zero_nn_manifolds_v2.py`, `eval_e6_causal_key.py`, `audit_e6_v3_nuclear_stress_test.py`, `e6_v2_alignment_results.json`, `e6_pooled_3llm_summary.json`, and `e6_v3_nuclear_audit_results.json`.
- **Not verified this session:**
  - `eval_e6_geometry_and_anatomy.py` (`build_gpa_hub`, `eval_alignment`, `fit_procrustes_partial_isometry`).
  - `run_platonic_centroid_causal.py` (`build_swap_pairs`, `fit_procrustes_map.transform`, hit scoring).
  - The generator of `per_model_dm`.
  - The script that wrote `e6_pooled_3llm_summary.json`.
  - `e6_causal_key_results.json`, which holds the per-γ live `val_acc`.
- **Probes not observed:** I issued read-only forensic probes against the local caches: kNN object-transfer, token purity, unlabeled-QID counts, the Lohe-vs-eigenspace projection, and an object-oracle baseline. **Their outputs never came back to me, so this audit cites no numbers except those in the pasted JSON.** Those probes are listed again as Step 0 below.
- **Derived results:** the physics findings (A7, B-P1-8, B-P1-10) are exact derivations from the pasted update equations, not empirical claims.

## Verdicts

| Artifact | Verdict | One line |
|---|---|---|
| **E6 v2 live GPU** | **BLOCK** | The swap effect is real and large: the pooled diff CI lower bound is ≥ 0.188 for all 12 non-null manifolds. But the headline manifolds are transductive, the redaction leaks per domain, γ was selected on test, and "dark memory" is raw misses. "Pure-physics Lohe" is provably a convex spectral program. Only 3/5 recipients ran, and there are no class-level or coarse causal controls. |
| **E6 v3 offline nuclear** | **CONDITIONAL PASS: internal exploratory diagnostic only** | Train-only vocab/IDF/edges are genuinely fixed, and fine-grained retrieval survives (Top-1 22.4% vs coarse 1.8%). But the "VERIFIED ZERO-LEAK" check is circular. A 9-dim domain+type one-hot matches or beats it on Gram/CKA. The test set has been reused adaptively since v1, LOTO ≈ 0, and nothing here is causal. It cannot support any external claim. |

**What the effect most plausibly is right now:** the causal metric only asks whether the model outputs the donor's object. So any embedding that clusters entities by answer class passes. The real open question is *how a "redacted" graph still knows the answer class*: world structure, residual proxies, onomastics, or transductive structure. Nothing in v2 or v3 separates these.

---

## Part A: E6 v2 live GPU

### A2: Transductive graph, IDF and kNN in the headline manifolds — P0 (claim), P1 (magnitude)

`build_tfidf_ppmi_coupling` computes `df` over all N = 2,108 entities (train, val, test and DM), and from that:
- `max_df = 0.35·N`;
- IDF = `log((N+1)/(df+1))`;
- `normalize_coupling(..., knn_k=40)` takes top-k over **all** nodes;
- `nematic_liquid_crystal_lohe_ode(Kt_fused_s, …)` co-evolves test and DM oscillators with each other.

Every headline arm (`Z_lohe_nematic_g10`, `spec_t1`, `spec_t05`) is fully transductive. The words "strict" and "zero leakage" are false for them.

### A2b: `strict_inductive_nystrom` (v2) still leaks vocab/IDF — P1

It receives `K_wd_s`, `K_wiki_r` straight from `build_tfidf_ppmi_coupling`, which uses global df. Three effects follow:
- `min_df=2` admits features shared by exactly one train item and one non-train item. These are rare, maximum-IDF 1-to-1 bridges, which a train-only vocabulary would drop because `df_tr = 1`.
- IDF uses N = 2108 rather than n_tr = 900.
- Row L2 norms include features that only non-train entities have. This changes the per-row WD-vs-Wiki fusion weight after `0.5*(Kt_wd_at + Kt_wk_at)`.

The train-only eigenbasis, edges and kNN in `_inductive_norm_block` are correct. The label "100% STRICT … ZERO" is not.

The same-algorithm comparison (v2 Nyström → v3 Nyström, i.e. adding train-only vocab plus nuclear redaction) gives:
- Top-1 at t0: **43.6% → 32.7%**;
- Top-1 at t05: 23.7% → 18.8%;
- ProcCos at t05: 0.4885 → 0.4621.

So these features were carrying real signal.

### A1: Per-domain redaction leaves cross-domain and synonym proxies — P0

- **Wikipedia ban list is domain-local.** `tokenize_wiki_features` bans only the entity's own domain objects, plus the plural `obj+"s"`. A D4 (language) person keeps "France" and "Paris" from D2/D3. A D2 person keeps "Parisian" and "francophone".
- **Derived forms survive.** `\b(?:paris)\b` does not touch "parisian", "français", "actress", "acting" or "political".
- **The WD label filter is exact match and per domain.** `vl in ban or vl == obj_low` lets "Kingdom of France", "French Republic", and every sub-national value through.
- **The WD filter fails open.** `if vl and (...)` keeps every value QID that has no cached English label. This is true in v2 and v3.
- **Synonym properties are kept:** P1532, P1412, P2936, P407, P364, P20, P551, P937, P47, P150, P1376, P38, P30, P749, P127.
- **The subject string is removed only from `extract`.** Categories and links keep the subject name, so onomastic cues (name → nationality/language) survive. There is no name-only control.
- **Non-ASCII text fragments.** `[a-z]{3,}` splits "zürich" → "rich" and "québec" → "bec", which evades the ASCII ban regex (v2 and v3).

Evidence from the pasted JSON: unredacted t0 vs strict t0 gives causal **0.451 vs 0.350**. Answer-bearing tokens therefore move the causal swap by about 10 pp, which makes residual proxies a live explanation for part of the remaining 35–45%. The unredacted "upper bound" exists only at t0, so there is no matched upper bound for the headline configs (t1, Lohe g10).

### A3: Post-hoc hyperparameters and test-set selection — P0

- **The nematic term is not in the pre-registration.** The pre-registration specifies a scalar-γ repulsive Lohe. The nematic model was added after v1 collapsed to PR 2.19.
- **γ_nem was evaluated on test and the test argmax became the headline.** In `eval_e6_causal_key.py`, all three of γ_nem ∈ {1.5, 4, 10} are scored on test. The geometric validation criterion picks a different value: **val_cos = 0.5718 / 0.5869 / 0.5717 favours g4, not g10.**
- **γ = 10 sits on the grid boundary,** so the optimum may lie outside the searched range.
- **The t grid drifted.** It changed from {0, 0.5, 1, 2} in the pre-registration to {0, 0.25, 0.5, 1}. The causal script never selects t on val; it reports all t values on test, and t1 is the best.
- **The dashboard reports the test winner.** If `e6_causal_key_results.json` shows that g10 is not the val argmax for each recipient, then the g10 headline is test-selected.

### A3b: Multiplicity — P1

- **Comparison count.** 13 manifolds × 2 endpoints × 2 shell modes × 3 recipients are all compared on the same 358 pairs.
- **The bootstrap floor hides differences.** Every non-null manifold shows `p_boot = 1/3001`, which is exactly the floor. Nothing can be ranked or corrected at that resolution.
- **The main swap effect survives any correction.** The CI lower bounds of the diff are 0.188–0.366.
- **DM endpoints do not all survive.** At the pre-registered α = 1e-3, these **fail**:

  | Manifold | DM p |
  |---|---|
  | g4 | 1.3e-3 |
  | torus | 1.5e-3 |
  | Nyström t0 | 2.3e-3 |
  | wiki | 2.5e-3 |
  | wd | 2.7e-2 |
  | g1.5 | 0.26 |

### A4: `dm_ids` is raw misses, not verified dark memory — P0 (wording), P1 (method)

`dm_ids` is defined as `per_model_dm[recip] ∧ split=="test" ∧ not base_ok[eid]`. That is a raw greedy-generation miss. It has no `dm_rank`, `dm_icl` or `dm_para` verification, and the provenance of `per_model_dm` is unverified.

The nulls do not hold up:
- `Z_random_null` "unlocks" **17.1%** of DM items, against 15.5% for its own shuffle. About one in six "dark memories" flips under any injection, which points to near-misses or string-scoring noise.
- The DM shuffle null swings between **10.6% and 19.5%** across manifolds. That instability is consistent with DM items sharing object classes.
- n = 123 pooled, about 41 per model.

The deeper problem: the injected vector is the entity's own external-graph vector. If it lands near train entities with the same object, the model reads off their shared answer. That is kNN label transfer through the LLM, not latent memory. Without a "known by 0/5" contrast set, "unlocking" cannot be told apart from "writing the answer in".

### A5: Only 3/5 recipients — P1

The pre-registration requires 5 recipients pooled. qwen25_7b and falcon3_7b are missing. Every "pooled" figure must say 3/5. The bootstrap clusters on pairs, not models, so between-model variance is not captured.

### A6: Missing causal LORFO/LOTO, coarse control and class-level controls — P1

- **The global shuffle null is weak.** `vecs_te[perm]` permutes donors across domains, so most null vectors are domain-invalid. It tests against "nothing", not against coarse or class-level steering.
- **The swap endpoint is answer-class level by construction.** Success means the model outputs the donor's object. Entity-level geometry is never tested causally.
- **Missing arms:**
  - same-domain different-object null;
  - same-object different-entity donor;
  - coarse Z through the causal pipe;
  - object-centroid oracle;
  - label-free k-means-quantised Z;
  - name-only Z;
  - causal LORFO and LOTO.
- **The v3 geometric LOTO predicts the causal result.** Entity-type ProcCos is 0.018, so causal LOTO is expected to be about null.

### A7: `Z_lohe_nematic` is a convex nearest-correlation-matrix program, i.e. spectral — P0 (H-E6.3 interpretation)

**The update is a Riemannian gradient ascent.** The update `Z ← normalize(Z + dt·(G − ⟨G,z⟩z))` is Riemannian gradient ascent on the oblique manifold diag(ZZᵀ) = 1. The force is G = K̃Z − (γ_n/N)Z(ZᵀZ) − γ_m 1m̄ᵀ. Writing X = ZZᵀ, the potential is exactly:

  F(Z) = ½⟨K̃ − (γ_m/N)11ᵀ, X⟩ − (γ_n/4N)‖X‖²_F = −(γ_n/4N)‖X − (N/γ_n)(K̃ − (γ_m/N)11ᵀ)‖²_F + const.

**The equilibrium is therefore a known convex problem.** It is the **nearest correlation matrix** (Higham) to (N/γ_n)·K̃_deflated, under the constraints diag X = 1, X ⪰ 0, rank ≤ D. The objective is strongly concave in X, so **X\* is unique**.

**Random initialisation cannot matter.** With D = 256, D(D+1)/2 ≫ N, so the Burer–Monteiro landscape is benign. The random "phases" only choose the rotation W in Z = X\*^{½}W, and Procrustes absorbs W.

**Without the diagonal constraint the solution is plain spectral.** Ignoring diag X = 1, the stationary condition K̃U = (γ_n/N)US² gives Z = U_D diag(√(N(λ_k − μ)₊/γ_n)) W. This is a water-filling spectral filter of K̃, and γ_n sets how many modes are active.

Consequences:
- **"Zero eigensolver / physics finds the manifold from random phases"** is equivalent to "a convex program has a unique solution". It is an iterative eigensolver.
- **Seed invariance is a theorem.** The seeds give identical CKA 0.2522 and PR 36.99, as they must.
- **v1 collapse is explained.** v1 used scalar repulsion only, which is power iteration onto the Perron mode, hence the PR 2.19 collapse.
- **γ_n behaves like the predicted rank knob.** As γ goes 1.5 → 4 → 10, more modes activate. NN Top-1 goes 0.10 → 0.20 → 0.30 and causal goes 0.31 → 0.39 → 0.45, matching the prediction.
- **g10 is not better than spectral.** g10 at 0.4516 vs spec_t1 at 0.4469 is within one CI; the Lohe arm is a spectral arm with a different filter.
- **H-E6.3 is vacuous.** Its "≥70% retention" criterion passes trivially.

### A8: Geometric endpoints do not predict causal success — P1

From the pasted JSON:
- g1.5, g4 and g10 have ProcCos 0.579, 0.594 and 0.582 — nearly equal — but causal 0.308, 0.388 and 0.452.
- spec_t0 has the best strict NN Top-1 (0.4485) but only 0.350 causal.

The offline H-E6.1 metrics, and therefore all of v3, cannot stand in for live causal evidence.

### A9: Minor issues — P2

- **(a) Provenance.** The pooling/bootstrap script (B, clustering unit, DM McNemar pooling) is not in the audited set.
- **(b) Train/test coordinate asymmetry in Nyström.** `U_all[tr] = U_tr` overwrites the leave-one-out train extensions it just computed. As a result, the map is fit on exact eigen-rows but applied to neighbour-averaged test rows.
- **(c) Isolated nodes become zero vectors.** `row_l2_normalize` then injects the mean/shell vector, a degenerate donor.
- **(d) Possible random truncation of Lohe columns.** If `fit_procrustes_map` truncates to the first D columns, then D < 256 on Lohe is a random subspace (columns are in an arbitrary W), whereas on spectral it keeps the top modes. This needs verification.

---

## Part B: v3 nuclear and strictly inductive

### B1: Remaining leaks

**B-P0-1: The "VERIFIED ZERO-LEAK" check is circular and blind.**
- It uses the same regex to redact and to verify, and the ban list was built from the very test objects being checked.
- It looks only for the exact object string.
- It checks only Wikipedia features; the WD side is never checked.
- It checks only `test_shared`; DM and val are not checked.
- `\b` treats `_` as a word character, so every `B:` bigram token is invisible to it.
- Multiword objects can never appear inside `W:` or `B:` tokens.
- It prints a hard-coded `/388`.

It proves only that the regex removed what it was told to remove. Proxy leakage is untested.

**B-P0-2: The test set is burnt by adaptive reuse.**
- The same 388 test entities have been used through v1 → v2 → v3.
- The nuclear property list and ban list came from a "forensic scan" on an unspecified split.
- γ = 10 is inherited from v2's test-selected causal result.
- There is no v3 pre-registration.

Every v3 number is exploratory.

**B-P1-3: WD proxies the nuclear list does not cover.** The list is geography- and language-centric.
- *Profession proxies survive:* P641 sport, P1303 instrument, P54 team, P118 league, P264 label, P136 genre, P412 voice type, P166 award, P39 position held, P102 party, P69 educated at, P108 employer, P463 member of, P1344 participant in, P2416 discipline.
- *Product-sibling chains survive:* P155/P156 follows/followed by, P179 series, P361 part of, P279/P31, P112 founded by, P287/P170 designer/creator, P400 platform, P306 OS. Siblings share the manufacturer, which is the answer equivalence class.
- *Fail-open on unlabeled values:* `if vl and (…)` keeps any unlabeled value QID.
- *Second-hop geography survives:* any value entity located in an answer country or city whose label is not on the list.
- *Unbounded:* a string list cannot close this; it needs a graph-walk redaction.

**B-P1-4: Text proxies.**
- Derived forms beyond `+s`.
- Region and sub-national names that are not CF objects.
- Endonyms and historical names (e.g. Firenze, Köln, Peking, Saigon).
- Adjectival families (e.g. Hellenic, Iberian, Slavic, Lusophone).
- Script words (Cyrillic, kanji, hangul, devanagari) as language proxies.
- Non-ASCII fragments.
- Onomastic subject names in categories and links.

**B-P1-5: The ban list uses all items' labels, test included.** This is transductive label use. It is conservative for leakage, but it makes the inductive claim and the leak check depend on test answers. A deployment-faithful version would use train objects plus an external gazetteer.

**What v3 fixes (✓):**
- train-only df, IDF and `max_df`;
- train-only vocabulary;
- `K_at` is query→train only, with the self-edge zeroed;
- train-only kNN;
- row-independent frozen-bath query settling with no test–test coupling;
- `C_star` is fit on `tr_pos` (as called; the body was not read).

**B-P2-6: Smaller v3 issues.**
- `query_steps=120` has no convergence check.
- `Z_all[train_pos] = Z_tr` discards the leave-one-out-settled train rows, the same asymmetry as A9b.
- Isolated nodes: 194 WD and 20 wiki over all N. A fused-isolated row gives a Nyström zero vector, or one entity-independent Lohe vector (att = 0 makes it settle onto C_tr's minimum axis). Report counts per split.
- The global word ban (united, kingdom, republic, saint, island, …) causes collateral feature loss that differs by domain.
- `set(id_info["test_shared"])` is rebuilt inside the loop.

### B2: What the v3 drop proves and does not prove

**B-P0-7: Coarse 9-dim one-hot ≥ v3 on global geometry.**

| Metric | Coarse | Lohe | Nyström t05 | WD-only |
|---|---|---|---|---|
| Gram r | **0.6223** | 0.6194 | | |
| Gram ρ | **0.5731** | 0.5088 | | |
| CKA | 0.228 | 0.252 | | |
| ProcCos | 0.452 | 0.535 | 0.462 | **0.357** |

The global H-E6.1 endpoints are dominated by domain and type structure. Part of that is plausibly the prompt template in C\*: the activation at the subject's last token sees the relation prefix. Only retrieval shows fine-grained signal. Any "matches the Platonic hub" claim must be domain-residualised.

**B-P1-8: The LORFO coarse comparison is uninformative by construction.** A one-hot cannot transfer to an unseen class, so its 0.8% says nothing about E6. The real finding is **negative**:

| Holdout | ProcCos | Notes |
|---|---|---|
| none | 0.535 | |
| domain out | 0.226 | Top-10 is 31% against a domain-localisation reference of about 10/65 |
| entity type out | **0.018** | Top-1 1.5% |
| entity type out (Nyström) | **−0.142** | |

A single O(d) map does not transfer across entity types. This contradicts the strong "universal manifold up to O(d)" thesis.

**B-P1-9: No factorial design.** Four things change between v2 and v3 at once:
- nuclear redaction;
- train-only vocab/IDF;
- removal of test–test edges;
- frozen-bath vs joint flow.

The drop cannot be attributed to any one of them. ProcCos falls 0.582 → 0.535 and Top-1 falls 30.4 → 22.4 (−27% relative).

**B-P1-10: "Lohe vs Nyström" in v3 is a spectral-filter comparison.** The frozen-bath query is a trust-region subproblem, max ⟨a_x, x⟩ − (γ_n/2)xᵀC_tr x on the sphere. Its unique solution is x ∝ (γ_n C_tr + μI)⁻¹a_x, which is a ridge-filtered Nyström extension, so seed invariance is again mathematical. Across filters, Top-1 and ProcCos are anti-correlated:
- Nyström t0: Top-1 0.327, ProcCos 0.245;
- Lohe: Top-1 0.224, ProcCos 0.535.

Neither metric tracked causal success in v2 (A8).

**B-P1-11: CKA p-values sit at the permutation floor.** p = 1/51 with n_perm = 50, and p = 1/31 with n_perm = 30. The pre-registered H-E6.1 threshold of p < 1e-4 cannot be tested at that resolution.

**B-P2-12: Coarse D-selection bug.** The coarse baseline shows `val_cos = −1e9` and `best_D_val = 32`, larger than its 9 columns. The validation loop never ran, and the fit happened at an invalid D.

**B-P2-13: Identical CKA across different graphs.** CKA is 0.2522 for both v2 g10 (transductive, per-domain) and v3 g10 (inductive, nuclear), identical to 4 dp. The ProcCos and Gram values differ. Check for a stale array, or a CKA computed on something independent of the manifold.

**What v3 proves (exploratory, internal):**
- Entity-discriminative signal beyond 6 domains × 3 types survives list-based nuclear redaction and a train-only pipeline in C\* geometry: Top-1 22.4% and Top-10 75.3%, against 1.8% and 15.7% for coarse.
- Nuclear-redacted WD adds nothing over Wiki: 0.462 vs 0.461 at t05.

**What v3 does not prove:**
- absence of answer leakage;
- entity-level information beyond the answer class (there is no object-oracle or quantised control);
- any causal steering;
- universality across entity types;
- physics beyond spectral methods;
- robustness from seed stability;
- global geometric match beyond coarse structure.

---

## Remediation checklist (ordered)

### Step 0: offline, cheap, before any GPU

1. **Freeze provenance.** Record sha256 of every npz and JSON plus the code commit. Relabel v1–v3 in `FINDINGS_E6.md` as *exploratory*, and remove the words "STRICT", "ZERO", "VERIFIED ZERO-LEAK" and "dark memory unlocking".
2. **Leak meter (mandatory).** For each feature set, predict the CF object from features using train-only TF-IDF kNN-10 label transfer and logistic regression, evaluated on val/test/DM per domain. Report against the within-domain majority baseline. The feature sets are:
   - unredacted;
   - v2 per-domain;
   - v3 nuclear;
   - graph-walk-clean (item 3);
   - WD-only.
   Also correlate leak-meter accuracy with causal accuracy across manifolds.
3. **Fail-closed WD redaction.**
   - Drop unlabeled value QIDs, or resolve them first.
   - Graph-walk the values: drop any value entity whose P17, P131\*, P27, P37, P2936, P407, P495 or P159 resolves to any CF object.
   - Add the profession and product-sibling properties from B-P1-3.
4. **Text redaction.**
   - ASCII-fold with unidecode before tokenising and matching.
   - Build the ban list from train objects plus an external gazetteer: Wikidata aliases, P1549 demonyms of all countries, endonyms, and historical names.
   - Stem ban matches.
   - Strip the subject string from categories and links too.
5. **Rewrite the leak check.**
   - Cover all splits, including DM.
   - Cover WD and Wiki.
   - Split tokens on `[_:\s]`.
   - Search phrases on the redacted raw text.
   - Use an **independent** list (aliases of the object QID), not the redaction regex.
6. **Build the controls:**
   - `Z_coarse`, with the D-grid fixed to include D ≤ 9.
   - `Z_name`: character 3–5-gram TF-IDF of the subject string, run through the same inductive Nyström.
   - `Z_quant`: train-fit k-means of the primary Z, with k = number of distinct train objects per domain.
   - Object-centroid oracle from train H_B (the ceiling).
   - `Z_unredacted` at the **headline** config.
7. **Domain-residualised metrics.** Subtract train-estimated domain means from Z and C\*. Report within-domain CKA, Gram, ProcCos and retrieval. Use a within-domain gallery, and report same-object-excluded Top-1.
8. **Lohe ≡ spectral check.**
   - Measure the fraction of centred Lohe variance in the top-k eigenspace of K̃.
   - Compute CKA against the water-filled spectral embedding and against a Higham nearest-correlation-matrix solve.
   - If ≥ 0.9, rename Lohe "nematic flow = nearest-correlation-matrix solver" and retire H-E6.3 as a distinct hypothesis.
9. **Statistics and code fixes.**
   - Use symmetric leave-one-out train coordinates; stop overwriting them (A9b, B-P2-6).
   - Add a convergence check to the query loop and log `steps_run`.
   - Use ≥ 10⁴ permutations for CKA.
   - Use Holm correction.
   - Commit the pooling script.
   - Read the per-γ `val_acc` from `e6_causal_key_results.json` and report the **val-selected** γ as the v2 headline.
10. **Fresh split and pre-registration.**
    - Draw ≥ 400 new CounterFact entities, disjoint in subject and QID from all 2,108, and fetch and build them inductively.
    - Write `PREREGISTRATION_E6_v4.md`. It must fix the primary manifold, the γ/t selection rule, the D-grid, the endpoints and thresholds, and the explicit prediction that causal LOTO ≈ null.

### Step 1: the exact live GPU run required before any headline causal claim

- **Inputs.** The frozen and hashed v4 manifolds from Step 0. Run on the **fresh** test split; the legacy test split is reported only as exploratory.
- **Primary arm.** One primary arm: the v4 nuclear strictly-inductive manifold. Its filter (γ or t) is chosen on val by the pre-declared rule (mean val causal accuracy across recipients), with D on {32, 64, 96, 128, 192, 256} on val.
- **Pipeline.** Use `centered_shell`; `global_s` is secondary only.
- **Arms**, all through identical `fit_procrustes_map` on train:
  1. primary;
  2. `Z_unredacted` at the same config;
  3. `Z_coarse`;
  4. `Z_name`;
  5. `Z_quant`;
  6. object-centroid oracle;
  7. `Z_random_null`.
- **Nulls per arm:**
  - (a) global shuffle (legacy);
  - **(b) same-domain different-object donor (PRIMARY null);**
  - (c) same-object different-entity donor. If accuracy equals primary, the effect is class-level.
- **Recipients.** All 5: llama3_8b, qwen25_7b, gemma2_9b, mistral_7b, falcon3_7b, at `canonical_layers`, with `verify_hook_mechanics` per model.
- **E1 (primary endpoint).** Pooled swap accuracy, primary vs null (b).
  - Statistics: hierarchical bootstrap (pairs within recipient), B ≥ 10,000; plus exact McNemar per recipient.
  - Pass criterion: pooled CI lower bound > 0, **and** ≥ 4/5 recipients at p < 0.01, with Holm correction across secondaries.
- **E2.** Paired differences: primary − `Z_quant`, primary − `Z_name`, primary − `Z_coarse`, primary − oracle.
  - Primary ≈ `Z_quant` means the wording must be "class-level".
  - Primary ≈ `Z_name` means the wording must be "onomastic".
- **E3: causal LORFO and LOTO.**
  - LORFO: for each of the 6 domains, fit the map on the other 5 domains' train entities and test on the held-out domain's pairs.
  - LOTO: the same with 3-way entity type held out.
  - Both against null (b).
- **E4: dark memory (secondary).**
  - Use the E1-verified DM criteria (dm_rank ∧ dm_icl ∧ dm_para, as defined in E1).
  - Compare against random_null injection and an object-mismatched shuffle.
  - Add the **contrast set U = facts unknown to all 5 models**. If unlock(U) ≈ unlock(DM), the effect is external label transfer, and the "dark memory" wording is dropped.
- **E5: leakage ladder.** Report causal accuracy and leak-meter score together for each level:
  - L0 unredacted;
  - L1 v2 per-domain;
  - L2 v3 nuclear;
  - L3 graph-walk-clean;
  - L4 WD-only.
- **Logging.** Save every generation's text, not just hits. Re-score with fixed normalisation. Report every arm, with no post-hoc drops.

### Step 2: allowed wording

Each wording is tied to an outcome:
- **E1 passes, E2 shows primary > `Z_quant` and > `Z_name`, and L3 ≈ L2:** "inductive zero-NN world-graph geometry causally steers recall beyond class/name/coarse controls".
- **Primary ≈ `Z_quant`:** "answer-class geometry recoverable from redacted world structure".
- **Always:** the Lohe result is described as a spectral/convex equivalent, never as independent physics.

## Critical files

- **v2 transductive fix:** `experiments/zero_nn_platonic_plm/build_zero_nn_manifolds_v2.py` (`strict_inductive_nystrom`, `nematic_liquid_crystal_lohe_ode`).
- **Leaky tokenizer and coupling:** `build_zero_nn_manifolds.py` (`tokenize_wiki_features`, `build_tfidf_ppmi_coupling`, `build_domain_object_banlist`).
- **v3 base to extend:** `audit_e6_v3_nuclear_stress_test.py`. Reuse `build_train_only_tfidf_coupling`, `strictly_inductive_nystrom_from_blocks` and `eval_lorfo_and_loto_on_hub`, adding a within-group shuffled null.
- **v4 GPU harness:** `eval_e6_causal_key.py`. Add the arms, nulls (b) and (c), 5 recipients, causal LORFO/LOTO, the U contrast set, and generation logging. Reuse `study.fit_procrustes_map`, `run_batched_causal_swaps`, `build_swap_pairs`, `verify_hook_mechanics`, and `exact_mcnemar_p`.
- **Metrics:** `eval_e6_geometry_and_anatomy.py` (`eval_alignment` D-grid ≤ dim, domain-residualised metrics, n_perm ≥ 10⁴).

## Verification

1. **Leak meter.** Run on the current caches. If the v3-nuclear accuracy is well above the domain-majority baseline, B-P1-3/4 are confirmed empirically.
2. **Lohe ≡ spectral.** Rerun the check (A7): rebuild `Kt_fused_s`, project `Z_lohe_g10` onto its eigenspaces, and compare with the Higham solve.
3. **Rebuild and diff.** Rebuild v3 with the fixes, confirm the hashes, then confirm that the new leak check reports non-zero hits on the *old* v3 features. This is the positive control showing the checker can detect leaks.
4. **Smoke test.** Run the v4 GPU harness on one recipient with 20 pairs, confirm every arm and null runs and logs generations, and only then launch the full 5-recipient run.
</parameter>
</invoke>
<invoke name="ExitPlanMode">
</invoke>
**Verdicts:** E6 v2 live GPU is **BLOCK**. E6 v3 offline nuclear is a **CONDITIONAL PASS**, valid only as an internal exploratory diagnostic.

The read-only probes I ran on the local caches returned no output, so every number below comes from the code and JSON you pasted. Those probes are now Step 0 of the plan. The full audit is in the plan file.

**The effect is real, but not yet explained.** The swap beats the shuffle by a wide margin: the lower confidence bound is at least 0.188 for every non-null manifold. But a swap counts as a success whenever the model outputs the donor's object. Any embedding that groups entities by answer class passes that test. The open question is how a "redacted" graph still knows the answer class.

**The P0 findings that block a headline:**
- **The headline manifolds are transductive.** Document frequency, IDF and kNN are computed over all 2,108 entities, and the Lohe flow couples test and dark-memory entities to each other.
- **v2's `strict_inductive_nystrom` still leaks vocab and IDF.** It is fed couplings built from all-entity document frequencies. Moving to train-only vocab plus nuclear redaction drops its Top-1 from 43.6% to 32.7%.
- **v2 redaction is per domain.** Cross-domain proxies, synonym properties and derived forms all survive. Value QIDs with no cached English label are kept (in v3 too).
- **γ_nem was chosen on the test set.** Validation geometry picks g4 (0.5869 vs 0.5717), the nematic term was never pre-registered, and the t grid changed.
- **"Dark memory" means raw misses.** The random null "unlocks" 17.1% of them. Without a set of facts no model knows, this looks like the model reading the answer off an external vector, not unlocking latent memory.
- **Lohe-nematic is a convex spectral problem.** The update is exactly gradient ascent toward the nearest low-rank correlation matrix to (N/γ_n)·K̃, and that problem has a unique solution. So the random starting phases only choose a rotation, which Procrustes removes. Seed invariance is guaranteed by the maths, and g10 (0.4516) is statistically the same as spec_t1 (0.4469).
- **v3's "VERIFIED ZERO-LEAK" check is circular.** It uses the same regex for redaction and verification, ignores the Wikidata side and the dark-memory and validation items, and cannot see bigram tokens because `_` counts as a word character.
- **A 9-dimensional domain+type one-hot matches v3 on global geometry.** Its Gram r is 0.622 vs 0.619 and its Gram ρ is 0.573 vs 0.509.
- **The test set has been reused** from v1 through v3, with design changes made after seeing results.

**v3 negative results:**
- **Leave-one-entity-type-out gives ProcCos 0.018**, and −0.14 for Nyström. A single orthogonal map does not transfer across entity types.
- **The coarse baseline's 0.8% LORFO score is uninformative.** A one-hot cannot transfer to an unseen class, so that comparison says nothing about E6.

**Required GPU run before any headline:**
- **All 5 recipients**, on a fresh held-out entity split.
- **One pre-registered primary manifold**, with its settings chosen on validation.
- **New nulls:**
  - The primary null is a donor from the same domain with a different object.
  - A same-object, different-entity donor tells you whether the effect is just answer-class level.
- **Control arms:** name-only, k-means-quantised, coarse, unredacted at the same settings, and an object-centroid oracle.
- **Statistics:** causal LORFO and LOTO, verified dark-memory criteria with the unknown-to-all-models contrast, a leakage ladder, and a hierarchical bootstrap with at least 10,000 resamples.
