# R3D v1.1 re-audit against Section 6 of my v1 report

**Verdict: MINOR-REVISIONS.** N-P0-1 is fixed. The 4/10 confirmatory table is arithmetically exact and now rests on 20 genuine partitions. None of the open issues changes a PASS. H2's two arms share the same charges and spectral recipe, D5b plays no part in H2, and H7's conclusion doesn't depend on it. What's left is false disclosure text, a lock chain that doesn't verify, and defects in secondary parts (D5b, some charge states, coumarin enolate charges). No new confirmatory run is needed, and none should be done (§6).

**What I checked:**
- Every file you listed, in full.
- The v1.0 helpers that actually produce every p-value (`bench_r3d_v1.py:111-170`).
- The pre-registration, all 155 OpenBabel divergences, and the v1 cohort header.
- Per-molecule checkpoints: individual reads for sentinel drugs and grep counts across all 1,011.

**Limits:**
- No shell: nothing was re-run, no hash was recomputed, no `git diff`.
- I couldn't inspect the installed scikit-learn (outside the sandbox) or open the `.npz` files.
- An `OPUS_ADVERSARIAL_AUDIT_R3D_v1_1_2026-11-27.md` already exists. I didn't read it, so this report is independent of it.
- I have no file-writing tool, so this report exists only here.

## 1. Section 6 scorecard

| # | Item | Verdict |
|---|---|---|
| 1 | Distinct partitions, split SD, H1–H7 re-derived | **PASS** |
| 2 | Deviations section with diffs and timestamps | **FAIL** |
| 3 | D5b | **PARTIAL** |
| 4 | Protonation | **PARTIAL** |
| 5 | Fragment chooser, de-duplication, twin flag | **PASS** |
| 6 | Tier B | **MOSTLY PASS** |
| 7 | Scoped Paper B | Pending. My condition for publish-ready ("if H1, H2b, H2c and H7 survive") failed: H1 didn't survive. |

**Item 1 — PASS.**
- The code uses `shuffle=True, random_state=100+r` and asserts that all 20 partitions are distinct (`bench_r3d_v1_1.py:100,122`). It also asserts that split SD > 0 (`:566-570`).
- Arms that are deterministic given their training set now vary across splits: raw-kernel kNN 0.0077, Nyström 0.0094, SIZE_2D 0.0050 (v1: 0.0).
- Also in place:
  - leave-largest-cluster-out, now genuinely re-trained;
  - the strict 4-placebo H6;
  - H7 diagnostics on SIZE_CHARGE and 2D, with a real cluster-bootstrap CI (`:331-342`);
  - the pipeline-flag test.
- Consequence: **H1's v1 PASS did not replicate** (Holm 0.026 → 0.0635), and H2a flipped from FAIL to PASS.

**Item 2 — FAIL.** The deviations table is hand-typed (`finalize_r3d_v1_1_report.py:178-185`) and contradicts the data in two places:
- **"Excluded mesoionic Molsidomine" is false.** Molsidomine is in the cohort (id 789; `mmff_unsupported: 0`). The real accounting: v1 had 1,012 drugs with Molsidomine excluded; v1.1 drops 2 duplicates and adds Molsidomine, giving 1,011.
- **"35 non-standard fallback embeddings" is false.** The dict printed in the same cell sums to **22** (19+1+2). 35 was v1's count.
- **There are no diffs or timestamps.** The table also omits:
  - The three frozen v1 scripts are still modified and uncommitted, and v1.1 now imports from them (`CLASS_MAP_V1` via `compute_r3d_v1_1_cohort.py:45`; the Tier B sampler via `validate_tier_b_v2_1_dft.py:54`).
  - The checkpoint-versus-script hash mismatch (§3).
  - The change to cohort sort order.
  - An unexplained shift in fallback counts from 27/6/2 to 19/1/2.
  - A T5 D5b threshold of 0.80 written into the v1.1 code after the fact.
  - H7 being computed on only 5 of the 20 partitions (`:175`).
  - That v1.1 is an uncommitted, audit-driven re-analysis of hypotheses registered for v1.0. There's no v1.1 commit in the recent log.

**Item 3 — PARTIAL.**
- **Fixed:**
  - All neutral N and NH⁺ centres are skipped (`r3d_v1_1_physics.py:120`). Levobupivacaine now has D5b norm 0.2194 with n_unassigned = 0.
  - Single-centre racemates are flipped exactly (`:469-481`).
  - Epimers are embedded independently, and the isomer cap is 4.
  - Achiral and InChIKey-meso molecules are set to 0.
  - `n_confs_generated` is no longer double-counted.
  - Diphenhydramine and meso-tartaric acid were added to T9 (I confirmed the SMILES is 2R,3S), and D5b was added to T5.
- **Open:**
  - **(a) Multi-centre racemates.** 23 cohort drugs have no assigned and ≥2 unassigned centres. For these, the code enumerates balanced mirror pairs but embeds each mirror partner independently (`:169-180, 482-490`), so D5b doesn't cancel.
    - **Labetalol**, an equal mixture of four isomers, has D5b norm **0.258**. That exceeds genuine single-enantiomer values: Levobupivacaine 0.219, Dexchlorpheniramine 0.219, Escitalopram 0.109.
    - Milnacipran gets 0.030.
    - This breaks the pre-registered "0 on racemates to ≤1e-12", and T9 never tests this case.
    - Drugs with unspecified multiple centres (Tramadol, Milnacipran) are also averaged over the wrong diastereomers.
  - **(b)** There is still no check that the 3D coordinates have the intended stereochemistry.
  - **(c)** D5b reproducibility in T5 is r = 0.863 across seeds and 0.873 for 24 vs 64 conformers, against the 0.80 threshold set in v1.1. Only 2 of the 5 T5 molecules have a D5b that isn't forced to zero.

**Item 4 — PARTIAL.**
- **Fixed:**
  - rules for hydrazines and hydrazides, morpholines, α-ester amines, nitrocatechols and 1,2,4-triazoles;
  - the N⁺–N⁺ guard (`protonation_engine_v1_1.py:332`).
  - T4 passes 73/73, but that panel is in-sample by construction.
- **The full-cohort OpenBabel check ran: 856/1011 = 84.67%.** As reported, that is below the ≥95% criterion, and the project never adjudicated the disagreements.
- I adjudicated all 155 divergences:
  - **Most are OpenBabel's errors:** sulfonamides, pyrazolidinediones, sulfonylureas, ACE-inhibitor anions, tetracycline zwitterions, Methenamine (OB gives +4), and about 6 OB parse failures (`null`).
  - **About 14 are clear or probable engine errors**, three of them regressions introduced by the v1.1 patches:
    - Reboxetine and Viloxazine are NH-morpholines (pKa ≈ 8.1–8.3), forced neutral by the blanket pKa 6.2 morpholine rule.
    - In Scopolamine, the N–C–C–O(epoxide)–C–C ring matches the morpholine SMARTS (`:146,162`).
  - **Other engine errors:**
    - Irbesartan and Sparsentan: an imidazolin-4-one is typed as a basic imidazoline, giving 0 where the truth is −1.
    - Teriflunomide, Tipranavir, Atovaquone: acids with no rule, giving 0 instead of −1.
    - Dicumarol: −2 instead of −1.
    - Mitomycin: +2 instead of ≈0.
    - Streptomycin: +1 instead of ≈+3, because guanidines drawn as R–N=C(NH₂)₂ match no rule.
- **pH 1.0, which the OpenBabel audit doesn't cover:**
  - Valacyclovir and Valganciclovir are never protonated on their α-amino-ester NH₂ at any pH. The α-ester exclusion (`:147`) has no H-count limit, while its replacement rule (`:164`) only matches H1/H0 amines. So both drugs get the wrong charge at pH 1.0.
  - No pH 1.0 state has any reference check.
- My estimate after adjudication is ≈98–99% agreement, which would clear the bar. But that adjudication is mine; the project needs to publish its own.
- **Enolate charges:**
  - Correct for SMARTS 1 (indandiones, pyrazolidinediones, oxicams).
  - **Wrong for 4-hydroxycoumarins.** In SMARTS 2, `m[-1]` is the ring-fusion carbon C4a, not the lactone oxygen (`r3d_v1_1_physics.py:71,86`). So for warfarin, acenocoumarol, phenprocoumon and dicumarol, the O⁻ charge is averaged with a carbon.

**Item 5 — PASS.**
- One heavy-atom fragment chooser now feeds both 2D and 3D (`protonation_engine_v1_1.py:199-229`; cohort script `:118`).
- Barbexaclone and Dimenhydrinate are de-duplicated.
- The twin flag requires the same 14-character InChIKey prefix and a different full InChIKey, giving 16 pairs (v1 had 18, two of them salt duplicates).
- Side finding: standardization turned mesoionic Molsidomine (C₉H₁₄N₄O₄) into the non-aromatic dihydro structure `CCOC(=O)N=C1CN(N2CCOCC2)NO1` (C₉H₁₆N₄O₄). So "Molsidomine inclusion" computes a different molecule, consistently in both 2D and 3D.

**Item 6 — MOSTLY PASS.**
- **Zwitterion detector:** passes. Directly bonded charge pairs are excluded, and Enoxacin is the only zwitterion. It would give false positives on drugs with several nitro or nitrate groups, but none are in the sample.
- **True-neutral metrics (N = 12):** pass. I recomputed them by hand: ESP r 0.96639, dipole r 0.9145, dipole MAE 0.9572 D. The dipole r has a 95% CI of roughly [0.72, 0.98].
- **Size cap:** disclosed.
- **Monopole+dipole-subtracted ion ESP:** passes. Each method subtracts its own centre-of-mass dipole (`:204-209`); mean r 0.98709, checked by hand.
- **ESP-fit charges:** now correctly labelled (no longer "CHELPG").
- **D1 quadrature:** Lebedev degree ≤77, chosen adaptively — not the exact pair sums or degree ≥131 I asked for.
  - The code's own requirement, ⌈2·k·r_env⌉+8 (`:117`), exceeds 77 for the top 2–4 of the 14 points with k ≥ 1. The k-grid runs to 6 Å⁻¹ and r_env is about 7–9.5 Å.
  - There is no convergence test.
  - The gate PASS is safe, because under-resolution can only lower r. But "bandlimit-exact" is false at high k.
  - Residual error grows with molecule size, from 1.3% (Isoflurane) to 9.5% (Protriptyline), so quadrature error and the hydrogen error of the independent-atom model are still mixed together.
- **Enolates improved, not fixed:**
  - Phenindione's MMFF dipole went from 7.5 to 4.4 D (DFT 2.3 D); its S_q r of 0.73 is still the worst in the set.
  - Phenprocoumon's went from 7.7 to 4.8 D (DFT 2.5 D), but that change comes from the buggy SMARTS-2 path.

## 2. Holm–Bonferroni (m = 10), recomputed by hand

| Rank | ID | Raw p | × | Product | Step-down adjusted | Reported | α/(m−i+1) | Decision |
|---|---|---|---|---|---|---|---|---|
| 1 | H7 | 0.000999 | 10 | 0.00999 | 0.00999 | 0.00999 | 0.00500 | reject |
| 2 | H2c | 0.0012 | 9 | 0.0108 | 0.0108 | 0.0108 | 0.00556 | reject |
| 3 | H2b | 0.0023 | 8 | 0.0184 | 0.0184 | 0.0184 | 0.00625 | reject |
| 4 | H2a | 0.0028 | 7 | 0.0196 | 0.0196 | 0.0196 | 0.00714 | reject |
| 5 | H3 | 0.009499 | 6 | 0.056994 | 0.056994 | 0.056994 | 0.00833 | **stop** |
| 6 | H1 | 0.012699 | 5 | 0.063495 | 0.063495 | 0.063495 | 0.0100 | retain |
| 7 | H4 | 0.019398 | 4 | 0.077592 | 0.077592 | 0.077592 | 0.0125 | retain |
| 8 | H5 | 0.308469 | 3 | 0.925407 | 0.925407 | 0.925407 | 0.0167 | retain |
| 9 | H6 | 0.412359 | 2 | 0.824718 | 0.925407 | 0.925407 | 0.0250 | retain |
| 10 | H8 | 0.716928 | 1 | 0.716928 | 0.925407 | 0.925407 | 0.0500 | retain |

- **Exact to 6 decimal places; 4/10 confirmed.**
  - The PASS rule is applied correctly: Holm < 0.05, Δ > 0, and CI lower bound > 0.
  - The bench reserves slot 10 for H8 and the finalize script recomputes with H8 included. The results are identical because H8 has the largest p.
  - Raw p-values are (k+1)/10001 from 10,000 random sign-flips.
- **Monte Carlo stability.**
  - H1, H2a–c, H4 and H7 are stable. For example, ±2 SE on H2a's p gives Holm 0.012–0.027.
  - **H3 is not stable.** With 10,000 sign-flips its p = 0.0095 has SE ≈ 0.001, and its rank-5 threshold is 0.0083 — only 1.2 SE away. A different seed would flip it to PASS roughly 10% of the time.
  - Report that SE and don't re-seed.
  - The pre-registration calls the sign-flip test "exact", but it is Monte Carlo.
- **Forking-path hazard.**
  - H8 is a v1.0 result: v1.0 cohort, v1.0 features, single partition. As the largest p it is conservative for H1–H7.
  - But an H8 re-run returning p < 0.0083 would mechanically flip H3 to PASS (0.009499 × 5 = 0.0475).
  - Re-running after the D5b or protonation fixes carries the same risk, since H1 (0.0635) and H3 (0.057) sit close to the threshold.

## 3. FINDINGS fidelity and provenance

**All numeric table cells match the raw JSONs to 4 decimal places.** I checked:
- 10 confirmatory rows × 8 cells;
- 38 leaderboard rows, every cell;
- 14 exploratory rows;
- 8 leave-largest-cluster-out values;
- 16 stereoisomer rows;
- 7 Tier B rows and the strata counts;
- the H8 narrative numbers.

The PASS/FAIL lists are now derived in code (`finalize_r3d_v1_1_report.py:93-95`).

**Text defects (all hand-typed):**
1. The Molsidomine and "35" statements (item 2).
2. **"Code Locks (Verified by Assert)" (`:151`) is false.**
   - The asserts at `:58-64` check the gates-file hash and compare recorded data hashes against each other. No code hash is asserted anywhere.
   - I matched the recorded hashes by hand: physics `cc72770a`, protonation `c5e6ebd0`, cohort `5dd16c20`, bench `29a2210f`, gates `457f6df9`. They are consistent across provenance, bench output and the unified summary.
3. "100 unique folds" (`:153`) is hard-coded. The assert checks that partitions differ, not that every fold does.
4. The bench docstring promises a `PLACEBO_2D_plus_2D` arm that doesn't exist. The random-ETKDG geometry control from v1 G3 is also still missing.
5. The method strings "bandlimit-exact" and "resonance-symmetrized enolate charges" overstate what the code does.

**The lock chain doesn't verify where it matters.**
- All **1,011** per-molecule checkpoints carry cohort-script hash `012ef0fe…`, not the locked `5dd16c20…`.
- The cache key (`compute_r3d_v1_1_cohort.py:391`) still leaves out the cohort-script hash, repeating v1's P1-13.
- The provenance file was written by a 19.5-second run that only loaded cached results.
- The physics and protonation hashes match, and both sentinel input SMILES I checked match, so this is probably harmless — but it can't be verified.
- These modules are imported but never hashed:
  - `bench_r3d_v1.py`, which holds the whole inference engine (Holm, sign-flip test, kernels, Procrustes);
  - the Lohe embedding module, still unaudited;
  - the modified v1 scripts.

## 4. Remaining issues

**P0:** none.

**P1** — fix or disclose before submission; none changes a PASS:
- **P1-a Disclosure:** item 2.
- **P1-b Provenance:** §3.
- **P1-c D5b on multi-centre racemates:** item 3(a).
- **P1-d Protonation** (item 4):
  - publish the adjudication;
  - fix the three regressions;
  - disclose that pH 1.0 states are unaudited;
  - fix the coumarin SMARTS index.
- **P1-e Carried from v1 (N-P1-7): the H2 passes depend on linear 2D-size residualization.**
  - Without residualization the gains are +1.3 / +1.7 / +1.8 pp (exploratory p = 0.11 / 0.020 / 0.038).
  - Residualization costs the graph controls 2.4–2.9 pp but R3D only 1.7 pp.
  - One untested explanation is non-linear size information that survives linear residualization.
  - v2b is still the weakest control (0.107, below v2a's 0.110), so H2c is the cleanest test.

**P2:**
- There's no Nadeau–Bengio-corrected repeated-CV test. Inference is conditional on this one cohort. It was pre-registered, so the verdicts stand.
- The pipeline-flag arm scores 0.046 against random's 0.036 (p = 0.034, CI [−0.001, +0.021]). The flags encode flexibility and stereo annotation, so "≈ chance" holds only marginally.
- Raw-kernel kNN (0.206) still beats the Lohe embedding (0.195): Lohe adds nothing.
- "Leave-largest-cluster-out" drops that cluster rather than testing on it, so it should be renamed.
- The scikit-learn version isn't recorded.
- T9's zero cases all go through code paths that force zero, so they test the branching logic, not the physics. There is also dead code at `verify_r3d_v1_1_gates.py:254-257`.
- The Molsidomine case shows the need for a full-cohort molecular-formula check (standardized vs raw parent).
- RI-JK accuracy is checked on only one molecule.
- H8's steering instrument and its unpinned model revisions are unchanged (both disclosed).
- The cohort overlaps v0 (disclosed).

## 5. Paper B: what the 20-partition evidence supports

**Supported, confirmatory (Holm m = 10):**
- **C1 = H2a/b/c, reported as one finding, not three.** After train-fold linear 2D-size residualization, conformer-ensemble D1+D2 spectra beat the same spectra built from three 2D-derivable distance matrices: +2.5 / +2.8 / +2.6 pp (Holm 0.020 / 0.018 / 0.011; CI lower bounds +0.7 to +0.9 pp). It must always carry:
  - it holds only after residualization, and the unresidualized versions are not Holm-significant;
  - absolute accuracy is 0.135, against 0.239 for 2D.
- **C2 = H7.** R3D–language-model alignment exceeds a within-class permutation null for both models: BiomedBERT +0.030, Qwen +0.036 (p at the 1/1001 floor; Holm 0.010).
  - This shows information beyond the class prior only. The 9-D size+charge null does just as well (+0.030), and 2D does better (+0.050).

**Supported, descriptive:**
- Invariance gates T1, T2 and T9.
- Tier B, on single-conformer drugs of ≤42 atoms:
  - neutral surface ESP r 0.966;
  - ion ESP r 0.990 (monopole-subtracted) and 0.987 (monopole+dipole-subtracted);
  - neutral dipole r 0.914 (N = 12);
  - IAM D1 against DFT density, r 0.9987 for k ≥ 1.
  - 4 of the 5 pre-registered gates pass.

**Negative findings (lead with H6):**
- **H6:** 2D+R3D scores 0.2278, against the best placebo (2D + random) at 0.2234 (p = 0.41), and it sits below 2D alone (0.2392). This applies to equal-weight kernel fusion.
- **H1 fails:** +5.3 pp, raw p 0.013, Holm 0.0635.
  - R3D residualized on size+charge (0.1355) does no better than the size+charge null (0.1417).
  - The v1 single-partition PASS did not replicate.
- **H3 and H4 fail:** raw p 0.0095 and 0.019, Holm 0.057 and 0.078. They point the right way but aren't significant after correction; don't cite the raw p-values as support.
- **H5:** null (p = 0.31).
- **H8:** inconclusive, because its positive control failed.
- Neutral dipole MAE is 0.957 D, above the 0.80 D threshold.
- Two of the ten verdicts flipped between v1.0 and v1.1. Lead with effect sizes and CIs rather than binary verdicts.

**Not supported:**
- information beyond size + charge;
- non-redundant gain over 2D;
- "3D beats 2D distances" without the residualization qualifier;
- that charge placement matters;
- causal pH effects;
- language alignment that is 3D-specific or goes beyond size/charge;
- live steering of LLMs;
- "matches DFT" without qualification;
- D5b as a cohort-wide chirality measure, or as exactly 0 on racemates;
- an accurate pKa engine;
- bandlimit-exact D1 quadrature;
- a uniform conformer protocol (22 non-standard embeddings);
- R3D being competitive with 2D;
- the Lohe embedding adding value;
- code locks "verified by assert".

## 6. Final verdict: MINOR-REVISIONS

To reach PUBLISH-READY (scoped to §5), in this order:
1. **Disclosure.** Correct the two false statements. Add diffs and timestamps for every amended or imported script, add the omitted deviations, and commit v1.1.
2. **Provenance.** Add the cohort-script hash to the cache key, then recompute under the *unchanged* v1.1 code and assert the arrays equal those in spectra SHA `c11a369a…` (T7's bitwise determinism makes an exact match the expected outcome). Hash every imported module, and either make the code-lock assertion real or drop the claim.
3. **Fixes, as a v1.2 sensitivity analysis.** Preferably fix; at minimum, disclose and drop the affected claims.
   - Mirror-embed multi-centre racemates and add Labetalol to T9.
   - Fix the three protonation regressions and the coumarin SMARTS index.
   - Publish the adjudicated table of the 155 divergences.
   - Label any re-run as a sensitivity analysis. **v1.1's 4/10 stays the confirmatory record, and H8 must not be re-run now.**
4. **Paper B.** Write it on the §5 scope, leading with H6 and the non-replication of H1.
