# R3D v0: Adversarial Referee Audit (before Paper B)

**What I did.** I read all 7 requested files line by line, plus `waasmaier_kirfel_1995.json` and the 5,894-line provenance file, and re-derived every headline number by hand from the JSONs.

**Limits:**
- Nothing was re-run. There was no shell in this session, and I couldn't open the `.npz` binaries.
- Reads outside this directory were permission-denied. So the Lohe/Nyström embedding module (`zero_nn_platonic_plm/build_e6_v4_manifolds.py`, `build_zero_nn_manifolds.py`) and `e7c_molecules_dataset.json` are **unaudited**. The dataset fields I couldn't check are the STEMFREE stem list, `gen_scaffold`, `ik14`, `atc` and `primary_prompt`.
- There is already an `OPUS_ADVERSARIAL_AUDIT_R3D_v0_2026-11-27.md` in the directory. I didn't read it, so this report is independent of it.

---

## 1. Executive verdict: **REVISE-BEFORE-PUBLICATION**

**What holds up:**
- I found no label leakage and no test-fold statistic leakage in the code I could read.
- Everything claimed to be fit on training folds only really is: scaling, the size residualizer, the RBF bandwidth (median heuristic on train–train pairs), the k-NN graph, PCA, and the Procrustes rotation.
- The split check is a hard `assert`.
- All 144 cells of the FINDINGS §4 table match the JSON.

**What fails** is the inference and parts of the chemistry:
- Two of the three headline claims (C2, "true 3D through-space geometry", and C1, "non-redundant value beyond 2D") are not supported by the JSON they cite. The executive summary reports the tests that favour them and leaves out the ones that don't.
- The "pH 7.4 physiological" charge states are wrong for at least 19 drugs, in whole families.
- The Tier B "matches DFT" claim rests on a tautology (mean surface potential) and a dipole comparison made at mismatched origins.

**What survives:**
- R3D carries real class signal, far above the random null and the size-only null. C3 survives any reasonable multiple-comparison family.
- One size-residualized 3D-vs-graph contrast (BiomedBERT-name cosine, p = 0.0004) survives even a 54-test Holm correction.
- D1, D2 and D4 are exactly invariant to rotation, reflection, translation and atom order.

| # | Claim (FINDINGS line) | Verdict | Decisive evidence |
|---|---|---|---|
| 1 | 7/7 gates pass "to machine precision" (L12, L36–44) | Passes as coded; overstated | T5 and T6 are statistical tests; T2d error is 5.8e-7. T1 never tests a degenerate frame. T2a/b check the code against itself. The gate results file is older than the current `r3d_physics.py` (P1-13). |
| 2 | "Matches full quantum DFT, mean r = 0.9788" (L12, L52) | **Overclaimed** | Within-molecule surface ESP only: one conformer, 110-pt grid, smallest drug per class. Dipole r = 0.40. Vs_mean r = 1.0000 is a tautology (P1-10). |
| 3 | Exact WK1995 atomic form factors (D1) | Mostly supported | C/N/O coefficients match WK1995, including carbon's b₄ = −0.000294. The H entry is a contracted "bonded" hydrogen, not a free atom (P2). |
| 4 | E(3)-invariance of D1–D4 | D1, D2, D4 exact; D3 only up to quadrature error | Frame degeneracy for symmetric molecules; chloroform is in the set (P1-5). |
| 5 | pH 7.4 physiological protonation | **Fails for ≥19 drugs** | P1-1 |
| 6 | Novel-scaffold split: 0 shared scaffolds, max ECFP4 0.3966 | Verified | `bench:477-495` assert; JSON meta |
| 7 | Train-fold-only preprocessing | Verified for the audited code | `bench:211-225, 568-571, 337-355`; Lohe module unaudited |
| 8 | **C2** "true 3D through-space geometry drives real signal… wins decisively" (L14–18) | **Not supported** | P0-1 |
| 9 | **C3** "far beyond molecular size" (L19–20) | Partially supported | Survives Holm, but the size null has no charge information. After size residualization (C3r), R3D is no better than the size null on all 5 language metrics (P1-2). |
| 10 | **C1** "adds non-redundant value beyond 2D" (L22–24) | **Not established** | P0-2 |
| 11 | STEMFREE_v2 robustness (L21) | Partial; uncorrected | C3 holds. C2 holds on raw p only. C2r and C1 fail. |
| 12 | Language alignment via rigid Procrustes rotation (L6, L17–18) | Confounded by class prior | No within-class null exists (P1-6). |
| 13 | Intrinsic CKA as evidence | Uninterpretable as reported | The random-null CKA is about 0.3, as high as real arms (P1-7). |
| 14 | §4 table (144 cells) | Verified | One CI rounding error in the summary (P2). |
| 15 | "log1p-variance would fix the D3 dilution" (L28) | Untested | No ablation was run. |

---

## 2. P0 — findings that invalidate claims

No P0 was found for code-level label leakage or for number transcription, subject to the two unaudited dependencies. The P0s below each invalidate a headline claim as it is currently worded.

### P0-1 — C2, "true 3D through-space geometry drives the signal", is not supported

**(a) The control changes more than through-space geometry.** `r3d_physics.py:62,778` sets every edge of the explicit-hydrogen graph to 1.45 Å (via `GetDistanceMatrix(mol_h)`). That also destroys covalent geometry, which is 2D-derivable:

| Pair | GEOM_ABLATED | Real | Error |
|---|---|---|---|
| C–H | 1.45 Å | 1.09 Å | +33% |
| N–H | 1.45 Å | ~1.02 Å | +42% |
| O–H | 1.45 Å | 0.97 Å | +50% |
| geminal H···H (1-3) | 2.90 Å | ~1.77 Å | +64% |
| heavy-atom 1-3 | 2.90 Å | ~2.45 Å | +18% |
| C=O | 1.45 Å | 1.22 Å | +19% |
| C–Cl / C–Br / C–I | 1.45 Å | 1.76 / 1.94 / 2.14 Å | −18 / −25 / −32% |

- Polar hydrogens carry the largest MMFF charges, so the high-k part of the charge structure factor S_q (24 of the 52 matched features) is dominated by misplaced X–H pairs.
- Worked example for an N⁺–H pair: sinc(kr) at k = 3.13 Å⁻¹ is −0.024 at the true 1.03 Å but −0.217 at 1.45 Å. At k = 6.0 Å⁻¹ it is −0.018 versus +0.077, so the sign flips.
- Everything non-geometric does match between the two arms: Z, charges, self-terms, normalisation, Q_tot, q_rms and q_span. But U_debye (dominated by bonded pairs), conformer averaging and all bond lengths differ.
- So the C2 and C2m gains can come from correct bond lengths, which any 2D method already knows.

**(b) The size-residualized matched contrast C2r fails on 5 of 6 metrics** (`results_r3d_v0_benchmark.json`):

| Metric | C2r result | JSON lines |
|---|---|---|
| ATC kNN | Δ +4.4 pp, p = 0.237 | 917–928 |
| Qwen cosine | p = 0.387 | 1030–1040 |
| Qwen top-10 | p = 0.502 | 1256–1266 |
| Qwen class | p = 0.091 | 1143–1153 |
| BiomedBERT class | p = 0.098 | 1482–1492 |
| BiomedBERT cosine | **p = 0.0004 (the only pass)** | 1369–1379 |
| STEMFREE ATC | −1.7 pp, p = 0.74 | 1591–1601 |

**(c) The mapping-free metric reverses.**
- Intrinsic RSA against WHO ATC: GEOM_ABLATED 0.288 versus R3D_D1D2 0.276 (json:391 vs 127).
- Qwen-L14 intrinsic RSA: GEOM_resid 0.170 versus D1D2_resid 0.138 (json:449 vs 184).

**(d) Selective reporting.** FINDINGS:18 cites only the one C2r metric that survived.

An accurate restatement would be: "Euclidean-distance Debye spectra beat 1.45 Å graph-distance spectra without size control; with size control the difference is detectable only for BiomedBERT-name cosine." The residualizer also strips real 3D compactness (P1-8), so the evidence is inconclusive rather than refuted. As written, the claim is invalid.

### P0-2 — C1, "3D adds non-redundant value beyond 2D", is not established

- **No placebo fusion.** `bench:584-600` fuses a 50%-weighted second kernel into the 2D baseline f1, but no "2D + X" fusion with a 2D-derivable X was ever run.
  - The 15 plain RDKit 2D descriptors (f3) alone match R3D_full: 36.5% vs 36.3% ATC kNN, and RSA 0.302 vs 0.300 (json:602-604 vs 19-21).
  - A 50/50 "2D + f3" fusion could plausibly reproduce the +9.3 pp.
- **Null on all 5 language metrics:** Qwen cosine −0.002; Qwen class +0.2 pp; Qwen top-10 −2.9 pp; BiomedBERT cosine p = 0.13; BiomedBERT class p = 0.061.
- **Doesn't replicate on STEMFREE:** +4.2 pp, p = 0.180 (json:1547-1557).
- **Loses significance under a cross-metric family** (P0-3).
- **Uncorrected p cited as significant.** FINDINGS:24 cites C1r BiomedBERT class at raw p = 0.0186; its Holm-adjusted p over the 9 contrasts is 0.118 (json:1455).

### P0-3 — The p-value families are inconsistent, so "statistically significant proof" is invalid as written

- **Family definitions don't match the claims.**
  - Holm is applied separately within each metric (`bench:711-718`).
  - The FINDINGS then draws claims across 6 metrics, plus 5 uncorrected STEMFREE metrics (`bench:735`).
  - It mixes Holm-adjusted p for the core contrasts with raw p for others: C2m p = 0.0018, C2m BiomedBERT class p = 0.0152 (Holm 0.118), C1r 0.0186, and all STEMFREE values.
- **Recomputed with one family.** Pooling the 18 core tests (C1/C2/C3 × 6 metrics, raw one-sided p from the JSON), Holm step-down goes:
  - rank 1: BiomedBERT cosine C3, 0.0001 × 18 = 0.0018 — pass
  - rank 2: Qwen cosine C3, ×17 = 0.0051 — pass
  - rank 3: ATC C3, ×16 = 0.0080 — pass
  - rank 4: Qwen top-10 C3, ×15 = 0.027 — pass
  - rank 5: **ATC C1, 0.0039 × 14 = 0.0546 — fail.** Everything after it fails, including ATC C2.
- **All 54 contrasts as one family.** The survivors are every C5 (vs. random), C3 for BiomedBERT cosine, Qwen cosine and ATC, C3r for ATC, and C2r for BiomedBERT cosine (0.0004 × 46 = 0.018). C1, C2 and C2m all fail.
- **"Preregistered" is unverifiable.** The code comment says "Preregistered" (`bench:677-678`), but there is no hashed registration file in the directory. Had a 6-test family (ATC + Qwen cosine × core 3) been registered in advance, C1 and C2 on ATC would survive (Holm 0.016). The conclusion depends entirely on a family that was never fixed in advance.

---

## 3. P1 — major physics, statistics and control flaws

### P1-1 — Protonation and tautomer handling is wrong for identifiable acid families

Code: `r3d_physics.py:486-497` (RDKit canonical tautomer) and `501-531` (OpenBabel `-p 7.4`). Each case below was checked against the provenance file and approximate literature pKa values.

| Family | Drugs (provenance lines) | Pipeline result | Expected at pH 7.4 |
|---|---|---|---|
| 4-hydroxycoumarin / indandione anticoagulants | Warfarin (4733–4737), Acenocoumarol (1275–1279), Phenprocoumon (4663–4667), Phenindione (1373–1377) | Q = 0 | Anionic (pKa ≈ 4.1–5.0). This is 4 of 24 anticoagulants. |
| Oxicams | Piroxicam (4033–4037), Meloxicam (3081–3085) | Enol → keto, Q = 0 | Anionic (pKa ≈ 6.3 / 4.1) |
| Phenylbutazone | 449–453 | Q = 0 | Anionic (pKa ≈ 4.5) |
| N-heteroaryl sulfonamides | Sulfamethoxazole (3277–3281), Sulfisoxazole (4159–4163), Sulfamethizole (4271–4275), Sulfadiazine (1149–1153) | Q = 0 | Mostly anionic (pKa 5.0–6.5) |
| Tetracyclines | Tetracycline, Oxy-, Chlor-, Demeclo- (717–718, 941–942, 1053–1054, 4497–4498) | Imidic-acid `C(=N)O` tautomer, all-keto ring system, new unassigned stereocentres, Q = +1 | Zwitterion, Q ≈ 0 |
| Tetracyclines | Doxycycline (4231–4233), Methacycline (4315–4317) | All-keto, Q = +1 | Zwitterion, Q ≈ 0 |
| Tetracyclines (same class) | Minocycline (871–873) | Enolate zwitterion, Q = 0 — inconsistent with its classmates | — |
| Others | Ceftriaxone −1 instead of −2 (1065–1069); Nitrofurantoin turned into an aromatic hydroxy-imidazolone tautomer (4371–4373) | — | — |

- **Scale:** at least 19 of 408 drugs (4.7%), concentrated by class — about 12 of ~102 antibiotics, 4 of 24 anticoagulants, 3 of 35 anti-inflammatories.
- **Impact:** a 1 e net-charge error moves the D3 surface-potential monopole by roughly 55–65 kcal/mol/e (compare Tier B: Aspirin −65.3, Alclofenac −57.9 at Q = −1). It also moves S_q(k→0) from 0 to Q²/Σq². These are the dominant electrostatic coordinates in R3D.
- **Silent failures:** if OpenBabel fails, the code silently falls back to the unprotonated SMILES with no provenance flag (`r3d_physics.py:525, 530`).
- **Gate gap:** T4 only tests one amine (fluoxetine).

### P1-2 — The size null has no charge information, so C3 measures "size + charge state"

- R3D contains the charge state explicitly: Q_tot, q_rms and q_span in D2 (`r3d_physics.py:230-235`), plus S_q(0) = Q²/Σq². The size null (S only) contains none of this.
- D1 alone is roughly as good as size alone: 20.1% vs 18.4% ATC kNN. The signal jumps to 38.5% only when D2 is added.
- Gate T4 shows that going from Q = 0 to +1 changes D3 by 98% and D2 by 29% (`results_r3d_gates_T1_T7.json:58-62`).
- 226 of 408 drugs are charged at pH 7.4.
- So "far beyond molecular size" is really "size plus charge state beats size". A size+charge null is required.

### P1-3 — D4 contains a 2D descriptor, so the headline C2 contrast is unmatched

- `mr_per_heavy` is Crippen molar refractivity divided by heavy-atom count (`r3d_physics.py:573-574, 441`). It is a 2D atom-contribution descriptor, but it is labelled "intensive polarizability".
- It enters R3D_full and the charge-ablated arm (line 783) but not GEOM_ABLATED.
- The headline C2 compares R3D_full (70 features) with GEOM_ABLATED (52 features), FINDINGS:16. The extra blocks (D3, D4 and the Crippen term) have no ablated counterpart.

### P1-4 — D3 is not Murray–Politzer GIPF, and for ions it is mostly a charge proxy

- The surface is the solvent-accessible surface (Bondi radius + 1.4 Å, line 287), not the 0.001 au isodensity / van der Waals surface that GIPF is defined on.
- "Vs_max/min" are the 99.5% and 0.5% area quantiles (lines 335–336), not local extrema.
- The σ² terms are in (kcal/mol)², heavy-tailed, and enter the RBF kernel unscaled.
- For ions (55% of the set), Vs_mean ≈ 332·Q/R, i.e. the monopole term. Foscarnet's Tier B Vs_mean is −235.6. So D3 is roughly a function of charge and size.

### P1-5 — D3 has a frame-degeneracy discontinuity

- **What is handled:** sign flips and axis permutations of the principal axes are absorbed exactly, because the Lebedev grid is symmetric under all 48 signed permutations.
- **What isn't:** a rotation within a degenerate eigenspace of the gyration tensor (lines 281–283) is arbitrary.
  - Chloroform (C3v symmetry, provenance 3025–3029, also used in Tier B) has an exactly degenerate pair. Its D3 depends on whatever eigenvector LAPACK happens to return.
  - Near-symmetric molecules such as rimantadine (2605–2609) jump discontinuously under tiny perturbations.
- **Gate gap:** T1 only tests fluoxetine (`verify_r3d_gates.py:50`), so its 2e-15 error cannot detect this.
- **Size:** bounded by the 302-point quadrature error, and worst for the 0.5%/99.5% quantiles.

### P1-6 — The language-alignment metrics mostly read out the class prior

- The Qwen feature is the hidden state at the last token, "…is" (`extract_language_manifolds.py:112-113`). That is the model's belief about the class just before it emits it.
- `lang_centroid_acc` is a nearest-class-centroid classifier (`bench:369-376`).
- Top-10 retrieval among ~82 test drugs is reachable from class-level alignment alone, since each fold has about 7 drugs per class.
- Across the 16 arms, ATC kNN-10 and Qwen top-10 retrieval have a Spearman correlation of about 0.83 (computed from the JSON).
- There is no within-class permutation null. So "Procrustes aligns genuine geometry" is untested, and the 9 dependent metrics are not independent replications of each other.

### P1-7 — Linear CKA is biased upward at this sample size

- Each test fold has about 82 drugs, versus 64, 768 or 1536 feature dimensions (`bench:299-305`).
- The random null scores CKA 0.285 (Qwen, json:713) and 0.320 (BiomedBERT, json:735).
- That beats the size null on BiomedBERT (0.272, json:682) and the D1-only arm (0.300, json:258).
- Every between-arm CKA difference sits on top of a ~0.3 floor. A debiased (unbiased-HSIC) CKA with a permutation null is needed.

### P1-8 — The residualizer biases C2r in both directions

- The size vector S includes 3D-derived R_g and SASA (`r3d_physics.py:786`).
- Residualizing R3D on them strips real 3D compactness. The low-k part of D1 is essentially R_g (the Guinier law).
- Residualizing GEOM_ABLATED on them injects 3D compactness into the "geometry-free" arm, because its residual is X − Ŵ·S₃D.
- The number of rotatable bonds (a flexibility measure, not size) is also removed.
- The primary residualization should use 2D-only size.

### P1-9 — Inference is conditional on one CV split and one embedding seed

- There is a single `StratifiedGroupKFold(random_state=42)` (`bench:474`) and a single Lohe seed per fold (line 566).
- The cluster bootstrap and sign-flip test (lines 399–439) treat the out-of-fold predictions as fixed. They ignore training-set and embedding variance, so the CIs are too narrow.
- There is no balanced accuracy, even though antibiotics are about 25% of the data. Always guessing "antibiotic" scores ~25%; the random null scores 13.5%.
- Cluster sizes and the largest cluster's share are never reported. Single-linkage on generic scaffolds can chain unrelated classes together.

### P1-10 — The Tier B validation has a bug and overclaims

- **Dipole origin bug.**
  - The comment says "about COM" (`validate_tier_b_dft.py:78`), but `mf.dip_moment()` is called with no origin. PySCF then uses (0,0,0) in the raw RDKit coordinate frame (`compute_e7c_r3d_spectra.py:171`).
  - This makes the comparison origin-dependent for all 7 of the 12 molecules that are ions, not just Foscarnet.
- **FINDINGS:54's explanation is an untested guess.**
  - Turning 0.11 D (MMFF, about the centre of mass) into 28.96 D for a Q = −3 ion would need the origin to be about 2.0 Å from the centre of mass.
  - For a 7-atom RDKit-embedded molecule, the centroid-to-centre-of-mass offset is about 0.1–0.2 Å.
  - So the Foscarnet gap may be a genuine DFT or charge-model problem — for example, a trianion computed in def2-SVP with no diffuse functions (line 48).
- **"All neutral drugs matched closely" is false.**
  - Phenelzine 0.29 vs 0.93 D (3.2×); Chloroform 2.33 vs 1.43 (+63%); Bromazepam 4.97 vs 3.41 (+46%); Trimethadione 1.51 vs 2.13 (−29%).
  - Dropping Foscarnet gives r ≈ 0.93, but that is driven by the ion/neutral split.
- **The Vs_mean correlation of 0.99999739 is a tautology** (`results_tier_b_dft_validation.json:8`). The surface-averaged potential of enclosed charges is about kQ/R whatever their distribution, and both models share Q. The surface polarity Π correlation (0.978) is similarly driven by ions.
- **Wrong grid.** The validation uses Lebedev degree 17, i.e. 110 points (lines 83, 184), while the docstring says "identical 302-pt" (lines 7–8, 82). It is one conformer, not the Boltzmann ensemble.
- **Biased selection.**
  - The script picks the smallest eligible drug per class (lines 150–160): Chloroform has 5 atoms, Foscarnet 7, Fosfomycin 13.
  - There is no zwitterion, no macrocycle, and no fluorinated drug — even though FINDINGS:50 claims fluorine coverage.
  - Ions inflate the headline ESP correlation; the neutral-only mean is 0.962.
- **Weak reference charges.**
  - The reference charges are Meta-Löwdin population charges (lines 61–69), not ESP-fitted charges.
  - The S_q correlation runs over 24 strongly correlated k-points, which inflates r; Chlorprothixene still scores only 0.54.
  - D1, the "electron density" block, is never compared against the DFT density.

### P1-11 — The conformer pipeline differs by molecule type, and that correlates with class

- 48 molecules used random-coordinate embedding. Two never strictly converged: Daptomycin and Vancomycin, both antibiotics (provenance 1143, 4363).
- Molecules with a ring of 10+ atoms, 35+ heavy atoms, or |Q| ≥ 3 get a different branch (`r3d_physics.py:584-602, 681-691`):
  - a 16-conformer cap;
  - 500 MMFF iterations;
  - non-converged conformers silently dropped.
- That branch is close to "antibiotic or antiviral". Azithromycin had 5 of 16 conformers converge and kept 1.
- The OpenBabel `--gen3d` fallback (lines 648–663) is not flagged in the provenance.
- Boltzmann weights come from MMFF94s energies alone at kT = 0.59 kcal/mol. The effective number of conformers is probably 1–3, even though the mean number kept is 7.4 (provenance:177).

### P1-12 — Unassigned stereocentres mix diastereomers in the ensemble

- ETKDG picks a random chirality per conformer for unspecified centres. Diastereomers are then Boltzmann-weighted against each other (lines 733–736).
- The tetracycline tautomer artifacts create new unassigned centres (provenance:717).
- This is harmless for single-centre racemates while features are reflection-invariant, but it breaks the planned v1 chirality block D5.

### P1-13 — The certification files are older than the code they certify

- I listed the files by modification time; the listing is oldest-first, which matches the scripts' own npz → conformers → provenance write order. It runs `results_r3d_gates_T1_T7.json` → `mol_068.json` → `mol_000.json` → **`r3d_physics.py`** → `e7c_r3d_v0_spectra.npz`.
- So the physics module was edited after the gates last ran, and after at least part of the per-molecule cache was written.
- The final assembly reuses cached per-molecule files with no code-version hash (`compute_e7c_r3d_spectra.py:99-110`).
- The edit may be harmless, but nothing can prove that.

---

## 4. P2 — minor polish and precision

- **Hydrogen form factor.** The H entry gives f(s = 0.2) = 0.568, f(0.5) = 0.103, and 0.117 at k = 6 Å⁻¹. The exact free-atom hydrogen 1s value 16/(4 + k²a₀²)² gives 0.481, 0.0706 and 0.0807 — so the table is +18%, +46% and +45% high, i.e. a contracted, bonded-type hydrogen. The entry is also formatted unlike every other one (12-digit values, c = 0, negative a₁). The model therefore mixes a bonded hydrogen with free-atom heavy elements; document this and run a sensitivity test.
- **Gate design.**
  - T2a/b check `atomic_form_factors` against itself (`verify:92-108`) rather than against independent reference values.
  - T5 uses one global ICC over 8 very different drugs (`verify:212-222`), which hides per-feature failures; the minimum per-molecule cosine is 0.959.
  - T6 is linear-only, fits 13 regressors on 23 molecules, and interpolates within each homologous series. Its negative R² values reflect overfitting, not success.
- **D1 averaging.** D1 is Boltzmann-averaged in log space (line 765), i.e. a geometric mean. The physical ensemble intensity is the arithmetic mean of P; `Praw_mean` is computed but unused.
- **U_debye.** It is called a "self-energy" but is the intramolecular pair sum (lines 215–218), dominated by 1-2 and 1-3 pairs that MMFF itself excludes. It also lacks the 1/ε factor.
- **Non-Euclidean graph distances.** The GEOM S_q can go negative. D1 can hit the log(1e-12) = −27.6 clip (line 223), which the finiteness check (`compute:153-156`) cannot catch. Report how often either happens.
- **Naming and consistency.**
  - "Butina-0.4" is actually single-linkage connected components (`bench:68-118`).
  - The arm count reads 13 / 14 / 16 in different places.
  - The extractor docstring says layer L10/28; the code uses L9 (`extract:9` vs `94`).
  - The "12 WHO ATC classes" are E7c therapeutic labels.
  - The FINDINGS doesn't say which BiomedBERT variant the table uses (it is bare-name).
- **Rounding.** FINDINGS:16 gives the CI upper bound as +20.8; the JSON value 0.20745 rounds to **+20.7**.
- **Untested comparisons.** "Edges out 2D_E7c on BiomedBERT" (FINDINGS:26) is +1.7 pp / +0.003 and was never tested. "+12 pp over ECFP4-svd" cherry-picks the weakest 2D baseline while ignoring f3 ≈ R3D.
- **Zero-shot audit.** It scores only the first token of each class name (`extract:97-103`), which risks collisions among the eight "anti-" classes. The result is never reported.
- **Unknown RDKit attribute.** Check that `params.timeout` (line 597) exists in RDKit 2025.09.1. Boost.Python may accept unknown attributes silently.
- **Sulfoxides.** RDKit's normalizer writes them as `[S+][O-]` (Sulindac, provenance:339–340); check MMFF typing and charges for these.
- **Provenance.** The versions block has no OpenBabel version or `phmodel.txt` hash, and determinism was tested on one platform only. MMFF94 lacks Pt, Gd, As, Bi and B, and such molecules are dropped with no logged exclusion.

---

## 5. Pre-registered fix and upgrade checklist for R3D v1

### G0. Governance (before any v1 run)
- [ ] **Hash-commit a registration document** containing:
  - one primary endpoint: balanced accuracy of kNN-10 on cluster-held-out drugs;
  - one Holm family listing every (contrast × metric) that will be claimed;
  - α = 0.05.

  Everything else is labelled exploratory.
- [ ] **Generate FINDINGS from the JSON by script.** The executive summary must list every confirmatory test, pass or fail.
- [ ] **Do the power arithmetic.**
  - v0's paired-Δ SD is about 3.3 pp with 124 clusters, so about 2.1 pp with ~300 clusters.
  - The minimum detectable effect is about 5 pp (one-sided α = 0.05, 80% power) even before Holm.
  - Effects under 5 pp will not be reliably detected even at N ≈ 1,000.

### G1. Chemistry
- [ ] **Replace `obabel -p` with a rule-based (zero-NN) protonation engine.** It needs explicit SMARTS rules for:
  - vinylogous acids: 4-hydroxycoumarins, indandiones, oxicams, pyrazolidinediones, the tetracycline A-ring;
  - N-heteroaryl and acyl sulfonamides;
  - tetrazoles, triazinediones, hydantoins and barbiturates;
  - amidines/guanidines, phosphonates and quaternary nitrogens.

  **Accept:** 100% correct dominant species on a panel of ≥60 drugs with literature pKa (including all 19 above), ≥95% agreement against an independent reference on the full set, and a per-molecule flag recording which rule fired or failed.
- [ ] **Stop applying RDKit canonical tautomers before protonation.** **Accept:** zero imidic acids from primary amides and zero aromatic-enol hydantoins, plus a diff of every tautomer change.
- [ ] **Handle stereo explicitly.** Count unassigned centres. Enumerate both enantiomers of single-centre racemates and average them, so D5 = 0 by construction. Enumerate or exclude multi-centre cases. **Accept:** no conformer's stereo differs from its declared isomer.
- [ ] **Use one uniform conformer protocol for all sizes** (or stop on a convergence criterion). Log the embedding path, protonation success and effective number of conformers per molecule. **Accept:** per-feature agreement ≥ 0.95 across 32 / 64 / 128 / 256 conformers, and ≥ 0.90 across seeds (minimum over features, not a global average).
- [ ] **Hash `r3d_physics.py`, the form-factor table and the OpenBabel version into every cache record.** Re-run the gates and the full spectra from an empty cache on the frozen commit.

### G2. Physics descriptors
- [ ] **D1:** use log(Σ_c w_c P_c) as primary and the log-average as a variant. Validate against the DFT density's orientation-averaged form factor. **Accept:** r ≥ 0.99 for k ≥ 1 Å⁻¹. Run a sensitivity test with a free-atom hydrogen.
- [ ] **D2:** rename U_debye; apply MMFF 1-2/1-3 exclusions, 1-4 scaling of 0.75, and 1/ε. Move net charge into a separate **charge-state nuisance block**.
- [ ] **D3:**
  - compute on a molecular surface (van der Waals, or the promolecule 0.001 au isosurface) with true local extrema;
  - pre-register the transform — log1p(σ²) or signed-log;
  - add a monopole-subtracted D3 (ESP minus Q/|r − r_c|);
  - use Lebedev degree ≥ 59 (1,202 points) or an analytic surface.

  **Accept:** frame-induced variation ≤ 1e-3 relative for means and ≤ 1e-2 for quantiles, measured over 64 random grid rotations.
- [ ] **D4:** remove `mr_per_heavy`. For ions, use the centre of charge as origin, or report the charge-centroid offset explicitly.
- [ ] **D5 (signed chirality): watch the trap.** An orientation-averaged 3-point Fourier bispectrum *cannot* tell enantiomers apart:
  - a 180° rotation about the triangle's normal maps k → −k, and F(−k) = F*(k) for a real density, so the average is real;
  - a mirror image maps B → B*, so the average is unchanged between enantiomers;
  - the same holds for spherical-harmonic power spectra.

  The lowest-order chiral invariants are 4-body. Use either atom-centred spherical-harmonic bispectrum channels with odd l₁+l₂+l (pseudoscalars), or smooth signed-volume sums Σ w·φ(r)·det[r_j−r_i, r_k−r_i, r_l−r_i]. **Accept:**
  - D5(mirror image) = −D5 to 1e-12;
  - D5 = 0 for achiral and meso molecules and for racemates;
  - invariant to rotation, translation and atom order to 1e-12;
  - D1–D4 identical across enantiomers.
- [ ] **New gates:** T1 must include chloroform (C3v), an adamantane-type molecule, methenamine (Td) and benzene, each with 1e-6 Å perturbations.

### G3. Killer controls (each claim dies if its control isn't beaten under the registered Holm family)

| Claim | Killer control | Kill rule |
|---|---|---|
| "3D through-space geometry" | A family of 2D-derivable distance controls, all residualized on 2D size + charge: (a) bond-length-aware graph distance (sum of MMFF bond lengths along the path); (b) RDKit distance-geometry bounds-matrix midpoints; (c) exact 1-2/1-3 distances with topological 1-4+; (d) one unminimized random ETKDG conformer | R3D_D1D2 must beat (a)–(c) on the primary endpoint |
| "Non-redundant beyond 2D" | 50/50 placebo fusions: 2D+f3, 2D+GEOM-v2, 2D+size+charge, 2D+random, 2D+2D | 2D+R3D must beat the best placebo |
| "Beyond size" | A size+charge null: 2D size plus Q, number of cations, number of anions, number of ionizable groups | R3D must beat it |
| "Charge distribution matters" | Charges shuffled among same-element/hybridization atoms (keeping Q), and uniform charges q_i = Q/N | R3D must beat both |
| "Physiological electrostatics" | Features at pH 7.4 vs pH 1.0 vs all-neutral. Predictions: D1 changes < 1% while D2/D3 change; ranking 7.4 > 1.0 ≥ neutral | Prediction fails → drop the causal language |
| "Language geometry alignment" | Within-class, within-fold permutation of language vectors (≥1,000 permutations); name-scrambled LM inputs; published stem list | No gain over the within-class null → class-level alignment only |
| Pipeline sanity | Labels permuted within folds → chance; a null built only from pipeline flags; raw-kernel kNN without Lohe; Nyström variant | Any deviation invalidates the run |
| Inductive embedding | Perturbing test-set features must leave train embeddings bit-identical, and no test embedding may depend on other test molecules | Any dependence means transductive leakage |

### G4. Statistics
- [ ] ≥20 repeats of grouped 5-fold CV, each with its own Lohe seed. Infer with a two-level bootstrap (clusters × repeats) or a corrected repeated-CV t-test.
- [ ] Make balanced accuracy / macro-F1 primary, and report per-class recall.
- [ ] Use debiased CKA with a permutation null. **Accept:** random-null CKA ≈ 0.
- [ ] Report the cluster-size histogram, per-fold class composition, and a leave-largest-cluster-out sensitivity run.

### G5. Tier B v2
- [ ] Compute DFT dipoles about the centre of mass. Report neutral molecules separately; for ions, report Q and the charge-centroid offset.
- [ ] Use a stratified random sample of ≥60 drugs (≥5 per class) that includes zwitterions, macrocycles, fluorinated drugs and polyions.
- [ ] Use def2-SVPD (diffuse functions) for anions.
- [ ] Validate on the production surface and grid, using the top-3 conformers.
- [ ] Use ESP-fitted CHELPG/MK charges, compute the exact DFT charge structure factor, and validate D1 against the DFT density.
- [ ] **Accept:** neutral-only ESP r ≥ 0.95; monopole-subtracted ion ESP r ≥ 0.90; neutral-molecule dipole r ≥ 0.90 with MAE ≤ 0.8 D.
- [ ] Drop the Vs_mean correlation as evidence.

### G6. Live 5-LLM E7c-3D steering
- [ ] Pin model and tokenizer revisions by hash and use deterministic scoring. Score each class by the full-sequence log-probability of its name, not its first token.
- [ ] Derive steering vectors from training folds only, at a pre-registered layer and scale. Evaluate on held-out clusters, with STEMFREE as a co-primary.
- [ ] Run these controls: norm-matched random directions; 2D-, GEOM-v2- and size+charge-derived vectors; within-class-shuffled R3D vectors; sham (zero) steering.
- [ ] **Accept:** a Holm-significant Δ log-odds over the best control in ≥4 of 5 models, with the same sign in all.

### G7. Re-scoping before submission
- [ ] Rename C2 to "Euclidean vs. graph-distance Debye spectra" unless the G3 geometry control passes.
- [ ] State that the signal is mostly size + charge state + covalent geometry unless G3 shows otherwise.
- [ ] Fix the false statements: fluorine coverage, "all neutral dipoles matched", "identical 302-pt grid", and "machine precision".
