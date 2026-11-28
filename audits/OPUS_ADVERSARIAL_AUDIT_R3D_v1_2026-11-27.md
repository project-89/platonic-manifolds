# R3D v1 follow-up audit, checked against my v0 findings

**Verdict: REVISE-BEFORE-PUBLICATION.** The revision needed is bounded: one re-run, disclosure of the deviations, and fixing or dropping the chirality block.

**What I did.** I read every file you listed in full: the v0 audit, the pre-registration, all nine scripts, all six result JSONs and FINDINGS. I also checked about 40 of the 1,015 per-molecule cache records, the cohort provenance and header, and the non-RI DFT checkpoint.

**Limits:**
- There was no shell. Nothing was re-run, no hash was recomputed, and I couldn't run `git diff` or `git log`.
- I couldn't open the `.npz` binaries, and the Lohe embedding module is still unaudited.
- An `OPUS_ADVERSARIAL_AUDIT_R3D_v1_2026-11-27.md` already exists in the v1 directory. I didn't read it, so this report is independent of it.
- I had no file-writing tool, so this report exists only here.

---

## 1. Why the verdict

v1 is a large improvement, and its reporting is honest:
- All ten pre-registered tests appear in FINDINGS with PASS/FAIL.
- The tables are generated from the JSON and match it.
- The Holm m = 10 arithmetic is exact (I recomputed all ten adjusted p-values).
- Six failures are reported plainly.

**What blocks publication:**
- **New P0 — the "20 × 5 repeated CV" is a single partition run 20 times.** Only the Lohe embedding seed changes between repeats, so every confirmatory result rests on one split. Three passes are close to the threshold (Holm p = 0.019–0.026).
- **Undisclosed departures from the frozen pre-registration.** Three frozen scripts were modified after the freeze commit, and the cohort was computed in two passes on two cohort definitions.
- **D5b (the chirality block) is broken on real drugs** in two directions (§3, N-P1-1).
- **The protonation engine's 65/65 is in-sample.** The panel was built alongside drug-specific rules, and it fails on drug families outside the panel.

---

## 2. Remediation scorecard against v0

| v0 | Status | Evidence and what remains |
|---|---|---|
| **P0-1** C2 "3D geometry" (confounded control, selective reporting) | **FIXED as a method; the general claim fails** | Three 2D-derivable distance controls (v2a/b/c), residualized on 2D size and pre-registered. H2a FAILS (Holm 0.087); H2b and H2c PASS. Without residualization, R3D_D1D2 vs the bond-length graph is Δ = +0.1 pp, p = 0.46. |
| **P0-2** C1 "non-redundant beyond 2D" | **FIXED as a method; the claim is refuted** | H6: 2D+R3D scores 0.2168, below 2D alone (0.2441) and level with 2D+random noise (0.2160). |
| **P0-3** inconsistent p-value families | **FIXED** | One m = 10 family; Holm values exact. Two control sets were widened without disclosure (H6 added 2D-only; H8 added 2D+f3). Both make the tests more conservative and change no verdict. |
| **P1-1** protonation wrong for ≥19 drugs | **PARTIAL** | All 19 now correct and tautomer canonicalization removed. No full-set independent check (the v0 acceptance criterion). Out-of-panel errors confirmed (N-P1-3). |
| **P1-2** size null lacks charge | **FIXED** | SIZE_CHARGE_NULL exists; H1 PASSES. But R3D residualized on size+charge is no better than that null (+0.85 pp, p = 0.35). |
| **P1-3** 2D `mr_per_heavy` inside D4; unmatched contrast | **FIXED** | Removed; the H2 arms are now 49 vs 49 dimensions. |
| **P1-4** D3 is not true GIPF; mostly a charge proxy for ions | **PARTIAL** | Monopole-subtracted block and signed-log transform added. Still a soft exposure-weighted sphere surface with smooth L⁴ envelopes. The docstring still claims "true local min/max" and "deg=47 → 770 pts". |
| **P1-5** D3 frame-degeneracy jump | **FIXED** | No inertia frame any more; the gate now includes chloroform, adamantane, methenamine and benzene. Worst rotation variation is 2.1e-4 (the metric floors its denominator at 1.0). |
| **P1-6** language metrics read the class prior | **FIXED for class prior** | H7 within-class 1,000-permutation null PASSES; scrambled-name control added. Not tested against the size or 2D arms (N-P1-8). |
| **P1-7** CKA biased upward | **FIXED** | Debiased CKA; random null now −0.002 / −0.003. |
| **P1-8** residualizer used 3D size | **FIXED** | 2D size only. New caveat: it penalizes the graph controls more than R3D (N-P1-7). |
| **P1-9** one split, one seed, no balanced accuracy | **PARTIAL; split variance still OPEN** | Balanced accuracy and per-class recall now reported. But one partition (N-P0-1); top-10 cluster sizes only, no per-fold class composition. "Leave-largest-cluster-out" only masks the evaluation; nothing is retrained. |
| **P1-10** Tier B dipole-origin bug and overclaims | **PARTIAL** | Fixed: centre-of-mass origin, neutrals reported separately, diffuse basis for anions, production surface, Vs_mean dropped. Remaining: n = 36 (not ≥60), an undisclosed cap of ≤42 atoms, one conformer, one real zwitterion rather than 3, and an under-resolved D1 quadrature (N-P1-6). |
| **P1-11** conformer protocol differs by molecule type | **PARTIAL** | Uniform parameters and logging added. But 35 of 1,012 molecules still fall back to other embedding paths, clustered by class (N-P1-5). The pre-registered "zero branching" claim is false. |
| **P1-12** unassigned stereocentres mixed | **PARTIAL, with new defects** | Racemate mirror averaging added; four new defects (N-P1-1). |
| **P1-13** certification files older than the code | **PARTIAL** | Hashes are in every record and agree across gates, cache, DFT and summary. Remaining: the cohort script isn't part of the cache key, two-pass computation, no OpenBabel version recorded. |
| **G0** governance | **PARTIAL** | Pre-registration committed; FINDINGS generated from JSON; every test listed. No power analysis. Deviations undisclosed. The pre-registration says "24 classes" but lists 27, and gives N ≈ 1,045 against 1,012. |
| **G1** chemistry | **PARTIAL** | See P1-1, P1-11, P1-12, P1-13. |
| **G2** physics descriptors | **MOSTLY FIXED** | D1 arithmetic ensemble mean with free-atom H; MMFF exclusions and 1/ε in D2; D4 cleaned. D5b is mathematically correct (gate T9 exact) but broken on real drugs. No charge-centroid offset for ions. |
| **G3** killer controls | **MOSTLY FIXED** | Missing: the random-ETKDG geometry control and the 2D+2D placebo. Pipeline-flag null scores **0.059 against chance 0.037** — not "≈ chance", and never tested. |
| **G4** statistics | **PARTIAL** | Single partition. The "repeat" level of the two-level bootstrap resamples only seed noise. No corrected repeated-CV test. |
| **G5** Tier B v2 | **PARTIAL — 4/5 gates** | Dipole MAE 0.891 D fails. Excluding the zwitterion from the "neutral" set: r = 0.914, MAE = 0.957 D. |
| **G6** live 5-LLM steering | **PARTIAL** | Fixed: full-sequence scoring, train-only alignment, every requested control, Holm across 5 models. Remaining: model revisions are **not pinned** (`commit_hash: "unknown"` for all 5; two models are unsloth mirrors), only a partial tokenizer fingerprint, and up to 0.12 nats of hook self-injection error. |
| **G7** re-scoping | **PARTIAL** | FINDINGS makes no narrative claims, which is good, but it does no re-scoping either. False statements persist (§4). |

**v0 P2 items:**
- **Fixed:** free-atom hydrogen form factor, independent analytic gate T2, arithmetic D1 averaging, the U term, clip counts, Qwen layer naming, full-sequence class scoring.
- **Still open:** gate T5 still pools features per block, leaves out D5b, and is mislabelled "32 vs 64" when it compares 24 vs 64 (`verify_r3d_v1_gates.py:243-248`). The OpenBabel version is unrecorded. `params.timeout` is still unverified.

---

## 3. New findings

### P0

**N-P0-1 — All 20 "repeats" use the same partition.**
- **Code:** `experiments/r3d_v1_molecular_resonance/bench_r3d_v1.py:363-368` only permutes item order before calling `StratifiedGroupKFold(n_splits=5)` without shuffling. That function assigns groups using sorted group labels and per-class counts, so permuting rows changes nothing. The comment promises "randomly relabel cluster IDs", but that is never done.
- **Proof in the data:** every arm that is deterministic given its training set has `bal_acc_sd: 0.0` across the 20 repeats — raw-kernel kNN, Nyström, SIZE_2D and SIZE_CHARGE (`results_r3d_v1_benchmark.json:369, 376, 475, 482`).
- **Consequences:**
  - The pre-registered primary endpoint ("averaged across the 20 repeated splits") was never computed.
  - Every "±SD" in the leaderboard is seed noise, not split variability.
  - The header claim "20 × 5 (100 folds)" is false.
  - H1, H2b and H2c are unreplicated across partitions.
  - The GPU bundle reuses the same five folds (`prepare_e7c_3d_gpu_bundle.py:83-86`).
- **Fix:** relabel cluster IDs randomly per repeat, or use `shuffle=True, random_state=100+r`; assert the partitions differ; re-run and report split-level SD.

### P1

**N-P1-1 — D5b is broken on real drugs.**
1. **Protonated amines treated as stereocentres.** Only neutral nitrogens are skipped (`r3d_v1_physics.py:851-853`). At pH 7.4, protonated tertiary amines become "unassigned centres", which sends enantiopure drugs down the racemate branch where D5b is forced to 0.
   - Confirmed for **levobupivacaine**: D5b = 0.0000, identical to racemic bupivacaine (ΔD1 = 0).
   - The same pattern (`n_unassigned_stereo = 1` despite full ChEMBL stereo) appears for buprenorphine, bromocriptine, emetine, nelfinavir, saquinavir and adagrasib.
   - Because this happens only when the amine is protonated, it also contaminates the pH contrasts H4/H5.
2. **Epimers treated as mirror images.** `r1 = dict(r0); r1["D5b"] = -r0["D5b"]` (`r3d_v1_physics.py:1194-1195`) assumes the second isomer is an enantiomer. When the molecule also has assigned centres, it is actually an epimer, which needs its own geometry and its own D5b.
3. **Too few isomers.** Production uses `max_isomers=2` (`:1182`), so only one diastereomer pair, chosen by atom order, is embedded. The pre-registration says "up to 4".
4. **Not zero on achiral drugs.** D5b is non-zero for achiral flexible drugs: diphenhydramine 0.0271, and small non-zero values for the retinoids. Gate T9 only tested exactly symmetric geometries (`verify_r3d_v1_gates.py:391-421`). Its docstring lists aspirin and meso-tartaric acid, which the code never tests.
5. **Net effect.** "D5b exactly 0" really means "ChEMBL marks the drug as racemic, or it has a protonated amine". The 18-pair "stereoisomer twin" audit separates racemates from single enantiomers — a 2D annotation channel, not 3D chirality.
6. **Provenance double-counting.** For racemates, `n_confs_generated` is double-counted (48 reported, 24 actually computed). This feeds the pipeline-flag null.

**N-P1-2 — Undisclosed post-freeze deviations.**
- **Modified frozen scripts:** git status shows `compute_r3d_v1_cohort.py`, `validate_tier_b_v2_dft.py` and `eval_e7c_3d_gpu.py` changed since the freeze commit (`2c98b0a41`).
- **Two-pass cohort:**
  - The first pass wrote 867 index-named checkpoints, largest molecules first. `mol_1012.json` (Ulipristal) means that cohort had at least 1,013 drugs.
  - The modified script finished the 148 smallest drugs, with checkpoints named by ChEMBL ID.
  - The final cohort is 1,012, consistent with the new MMFF charge-conservation exclusion dropping one drug.
  - Either computation began before the freeze commit, or the frozen script was edited mid-run. Both need disclosure.
- **Other deviations:**
  - Tier B switched to RI-JK after a non-RI attempt. The 2e-4 D dipole agreement was checked on Nitrofurantoin only.
  - The H6 and H8 control sets were changed.
  - Pre-registered vs final: N ≈ 1,045 vs 1,012; about 475 vs 468 clusters; 6.5% vs 5.43% largest-cluster share.
- **Nothing is disclosed in FINDINGS.** I can't see the diffs, so I can't rule out edits made after seeing results. Publish the diffs with timestamps.

**N-P1-3 — The protonation engine doesn't generalize beyond its panel.** I probed 10 drugs from families I suspected (so the error rate below is not representative). Production results:

| Drug | Engine output | Expected | Reason |
|---|---|---|---|
| Moclobemide | +1 | 0 | pKa 6.2 |
| Clopidogrel | +1 | 0 | pKa ≈ 4.5 |
| Procarbazine | +1 | 0 | pKa ≈ 6.8 |
| Iproniazid | +1 | 0 | hydrazide nitrogen |
| Entacapone | 0 | −1 | nitrocatechol, pKa ≈ 4.5 |
| Tolcapone | 0 | −1 | nitrocatechol, pKa ≈ 4.5 |
| Fluconazole at pH 1.0 | 0 | +1 | pKa 1.76 |

- At pH 1.0, phenelzine and procarbazine are turned into adjacent N⁺–N⁺ hydrazinium dications, which is chemically implausible.
- There is no hydrazine guard at all (`protonation_engine_v1.py:147-159`).
- Even where the net charge is right, the new localized enolate SMILES give MMFF charges that disagree with DFT:

| Drug | MMFF dipole | DFT dipole | S_q r | Monopole-subtracted ESP r |
|---|---|---|---|---|
| Phenindione | 7.5 D | 2.3 D | 0.68 | 0.88 |
| Phenprocoumon | 7.7 D | 2.5 D | 0.89 | 0.84 |

  These are exactly the anticoagulant, oxicam and pyrazolidinedione families the v1 engine was built to fix.

**N-P1-4 — 2D and 3D features can describe different molecules.** The cohort builder picks the largest fragment by heavy-atom count (`compute_r3d_v1_cohort.py:181`). The protonation engine uses RDKit's `LargestFragmentChooser`, which counts all atoms including hydrogens (`protonation_engine_v1.py:247-248`).
- **Barbexaclone's R3D was computed on propylhexedrine** (`C[NH2+]C(C)CC1CCCCC1`), while its 2D features and cluster come from phenobarbital (its ΔD1 against phenobarbital is 1.157).
- The stereo-twin flag only compares the first 14 InChIKey characters (`:288-290`). So two pairs of identical structures (Barbexaclone/Phenobarbital, Dimenhydrinate/Diphenhydramine) are counted as stereo twins.
- Scan the whole cohort for multi-fragment SMILES.

**N-P1-5 — The conformer protocol is not uniform.** The pre-registration says limiting to ≤50 heavy atoms "guarantees" zero branching. In fact 35 of 1,012 molecules took other paths (`cache/r3d_v1_provenance.json:28-33`; code at `r3d_v1_physics.py:930-968`):

| Path | Count | Notes |
|---|---|---|
| Basic distance-geometry fallback | 27 | ≤8 conformers, no torsion preferences |
| Random-coordinate embedding | 6 | — |
| OpenBabel single conformer | 2 | Prajmalium, buprenorphine |

These cluster by class:
- 9 aminoglycosides and tetracyclines (all antibiotics);
- doxorubicin, etoposide, teniposide and irinotecan;
- three HIV protease inhibitors (nelfinavir, saquinavir, telaprevir);
- pancuronium and vecuronium.

Most of them have an effective conformer count of about 1.

**N-P1-6 — Tier B v2 defects.**
- **Zwitterion detection** checks for `+` and `-` anywhere in the SMILES (`validate_tier_b_v2_dft.py:255, 301`). So nitro (Nitrofurantoin) and azide (Zidovudine) groups count as zwitterions; the only real one is Enoxacin.
- **The reported neutral dipole r is inflated by one point.** Enoxacin's 55.9 D dipole sits inside the "neutral" set and dominates the correlation (0.9965). My hand recomputation without it gives r = 0.914 and MAE = 0.957 D.
- **Undisclosed size cap.** `len(Z) <= 42` atoms (`:295`): the largest sample drug has 25 heavy atoms, against a cohort maximum of 50. No ions with |Q| ≥ 2 and no macrocycles.
- **The "exact DFT density" D1 check is under-resolved.** It orientation-averages over only 86 directions (Lebedev degree 15, `:114, 245`). For k ≥ 1.25 Å⁻¹ and a molecular radius around 6 Å, the angular structure needs roughly degree 70. The observed 3–19% relative errors are about what that sampling would produce, so they can't be attributed to the IAM model. Six of 36 molecules are individually below r = 0.99.
- **"CHELPG" is mislabelled.** The charges are an ESP fit on the production surface with the same smoothed Coulomb kernel, not CHELPG.
- **A weakness of my own v0 criterion.** The ion criterion I set (monopole-subtracted ESP r) is dominated by the charge-centroid dipole. Subtract monopole and dipole next time.

**N-P1-7 — The H2 passes depend on residualization, and the controls aren't ordered by strength.**
- Residualizing on 2D size costs the bond-length graph control 3.9 pp but R3D only 1.5 pp. Without residualization, H2a/b/c come out at Δ = +0.1 / +1.7 / +2.2 pp (p = 0.46 / 0.10 / 0.05).
- The v2b control, which uses exact 1-2/1-3 distances, does *worse* than plain bond-length paths (0.104 vs 0.117 residualized). Its ≥1-4 distances are bare path-length sums, so H2b beats a weak comparator. H2c (distance-geometry bounds midpoints) is the cleaner test.

**N-P1-8 — H7 shows "beyond class prior", not "3D-specific".**
- The within-class null was applied only to R3D, not to the size or 2D arms.
- Debiased CKA for R3D is level with the 9-D size+charge null: 0.111 vs 0.109 (BiomedBERT) and 0.190 vs 0.179 (Qwen). The 2D arm is higher (0.156 / 0.259).
- H7's "95% CI" is the observed value minus the null's quantiles — a null band, not a confidence interval on the effect (`bench_r3d_v1.py:664-667`).

**N-P1-9 — The H8 steering instrument barely responds.**
- The positive control (ORACLE class-centroid patch) only reaches balanced accuracy 0.017 against SHAM's 0.016, and +0.05 nats.
- Hook self-injection error (0.05–0.12 nats max) is at or above most arm differences.
- SHAM is a weak control: patching in a random vector already beats it by +0.019, because it erases the base drug's identity.
- The exploratory "R3D beats 2D" steering result comes from 2D vectors steering *worse than random* (−2.256 vs −2.244).
- The same contrast carries two p-values in two files (0.0225 vs 0.0200, from different bootstrap seeds).
- H8 should be reported as **inconclusive**, not as a clean null.

### P2

- **Hard-coded verdict line.** `finalize_r3d_v1_report.py:180` types out the PASS/FAIL list instead of deriving it. It is correct today, but this contradicts "zero manual transcription".
- **"Verifies SHA-256 locks"** in bench and finalize only *records* hashes; nothing asserts them against expected values. The GPU results carry no code or pre-registration hash.
- **Pipeline-flag null** at 0.059 balanced accuracy is not "≈ chance"; it needs a formal test.
- **Raw-kernel kNN (0.2115) beats the Lohe embedding (0.1964).** Lohe adds nothing.
- **Gate T1** skips the topology-hop path production uses for D2. **Gate T8** tests a gate-local re-implementation (k = 15, D = 32) rather than the benchmark's own builder (k = 25, D = 64).
- **Stale numbers and labels:** "485 clusters", "1,045 drugs", STEMFREE v2 vs v3. H8's "log-odds" is really a margin of length-normalized scores; the class verbalization "antihypertensive ras" is unnatural.
- **Cohort overlap.** The cohort is built from the same ChEMBL files as v0, so v0 drugs are presumably reused and v1 is not an independent confirmation sample.

---

## 4. Table fidelity: FINDINGS vs the four raw JSONs

| Source | Checked | Result |
|---|---|---|
| benchmark JSON | H1–H7 rows (all cells), 15 leaderboard cells, 4 exploratory rows, leave-largest-cluster-out (7), 6 stereo rows | All match at 4 decimal places |
| unified m = 10 JSON | H8 row, 4/10 scorecard, all 10 Holm adjusted p-values recomputed by hand | Exact |
| Tier B DFT JSON | 7 metric rows, strata counts; neutral MAE recomputed by hand from 13 rows (0.8913) | Match |
| GPU JSON | H8 pooled Δ = −0.00379, CI [−0.0166, +0.0080], p = 0.717; 1/5 positive; 0/5 Holm; hook errors; arm means | Match |

**Numerically faithful, but misleading in six places:**
1. "20 repeats × 5-fold (100 folds)" is false (N-P0-1).
2. The "±SD" column is seed SD, not split SD.
3. "3 zwitterions" faithfully copies a mislabel.
4. The H7 "CI" is a null band.
5. H6's comparator (2D only) is not in the pre-registered placebo set. Against the registered best placebo (2D+random) the difference is about +0.0008 — still FAIL.
6. The scorecard sentence is hard-coded.

---

## 5. Paper B: what the evidence supports

All cross-validation claims carry the caveat "one partition" until the re-run.

**Supported (scoped):**
- **S1 — Beyond size and charge.** R3D with the explicit charge block beats the 9-D 2D-size+charge null: balanced accuracy 0.200 vs 0.125 (H1, Holm 0.026). It also beats every sanity null.
  - The gain is uneven across classes: large for steroids, antifungals, antihistamines and NSAIDs.
  - On antibiotics R3D is *worse* than the size+charge null (7% vs 31% recall).
- **S2 — Narrow geometry claim.** After 2D-size residualization, Euclidean D1+D2 beat two 2D-derivable distance constructions:
  - exact 1-2/1-3 plus path sums: H2b, +3.8 pp;
  - distance-geometry bounds midpoints: H2c, +3.4 pp.
- **S3 — Language alignment carries item-level information.** R3D-to-language-model alignment exceeds a within-class permutation null for both BiomedBERT and Qwen (H7). It is not shown to be 3D-specific.
- **S4 — Invariances.** D1, D2, D4 and D5a are invariant to about 1e-14 under rotation, translation and atom permutation. D1–D5a are also mirror-invariant. D3 varies by at most 2.1e-4. D5b is exactly parity-odd on a fixed geometry.
- **S5 — DFT agreement, within molecules, for drugs of ≤42 atoms and one conformer:**
  - neutral surface ESP r = 0.969 (0.966 without the zwitterion);
  - monopole-subtracted ion ESP r = 0.982;
  - neutral dipole r = 0.914 (honest figure);
  - IAM D1 tracks DFT log-power, r = 0.994 for k ≥ 1 Å⁻¹, with the quadrature caveat.
- **S6 — Negative results, stated as findings:**
  - no gain from fusing R3D with 2D (H6);
  - no Holm-significant effect of charge placement (H3), pH 7.4 vs neutral (H4) or pH 7.4 vs pH 1.0 (H5);
  - no steering effect beyond the within-class shuffle (H8, inconclusive);
  - neutral dipole MAE 0.89 D, above the 0.80 D threshold.

**Not supported:**
- "3D through-space geometry beyond 2D distances" in general: H2a fails; without residualization the gain is ≈ 0.
- "Non-redundant 3D lift beyond 2D": refuted in direction — fusion scores below 2D and level with 2D+noise.
- "Charge placement matters": H3 fails. Don't cite its raw p = 0.016 as support.
- "Physiological pH electrostatics are causal": H4 and H5 fail. On the STEMFREE subset the direction reverses (pH 1.0 0.190 vs pH 7.4 0.174).
- "Live 3D steering of LLMs": H8 fails, and the instrument failed its own positive control.
- "Matches quantum DFT" without qualification: 4/5 gates; dipole MAE fails; the enolate anions fail.
- "D5b captures molecular chirality across the cohort": in production it is a racemate/protonated-amine flag plus conformer noise.
- "Accurate pKa engine": the 65/65 is in-sample only.
- "Uniform conformer protocol", "20 × 5 repeated CV", "3 zwitterions", "pinned model revisions": false as implemented.
- "R3D is competitive with 2D": 0.196–0.200 vs 0.244. "Language alignment beyond size/charge": CKA is level with the size+charge null.
- "Nematic Lohe adds value": raw-kernel kNN beats it.

---

## 6. Minimum revision before submission

1. **Re-run the benchmark on genuinely distinct partitions** (N-P0-1). Report split-level variance and re-derive H1–H7 with Holm.
2. **Add a deviations section** with diffs and timestamps covering: the three modified scripts, the first-pass cohort, the RI-JK switch, the changed H6/H8 control sets, N and cluster counts, the Tier B size cap, and the conformer fallback chain.
3. **D5b:** skip all nitrogens in stereo enumeration; flip only full mirror images; embed epimers separately; follow the pre-registered isomer cap; verify the output stereo from the 3D coordinates; symmetrize achiral ensembles or drop the "= 0 on achiral" claim. Add flexible achiral drugs to T9 and D5b to T5. Otherwise remove D5b from every claim.
4. **Protonation:** fix the hydrazine/hydrazide, morpholine, α-ester amine, nitrocatechol and triazole rules. Run a full-set independent check against a reference (v0's ≥95% criterion). Use resonance-symmetrized charges for enolates.
5. **One fragment chooser** for both the 2D and 3D pipelines; de-duplicate identical structures; fix the stereo-twin flag.
6. **Tier B:** fix the zwitterion flag; report true-neutral metrics; disclose the size cap; replace the 86-direction average with exact Debye pair sums on the DFT grid (or Lebedev degree ≥131); add a monopole-plus-dipole-subtracted ion ESP.
7. **Write Paper B as the scoped, largely negative paper in §5, leading with H6.** If H1, H2b, H2c and H7 survive the re-run, I would rate it publish-ready on that scope.
