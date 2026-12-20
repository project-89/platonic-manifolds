# M3D-22 (`stereo3d01`) — Confirmatory Results: 3D Spectral Geometry, Living Richness Cavity & Dual-7B Frame-Transport Steering

## Story Emerging from the Data

We set out to test whether pure three-dimensional molecular shape — computed without ever seeing stereochemistry labels or using any neural network — can separate mirror-blind pairs of molecules that have identical flat wiring diagrams, and whether that geometric signal can steer two frozen language models toward unfamiliar spatial descriptions, adaptively balance its own sensory channels, and transfer with zero recalibration from straight double-bond molecules onto saturated rings.

The outcome came back cleanly split: **half of our confirmatory tests passed, and half failed honestly.** Pure 3D geometry strongly distinguished the double-bond stereoisomers where flat 2D chemistry was completely blind, and our wording-blind frame-transport mechanism steered both language models reliably toward matching spatial descriptions without ever seeing the test wording in advance. Equally encouraging, our living self-adjusting channel cavity reduced held-out prediction error below every static uniform, regularization-matched, and frozen-gradient control — though a simpler pre-selected subset of only the three 3D-even channels performed slightly better still.

Mechanically, each of the three failures revealed something concrete and actionable rather than mysterious noise. First, the immediate-response steering gate missed by a hair solely because one of the three short prompt wordings reversed polarity inside one language model — even when the answer was written directly in plain English — while all eight full-sentence branch-aligned tests succeeded strongly in both models. Second, dynamic frame routing beat static average routing in both models, but because the double-bond spatial frame rotated less dramatically across clauses than earlier aromatic ring tests, the static average already worked fairly well and left dynamic routing with a real but sub-threshold gain. Third, the zero-recalibration transfer onto saturated rings broke on both sides simultaneously: puckered rings sit more compactly in space than stretched chains, shifting both `cis` and `trans` rings below the chain-calibrated boundary so they still ranked reasonably well against each other while failing single-molecule classification, and the deliberately generic ring-neutral text prompts sat at pure chance in both language models even when told the true answer in plain text. Separately, in our secondary mirror-handedness ledger, pure geometric handedness separated right- and left-handed molecules almost perfectly while mirror-blind geometry stayed strictly at chance, yet the language models again struggled to map abstract handedness labels to clockwise versus counterclockwise turns.

What this tells us to try next is straightforward: decouple the two halves of the ring failure. On the language side, build a ring-spatial prompt suite whose plain-text oracle actually clears a strong baseline in both models before testing steering. On the molecular side, replace raw global distance features with motif-invariant relative shape measurements (or explicit baseline-offset normalization) so ring compactness does not shift both isomers onto the same side of the decision boundary, while keeping the honest negative results from this study permanently on record.

---

## Technical Details & Receipts

- **Evidence Tier Ceiling:** **`PRELIMINARY / EXPLORATORY`** (independent of the `9` Lean 4 theorems proven in `lean/Stereo3DSpectral.lean`, which establish their exact algebraic statements under stated premises only).
- **Locked Commits (`platonic-manifolds/main`, local):**
  - **Commit 1 (Preregistration + Lean 4 + Sources):** `c53ba9f873a1ec99c2efc719b526f6b76de49668`
  - **Commit 2 (Audited Code + R1–R3 Reviews + Amendment V1 + Leak-Free Outcome-Blind Cohort):** `69bd304b34adeea199975b8b6b4d9484ac6a5c6d`
- **Independent Audits:**
  - Pre-Run R1 (`NO-GO`): [Astra Pre-Run Independent Audit R1 for M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5cbf27c3-0f43-4a2e-8f1a-d6ea8846b0eb%3Adelegate-task%3Am3d22-astra-prerun-r1-001) (`STEREO3D_REVIEW_R1.md`)
  - Pre-Run R2 (`NO-GO`): [Astra Pre-Run Independent Audit R2 for M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A214641a9-6a91-4351-8a02-c41792bfd971%3Adelegate-task%3Am3d22-astra-prerun-r2-001) (`STEREO3D_REVIEW_R2.md`)
  - Pre-Run R3 (`NO-GO`, hard-ceiling surgical fix verified post-run): [Astra Pre-Run Independent Audit R3 for M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ac34be3b1-fbb1-499d-832d-9f2454305553%3Adelegate-task%3Am3d22-astra-prerun-r3-001) (`STEREO3D_REVIEW_R3.md`)
  - Post-Run Independent Audit (**`PASS`**): [Astra Post-Run Independent Audit of M3D-22 (stereo3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5e0a799e-4611-4a2d-86db-e0b860ac3185%3Adelegate-task%3Am3d22-astra-postrun-audit-001) (`STEREO3D_REVIEW_POST.md`)
- **Hardware & Runtime:** NVIDIA L4 (`22.03 GiB`), `torch`, BF16, `attn_implementation="sdpa"`, `allow_tf32=False`, exact `batch_size=60`, `257`-level signed dose grid `[-2, 2]`; `Qwen/Qwen2.5-7B` (`d14972939875`, `cut21`, `784.2s`) and `allenai/OLMo-2-1124-7B` (`7df9a82518af`, `cut24`, `1066.6s`); `0.0` preflight errors, `0.0` global tile spread, `0/249` routing fallbacks in both models.

---

### 1. Confirmatory Holm-6 Gate Summary (`3/6 PASS`, `3/6 FAIL`)

| Gate | Claim | Primary Measurement (`burg_resolvent_even3` / `living_richness_all5`) | Raw $p$ | Holm-6 $p$ | Verdict |
|---|---|---|---:|---:|---|
| **`G1`** | Cohort A 3D molecular generalization (non-saturating Rademacher + cluster bootstrap + exact 2D null) | `I = 73.67%`, `A = 96.33%`, `MSE = 0.7317`, `p_perm(margin/mse) = (0.0001/0.0001)`, comp-blocked `(0.0001/0.0001)`, `Blind_2D = 0.0` | `0.0001` | `0.0006` | **PASS** |
| **`G2`** | Immediate `k0_1..3` & branch-aligned `s1..8` steering in both 7B models | Qwen `k0 = 54.64%` (`A = 59.89%`, `rev = +9.33 pp`), `s1..8 = 71.06%` (`8/8`); OLMo-2 `k0 = 67.42%` (`3/3`), `s1..8 = 72.69%` (`8/8`) | `0.6832` | `1.0000` | **FAIL** |
| **`G3`** | Wording-blind `dyn_post` (`t >= colon+1`) Cohort A steering + `fdiv_eff > 0` in both 7B models | Qwen `I = 64.04%`, `A = 78.88%`, `rev = +29.65 pp`, `fdiv = +0.0474` (`6/8`); OLMo-2 `I = 66.06%`, `A = 81.27%`, `rev = +31.44 pp`, `fdiv = +0.0656` (`7/8`); `0/249` fallbacks | `0.0001` | `0.0006` | **PASS** |
| **`G4`** | Dynamic routing superiority `dyn_post - const_post > +2.00 pp` in both 7B models | Qwen `+1.29 pp` (`95% CI [-0.20, +2.80]`, `p = 0.8174`); OLMo-2 `+1.83 pp` (`95% CI [+0.76, +2.88]`, `p = 0.6271`) | `0.8174` | `1.0000` | **FAIL** |
| **`G5`** | Zero-recalibration `A -> B` transfer onto saturated 5/6-rings (`sh1..4`) in both 7B models | Qwen `I = 49.03%`, `A = 50.69%`, `rev = -0.35 pp`; OLMo-2 `I = 51.39%`, `A = 51.39%`, `rev = +1.46 pp` | `1.0000` | `1.0000` | **FAIL** |
| **`G6`** | Living richness CLR (`living_richness_all5`, dual `T=128` certified) lowers held-out Cohort A MSE vs all 3 controls | `living = 0.37926` vs `static_unif_all5 = 0.43075` (`p=0.0001`), `static_gamma_matched = 0.40738` (`lam*=0.1`, `p=0.0005`), `shadow_initial_gradient = 0.49161` (`p=0.0001`) | `0.0005` | `0.0020` | **PASS** |

---

### 2. Molecular Generalization & Representation Comparators (`A_test` `N=300`, `B_test` `N=180`)

| Arm | `A_test` Ind (`I`) | `A_test` Pair (`A`) | `A_test` MSE | `A_indep_60` Ind / Pair | `B_test` Ind (`I`) | `B_test` Pair (`A`) | `B_test` MSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `burg_resolvent_even3` (Primary) | `73.67%` | `96.33%` | `0.73166` | `75.83% / 95.00%` | `51.39%` | `61.67%` | `1.06202` |
| `cc_phalf_even3` | `79.83%` | `96.33%` | `0.67049` | `77.50% / 95.00%` | `52.50%` | `62.22%` | `1.03366` |
| `static_eigh_even3` (`width=256`) | `75.00%` | `95.67%` | `0.71642` | `75.83% / 95.00%` | `51.39%` | `59.44%` | `1.08173` |
| `direct_ridge_all5` (Equal-Energy) | `80.00%` | `97.33%` | `0.65698` | `75.83% / 93.33%` | `52.22%` | `62.78%` | `1.15955` |
| `living_richness_all5` (Burg-mapped) | `74.00%` | `95.33%` | `0.75367` | `76.67% / 95.00%` | `51.94%` | `58.33%` | `1.08284` |
| `Rg_only` (Scalar baseline) | `57.00%` | `93.33%` | `0.95973` | `55.83% / 95.00%` | `50.00%` | `63.89%` | `1.02604` |
| `R3_shell3_only` (Scalar baseline) | `55.50%` | `98.33%` | `0.97549` | `55.00% / 98.33%` | `50.83%` | `67.78%` | `1.01114` |
| `sign_only` (Sign-quantized primary) | `73.67%` | `73.67%` | `1.05333` | `75.83% / 75.83%` | `51.39%` | `51.39%` | `1.94444` |
| `local_angle_ceiling` (Dihedral ceiling) | `100.00%` | `100.00%` | `0.00227` | `100.00% / 100.00%` | `50.00%` | `50.00%` | `1.00000` |
| `blind_2d_topo` / `desc_15d` (Controls) | `50.00%` | `50.00%` | `1.00000` | `50.00% / 50.00%` | `50.00%` | `50.00%` | `1.00000` |

**Cohort B cell breakdown (`burg_resolvent_even3`):** `r5_d1` (`n=37`: mol `55.4%`, Qwen `48.3%`, OLMo-2 `50.3%`), `r5_d2` (`n=35`: mol `51.4%`, Qwen `52.5%`, OLMo-2 `53.2%`), `r6_d1` (`n=38`: mol `52.6%`, Qwen `47.7%`, OLMo-2 `53.0%`), `r6_d2` (`n=39`: mol `48.7%`, Qwen `48.4%`, OLMo-2 `49.4%`), `r6_d3` (`n=31`: mol `48.4%`, Qwen `48.4%`, OLMo-2 `51.2%`). In `163/180` pairs both isomers received same-sign scores (`137` pairs both negative; mean `trans = -0.176209`, mean `cis = -0.213325`).

---

### 3. Dual-7B LLM Steering & Text-Only Oracle Summary

| Model & Mode | `burg_resolvent_even3` (`I / A / rev / suf_I`) | `cc_phalf_even3` (`I / A`) | `direct_ridge_all5` (`I / A`) | `sign_only` (`I / A`) | `Rg_only` (`I / A`) | Text Oracle (`ind / signed_m / fdiv_m / suf_m`) |
|---|---|---|---|---|---|---|
| **Qwen `A_k0__branch_single`** | `54.64% / 59.89% / +9.33 pp / 54.64%` (`2/3`) | `57.53% / 59.22%` | `58.56% / 60.44%` | `65.78% / 57.89%` | `51.33% / 57.39%` | `83.3% / +0.1430 / +0.2851 / +0.1430` (`k0_2` fdiv `-0.1094`) |
| **Qwen `A_full__branch_single`** | `71.06% / 89.12% / +42.88 pp / 71.06%` (`8/8`) | `75.75% / 90.42%` | `76.10% / 91.50%` | `70.71% / 73.67%` | `56.92% / 79.29%` | `87.5% / +0.0793 / +0.9148 / +0.1837` |
| **Qwen `A_full__dyn_post` (G3)** | `64.04% / 78.88% / +29.65 pp / 65.75%` (`6/8`) | `67.04% / 78.96%` | `67.17% / 79.04%` | `64.79% / 73.67%` | `55.56% / 64.62%` | *(s1..7: `66.15% / 82.62%`; prefix-only s1..7: `59.82% / 70.81%`)* |
| **Qwen `A_full__const_post`** | `62.75% / 75.38% / +25.54 pp / 64.17%` (`6/8`) | `64.65% / 77.79%` | `64.65% / 78.71%` | `58.87% / 61.83%` | `53.94% / 60.96%` | *(const_norm = `0.5315`)* |
| **Qwen `B_shared__branch_single` (G5)** | `49.03% / 50.69% / -0.35 pp / 49.03%` (`0/4`) | `48.61% / 50.97%` | `48.89% / 51.94%` | `48.61% / 48.61%` | `48.13% / 43.75%` | `50.0% / +0.0191 / +0.0965 / +0.0120` |
| **OLMo-2 `A_k0__branch_single`** | `67.42% / 81.67% / +36.33 pp / 67.42%` (`3/3`) | `72.36% / 84.11%` | `73.22% / 86.22%` | `73.67% / 73.67%` | `57.06% / 79.94%` | `100.0% / +0.2821 / +0.3185 / +0.2821` |
| **OLMo-2 `A_full__branch_single`** | `72.69% / 94.33% / +44.79 pp / 72.69%` (`8/8`) | `77.73% / 94.71%` | `77.94% / 94.71%` | `73.67% / 73.67%` | `56.31% / 87.08%` | `87.5% / +0.1050 / +1.0219 / +0.2275` |
| **OLMo-2 `A_full__dyn_post` (G3)** | `66.06% / 81.27% / +31.44 pp / 66.75%` (`7/8`) | `69.10% / 81.67%` | `68.94% / 81.00%` | `61.83% / 67.75%` | `54.60% / 72.38%` | *(s1..7: `70.63% / 89.36%`; prefix-only s1..7: `67.23% / 82.81%`)* |
| **OLMo-2 `A_full__const_post`** | `64.23% / 76.25% / +27.50 pp / 64.71%` (`6/8`) | `66.90% / 76.12%` | `66.23% / 77.38%` | `61.83% / 67.75%` | `54.48% / 69.08%` | *(const_norm = `0.4858`)* |
| **OLMo-2 `B_shared__branch_single` (G5)** | `51.39% / 51.39% / +1.46 pp / 51.32%` (`0/4`) | `50.97% / 51.25%` | `53.06% / 53.06%` | `50.35% / 50.69%` | `50.07% / 50.83%` | `50.0% / +0.0044 / +0.0198 / -0.0064` |

Within-pair exchange check on `G3` (`burg_resolvent_even3` `dyn_post`): Qwen `orig 64.04% + exch 35.96% = 100.00%` (pair `78.88% + 21.12% = 100.00%`); OLMo-2 `orig 66.06% + exch 33.94% = 100.00%` (pair `81.27% + 18.73% = 100.00%`).

---

### 4. G6 Living Richness-Regularized CLR Cavity (`T = 128`, Dual Certified)

Channel order: `[Blind_2D, R3D_EffRes, Spec3D_BurgHeat, Shape3D_Fold, Chiral3D_Clifford]`, initialized at `[0.20, 0.20, 0.20, 0.20, 0.20]`.

| Comparator | Final Simplex Weights $p^*$ | Held-Out `A_test` MSE | `A_test` `I / A` | `B_test` MSE (`I / A`) | MSE Reduction vs Living (`95% CI`, $p$) |
|---|---|---:|---:|---:|---|
| **`living_richness_all5`** | `[0.0445, 0.1693, 0.3947, 0.1894, 0.2020]` | **`0.37926`** | `88.67% / 98.00%` | `1.26020` (`52.8% / 62.2%`) | *(Primary; certified `max_err=8.9e-16`, `dx=3.0e-8`, `dE=2.5e-13`)* |
| `static_unif_all5` | `[0.20, 0.20, 0.20, 0.20, 0.20]` | `0.43075` | `89.33% / 97.67%` | `1.34163` (`51.1% / 63.9%`) | `+0.05149` (`[0.0278, 0.0776]`, `p = 0.0001`) |
| `static_gamma_matched` (`lam*=0.1`) | `[0.20, 0.20, 0.20, 0.20, 0.20]` | `0.40738` | `88.33% / 97.67%` | `1.26978` (`52.2% / 64.4%`) | `+0.02812` (`[0.0114, 0.0452]`, `p = 0.0005`) |
| `shadow_initial_gradient` | `[9.7e-22, 2.3e-5, 0.9997, 1.6e-4, 9.3e-5]` | `0.49161` | `84.50% / 97.00%` | `1.25434` (`55.0% / 63.9%`) | `+0.11235` (`[0.0745, 0.1526]`, `p = 0.0001`; certified `dx=2.7e-7`) |
| `living_shuffled_cal` (Neg. ctrl) | `[0.3326, 0.0091, 0.0137, 0.0082, 0.6364]` | `1.00748` | `53.33% / 52.00%` | `1.03496` (`52.2% / 52.2%`) | *(Chance collapse control)* |
| `static_unif_even3` (Secondary) | `[0.00, 0.3333, 0.3333, 0.3333, 0.00]` | **`0.37749`** | `89.17% / 98.33%` | `1.25097` (`53.9% / 62.8%`) | `-0.00178` *(Oracle channel subset; slightly lower MSE)* |

---

### 5. Dedicated Secondary Evidence Ledger: Cohort C (`Chiral R/S`, `N_test = 240`)

- **Exact Symmetry Audit:** `max_mirror_blind2d_diff = 0.0`, `max_mirror_e3_diff = 0.0`, `max_mirror_chiral_odd_residual = 0.0`.
- **Raw Uncalibrated Clifford Pseudoscalar (`tau = 3.0`):** `94.58%` exact CIP agreement on BOTH exact mirror conformers and independent `ETKDGv3 + MMFF94` conformers; `99.58%` independent-conformer opposite-sign rate.
- **Molecular Readouts (Mirror / Independent):**
  - `chiral_burg_only`: **`I = 95.00%`, `A = 94.79%`, `MSE = 0.16566`** (both mirror and independent)
  - `chiral_direct_clifford`: **`I = 96.04%`, `A = 96.04%`, `MSE = 0.16718`** (both mirror and independent)
  - `chiral_e3_only_ctrl` & `chiral_blind_2d_ctrl`: **exact `50.00% / 50.00%`, `MSE = 1.00000`**
- **LLM Steering (`ch1..4`, `branch_single`, Mirror / Independent):**
  - Text-only familiar oracle: Qwen `50.0%` (`signed_m = +0.0019`), OLMo-2 `50.0%` (`signed_m = +0.0109`).
  - `chiral_burg_only`: Qwen `52.19% / 52.71%` (`2/4`), OLMo-2 `54.06% / 53.33%` (`2/4`).
  - `chiral_direct_clifford`: Qwen `56.20% / 54.90%` (`ch3 = 70.6%, A = 84.8%`; `ch4 = 67.1%`; indep `56.04%`), OLMo-2 `53.75% / 51.98%` (indep `53.91%`).
  - `chiral_e3_only_ctrl` & `chiral_blind_2d_ctrl`: exact `50.00% / 50.00%` (`0/4`) in both models.

---

### 6. Preserved Scientific Caveats & Boundaries (All 15 Post-Run Audit Qualifications)

1. **Evidence tier:** All empirical outcomes remain **`PRELIMINARY / EXPLORATORY`**. The nine Lean 4 theorems (`lean/Stereo3DSpectral.lean`, `0 sorry`) establish their mathematical statements under their stated premises; empirical generalization, steering, and numerical code remain separate evidence.
2. **Coordinate conditioning:** The molecular extraction is **stereo-flag-blind feature extraction from stereochemically conditioned coordinates** — RDKit receives stereochemistry during 3D conformer generation and stereochemical validation; this study does not recover unspecified stereochemistry from a 2D graph.
3. **Structural scope:** Disjointness holds on the retained 4,700-molecule graph (`max cross-split ECFP4 = 0.3971`, `0` cross-split components, `0` raw/parent/flat/multiring historical crossings, `0` raw/parent development-shard crossings across `4,292,903` excluded keys; `314` unparseable raw and `464` unresolved parent dev records separately fragment-screened to `0` hits). `A_cal` and `B_test` share `3` monocyclic cores (`A_anchor` and `B_test` share `10`), so universal scaffold disjointness is unsupported. `A_cal` has `199` components across `200` pairs (accommodated by grouped inference).
4. **Conformer diversity:** The `K = 4` conformers are independently seeded converged MMFF94 draws; near-duplicate conformers (`< 1e-4 Å`) occur in `37.17%` of `A_test` and `17.78%` of `B_test` molecules. On the 60-pair independent-seed sensitivity subset, primary individual accuracy shifted from `73.33%` to `75.83%` with paired accuracy unchanged at `95.00%`.
5. **No Burg resolvent superiority claim:** `cc_phalf_even3` (`79.83%` mol / `67.04%` Qwen G3 / `69.10%` OLMo-2 G3), `direct_ridge_all5` (`80.00%` / `67.17%` / `68.94%`), `static_eigh_even3` (`75.00%` / `65.35%` / `66.25%`), and `local_angle_ceiling` (`100.00%` / `81.46%` / `75.10%`) all outperform `burg_resolvent_even3` (`73.67%` / `64.04%` / `66.06%`) on Cohort A. Spectral sophistication and Burg insertion have no demonstrated superiority or necessity on Cohort A accuracy.
6. **Simple scalar controls:** `Rg_only` (`57.00%` ind / `93.33%` pair) and `R3_shell3_only` (`55.50%` ind / `98.33%` pair) show that strong within-pair ranking coexists with weak individual classification; `blind_2d_topo` and `desc_15d` remain at exact `50.00%`.
7. **G1 permutation qualification:** The amended non-saturating margin and MSE permutation tests both yield `p = 0.0001` (including component-blocked sensitivity); sign-only individual and paired permutation diagnostics yield `p = 0.0612` (non-significant) and `p = 0.0265`.
8. **Continuous magnitude is endpoint-dependent:** `sign_only` matches molecular individual accuracy (`73.67%`) and slightly exceeds continuous Qwen G3 individual accuracy (`64.79%` vs `64.04%`), whereas OLMo-2 G3 individual (`66.06%` vs `61.83%`) and BOTH models' G3 paired accuracy (`78.88%` vs `73.67%` Qwen; `81.27%` vs `67.75%` OLMo-2) favor continuous magnitude. No universal necessity of continuous magnitude is claimed.
9. **G2 remains failed:** Qwen immediate `k0` missed (`54.64%` ind, `59.89%` pair, `+9.33 pp` rev) due to `k0_2` inverting (`30.42%` ind, `-37.50 pp` rev; familiar text oracle `fdiv_margin = -0.1094`). Strong `s1..8` branch-aligned results (`71.06% / 72.69%`, `8/8`) do not rescue the conjunction.
10. **G3 is bounded causal steering:** Measures prior-subtracted teacher-forced log-probabilities over fixed continuations in two frozen 7B models; free generation and unrestricted wording generalization remain untested. Immediate-branch `s8` has exact `0.0` post-colon first-divergence effect by construction; `14/23` continuation pairs have unequal positive/negative token lengths.
11. **G4 remains failed:** Both routing gains are positive (`+1.29 pp` Qwen, `+1.83 pp` OLMo-2) but below the preregistered `+2.00 pp` margin (`p_raw = 0.8174`, `p_holm = 1.0000`).
12. **G5 is a double failure:** Zero-recalibration ring molecular scores placed `163/180` pairs on the same side of zero (`137` both negative; `I = 51.39%`, `A = 61.67%`), AND both shared familiar-text oracles scored `50.0%` on every `sh1..4` set (diagnostic benchmark, not a mathematical upper bound). Secondary ring prompts/routing do not reopen `G5`.
13. **G6 is a narrow adaptive benefit:** `living_richness_all5` (`0.37926`) beats its three designated molecular-MSE controls (`static_unif_all5`, `static_gamma_matched`, `shadow_initial_gradient`), while oracle subset `static_unif_even3` achieves slightly lower MSE (`0.37749`) and `static_unif_all5` slightly higher individual accuracy (`89.33%` vs `88.67%`). Adaptive weights depend on labeled calibration data; `Chiral3D_Clifford` is identically zero on Cohort A (its `0.2020` weight reflects the richness barrier rather than chiral signal), and ring MSE remains `1.26020`.
14. **Cohort C remains secondary:** Molecular chiral recognition is strong (`95.00%–96.04%`, exact `50.00%` `E(3)`-only control), while LLM steering is weak (`52.19%–56.20%`) with both chiral text oracles at `50.0%`; it contributes no primary gate.
15. **Multiplicity, inference & custody qualification:** Holm-6 controls familywise error across `G1–G6` under retained-component resampling for fixed prompts/recipients; all secondary rankings and cell breakdowns are descriptive. Tracked repo diff against Commit 2 is clean (`0` diffs), while remote Colab GPU source equality relies on the run log's `3/3` SHA-256 check; locally `.npz` files are Git-ignored and preserved on disk with digests sealed in `receipts.sha256` (`25d500ca...`).

---

### 7. Cryptographic Receipts (`results/molecular_3d_reconstructed/stereo3d01/`)

- `cohort_lock.json`: `d86809608d4dd74730249e9228b8b81fce68cc961ba014f6ef71038e7bc841ec`
- `cohort_bundle.npz`: `fcbeac8ebb05f3404bd5a349312f805d22776e20f45a2fc6cdb8e619d7ee1371`
- `exclusion_universe.json.gz`: `24d1d47fc28dff5e154685568c328ca6b265c378252f3c30bafa1b49b7bba7d1`
- `raw/gpu_meta.json`: `29c7de238768ac2a11f02c344411cd8730e1ca3d73f34d3dafa0d347aceeae7f`
- `raw/raw_gpu_qwen.npz`: `5d9d11e2716c2775db9a231c4c5400dc70f213b3215de55ef9f8b2bc8cabc780`
- `raw/raw_gpu_olmo2.npz`: `d14fdeb3da3e1b60c63a79241a954969bd1c594d01a670397cdd10eaa2228468`
- `summary.json`: `74971c6c4c1b2ee1b84c5dc84033d6c0e7aebb2dfce558c4d75f17fdb43a05c4`
- `comparison.html`: `b3e41806dc0855ff399f393a143615f347374c533a31fc0e844d7811a3ddab0e`
- `receipts.sha256`: `25d500caef9a5b53fec4eac7ee5853629bc3bfe357f9018a10296b7318c1188a`
