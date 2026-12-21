# M3D-23 (`ring3d01`) — Final Results & Audited Scientific Report

- **Study:** M3D-23 (`ring3d01`) — Three-Rung Cross-Motif Transfer Ladder (`Alkene A -> Saturated Ring B`), Dual-7B Causal Steering (`Qwen2.5-7B` & `OLMo-2-1124-7B`), Living Richness CLR, and Chiral Clifford Generalization
- **Evidence Ceiling:** **`PRELIMINARY / EXPLORATORY`** (Pure analytical physics/geometry molecular substrate — zero neural networks, zero stereochemistry flags inside feature extraction; frozen neural 7B language models evaluated strictly as external recipients of geometric steering)
- **Custody Chain (Local `platonic-manifolds/main`):**
  - Commit 1 (Preregistration + Lean 4 + Pre-validated Oracles): `d3c01013fc4bf83d13dae0d6b4794144f437acdb`
  - Commit 2 (Audited `M3D-23-AMEND-V1` Code + Exclusion Universe + Locked Cohorts): `4821ca9a600b42f04aba4e7dac71682063a044d7`
- **Independent Post-Run Audit:** `PASS for result integrity` (`0 P0 / 0 P1`) — `[Astra Post-Run Independent Audit of M3D-23 (ring3d01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3Ae61bb1c2-4402-4e52-9d21-755af3a8a294%3Adelegate-task%3Am3d23-astra-postrun-audit-001)`

---

## Story Emerging from the Data

We tested whether a single, pure-geometry measurement of three-dimensional molecular shape—calibrated solely on simple flat double-bond molecules without ever seeing a saturated ring label—could recognize the same "same-side versus opposite-side" relationship on completely unfamiliar saturated rings, steer two independent frozen language models to write the matching spatial description, generalize mirror-handedness on chiral molecules, and let a living, self-adjusting oscillator cavity discover the best geometric channel automatically.

The verdict is a sharp, informative **split**: the unified geometric transport and both cross-motif language-steering tests passed overwhelmingly, pure-geometry handedness generalization passed, and both the whole-molecule distance-ratio shortcut and the adaptive channel-weighting mechanism returned clean, honest nulls.

Mechanically, the two failures explain the successes with striking clarity. First, comparing raw three-dimensional distances against two-dimensional bond paths failed to carry over to rings because puckered six-membered rings invert the distance rule at the middle substitution pattern: putting two attached groups on the same face pushes them *farther apart* around the ring rim rather than closer together, flipping any global distance heuristic upside down. Measuring the attached groups' directions relative to the local ring surface—and carrying them smoothly around the structure—never suffers that inversion, so it transfers almost perfectly from flat double bonds to unseen rings (including low-pucker conformers that earlier filters threw away) and cleanly steers both frozen language models into the matching ring descriptions. Second, the living adaptive cavity moved its weights in the right direction—toward that unified geometric channel—but stalled almost immediately because the invariant channel was already so accurate at its starting equal weight that almost no prediction error remained to push against the cavity's built-in balance preference.

This points cleanly to the next frontier: testing autonomous site discovery when a molecule carries multiple competing stereochemical sites without telling the readout which site changed, and testing adaptive channel discovery in regimes where candidate geometric signals genuinely compete rather than starting inside a nearly zero-error basin.

---

## Technical Details & Receipts

### 1. Confirmatory Holm-6 Gate Summary (`alpha = 0.05`)

All six preregistered verdicts were independently reproduced from raw bundles and verified byte-for-byte under `-B -O --verify` (`4/6 PASS`, `2/6 HONEST NULL`).

| Gate | Hypothesis Tested | Key Measured Result | Raw `p` | Holm-6 `p` | Verdict |
|---|---|---|---:|---:|---|
| **G1** | Rung-2 core-agnostic `metric_ratio_3d2d` raw `A -> B` transfer (`I>55%`, `P>60%`, beats global) | `B` raw `I=54.8%`, `P=62.0%`, gain `+1.8 pp` (`p=0.1174`), `perm=0.0001` | `1.0000` | `1.0000` | **FAIL (Honest Null)** |
| **G2** | Centerpiece Rung-3 `normal_bundle_resolvent` (`A I,P>90%`; zero-recal `B I>80%, P>85%`, `+10 pp` over global) | `A I/P=100.0%/100.0%`; `B I/P=99.4%/100.0%`, gain `+46.4 pp`, `slope=+0.9538`, `perm=0.0001` | `0.0001` | `0.0006` | **PASS** |
| **G3** | Shared cross-motif steering (`sh1..6`, `branch_single`) on BOTH `A_test` & `B_test_single` in BOTH 7B models | Qwen `A/B I=99.9%/99.4% (6/6)`; OLMo-2 `A/B I=100.0%/99.4% (6/6)` | `0.0001` | `0.0006` | **PASS** |
| **G4** | Ring-specific wording-blind `dyn_post` steering (`rg1..8`, `t >= colon+1`) on `B_test_single` in BOTH 7B models | Qwen `I=71.6%, P=88.6% (7/8)`; OLMo-2 `I=96.3%, P=98.9% (8/8)` (`0/240` fallbacks in both) | `0.0001` | `0.0006` | **PASS** |
| **G5** | Pure-physics `chiral_direct_clifford` on independent `C_test_ind` (`I,P>85%`, `perm`, mirror residuals `<=1e-12`) | `C_test_ind I/P=91.75%/91.75%` (`183` right, `16` wrong, `1` tie), `perm=0.0001`, mirror/odd `0.0` | `0.0156` | `0.0469` | **PASS** |
| **G6** | Living richness CLR (`all-5`, fitted on `A_cal` only) beats `static_unif`, `static_gamma_matched`, and `shadow_initial_gradient` on BOTH `A_test` & `B_test_single` MSE | `A MSE=0.00278` (vs `0.00278 / 0.00271 / 0.00276`); `B MSE=0.02478` (vs `0.02480 / 0.02371 / 0.02463`) | `1.0000` | `1.0000` | **FAIL (Honest Null)** |

---

### 2. Three-Rung Cross-Motif Molecular Breakdown (`B_test_single`, `250` pairs, `50/cell`)

| Ring Cell (`n=50` each) | Rung 1 `global_direct_even3` (`I / P`) | Rung 2 `metric_ratio_3d2d` (`I / P`) | Rung 3 `normal_bundle_resolvent` (`I / P`) | Local-Plane Baseline (`I / P`) |
|---|---:|---:|---:|---:|
| `r5_d1` (5-ring, 1,2) | `57.0% / 74.0%` | `57.0% / 78.0%` | `100.0% / 100.0%` | `100.0% / 100.0%` |
| `r5_d2` (5-ring, 1,3) | `53.0% / 60.0%` | `60.0% / 60.0%` | `100.0% / 100.0%` | `100.0% / 100.0%` |
| `r6_d1` (6-ring, 1,2) | `57.0% / 84.0%` | `57.0% / 86.0%` | `100.0% / 100.0%` | `99.5% / 100.0%` |
| `r6_d2` (6-ring, 1,3) | `46.0% / 42.0%` | **`50.0% / 38.0%`** (inverted) | **`98.0% / 100.0%`** | `96.5% / 100.0%` |
| `r6_d3` (6-ring, 1,4) | `52.0% / 46.0%` | `50.0% / 48.0%` | `99.0% / 100.0%` | `100.0% / 100.0%` |
| **All `B_test_single` (`250`)** | **`53.0% / 61.2%`** | **`54.8% / 62.0%`** | **`99.4% / 100.0%`** | **`99.2% / 100.0%`** |

- **Diagnostic `r6_d2` sign inversion (descriptive, non-confirmatory):** Rung 2 `metric_ratio_3d2d` correctly ranked `19/50` pairs and reversed `31/50` pairs (`mean signed margin = -0.01384`), while `normal_bundle_resolvent` ranked `50/50` pairs correctly (`mean signed margin = +1.63385`).
- **Cremer–Pople-free robustness (`B_test_single` subgroups):**
  - Low Cremer–Pople projection (`min|f| < 0.15`, `n=114`, previously rejected in M3D-22): `normal_bundle_resolvent` = `98.7% / 100.0%` (vs `local_plane_angle_baseline` `98.2% / 100.0%`, `metric_ratio` `53.1% / 60.5%`).
  - High Cremer–Pople (`n=136`): `100.0% / 100.0%`.
  - Carbocycles (`n=68`): `100.0% / 100.0%`; Heterocycles (`n=182`): `99.2% / 100.0%`.
  - Pure single-core (`n=44`): `100.0% / 100.0%`; Spectator-core (`n=206`): `99.3% / 100.0%`.
  - Lean Thm 13 sufficient condition `> 0` (`n=236`): `99.6% / 100.0%`; `<= 0` (`n=14`): `96.4% / 100.0%`.
- **Unlabeled mean-alignment algebraic identity (`NormalBundleTransport.lean` Thm 15):** Max pair-difference error `1.94e-16` (`global_direct_even3_unlabeled_align`, `I=53.8% / P=61.2%`) and `9.99e-16` (`metric_ratio_3d2d_unlabeled_align`, `I=55.2% / P=62.0%`).
- **Multi-tuple distractor challenge (`B_test_distractor`, `n=42`, mean `2.29` tuples):** Blind equal-average normal bundle `61.9% I / 100.0% P`; addressed-query normal bundle `100.0% I / 100.0% P`; raw `metric_ratio_3d2d` `51.2% I / 61.9% P`.
- **Cohort A independent-seed robustness (`A_test_indep_60`):** `normal_bundle_resolvent` `100.0% / 100.0%` (`delta_ind = 0.0`).

---

### 3. Dual-7B Causal Steering & Controls (`Qwen2.5-7B cut21` & `OLMo-2-1124-7B cut24`)

| Block & Arm | Qwen2.5-7B (`I / P / R / Breadth`) | OLMo-2-1124-7B (`I / P / R / Breadth`) |
|---|---|---|
| `A_shared__branch_single` (`normal_bundle_resolvent`, **G3**) | `99.9% / 100.0% / +0.999 / 6/6` | `100.0% / 100.0% / +1.000 / 6/6` |
| `B_shared__branch_single` (`normal_bundle_resolvent`, **G3**) | `99.4% / 100.0% / +0.988 / 6/6` | `99.4% / 100.0% / +0.988 / 6/6` |
| `B_ring__dyn_post` (`normal_bundle_resolvent`, **G4 primary**) | `71.6% / 88.6% / +0.450 / 7/8` (missed `rg2`) | `96.3% / 98.9% / +0.932 / 8/8` |
| `B_ring__const_post` (`normal_bundle_resolvent`, secondary) | `74.1% / 89.8% / +0.462 / 8/8` | `64.8% / 76.8% / +0.293 / 5/8` |
| `B_ring__dyn_post_prefix_only` (causal isolation check) | `69.0% / 85.4% / +0.394 / 6/8` | `97.2% / 99.5% / +0.941 / 8/8` |
| `B_ring__branch_single` (single-position ceiling diag) | `91.2% / 100.0% / +0.815 / 8/8` | `99.5% / 100.0% / +0.989 / 8/8` |
| `B_ring__dyn_post` (`metric_ratio_3d2d` / `global_direct_even3`) | `51.9% / 54.0%` (`0/8`) · `50.8% / 53.9%` (`0/8`) | `53.5% / 58.4%` (`0/8`) · `52.4% / 58.4%` (`0/8`) |
| `B_ring__dyn_post` (`blind_2d_topo` null control) | `50.0% / 50.0% / 0.000 / 0/8` | `50.0% / 50.0% / 0.000 / 0/8` |
| Secondary `dyn_post - const_post > 0.02` contrast | `-2.48 pp` (`95% CI [-3.50, -1.45] pp`, `p=1.0`, FAIL) | `+31.45 pp` (`95% CI [+30.58, +32.33] pp`, `p=0.0001`, PASS) |
| Diagnostic `chiral` (`ch1..6`, `chiral_direct_clifford`, `C_test_ind`) | `72.7% / 86.9% / +0.453 / 5/6` | `56.5% / 61.6% / +0.130 / 3/6` |
| Diagnostic `chiral_rev` (`ch_rev1..4`, `chiral_direct_clifford`) | `59.9% / 62.0% / +0.199 / 2/4` | `41.3% / 29.9% / -0.174 / 1/4` |

- **GPU Preflight & Causal Integrity:** `0.0` zero-hook parity error, `0.0` pre-colon drift, `0.0` prefix-vs-post first-divergence drift, `0.0` max tile spread, `0/240` (`0.0%`) dynamic routing fallback rate, and exact `1.0 / 1.0` within-pair exchange sum in BOTH models.

---

### 4. Living Richness CLR Equilibrium Analysis (`G6` Honest Null)

Both `living_richness_all5` and `shadow_initial_gradient` trajectories passed full numerical refinement certification (`max_simplex_err <= 8.88e-16`, `refine_dx_inf <= 3.54e-10`).

- **Final weights (`living_richness_all5`):** `Blind_2D=0.19936`, `Global_Spec3D=0.19930`, `Metric3D_2D_Ratio=0.19936`, `NormalBundle_Resolvent=0.20220`, `Chiral3D_Clifford=0.19977`.
- **Equilibrium diagnosis:** Initial leave-one-component-out `PRESS = 7.939e-5` fell to `7.743e-5`. Because `NormalBundle_Resolvent` already solves `A_cal` near-perfectly at `w = 0.20`, the centered predictive gradient (`+3.41567e-4`) was almost exactly cancelled by the richness-balance gradient (`-3.41529e-4`, net residual `+3.74e-8`). Living CLR beat `static_unif_all5` (`p=0.0001` on A & B) and `permuted_final_weights` (`p=0.0001` on A & B), yet lost to both stronger required controls: `static_gamma_matched` (`lam=0.0001`: `A=0.00271`, `B=0.02371`) and `shadow_initial_gradient` (`w_nb=0.22079`: `A=0.00276`, `B=0.02463`), while `normal_only` (`[0,0,0,1,0]`) achieved the lowest MSE (`A=0.00270`, `B=0.02338`).

---

### 5. Mandatory Scientific Caveats (Preserved Verbatim from Independent Post-Run Audit)

> **Evidence ceiling.** M3D-23 is PRELIMINARY / EXPLORATORY. The molecular substrate uses zero neural networks and no stereochemistry flags inside feature extraction. Qwen2.5-7B and OLMo-2-1124-7B are frozen neural recipients of externally supplied geometric steering. Lean verification applies to the stated mathematical identities under their premises. Empirical transfer and steering remain experimental findings.

> **G1 and G6 are honest nulls.** Core-agnostic metric distortion failed the registered cross-motif transfer gate. Living CLR changed its channel weights and improved over uniform weighting, but failed to outperform both the gamma-matched static and frozen-initial-gradient controls on either held-out cohort.

> **Geometric calibration boundary.** The uncalibrated and calibrated normal-bundle scores produced identical individual and paired classification and identical steering dose indices on A and B. Positive scalar calibration cancels under RMS normalization. The sign-only B comparator achieved 99.4% individual and 99.4% paired accuracy. The conventional local-plane comparator achieved 99.2% individual and 100% paired accuracy. These results do not establish a unique predictive advantage for the resolvent over conventional local geometry.

> **Target-selection boundary.** Across 42 multi-tuple distractor pairs, blind equal averaging achieved 61.9% individual accuracy and 100% paired assignment. Explicitly addressing the changing tuple achieved 100% on both endpoints. The addressed result uses supplied target information and does not demonstrate autonomous target discovery.

> **Oracle and routing boundary.** The locked `ring_v2_stem_2` screen recorded `complete=false`. Strict neutral-centered bilateral screening passed 3/8 Qwen slots and 7/8 OLMo-2 slots, with positive antisymmetric separation in all 8/8 slots in both models. G4 passed its primary steering gate. The secondary dynamic-over-constant contrast was negative on Qwen and positive on OLMo-2. No universal dynamic-routing advantage is established.

> **Chiral boundary.** G5 is a molecular generalization result with Holm-adjusted p=0.0469132332. Separately embedded partners shared the stereo-independent seed schedule. Exact mirrors were evaluated separately. Chiral language steering remains diagnostic following the 4/6 Qwen and 0/6 OLMo-2 bilateral oracle results and 0/4 reversed-view results in both models.

---

### 6. Custody & SHA-256 Receipts

| Artifact | Verified SHA-256 |
|---|---|
| `experiments/molecular_3d_reconstructed/ring3d_inputs.sha256` (`23/23` OK) | `d93998879d5cbb01400e1fe982d957786ddf8151bd9a790bcf1c804c6c7f668b` |
| `experiments/molecular_3d_reconstructed/ring3d_amendment_sources.json` | `3629a61c75bb783b2071dd1cfc11272e0a9370396469635f2f24af108c51ea69` |
| `results/molecular_3d_reconstructed/ring3d01/dev_shards_excl_v2.json.gz` | `a2d9b716395225368fcb661d77b173e4c0169391ad73c2578cc5c636fd99b48c` |
| `results/molecular_3d_reconstructed/ring3d01/cohort_lock.json` | `3ade843a4d4d9fa6eabda5fa20ddc64e1e4a2f744cdc70aa53d1d59d5a74a9b1` |
| `results/molecular_3d_reconstructed/ring3d01/cohort_bundle.npz` (local, gitignored `*.npz`) | `e6521e044dc3a66ef940b6adf366c8f5e2621844251f946eedcbc0e5e82d0bd3` |
| `results/molecular_3d_reconstructed/ring3d01/raw/gpu_meta.json` | `65b565d931f8b95755e006c2a6fd34f4d87e4c5304c704b8a5ce8409a83b985d` |
| `results/molecular_3d_reconstructed/ring3d01/raw/raw_gpu_qwen.npz` (local, gitignored `*.npz`) | `0e10655680d97f2215ab85c85649acd8aa902b461acb6652baa29bc4f517fa05` |
| `results/molecular_3d_reconstructed/ring3d01/raw/raw_gpu_olmo2.npz` (local, gitignored `*.npz`) | `4a7fc88b70c3ad99d7d71f5601519ae4205783860390a8775b8dcbe5ff7bc74c` |
| `results/molecular_3d_reconstructed/ring3d01/summary.json` | `a55f8b929574ecd4e9163878d604c9330978feacf9eebae4d00fe03f466f7daa` |
| `results/molecular_3d_reconstructed/ring3d01/comparison.html` | `cd38d9dc4971cee7b53b9aae19f9f95bdf7440f3bbac5f218e5c76cf0e2f392f` |
| `results/molecular_3d_reconstructed/ring3d01/receipts.sha256` (`11/11` OK) | `0b209f55a1b568e66c7025d1a6fd71b0386f7784788823eb475089f46d001c03` |
