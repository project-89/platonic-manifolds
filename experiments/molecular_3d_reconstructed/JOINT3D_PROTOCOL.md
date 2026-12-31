# M3D-27 (`joint3d01`) — Preregistered Confirmatory Study Protocol

- **Study ID:** `M3D-27 / joint3d01`
- **Epistemic Tier:** `HYPOTHESIS` (locked prior to GPU execution; promoted to `MEASURED (Audited)` only after Commit-3 post-run audit & bit-exact `--verify`)
- **Stage-1 Co-Design:** [`JOINT3D_STAGE1_CODESIGN.md`](JOINT3D_STAGE1_CODESIGN.md) (`codex / gpt-6.3-astra`, `xhigh`, verbatim normalized record)
- **Lean 4 Companion (`0 sorry`, `-DwarningAsError=true`, standard axioms only):**
  - [`lean/Joint3DClosure.lean`](lean/Joint3DClosure.lean) — 11 machine-checked theorems covering:
    1. Regular-simplex affine barycentric interpolation (`regular_simplex_affine_interpolation`, `regular_simplex_affine_unique`, `regular_simplex_affine_perm_equivariant`, `regular_simplex_centered_tare_average`).
    2. Symmetric Löwdin orthogonalization (`lowdin_orthonormal`, `lowdin_column_permutation_equivariant`, `lowdin_distortion_bound`: $\|Q - V\|_2 \le \rho / (1 + \sqrt{1 - \rho})$ for $\|G - I\|_2 \le \rho < 1$).
    3. Switched-ridge multi-channel interference (`switched_ridge_interference_exact`, `switched_ridge_symmetry_zero_interference`, `switched_ridge_mse_improvement_exact`, `switched_ridge_mse_strict_improvement_iff`).
  - Reuses [`lean/Tare3DClosure.lean`](lean/Tare3DClosure.lean) (`switched_clr_phase_ascent`, `switched_clr_positive_floor`, `directional_drive_melting_bound`).
- **Standing Philosophy:** Zero neural networks, zero backpropagation, zero LLM weight training in all physical substrates. Calibration labels supply an external supervisory drive for closed-form ridge readouts and living coupling updates (`dK/dt != 0`); that information budget is disclosed explicitly everywhere.

---

## 1. Confirmatory Family — Holm-4 at Familywise $\alpha = 0.05$

Four independent scientific tracks are adjudicated under one familywise Holm-Bonferroni correction ($\alpha = 0.05$), with Intersection-Union Testing (IUT) inside each gate ($p_{J_k} = \max$ of required constituent one-sided $p$-values; any failed deterministic requirement or unavailable mandatory endpoint sets $p_{J_k} = 1.0$):

| Gate | Confirmatory Claim | Required Population |
|---|---|---|
| **J1** | Independent single-axis calibrations support accurate, selective 8-way joint 2D+3D molecular communication on unseen real 3D saturated rings | Both `Qwen2.5-7B-Instruct` (cut 21) & `OLMo-2-7B-Instruct` (cut 24) |
| **J2** | The original locked equilateral 2D tare `(0.5625, -0.1875)` at `alpha = 0.75` replicates 3-class (`ortho/meta/para`) free generation on strictly fresh unseen benzene scaffolds | `OLMo-2-7B-Instruct` (cut 24) |
| **J3** | Exact affine barycentric 2D calibration recovers Qwen's missing third class (`meta`) and improves 3-class free generation over untared affine & equally screened equilateral calibration | `Qwen2.5-7B-Instruct` (cut 21) |
| **J4** | Continuous interfering multi-channel Living `CliffordCLR` switching (`dK/dt != 0`) passes mechanism checks (`J4a`), lowers held-out CPU MSE (`J4b`), and improves downstream 8-way joint communication (`J4c`) over matched frozen controls | Both switched phases (`Phase 2: chem`, `Phase 3: stereo`) & both 7B recipients |

### Prespecified Archived Reconnaissance Boundaries (Not Re-Swept)
- **Frontier 1 (13B/14B `T4` literal CIP `R/S` viewpoint reversal):** Archived as honest scale-boundary negative (`0/6` bilateral on both `Qwen2.5-14B-Instruct` and `OLMo-2-13B-Instruct`; receipt `results/molecular_3d_reconstructed/frontiers_probe/frontiers_receipt.json`, SHA-256 `f7ea4a1cd358e6b21aacad9b782f3149d737b7ef36620ae5c6a13d8c2a2d5768`).
- **Frontier 3 (digit-free 3-level 3D ring puckering):** Archived as honest 1D lexical-step boundary (binary 2-tier steps on `puck_direct_1`, zero clean 3-tier monotonic ladder on either 7B model).

---

## 2. Track A — Real 2D+3D Joint Compositional Steering & Subspace Geometry (`J1`)

### 2.1 Cohort & Complete Historical Exclusion Universe
- **Exclusion Universe (`joint3d_exclusions.py`):** Union of all `M2D-L1..L20` keys/scaffolds, dev shards `001..003` & `043` (4M rows), all `M3D-01..M3D-26` splits (including `M3D-22` superseded R1–R3 & `M3D-25` R1), AND all 900 pairs of `M2D-L16 / L19A / frontier_probe` (`fresh_pairs.json`). Enforces global `ik14`, `std_ik14`, nonempty multiring Murcko scaffold (`mr != ""`), and stereo-blind `ECFP4 < 0.40` against all `40,648` historical reference molecules AND pairwise across every Track A calibration & evaluation molecule (`max cal-vs-test = 0.3913`, `within-test = 0.3455`, `within-cal = 0.3623`); Track A and Track B share zero `ik14` or Murcko scaffolds.
- **Reference Trait Definitions (locked prior to mining):**
  - **Polarity (`P`):** TPSA $\le 40\;\text{Å}^2$ (`-1`) vs TPSA $\ge 55\;\text{Å}^2$ (`+1`); intermediate `(40, 55)` excluded. Treated strictly as a **polar surface area proxy** (LogP logged separately, never conflated with measured solubility).
  - **Ring Core Composition (`C`):** All-carbon unique addressed saturated 5/6-membered ring (`-1`) vs N/O heteroatom inside addressed ring (`+1`; S/P rings excluded).
  - **3D Ring Stereochemistry (`S`):** `cis` (`-1`) vs `trans` (`+1`), unique stereo-addressed saturated 5/6-membered ring with no competing stereo tuples.
- **Singleton Calibration + Paired Evaluation (Eliminating Stereo-Blind Pair Cancellation):**
  - **Calibration (`A_cal`):** 16 independently scaffolded **singleton** molecules per `P × C × S` cell (`128` total; outcome-blind fallback `12/cell = 96`), choosing at most ONE stereoisomer per flat connectivity so stereo-blind 2D kernels (`K_pol`, `K_chem`) genuinely interfere with `y_stereo` (`K_wrong y_stereo != 0`, breaking the complete-pair cancellation proven in `switched_ridge_symmetry_zero_interference`).
  - **Evaluation (`A_test`):** 24 independently scaffolded `cis/trans` pairs per `P × C` cell (`96` pairs = `192` molecules; fallback `18/cell = 72` pairs = `144` mols), stratified round-robin across `(ring_size, ring_dist, heavy_band)` with 4 independently seeded converged ETKDGv3+MMFF94 conformers per molecule.

### 2.2 Strictly Neutral Single-Axis Calibration, Subspace Geometry & Scoring
- **Calibration (`joint3d_prompts.py`):** Four independent single-axis post-header atlases (`pol`, `chem`, `ring3d`, `chiral3d`; `tau = 10.0`, `gamma_max = 4.0`, header weight exact `0.0`). All `pol` and `chem` continuation clauses are strictly pole-neutral; `verify_joint3d_prompts()` programmatically verifies that both held-out paraphrase families (`fam_a`, `fam_b`) contain zero forbidden calibration keywords and zero 3-gram overlap with the generic calibration continuation clauses (note: the positive chemistry instruction prompt shares the descriptor phrase `"nitrogen or oxygen"` with the held-out chemistry clauses; all Commit-1a prompts remain locked verbatim).
- **Subspace Geometry (Recorded Pre-Orthogonalization):** Rank-1 mean-direction principal angles, rank-3 local contrast SVD principal angles, held-out per-token Gram eigenvalues & cosines over unmodified candidate histories, and matched isotropic random-direction reference distributions (`1,000` seeded draws).
- **Primary Transport:** Order-invariant symmetric Löwdin orthogonalization $Q = V_n (V_n^\top V_n)^{-1/2}$ followed by column-norm restoration and clause-routing gates (`stack_cr_ortho`, fixed gain `alpha = 0.75`, eigenvalue floor `1e-6` activations logged). Evaluated across balanced primary + exact reverse clause orders per scaffold on `fam_a` and `fam_b`.
- **Primary Score:** Length-normalized steering-induced log-likelihood shift $s_c(u) = \overline{\log p_u(c)} - \overline{\log p_0(c)}$ (raw likelihood winners archived alongside).

### 2.3 J1 Adjudication Criteria (Required in BOTH Recipients)
All metrics aggregated at the **scaffold-component** level (averaging stereo partners and primary+reverse orders within each scaffold):
1. Synthetic 8-way joint accuracy (`stack_cr_ortho`, 12 templates) $\ge 85\%$ (deterministic from Commit-1a).
2. Real exact-eight accuracy $> 65\%$ (one-sided Bernoulli-KL).
3. Real pair both-correct $> 50\%$ (one-sided Bernoulli-KL).
4. Each real marginal trait accuracy (`P`, `C`, `S`) $> 75\%$ (one-sided Bernoulli-KL).
5. Real-molecule $3 \times 3$ surgical single-dial flip matrix $M_{ij} = \Pr[\hat y_j(u^{\mathrm{flip}\,i}) \ne \hat y_j(u)]$ satisfies $\min_i M_{ii} \ge 0.75$ and $\max_{i \ne j} M_{ij} \le 0.10$ (deterministic; continuous marginal score shifts & counterfactual accuracy reported alongside).
6. Significant paired superiority over all 4 physical GPU molecule-reassignment replay runs (stratified within balanced clause-order strata; exact discordant-component binomial + enforced exact GPU replay equivalence `replay_equiv_max_err <= 1e-4`) AND 9,999-permutation within-clause-order pair reassignment test.
7. Strictly positive real joint accuracy advantage over the unpatched constant-answer baseline in every one of the 6 clause-order strata (both combined primary+reverse component strata and exact primary-order slices; deterministic).

### 2.4 Optional 3D Vector-Tare Structured Free-Gen Feasibility Screen
Run strictly molecule-blind in Commit-1a across 27 centers `{-0.5, 0, +0.5}^3` at `alpha = 0.85` on structured 3-field prompt `joint3d_fg_0`. Qualifies iff `8/8` unambiguous corners pass at `0.85`, `0.75`, and `0.95`; otherwise records `UNAVAILABLE`.

---

## 3. Track B — 2D Simplex Vector Prompt Taring (`J2` & `J3`)

- **Fresh Cohort:** 270 calibration pairs + 180 evaluation pairs across 9 cells (`{F, Cl, Br} × {ortho-meta, ortho-para, meta-para}`), 100% disjoint from all historical L1..L20 panels (including all 900 `fresh_pairs.json` L16 pairs) and all Track A scaffolds, with `ECFP4 < 0.40` against historical reference.
- **Pure-Physics 2D Readout:** Preserves the exact fourth-root `K_topo_ring_spectral` kernel with exact historical RBF denominator $\exp(-d^2 / s)$ (`molecular_2d_compositional_atlas/prepare.py:589`, `probe_2d3d_prep.py:59`), top-128 calibration spectral extension, paired-difference ridge `lambda = 0.05`, and unit-circle normalization for bit-exact replication; records conventional single-square-root kernel as a separate CPU diagnostic. Primary doses (`B_test__u_live`, `B_test__u_partner_exchange`) and all Track A/C dose arrays are 100% test-label-free; `doses_bundle.npz` also carries the contrast-conditioned secondary replication diagnostic `B_test__u_cal_swap` (never used in J2 or J3 adjudication).
- **Two Exact Maps on Identical Keys & Routing:**
  - Equilateral Procrustes PCA: $F_m^{\mathrm{eq}} = r_m B_m$.
  - Affine Barycentric Interpolation: $F_m^{\mathrm{aff}} = \frac{2}{3} H_m^\top Y$ ($F_m^{\mathrm{aff}} Y^\top = H_m^\top$ identically).
  - Plus same-history displacement-norm-matched affine (`affine_norm_matched`) distinguishing directional shape correction from larger displacement norm.
- **Commit-1a Deterministic Selection:** Merged `[-2,+2]^2` + `[-1.5,+1.5]^2` grids (`alpha = 0.75`, `||t||_inf <= 1.1875`), top-8 triple-point candidates evaluated at center + 4 perturbations `±0.0625 e_i` (15/15 exact matches required to qualify; smallest `||t||_2`, lexicographic ties; best-hit non-qualified fallback recorded solely as a disclosed comparator if equilateral fails qualification).
- **J2 (OLMo-2 Exact Replication):** Preserves locked historical tare `(0.5625, -0.1875)` at `alpha = 0.75`. Requires `exact3 > 85%`, `both_correct > 75%`, each class recall `> 75%`, paired superiority over `untared 0.75`, `untared 1.00`, `tare_only`, and **literal partner exchange**, reversed `both_correct > 75%` under literal partner exchange, 9,999-permutation within-halogen significance, and `0` tile/unpatched/row-reversal mismatches.
- **J3 (Qwen Affine Rescue):** Requires Commit-1a affine qualification, `exact3 > 75%`, `meta` recall `> 65%`, `both_correct > 60%`, paired superiority over `untared affine`, equally screened `equilateral`, and literal partner exchange, 9,999-permutation within-halogen significance, and `0` tile/unpatched/row-reversal mismatches.

---

## 4. Track C — Interfering Sequential Living `CliffordCLR` Switching (`J4`)

- **Pure-Physics Channel Kernels (Zero RDKit TPSA/LogP/desc_15d, Zero Stereo Flags):**
  - `K_pol`: 6D bond-order graph Laplacian polarization $\phi_P$ (`q = (I+L)^{-1} L \chi`, heat-kernel energies at $t = 1/4, 1$), calibration-standardized median-bandwidth RBF.
  - `K_chem`: 4D addressed-ring Laplacian $\phi_C$ (`z_i = Z_i / 6`, heat-kernel energies), calibration-standardized median-bandwidth RBF (transparent elementary ring-atom inventory ceiling reported alongside).
  - `K_stereo`: 4-conformer `NormalBundle_Resolvent`, linear kernel $K_S = s s^\top / \mathrm{RMS}_{\mathrm{cal}}(s)^2$.
- **Living Law (`dK/dt != 0`):** Fixed ridge `lambda = 0.05` across ALL arms, grouped deleted-component PRESS (`L`), phase-specific relative-floor predictive + richness capital `F = -0.5 log((L + 1e-4 L_ref)/L_ref) + (0.02/3) sum log x_a`, analytic drives `c_a = 3 dF/dx_a`, Bessel mobility `m_a = x_a I_1(x_a)/I_0(x_a)`, projected velocity `dx_a/dt = m_a (c_a - mu)`, exact midpoint ODE (`T = 128`, 256 nominal & 512 refined steps), exact state handoff across `Phase 1 (Polarity) -> Phase 2 (Ring-Chem) -> Phase 3 (3D Cis/Trans)`.
- **Mandatory Controls:** `static_uniform`, `prev_env_frozen`, `kta_static`, `shuffled_clr` (plasticity-isolated with true current calibration readout + full-shuffled diagnostic), `direct_single_channel`, `restarted_clr`, `shadow_initial_gradient`, plus final-state retention across all 3 targets. Common uniform-calibrated dose scale per trait across arms.
- **J4 Compound Gate (`J4a` + `J4b` + `J4c`):**
  - **J4a (Mechanism, both switched phases):** Positive amplitudes, budget error `< 1e-8`, refined state/capital diff `< 1e-2`, `delta_F > 0`, target weight rise `>= 0.05`, kernel motion `> 0.01`, calibration wrong-channel deletion RMS prediction change `>= 0.01`.
  - **J4b (CPU capability, both switched phases):** Strictly lower held-out component MSE AND significant exact one-sided component win test (`tol = 1e-12`) against `prev_env_frozen`, `static_uniform`, `kta_static`, and `shuffled_clr`.
  - **J4c (Downstream 8-way joint communication, both recipients):** Significant paired improvement in `fam_a` joint pair `both_correct` over `prev_env_frozen` and `static_uniform` (holding Phase-1 coordinate common to `living_clr` to isolate switching). If `J4b` passes while `J4c` ties/fails, report `J4b PASS, J4c FAIL, J4 compound FAIL`.

---

## 5. Sealed Commit-1a/1b Screen & Cohort Pins (Locked Prior to R1 Audit & Real-Molecule GPU Execution)

- **Execution Hardware (Matched Across Commit-1a and Commit-2):** Apple Silicon MPS (`arm64`, BF16, unified `BATCH_SIZE = 60` with exact causal prefix-KV caching; Google Colab `G4`/`L4` returned external HTTP 503 across repeated attempts).
- **Commit Pins:**
  - Commit-1a engine/screen commit: `89946fc5839aefca93ba4e948bbe6134c3f51417`
  - Commit-1b screen receipt commit: `9969d007b8e0e25c76777ad8bf13bcd93f69d1a5`
  - Complete file manifest: [`joint3d_sources.json`](joint3d_sources.json)
- **Screen Receipt SHA-256:**
  - `results/molecular_3d_reconstructed/joint3d01/joint3d_screen_receipt.json`: `5eb122fa24bd9ba8c4c172d132fc4ef1289060924225ba6c037d3cbc8a700448`
- **Commit-1a Preflight & Qualification Summary (Strictly Molecule-Blind, Preserved Without Retuning):**
  - `u = 0` self-parity at `BATCH_SIZE = 60`: `0.00e+00` on BOTH `Qwen2.5-7B` and `OLMo-2-7B`; 2D KV-cache vs uncached parity: `0/6` mismatches on BOTH models.
  - Note on `OLMo-2` preflight: `joint3d_screen_receipt.json` explicitly records `zero_parity_passed = false` on `OLMo-2` because the cross-width `B = 60` vs uncached `B = 1` check `full_b1_tail_lp_diff = 7.45e-03` exceeds the `1e-3` screen threshold (reflecting MPS BF16 GEMM-vs-GEMV tiling accumulation), while same-width `B = 60` zero-dose self-parity is `0.00e+00` and 2D KV-cache parity is `0/6` mismatches. Production scoring subtracts matched `B = 60` baselines from `B = 60` steered scores, avoiding any `B = 1` baseline offset.
  - **OLMo-2-7B:** `stack_cr_ortho` synthetic 8-way joint FC = `100.0%` (`96/96` across all 6 orders × `fam_a`/`fam_b`); Track B `gen_term_direct` qualified `15/15` on all 3 maps at `[0.75, 0.0]`; locked historical tare `(0.5625, -0.1875)` passed `3/3`; optional 3D tare = `UNAVAILABLE` (`3/8`).
  - **Qwen2.5-7B:** `stack_cr_ortho` synthetic 8-way joint FC = `38.5%` overall (`fam_a = 54.2%` with `pol = 95.8%`, `chem = 100.0%`, `ring3d = 58.3%`; `fam_b = 22.9%` with `ring3d = 89.6%`); Track B `gen_term_direct` affine barycentric map (`max_affine_interp_err = 2.83e-15`) still yielded `0/289` `meta` grid points (`QUAL = False`, `10/15` fallback `[0.1875, 0.0]`); optional 3D tare = `UNAVAILABLE` (`1/8`). Per preregistration (Astra Stage-1 Sec. 3.2 & 4.3), NO prompts, signs, or thresholds are altered post-screen: `J3` is already recorded as an honest molecule-blind `FAIL_UNQUALIFIED` (`p_J3 = 1.0`), and both models proceed unmodified to Commit-2 real-molecule evaluation to measure `J2`, `J4`, OLMo-2's full real-molecule Track A performance, and Qwen's full real-molecule diagnostics.
- **Sealed Cohort & Label-Free Dose Bundle SHA-256s (`results/molecular_3d_reconstructed/joint3d01/`):**
  - `cohort_bundle.npz`: `c494df3dd4a0fd7396eb7ed136851976c98f51685432981ebdcf40cf07b6f7fa`
  - `doses_bundle.npz` (restored historical RBF $\exp(-d^2/s)$ for Track B; Track A/C bit-exact to Commit-2a): `d4223766762de950c84c4e1c4870d0bf58e193522fc6b575a7f1e65cf044578c`
  - `doses_bundle_commit2a_superseded.npz` (preserved Commit-2a archive): `344fcbe201fb7b0bfa0bff675a0407ac40832350145b9a01d072c04c0fab00be`
  - `cohort_lock.json`: `cd4a1dbc54dcac4ee2d22a8c8c5a12b6bf9e7e7e2866cf6a0079c87ddc3ca41e`
