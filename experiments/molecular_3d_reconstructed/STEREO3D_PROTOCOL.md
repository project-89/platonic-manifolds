# M3D-22 (`stereo3d01`) — Preregistration Protocol: 3D Spectral Geometry, Zero-Drift Burg Coherence Capital & Causal Frame-Transport Steering

- **Study ID:** `M3D-22` (`stereo3d01`)
- **Evidence Tier:** `HYPOTHESIS` (empirical outcomes ceiling: `PRELIMINARY / EXPLORATORY`; `PROVEN (Lean 4)` applies strictly to the `9/9` closed-form theorems in `lean/Stereo3DSpectral.lean`)
- **Formal Companion:** `experiments/molecular_3d_reconstructed/lean/Stereo3DSpectral.lean` (`0 sorry`, `0` warnings under `-DwarningAsError=true`, standard axioms `[propext, Classical.choice, Quot.sound]` only; SHA-256 `444f0d58a43b0c6eace340c26bef6e55021ab4bfa5bc28ca60c54e0b1ecd0b75`)
- **Input & Source Manifests:** `experiments/molecular_3d_reconstructed/stereo3d_sources.json` (`fa2113e2ce88c432f63982ffc21513822a402fc1428b384783c1b4887b389e81`) and `experiments/molecular_3d_reconstructed/stereo3d_inputs.sha256` (`22f7487a54af7b2357c5ec7aaea7f0b90a742c761d56cd6999ed451ce9257770`)
- **Stage-1 Co-Design:** Independent Astra Stage-1 Co-Design (`PROCEED WITH CORRECTIONS`; all 8 sections integrated below prior to locking Commit 1)
- **Frozen Recipients (Matched 75% Depth, BF16, `sdpa`, Exact `batch_size = 60`):**
  1. `Qwen/Qwen2.5-7B` (`d149729398750b98c0af14eb82c78cfe92750796`, 28 layers, `d = 3584`, `cut21`)
  2. `allenai/OLMo-2-1124-7B` (`7df9a82518afdecae4e8c026b27adccc8c1f0032`, 32 layers, `d = 4096`, `cut24`)

---

## 1. Central Scientific Hypothesis & Nested 3D Symmetry Hierarchy

Moving beyond 2D positional isomers (`M2D-L14`–`L17`), we test whether **pure intrinsic 3D spectral molecular geometry combined with full-rank Burg Log-Det Coherence Capital** (zero neural networks, zero text, zero stereobond lookup, zero stereo flags during feature extraction) can causally steer unfamiliar full-sentence descriptions of 3D spatial arrangement across two independent 7B language-model families on **2D-identical stereoisomer pairs**, generalize **wording-blind** via norm-preserving parallel frame transport, and transfer **zero-recalibration across chemical motifs** from acyclic `C=C` alkenes (`Cohort A`) to saturated `cis`/`trans` rings (`Cohort B`).

The experiment exploits an exact algebraic hierarchy of nested symmetry groups (formalized in `lean/Stereo3DSpectral.lean` Families 1–2):
$$\text{2D Bond-Graph Isomorphism (`Blind\_2D`)} \;\supsetneq\; \text{3D } E(3)\text{ Isometry (`R3D`, `Spec3D`, `Shape3D`)} \;\supsetneq\; \text{3D } SE(3)\text{ Proper Motion (`Chiral3D`)}$$

- On **Cohort A** (`cis`/`trans` alkenes) and **Cohort B** (`cis`/`trans` saturated rings): every stereo-blind 2D graph feature (`Blind_2D`, `desc_15d`) is **identically zero in pair difference** (`0.0` exact null).
- On **Cohort C** (`R`/`S` chiral enantiomers, dedicated secondary evidence ledger): on exact mirror-reflected conformers, BOTH `Blind_2D` AND all $E(3)$-invariant 3D distance/Laplacian features have **exact `0.0` pair difference**, isolating the $SE(3)$-only **2D-Burg-Resolvent $\times$ 3D-Clifford Grade-3 Chiral Pseudoscalar**.

---

## 2. Untouched PubChem Shards, Complete Exclusions & Split Architecture

### 2.1 Complete Historical Exclusion Universe
Rebuild the complete historical exclusion set programmatically from every tracked manifest in `stereo3d_inputs.sha256`, covering:
- `M2D-L1..L9` historical keys and scaffolds (`results/molecular_2d_minimal_pairs/`, `results/molecular_2d_positions/`),
- `M2D-L16` (`results/molecular_2d_cross_generalization/fresh_pairs.json`, `1,800` molecules),
- `M3D-01..M3D-21` (including `cavity01` D1, D2, D3 raw and standardized-parent connectivity keys),
- Development feasibility shards `shard_001.parquet`–`shard_003.parquet` and `shard_043.parquet` (excluded by shard partition plus explicit key exclusion of any development molecules).

### 2.2 Untouched Data Source & Deterministic Mining Policy
- **Source:** Pinned `hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC` (`d4240af10be3a99139ae33e240afcd1807dcb52d`), scanning strictly untouched shards **`shard_044.parquet` through `shard_093.parquet`** in exact numeric order (`50` shards; exact LFS SHA-256 digests locked in `stereo3d_sources.json`).
- **Deterministic stopping rule (outcome-blind):** Scan shards `044..093` sequentially, verifying each shard's SHA-256 against `stereo3d_sources.json`, collecting all eligible stereo-stripped 2D connectivity groups until all candidate pools reach their target + 50% buffer (`>= 800` Alkene E/Z pairs, `>= 300` Ring cis/trans pairs, `>= 700` Chiral R/S pairs, `>= 3,600` unlabeled anchor candidates) OR all `50` shards are scanned. Log exact scanned shard list and SHA-256s in `lock.json`.

### 2.3 Connectivity- & Structural-Component-Disjoint Split Definition
Explicitly labeled **connectivity- and structural-component-disjoint transfer** (not universal Murcko disjointness, since acyclic alkenes share empty Murcko scaffolds and simple rings share single bare ring cores; shared monocyclic cores are reported explicitly):
1. Exact stereo-stripped connectivity (`InChIKey-14` + canonical stereo-stripped SMILES) and standardized-parent disjointness across all splits and against the complete exclusion universe.
2. Exact nonempty multiring (`>= 2` rings) Murcko scaffold disjointness across all splits and exclusions.
3. Structural connected components using stereo-blind `ECFP4` Tanimoto `>= 0.40` (keeping every stereoisomer partner, duplicate record, and connected component inside a single split). Verify component counts and absence of giant-component collapse before locking Commit 2.
4. **Target-motif isolation:** Saturated monocyclic `cis`/`trans` target-ring scaffolds (Cohort B eligibility class) are strictly excluded from Cohort A's unlabeled anchor bath and Cohort A's calibration split so `A -> B` tests genuine unseen-motif transfer.

### 2.4 Cohort Eligibility & Locked Allocations
- **Cohort A (`Alkene cis/trans`, Primary `E(3)` Track):** Single fragment, `6 <= heavy_atoms <= 24`, neutral organic (`C, H, N, O, F, P, S, Cl, Br, I`), zero chiral centers (`FindMolChiralCenters(includeUnassigned=True) == []`), exactly one stereogenic acyclic `CH=CH` double bond (`STEREOE`/`STEREOZ`, both carbons `Z=6` with `TotalNumHs == 1`, zero other double bonds with stereo potential). Both `E` (`trans`, `y = +1`) and `Z` (`cis`, `y = -1`) must co-occur as real PubChem records.
  - **Unlabeled Anchor Bath (`N_anchor = 2,400`):** Individually sampled real stereochemically specified acyclic `CH=CH` alkenes (`1,200 E` + `1,200 Z`, distinct structural components from Cal/Test, zero Cohort B ring motifs).
  - **Calibration (`N_cal_A = 200` real co-occurring pairs, `180–240` valid window)** and **Held-Out Test (`N_test_A = 300` real co-occurring pairs; deterministic SHA-256 priority order `"M3D-22/A/"`)**.
- **Cohort B (`Ring cis/trans`, Zero-Recalibration Cross-Motif Transfer):** Single fragment, `7 <= heavy_atoms <= 24`, neutral organic, zero double-bond stereo, exactly 2 chiral centers (`R`/`S`) lying on the same non-aromatic 5- or 6-membered ring, neither center bridgehead (`NumAtomRings == 1`), both centers `Z=6` with `TotalNumHs == 1` and exactly one exocyclic heavy neighbor.
  - **Independent relative configuration ground truth:** Compute relative configuration (`cis` vs `trans`) independently from the two tetrahedral parities under a consistent cyclic ring atom ordering, and cross-check against the 3D Cremer–Pople mean-plane normal projection $f_i = \hat{n} \cdot (r_{\mathrm{sub},i} - r_{\mathrm{ring},i}) / \|r_{\mathrm{sub},i} - r_{\mathrm{ring},i}\|$ (`cis` iff $f_1 f_2 > 0$, `trans` iff $f_1 f_2 < 0$). Require `min(|f_1|, |f_2|) >= 0.15`, `100%` sign agreement across all `4` converged conformers, and `100%` agreement with tetrahedral parity; log exact attrition counts.
  - **Allocation:** `N_cal_B = 0` (strictly zero ring calibration!), `N_test_B = 180` real co-occurring pairs, stratified across the 5 feasible `(ring_size ∈ {5, 6}) × (ring_distance ∈ {1-2, 1-3, 1-4})` cells as available (note: symmetric 1,4-cyclohexanes without ordinary CIP stereocenters are naturally excluded by the two-CIP-center criterion).
- **Cohort C (`Chiral R/S`, Dedicated Secondary Evidence Ledger):** Single fragment, `6 <= heavy_atoms <= 22`, neutral organic, zero double-bond stereo, exactly 1 chiral center (`R` = `+1`, `S` = `-1`), both real co-occurring PubChem records.
  - **Allocation:** `N_anchor_C = 1,200` real chiral anchors, `N_cal_C = 180` real co-occurring pairs, `N_test_C = 240` real co-occurring pairs.
  - **Dual conformer evaluation:** Evaluated on (1) **exact mirror-reflected conformers** (choosing the source member independently of CIP label via SHA-256 hash of connectivity, reflecting `(x, y, z) -> (-x, y, z)` for exact bit-identical squared distances!), AND (2) **independent `ETKDGv3` + `MMFF94` conformers** (empirical conformer-noise robustness).

---

## 3. Conformer Policy & Intrinsic 3D Spectral / Clifford Channels

### 3.1 Stereo-Flag-Blind Feature Extraction From Stereochemically Conditioned Coordinates
RDKit `2025.9.1` explicitly receives SMILES stereochemistry during `ETKDGv3` + `MMFF94` conformer generation; **feature extraction itself receives ONLY 3D coordinates, atomic numbers, and stereo-stripped bond orders (zero stereo flags, zero stereobond lookup, zero CIP calls)**.
- **Primary conformer protocol (Cohorts A, B, and C-independent):** Explicit H's, `K_conf = 4` converged `MMFF94` conformers per molecule (`maxIts = 300`, `max_attempts = 12` per conformer), deterministic stereo-independent seeds `seed_{ik} = H(connectivity_i, k, "M3D-22/conf/v1")`, matched atom ordering across partners, post-optimization stereochemistry revalidation (`MolToSmiles` + `AssignStereochemistryFrom3D`), pair-level exclusion on any failure (complete rejection log archived), and arithmetic averaging of conformer features (zero selection for favorable separation).
- **Independent-seed robustness subset:** Separate independently seeded 4-conformer replicate on the first `60` test pairs of Cohort A (random partner seed order independent of `E`/`Z` label).

### 3.2 Five Pure-Physics Feature Channels
All features are standardized strictly using anchor-bath mean and std (zero calibration or test leakage):
1. **`Blind_2D` (Element-Agnostic 2D Control):** Stereo-stripped `AtomPair` (`2048` bits) + `TopologicalTorsion` (`2048` bits) + 2D shortest-path histograms (`12` all-pair + `12` heteroatom-to-all) + 2D graph-Laplacian $L_{2D}^+$ effective-resistance & distance moments (`16` dims). Exact `0.0` pair difference on ALL 3 cohorts.
2. **`R3D_EffRes` ($E(3)$-Invariant 3D Spatial Laplacian Resistance):** For $\sigma \in \{2.0, 3.5, 6.0\}\text{ \AA}$, $W_{ij}(\sigma) = \exp(-d_{ij}^2 / (2\sigma^2))$ ($i \neq j$), $L_{3D}(\sigma) = \operatorname{diag}(W\mathbf{1}) - W$, $R^{(3D)}_{ij} = (L_{3D}^+)_{ii} + (L_{3D}^+)_{jj} - 2(L_{3D}^+)_{ij}$: global moments (mean, std, q25, q75, max) + intrinsic 2D-bond-shell moments (`d_2D = 2, 3, 4, >=5`: mean, min, max, std).
3. **`Spec3D_BurgHeat` ($E(3)$-Invariant 3D Burg Resolvent, Heat Kernel & Debye Spectrum):** For $\sigma \in \{2.0, 3.5, 6.0\}\text{ \AA}$, 3D Burg resolvent $G_{\mathrm{res}}^{(3D)} = ((\lambda_{\max}(W) + 1) I - W)^{-1}$ (trace/n, shell means/maxes at `d_2D = 3, 4, >=5`), 3D heat kernel $\exp(-\beta L_{3D})$ traces ($\beta \in \{0.2, 0.5, 1.5\}$), Fiedler gap $\lambda_2(L_{3D})$, mean eigenvalue, plus 16-bin Debye scattering profile $S(q)$ ($q \in [0.5, 8.0]\text{ \AA}^{-1}$).
4. **`Shape3D_Fold` ($E(3)$-Invariant Global Shape & Intrinsic 2D-Shell Folding):** Principal inertia eigenvalues ($R_g$, principal ratios, asphericity, acylindricity) + intrinsic 2D-shell 3D Euclidean distance moments (`d_2D = 3, 4, >=5`: mean, min, max, std, contraction ratios $d_{3D}/d_{2D}$).
5. **`Chiral3D_Clifford` ($SE(3)$-Invariant, Reflection-Odd Pseudoscalar):** On H-included stereo-stripped bond-order matrix $A_{\mathrm{bond}}$ and nuclear charges $Z$, compute exact 2D-bond Burg resolvent potentials $\phi(\tau) = (\tau I - A_{\mathrm{bond}})^{-1} Z$ at $\tau = \lambda_{\max}(A_{\mathrm{bond}}) + \tau_{\mathrm{shift}}$ for $\tau_{\mathrm{shift}} \in \{8.0, 16.0, 30.0, 60.0\}$ (plus $Z^2$-weighted nuclear charge variant at $\tau_{\mathrm{shift}} \in \{16.0, 30.0\}$). Sum signed `cliffordChiral4(phi[nbrs], u_unit[nbrs])` (`sign(x) * log1p(|x| * s)` at scales `s ∈ {1e4, 1e6}` + raw sign-sum) over all 4-coordinate atoms. Strictly signed throughout!

---

## 4. Spectral Coherence Capital Embeddings, Living Richness & Binary Calibration

### 4.1 Inter-Molecular Spectral Arms (Zero Anchor Drift)
For any normalized positive-definite anchor similarity matrix $K_A \in \mathbb{R}^{N_A \times N_A}$ (symmetric RBF / Tanimoto kernel with unit diagonal, using common mean-square channel normalization across arms):
1. **`burg_resolvent_even3` (PRIMARY geometry-to-language arm for `G1–G5`):** Equal-weight reflection-even 3D kernel $K_{3D} = \frac{1}{3}(K_{\text{R3D}} + K_{\text{Spec3D}} + K_{\text{Shape3D}})$. Exact full-rank Burg anchor Gram $G_A = \alpha(\tau I - K_A)^{-1}$ ($\alpha = 3.0$, solving $\sum_j \alpha / (\tau - \lambda_j) = N_A$ on the full anchor spectrum, factored as $G_A = X X^\top$ with $X \in \mathbb{R}^{N_A \times N_A}$), plus **exact derived conditional zero-drift Burg insertion** (`Stereo3DSpectral.lean` Thm 3.1):
   $$a = k^\top G_A k, \qquad t = \frac{2}{\alpha + \sqrt{\alpha^2 + 4a}}, \qquad z_q = t X^\top k, \qquad 1 - \|z_q\|^2 = \alpha t > 0.$$
   Only the shared anchor-span coordinates $z_q$ enter downstream prediction (never the private residual $\sqrt{\alpha t}$).
2. **`cc_phalf_even3`:** Exact positive-spectral $p = 1/2$ Coherence Capital fixed-point Gram $G_{1/2} = (N_A / \operatorname{Tr}(K_+)) K_+$ (`CoherenceCapitalPlatonicLohe.lean` Thm 1.5) + zero-drift Nyström insertion, plus finite-width (`D = 256`) spherical optimizer diagnostic.
3. **`static_eigh_even3`:** End-to-end static ($dK/dt = 0$) top-`D` (`D = 256`) eigenvectors of normalized $K_{3D}$ + zero-CLR insertion.
4. **`living_richness_all5` (PRIMARY living arm for `G6`, calibration-driven adaptation):** Starts uniform ($p_c = 1/5$) across ALL 5 channels (`Blind_2D`, `R3D_EffRes`, `Spec3D_BurgHeat`, `Shape3D_Fold`, `Chiral3D_Clifford`) and ascends **grouped deleted-component PRESS + sample-scaled Burg channel richness**:
   $$\mathcal{E}(p) = -\frac{1}{2}\operatorname{PRESS}_{\mathrm{group}}(p) + \frac{1}{N_{\mathrm{cal,groups}}}\sum_{c=1}^{5}\log(5 p_c), \qquad \dot{p}_c = M_c (g_c - \bar{g}), \qquad M_c = \frac{I_1(5p_c)}{I_0(5p_c)},$$
   at fixed ridge stiffness ($\lambda = 0.05$), certified by step-doubling refinement (`dx_inf <= 1e-4`, `dE <= 1e-7`, simplex conservation `<= 1e-12`, strictly interior `p_c > 0`, Theorems 4.1–4.2!). Compared against `static_unif_all5`, `static_unif_even3`, `static_gamma_matched`, `shadow_initial_gradient`, `living_shuffled_cal`, and direct ridge.

### 4.2 Balanced Midpoint-Penalized Binary Estimator & Required Simple Controls
For calibration pairs $(z_{i,+}, z_{i,-})$ (`y = +1` trans/R, `y = -1` cis/S), define half-differences $d_i = (z_{i,+} - z_{i,-})/2$, midpoints $m_i = (z_{i,+} + z_{i,-})/2$, and calibration mean $\mu = \frac{1}{n}\sum_i m_i$. Fit:
$$w = \arg\min_{w} \frac{1}{n}\sum_{i=1}^{n}\Big[(w^\top d_i - 1)^2 + (w^\top(m_i - \mu))^2\Big] + \lambda\|w\|^2, \qquad \lambda = 0.05.$$
For an independently inserted query $z_q$ (**NEVER centering against its test partner, test cohort, or test score distribution!**):
$$s_q = w^\top(z_q - \mu), \qquad a_q = \operatorname{clip}\!\left(\frac{s_q}{c},\; -2,\; 2\right),$$
where $c > 0$ is the calibration-only, grouped out-of-fold RMS scale of $s_i$ (returning `a_q = 0` if calibration signal is identically zero).
- **Required matched controls (all scored identically on the 257-level grid):** `sign_only` (`sign(s_q)`), `Rg_only`, `R3_shell3_only`, `local_angle_ceiling` (stereo-flag-blind projected heavy-substituent dihedral cosine across the unique eligible `CH=CH` bond), `blind_2d_topo`, `desc_15d`, negated mapping (`-a_q`, causal reversal), within-pair query exchange (sanity diagnostic), and **`9,999` calibration-pair Rademacher sign-flip permutations** (one shared sign vector per draw across every atlas entry, template, and recipient!).

---

## 5. Prompts, Deconfounded 2 × 2 Wording-Blind Transport & 257-Level Dose Grid

### 5.1 Locked Dual-Tokenizer-Verified Prompts (`0` BPE Drift, Exact Matched Lengths on Both Qwen2.5-7B & OLMo-2-7B)
- **Alkene neutral / familiar (`pb_len = 22`; familiar `len = 32`, single differing token `[23]`):**
  - Neutral: `"A disubstituted alkene has a rigid carbon-carbon double bond.\nRelative 3D arrangement:"`
  - Familiar: `"A disubstituted alkene has a rigid carbon-carbon double bond with its two substituents in the {cis|trans} configuration.\nRelative 3D arrangement:"`
  - Immediate-branch `K=0` sets (`k0_1..k0_3`, branch `0`) & 8 unfamiliar full-sentence sets (`s1..s8`, branch `[6, 9, 12, 13, 6, 14, 9, 0]`, zero `"cis"/"trans"/"E"/"Z"` words).
- **8 Strictly Disjoint Generic 3D-Alkene Atlas Clauses (`97` post-colon tokens, `0` 2-gram / `0` 3-gram overlap with ALL test continuations, `0` spatial answer words):** Locked verbatim in `stereo3d_prompts.py`.
- **Cross-Motif Shared-Plane Stem (`Block 3`, Gate `G5`, `pb_len = 19`; familiar `len = 23`, single differing token `[15]`):**
  - Neutral: `"Compare the directions of the two marked attachments relative to the reference plane.\nTheir spatial relationship is:"`
  - Familiar (calibrated STRICTLY on Cohort A alkenes — ZERO Cohort B rings!): `"Compare the directions of the two marked attachments relative to the reference plane in the {cis|trans} arrangement.\nTheir spatial relationship is:"`
  - 4 shared unfamiliar continuations (`sh1..sh4`, branch `[0, 11, 7, 0]`) + 4 secondary motif-specific ring continuations (`rg1..rg4`, neutral `"A saturated carbon ring carries two substituents.\nRelative to the ring plane:"`, `pb_len = 16`, branch `[0, 12, 8, 0]`).
- **Secondary Chiral `R`/`S` Stem (`Cohort C`, `pb_len = 41`; familiar `len = 46`, single differing token `[15]`):**
  - Convention-explicit prompt (Astra §4): `"A tetrahedral stereocenter has four distinct substituents numbered in conventional stereochemical priority order. Viewing down the bond to the fourth substituent, the path from first through second to third runs:"` (`ch1..ch4`: clockwise / counterclockwise / right-handed / left-handed).

### 5.2 Norm-Preserving Transport & Deconfounded 2 × 2 Routing Factorial
For every valid atlas entry $m$, $d_m = (h_{\mathrm{fam},+}^{(m)} - h_{\mathrm{fam},-}^{(m)}) / 2$, $r_m = \|d_m\|_2 > 10^{-4}$, $v_m = d_m / r_m$ (canonical sign `trans - cis`). Let $r_*$ be the calibration-only mean valid post-colon radius.
- For neutral unpatched causal hidden state $h_t$, $w_m(t) = \mathrm{softmax}_m(10\,\tilde{h}_t^\top \tilde{k}_m)$, $u_t = \sum_m w_m(t) v_m$.
- **Cancellation safeguard:** If $\|u_t\|_2 < 0.25$, fall back to the highest-weight valid atlas direction and increment `fallback_count`; if fallback exceeds `5%` of eligible positions, mark the norm-preserving routing interpretation `INVALID`. Apply the same threshold to the constant mean direction.
- **Injection:** $\Delta h_t(x_q) = 0.75\, a_q\, r_*\, u_t / \|u_t\|_2$.
- **2 × 2 Factorial:**
  - `const_post` vs **`dyn_post`** (strictly `t >= colon + 1`, colon excluded from BOTH atlas support and intervention positions — primary wording-blind arms for `G3` and `G4`!).
  - `const_with_colon` vs `dyn_with_colon` (identical colon intervention at `t = colon`, varying only post-colon routing).
- **Continuation-leakage guard:** Archive separately (1) full-sentence prior-subtracted `full_mean_lp`, (2) **first divergent-token prior-subtracted log-odds**, and (3) **shared-prefix-only steering** (switched off after divergence!).

### 5.3 Exact 257-Level Signed Dose Grid (`batch_size = 60`)
All binary molecular arms enter each fixed `(model, prompt, continuation, intervention)` exclusively through the quantized signed dose $a_q \in \{-2, -127/64, \dots, 0, \dots, +2\}$ (`257` levels, step `1/64`, max rounding error `1/128`, padded to `5 × 60 = 300` rows with `43` duplicate-row parity checks verifying `max_tile_copy_spread == 0.0`). Evaluating the exact dose-response curve $F_{m,j}(a)$ once per `(model, continuation, intervention)` allows exact scoring of EVERY molecular arm, control, reversal, and all **`9,999` calibration-pair permutations** on both `Qwen2.5-7B` and `OLMo-2-1124-7B` inside a single clean Colab G4 session with exact `0.0` GPU preflight parity!

---

## 6. Preregistered Confirmatory Gates (`G1–G6`, Holm-6 at $\alpha = 0.05$) & Kill Conditions

All tests are one-sided against stated margins using `9,999` matched structural-component bootstrap / permutation replicates (plus-one correction), combined within each gate by the maximum component $p$-value, then Holm-adjusted across the `6` primary gates at familywise $\alpha = 0.05$. Breadth is an additional deterministic requirement.

| Gate | Claim | Primary Arm & Cohort | Required Conditions (ALL must hold for PASS) |
|---|---|---|---|
| **G1** | 3D molecular geometry generalizes | `burg_resolvent_even3` on Cohort A held-out (`N_test_A`) | Mol individual acc `> 0.55`, paired assignment `> 0.65`, calibration-correspondence permutation `p <= 0.05` (beats `9,999` sign-flip shuffles); `Blind_2D` exact `0.0` diff |
| **G2** | Immediate & branch-aligned 3D steering replicates | `burg_resolvent_even3` on Cohort A (`k0_1..3` & `s1..8` branch-aligned), **both** Qwen & OLMo-2 | Both recipients, both modes: `I > 0.55`, `A > 0.60`, reversal gain `(live - neg) > 0.10`, branch breadth `>= 5/8` sets (`I > 0.55` & `neg < 0.45`) |
| **G3** | Wording-blind 3D full-sentence steering replicates | `burg_resolvent_even3`, `dyn_post` (`t >= colon+1`) on Cohort A (`s1..8`, `full_mean_lp`), **both** Qwen & OLMo-2 | Both recipients: `I > 0.55`, `A > 0.60`, reversal gain `> 0.10`, breadth `>= 5/8` sets, AND **positive first-divergent-token effect** (`> 0`) |
| **G4** | Dynamic routing beats constant post-colon norm-matched mean | `dyn_post - const_post` (`t >= colon+1`) on Cohort A (`s1..8`, `full_mean_lp`), **both** Qwen & OLMo-2 | Both recipients: matched `dyn_post - const_post` individual gain `> 0.02` (`2.0 pp`) |
| **G5** | **Centerpiece:** Zero-recalibration cross-motif transfer (`A -> B`) | Alkene-fitted `burg_resolvent_even3` directly on Cohort B saturated rings (`sh1..sh4`, shared neutral stem), **both** Qwen & OLMo-2 | Both recipients: `I > 0.55`, `A > 0.60`, reversal gain `> 0.10` (with zero Cohort B calibration/refitting) |
| **G6** | Living richness-regularized channel allocation beats static comparators | `living_richness_all5` on Cohort A held-out molecular MSE | Strictly lower held-out Cohort A molecular MSE than `static_unif_all5`, `static_gamma_matched`, and `shadow_initial_gradient`, with `100%` trajectory certification (`dx_inf <= 1e-4`, `dE <= 1e-7`) |

- **Dedicated Secondary Ledgers (Non-Gating Exploratory / Mechanistic Controls):**
  - `Rg_only`, `sign_only`, `R3_shell3_only`, `local_angle_ceiling`, `cc_phalf_even3`, `static_eigh_even3`, `static_unif_even3`, `direct_ridge_all5`, `with_colon` routing factorial, shared-prefix-only steering, motif-specific ring prose (`rg1..rg4`), Cohort B living-specialization check, and independent-seed 60-pair conformer sensitivity. (If `Rg_only` or `sign_only` matches the primary arm, explicitly withhold claims of necessary spectral sophistication or continuous magnitude transmission.)
  - **Cohort C (`Chiral R/S`):** Exact reflection parity (`|f_E3(mirror) - f_E3| == 0`, `chi(mirror) == -chi`), CIP agreement, independent-conformer robustness, and convention-explicit clockwise/counterclockwise steering (`Chiral3D_Clifford` vs `Blind_2D` and `E3_only` controls).

### Hard Invalidation Conditions (Invalidate Affected Claim Only)
1. Any connectivity, standardized-parent, multiring Murcko, or structural-component crossing violating the locked split or complete exclusion universe.
2. Nonzero `Blind_2D` pair difference (`> 1e-12`) on Cohort A, B, or C, or failure of exact mirror parity (`> 1e-12`) / pseudoscalar oddness on Cohort C reflected pairs.
3. Any test-dependent centering, score scaling, anchor drift (`> 0.0`), or outcome-driven exclusion.
4. Inadequate rank for any fixed-width comparator, cancellation fallback `> 5%` on `dyn_post`/`const_post`, or uncertified/nonconserving living trajectory.
5. Failed GPU `0.0` preflight parity, nonzero duplicate-row tile spread (`> 1e-6`), or incorrect causal token indexing.
