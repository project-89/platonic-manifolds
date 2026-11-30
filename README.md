# Platonic Manifolds (`project-89/platonic-manifolds`)

**Zero-neural-network spectral-nematic representation geometry, rigid Platonic alignment, and $E(3)$-invariant physical domain manifolds.**

> **Core Ethos:** *No hype, all physics, math, and geometry.* Pretrained neural models trained by backpropagation converge onto a shared relational subspace (up to orthogonal rotation) because gradient descent approximates a pre-existing convex spherical equilibrium of the underlying coupling operator. Here we provide the reusable pure-math **`zero_nn`** library, plug-in physical domain encoders (starting with fail-closed world graphs and $E(3)$-invariant 3D molecular electron density), reproducible benchmarks, focused preprints, and verbatim independent Claude Opus adversarial audits.

---

## 2-Second CPU Quickstart (`pip install -e .`, NumPy + SciPy Only)

```bash
pip install -e .
python papers/01_zero_nn_platonic_manifold/reproduce.py
pytest -q
```

Verify in `< 2 s` on any laptop CPU:
- **InfoNCE ≡ Nematic Lohe algebraic identity** (`|err| ≤ 2.2e-16`; Lean 4 verified in `project-89/Foundation`).
- **Sub-millisecond zero-anchor-drift online insertion** (`0.02 ms` Nyström / `0.60 ms` Frozen-Bath Lohe, `0.0` anchor drift, `cos = 0.9998` global basin uniqueness).
- **Strictly causal prefix nematic anti-collapse** (`0.0e+00` future leakage in FP64/FP32; `6.9% → 90.8%` zero-NN depth-16 MQAR).
- **Rigid orthogonal Procrustes $R \in O(d)$ recovery** (`cos > 0.999999`).

---

## Reusable `zero_nn` Library API

Designed to be imported cleanly by sibling repos (`project-89/lohecore`, `project-89/coherence-compression`, `project-89/Foundation`) and external researchers:

```python
from zero_nn import (
    build_sym_knn_coupling,
    solve_nematic_lohe,
    solve_burg_logdet_lohe,
    adiabatic_burg_step,
    insert_online_burg_lohe,
    solve_tikhonov_resolvent,
    solve_tikhonov_heat_kernel,
    solve_directed_bipartite_product_sphere,
    water_filling_diagnostics,
    solve_nystrom,
    insert_online_nystrom,
    insert_online_frozen_bath,
    causal_prefix_nematic_force,
    causal_sherman_morrison_resolvent_force,
    causal_sherman_morrison_rollout,
    solve_coherence_capital_lohe,
    insert_online_coherence_capital,
    solve_sparse_coherence_capital,
    solve_sparse_directed_coherence_capital,
    insert_online_sparse_directed_coherence_capital,
    embed_sentence_coherence_capital,
    fit_procrustes_orthogonal,
    fit_abelian_torus_u1,
    fit_commuting_signed_orthogonal,
    fit_trigram_gauge_operators,
    transport_sentence_bidirectional_gauge,
    relax_spherical_nematic_batch,
    fold_sequence_with_r_super,
    build_centered_semantic_atlas,
    rollout_causal_semantic_base,
    compute_exact_train_4gram_discounts,
    fit_mkn3_eval_tables,
    fit_mkn4_eval_tables,
    build_exact_mkn_prob_batch,
    score_gibbs_fiber_bundle_cpu64,
    LivingPlatonicManifold,
    select_max_surprise_subset,
    ratio_margin_score,
    fit_rigid_procrustes,
    verify_infonce_nematic_identity,
)
```

Optional domain extras: `pip install -e ".[chem]"` (`RDKit`, `scikit-learn`), `.[dft]` (`PySCF`), `.[llm]` (`torch`, `transformers`).

---

## Research Papers Inside This Program (`papers/`)

| Paper | Folder | Evidence Tier | Headline Result |
|---|---|---|---|
| **Paper 0 — *The Platonic Rotation*** | [`papers/00_platonic_rotation/`](papers/00_platonic_rotation/README.md) | `MEASURED` | Constructive orthogonal rotation aligns `gemini-embedding-001` ↔ `text-embedding-3-large` at **`99.3%` held-out top-1** across 10 domains (`D* ≈ 109`, 7 embedders, Platonic Centroid Score). |
| **Paper 1 — *The Analytical Shape of Shared Representations* (`v2.1.0`, Zero-NN Static Core)** | [`papers/01_zero_nn_platonic_manifold/`](papers/01_zero_nn_platonic_manifold/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `MEASURED (Opus + Fable R4 PASS)` | Tight `~5,620`-word pure-geometry core (`0.02 s` CPU reproducer, 3 figures, zero chemistry): InfoNCE 2nd-order `≡` Nematic Lohe (`|err| ≤ 2.2e-16`), Spectral Lohe–Nyström–Fiedler unification & full-rank cures, 5-LLM Pareto plateau (`66.55%–68.61%`), live 5-LLM fail-closed `E6 v4` steering (`24.61%` vs `2.92%`, `5/5` LLMs), `E7b` $O(d)$ symmetry breaking, and §6 Transformer geometry implications. |
| **Paper 2 — *Do $E(3)$-Invariant 3D Spectra Beat 2D Graphs on Novel Scaffolds?*** | [`papers/02_3d_molecular_resonance/`](papers/02_3d_molecular_resonance/PAPER_DRAFT.md) | `MEASURED (Opus 5.5 + Fable 5.2 Audited E7c + R3D v1.1 + v2 + v3 + v3.2)` | Pure 2D graphs steer 5 live LLMs (`E7c`: `34.68%` vs. `2.03%`, `p ≤ 0.0002`). Scaled `R3D v1.1` (`N = 1,011`, `27` classes, `469` clusters, `20 × 5` CV, DFT `4/5` gates `r = 0.966–0.999`): `4/10` Holm PASS (`H2a/b/c`, `H7`); `H6`/`H8` fusion lift not supported. Pre-registered **`R3D v2`** (`MolecularFieldGeometry.lean`, `50` Lean thms): `2/8` Holm PASS (`V2-H2` `+8.01 pp` paired with adverse `3D < 2D` `-4.85 pp`; `V2-H8` calibrated live 5-LLM steering `+0.9954` vs on-manifold cross-class null, `5/5` LLMs Holm-5 sig, donor-specific not 3D-specific). Pre-registered **`R3D v3`** (`PREREGISTRATION_R3D_v3.md`, `DarbouxEnsembleGeometry.lean` `41` Lean thms, expanded `N = 597` ChEMBL `SINGLE PROTEIN` cohort + Cohort A Tiers 1–3, Fable 5.2 audited): **`2/7` Holm PASS** — confirming standalone 3D still trails 2D graphs (`-4.55` / `-11.19 pp`) and matched 2D pharmacophores (`V3-H2..H6` FAIL), while isolating (1) an **Aggregation × Pose-Family PSD–Localization Trade-off** on single targets, and (2) **regularized `diag = 0` Diffusion Nyström (`D=192`) beating rank-saturated Nematic Lohe (`PR_train = 28.8`) by `+7.08 to +7.99 pp`** (`V3-H7` `p_holm7 ≤ 0.0007`), resolved by full-rank Burg/Resolvent & Coherence Capital cures (`R3D v3.2`). |
| **Paper 3 — *Dynamics on the Platonic Sphere* (`v1.0.2`, Living-World & Causal Physics)** | [`papers/03_living_platonic_dynamics/`](papers/03_living_platonic_dynamics/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `EXPLORATORY (Fable R3 PASS)` | Tight `4,806`-word dynamics paper (`0.05 s` CPU reproducer, 3 figures): `CausalBurgShermanMorrison.lean` (`19` Lean thms), frozen-bath zero-ODE online insertion behind frozen $R_0$ (`+7.55 pp`, `p_holm9 ≤ 0.0009`, `0.156 ms/item`, `0.0` drift vs `fresh_eigh` `2.22%` crash), causal Huber-Nematic tangent duality & honest speed law, and `LivingPlatonicManifold` zero-NN D-optimal active anchor selection beating all 4 baselines at `N=128` across **5/5 LLMs** (`p_holm20 ≤ 0.0032`, Spearman `ρ = 0.9597` with log-det volume). |
| **Paper 4 — *The 50,257-Token Coherence Capital Atlas & Analytical Procrustes Gauge Transport* (`v1.0.1`, Zero-NN Language Geometry)** | [`papers/04_coherence_capital_gauge_atlas/`](papers/04_coherence_capital_gauge_atlas/MANUSCRIPT.md) | `PROVEN (Lean 4)` + `MEASURED (Fable 5.2 + Opus 5.5 + Neon Xhigh Audited)` | Unifies `CONV-011..014` (`0.07 s` CPU reproducer auditing all 6 invariants + `7/7` frozen receipts, 4 publication figures): literal $C_p = I_\phi \cdot \mathrm{PR}^p$ scale invariance (`0.00 pp` over $10^6\times$), `50,257`-word Jordan–Wielandt English atlas (`95.40%` Top-10 held-out `GPT-2 wte`), standalone zero-count Fiber-Bundle (`Base ⊕ O(128) Fiber`) + relaxation (`614.41 -> 518.43 -> 504.24` PPL), exact full-50K canonical Gibbs hybrids beating exact Chen–Goodman `MKN-3` (`99.47 -> 85.82` PPL, `20/0/0`, `p_holm12 = 2.29e-05`) and non-standard `4-gram→MKN-3` (`85.65 -> 76.51` PPL, `20/0/0`; `-5.63` PPL on `20/0/0` vs. post-hoc Opus R1 true recursive `MKN-4` `82.14`), DOF-matched non-commutativity closure within token-tied linear recurrences (`100.0%` vs `50.0%` Adam commuting oracles), and honest English role-swap & polarity-reflection boundaries. |

---

## Formal Lean 4 Verification (`project-89/Foundation`)

All mathematical theorems underlying `zero_nn` are machine-checked in Lean 4 (`0 sorry`, `#print axioms ⊆ [propext, Classical.choice, Quot.sound]`) in **`project-89/Foundation`** (**`2,561` unified `GenViews`-verified nodes on `main @ eb7ee333a`**, `PROGRAM CHECK PASS`), including `PlatonicProcrustes.lean`, `CouplingLaplacianPlatonic.lean`, `ZeroNNFrontierTheorems.lean` (`26` thms), `SpectralLoheNystromDuality.lean` (`38` thms, Fable 5.2 2-round PASS), `CausalBurgShermanMorrison.lean` (`19` thms, 3-round Fable 5.2 PASS), **`CoherenceCapitalPlatonicLohe.lean` (`19` thms, `2 .rooted` + `17 .mathematics`, 2-round Fable 5.2 `--effort xhigh` PASS: literal $C_p = I_\phi \cdot \mathrm{PR}^p \equiv$ self-tuning scale-invariant Nematic Lohe, exact `p = 1/2` Diffusion Nyström fixed point, `SU(2)` `MotherSpine` lifting, Sherman–Morrison thermodynamic ledger, sub-Fiedler `NPD = 0` collapse, and $S^{D-1}$ spawn/differentiation)**, `IsotropySNRTradeoffLaws.lean` (`5` thms), `ScaleInvariantActiveProbingLaws.lean` (`11` thms), `MolecularFieldGeometry.lean` (`50` thms), and `DarbouxEnsembleGeometry.lean` (`41` thms).

- **Full `50,257`-Token WikiText-103 Fiber-Bundle Hybrid LM & Compositional Algebra Closure (`CONV-014`, `zero_nn v0.5.0`, `43/43` `pytest` PASS; Track A Opus 5.5 R2 `PASS: 0 P0 / 0 P1`, Track B Fable 5.2 R2 `PASS: 0 P0 / 0 P1`, Paper 4 Opus 5.5 R2 `PASS: 0 P0 / 0 P1`, plus Dual-Model Neon Xhigh + Opus 5.5 Post-Commit Audit P1-1/P1-2 closed):**
  - **Track A (`results/FINDINGS_FIBER_BUNDLE_50K_LM_2026-11-30.md`, `12/12` pre-registered Holm-12 PASS across `60` test articles / `20` disjoint chunks, `277,498` transitions, `0.0e+00` causality, `<= 2.22e-16` float64 norm err):** Standalone pure-continuous zero-count Fiber-Bundle (`Base_contractive ⊕ Fiber_O(128)`) cuts perplexity from `614.41` to **`518.43` PPL** (`H1: -95.98`, `20/0/0`) and **`504.24` PPL** (`H3: -14.19`, split `-5.29` renorm/re-$\beta$ + `-8.90` relaxation); canonical Gibbs coupling (`tau = 1.0`, zero token-ID cache) beats exact Chen–Goodman `MKN-3` **`99.47 -> 85.82` PPL** (`H5: -13.65`, `20/0/0`, `p_holm12 = 2.29e-05`; `98.1%` PPL / `98.0%` overall NLL from centered base + significant `-0.26` PPL `H8` syntax lift & `-0.14/-0.16` `H10/H11` vs Abelian/Ridge; Opus R1 verified first-occurrence gain `+0.100` > repeat `+0.091` nats on chunk 0) and beats order-4 **`76.51` PPL** vs non-standard `4-gram→MKN-3` `85.65` (`H12: -9.14`, `20/0/0`) and vs post-hoc Opus R1 true recursive Chen–Goodman `MKN-4` `82.14` (`-5.63` PPL, `20/0/0`).
  - **Track B (`results/FINDINGS_TRACK_B_COMPOSITIONAL_2026-11-30.md`, Fable 5.2 R2 `PASS: 0 P0 / 0 P1` + Dual-Model P1-1 closed):** Addresses `R2-P1-1` within token-tied linear recurrences (`B1`: `6/6` Holm-6 PASS `20/0/0`, closed-form Procrustes **`100.0%`** vs omniscient Adam commuting oracles locked at exact **`50.0%`**); `B2-(ii)` intrinsic zero-LLM role-binding on real 50K embeddings (`5/6` Tier-2 Holm-6 PASS, `30.0%` [`2.4×` `12.5%` chance] vs `10.0%–12.5%` zero-shot D2 where all 4 comparators sit at/below chance; post-hoc `apply_r_super=False` ablation confirms `+10.83 pp` D2 from `R_t2_locked`); `B2-(i)` honest hero null + exploratory matched 512D `cc_fiber_bundle_base_plus_identity` (`79.0%` G12 / `83.0%` Q14 Role-100 SR); and `B3` exact `4.326e-16` double-negation involution (`det=-1`), `1/8` polar selectivity PASS, `3/8` token-deletion scope (`R=I`), and `4/8` honest cross-domain antonym null (`7.36%` top-1 SV).
- **Organ 4 Analytical Orthogonal Procrustes Gauge Transport & Associative `R_super` Folding on the 50,257-Token Atlas (`results/FINDINGS_ORGAN4_PROCRUSTES_50K_2026-11-29.md`, `zero_nn v0.4.2`, Fable 5.2 Round-3 `PASS: 0 P0 / 0 P1`):** Instantiates Wave 12 Lean 4 Theorems 4–6 (`ChiralStrategyAndGaugeComposition.lean`) with zero neural networks across four pillars: (1) on fresh unseen seeds (`42711..42730`) of a controlled synthetic multi-clause grammar (unseen nouns `20..31`), true `R_super`-applied associative NPD folding reaches **`99.65%` outer polarity, `99.90%` inner SRC/ORC roles, and `75.92%` joint-all exact accuracy** at unseen Depth 2/3 (`+49.45 pp` polarity / `+36.23 pp` joint-all over `npd_span_deletion_with_z_super`, `20/0/0`, `p_holm6=1.14e-05`; `-1.73 pp` outer-role trade-off `2/1/17`, `p_holm6=6.60e-04`; `+71.28 pp` fair single-vector `outer_joint` over `flat_unfolded_gauge`; candidly scoping the fixed-heuristic-basis `abelian_commuting_signed` `12.35%` inner gap against Fable R2's `93.43%` gradient-optimized commuting witness); (2) on full `50,257`-token WikiText-103 (`60` real articles → `20` strictly article-disjoint chunks, `277,498` transitions, `val`-locked lag-2 $\rho=0$ single-operator transport), `procrustes_O128_gauge` hits **`PPL = 614.41`** beating all 9 continuous comparators (`20/0`, `p_holm10=1.907e-05`, `-76.61` to `-118.27` PPL vs all 4 Ridge variants, `-89.04` vs $SO(2)^{64}$, `-140.79` vs `val`-tuned identity) and backtracking spherical nematic relaxation lowers it further (`-17.37` PPL, `20/0`) to **`PPL = 597.04`** (vs exact 50K symbolic count references `185.94` KN-bigram / `107.86` trigram); (3) on `33` post-1202 articles (`400` sentences), `cc_identity_recurrent` wins broad retrieval (`93.75%` G12 Top-10 / `97.00%` Q14 Top-1) while `cc_procrustes_gauge` (`80.50%` G12 / `82.00%` Q14) preserves the LOO shift-removed forward-vs-reversed order signal (tying identity `79.5%`/`80.0%` while significantly beating Abelian, Permuted, and Ridge by `10.0–25.8 pp`, `p_holm7 <= 0.0060`); and (4) `160` hand-constructed English compositional probes (`0/0` punctuation-normalized overlap) yield an honest Holm-10 null on role-swaps (`57%` G12 / `59%` Q14 canonical per-stratum SR) and negative polarity inversion across all Zero-NN and frozen LLM references.
- **Full `50,257`-Word English Manifold & Zero-NN Sentence Benchmark (`results/FINDINGS_COHERENCE_CAPITAL_50K_WIKITEXT_2026-11-29.md`, `zero_nn v0.4.1`, Fable 5.2 R2 `PASS: 0 P0 / 0 P1`, `0/1,004` non-timing diffs on independent full re-run):** Starting from random sphere noise with zero neural network, zero SVD, zero QR, and zero $\gamma$, alternating Jordan–Wielandt Coherence Capital (`solve_sparse_directed_coherence_capital`, `80` steps) reaches **`72.20%` Top-1 / `95.40%` Top-10** (`p=1.0`, zero-parameter $C = I_\phi \cdot \mathrm{PR}$) on `2,000` held-out `GPT-2` `wte` words (`+2.15 pp` Top-10 `p_holm10=0.0050` & `+3.05 pp` Top-1 `p_holm10=0.0360` over randomized `G2_pmi_svd`; within `-0.90 pp` of randomized `G3_dir_svd`; `CC_sym_p0.5` matches oracle scale-matched fixed-$\gamma$ Lohe at `+1.00 pp` Top-10 `p_holm10=0.2024`). Inductive zero-drift insertion (`1.52 ms/word`, `0.0/0.0` drift invariant) hits `81.60%` Top-1 / `99.40%` Top-10 (`-4.60 pp` Top-1 behind SVD fold-in without SVD). On `400` fresh untouched WikiText-103 holdout sentences (`blocks 1001..1202`), spherical-pooled `cc_jw05__mean` (`0.03 ms/sent`) reaches **`99.50%` GPT-2 L6 / `77.50%` GPT-2 L12 / `98.75%` Qwen2.5-1.5B L14** Top-10 (`+34.83 pp` vs random `p_holm8=0.0040`, tied with `dir_svd__mean` at `-0.25 pp`, `p_holm8=1.0000`), and M8 UV rotary phase (`cc_jw05__ordered_uv_unif`, `0.92 ms/sent`) lifts leave-one-out centred 2×2 forward-vs-reversed order accuracy to **`83.50% / 71.50% / 75.25%`** with zero retrieval drop (`+0.25 pp`, `p_holm8=1.0000`), while candidly documenting the `27×–36×` smaller role-swap separation and inert sentence-level bath.
- **Crown Jewel Empirical Validation (`results/FINDINGS_COHERENCE_CAPITAL_LOHE_2026-11-29.md`, `zero_nn v0.4.0`, Fable 5.2 R2 `PASS: 0 P0 / 0 P1`, `0/1,342` non-timing diffs):** Certified monotone `CapitalLegal` ascent (`solve_coherence_capital_lohe`) maintains **`0.00 pp` drift across a $10^6\times$ scale swing** (`max|ΔZ| = 6.99e-15`, while fixed-$\gamma$ collapses to `4.74%–5.52%`), self-discovers `γ = 44.86 ≈ γ_Nys = 45.39` at `p = 0.5` (`68.87%` test Top-10 on 5 LLMs, zero `eigh`), and takes **`#1` point estimate (`41.32%`)** at canonical zero-parameter `p = 1.0` (`C = I_φ · PR`) on cross-domain `R3D v3.2` Cohort B (`+8.60 pp` over `lohe_g10`, `+2.60 pp` over `nys_t05`, `p_holm ≤ 0.0120`, `100/100` monotone legal folds).
- **Exploratory `R3D v3.2` Spectral Duality Validation (`results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md`):** On `20 × 5` strict novel-scaffold folds across both Cohort B (`N=597`, `28` targets) and Cohort A Tier 1 (`N=1,011`, `27` ATC-2 classes), scale-invariant zero-eigendecomposition **Burg Log-Det Lohe** (`solve_burg_logdet_lohe`, `PR = 188.9 / 188.4`, `0.00e+00` inductive drift) lifts fixed-$\gamma=10$ Lohe by **`+9.93 pp` (`45.86%`)** on Cohort B and **`+7.95 pp` (`33.99%`)** on Cohort A (`p_holm42 = 0.0042` on both), matching its exact closed-form Graph Laplacian Resolvent optimum (`45.87%` B / `33.41%` A) to `0.01 pp` on Cohort B.
- **Living Manifold & Dynamics Suite (`results/FINDINGS_OVERNIGHT_SPECTRAL_DYNAMICS_2026-11-29.md`, `results/FINDINGS_LIVING_MANIFOLD_ENGINE_2026-11-29.md`, Fable 5.2 `PASS: 0 P0 / 0 P1`):** Full-rank 5-family plateau (`66.55%–68.61%`), frozen-bath zero-ODE resolvent insertion (`+7.55 pp`, `p_holm9 ≤ 0.0009`, `0.156 ms/item`, `0.0` drift), `LivingPlatonicManifold` D-optimal active anchor selection beating all 4 baselines at `N=128` across 5/5 LLMs (`p_holm20 ≤ 0.0032`, Spearman `ρ = 0.9597` at `N=64`), and honest causal speed & static OOD boundaries.

---

## Repository Structure

```text
platonic-manifolds/
├── zero_nn/                  # Core NumPy/SciPy library v0.5.0 (nematic_lohe, burg_resolvent, coherence_capital, sparse_coherence_capital, procrustes_gauge, fiber_bundle_lm, living_manifold, nystrom, causal_nematic, procrustes)
├── domains/                  # Plug-in zero-NN physical domain encoders
│   └── chemistry_3d_r3d/     # R3D v0: exact Waasmaier-Kirfel Debye + pH 7.4 Lebedev ESP + PySCF DFT check
├── papers/
│   ├── 00_platonic_rotation/
│   ├── 01_zero_nn_platonic_manifold/       # Paper 1 v2.1.0 (Static Zero-NN Core + 5-LLM Steering + Transformer Theory)
│   ├── 02_3d_molecular_resonance/          # Paper 2 (2D/3D Molecular Resonance & R3D)
│   ├── 03_living_platonic_dynamics/        # Paper 3 v1.0.2 (Living-World dK/dt!=0, Causal SM & Active Anchors)
│   └── 04_coherence_capital_gauge_atlas/   # Paper 4 v1.0.1 (50K Coherence Capital Atlas, Procrustes Gauge & Fiber-Bundle Hybrid LM)
├── results/                  # Compact verified JSON benchmark summaries (Pareto, online, causal, Living Manifold, Coherence Capital, 50K WikiText + Sentences, Organ 4 Procrustes Gauge, Fiber-Bundle 50K LM & Track B, R3D, DFT)
├── audits/                   # Verbatim independent Claude Opus & Fable 5.2 pre-run & post-run audits
└── tests/                    # Fast CPU CI invariant & hygiene tests (43/43 pytest PASS)
```

---

## Licensing & Attribution

- **Code (`zero_nn/`, `domains/`, `tests/`, scripts):** `Apache-2.0` (`LICENSE`)
- **Papers, figures, benchmark summaries & verbatim audits:** `CC-BY-4.0`
- **ChEMBL Attribution (for `E7c` / `R3D` drug cohort):** Data from the ChEMBL Database — https://chembl.gitbook.io/chembl-interface-documentation/about.

---

## Coherence Lattice Ecosystem

| Repository | Focus | License |
|---|---|---|
| **`project-89/coherence-lattice`** | Thin front-door meta-repo, `PROGRAM_MAP.md`, `.gitmodules`, stewardship | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/Foundation`** | Lean 4 formal math spine (**`2,561` unified nodes**, `0 sorry`) + `Living Mind` organisms | `Apache-2.0` / `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/platonic-manifolds`** *(this repo)* | Zero-NN representation geometry, `zero_nn` library, Platonic Rotation, 2D/3D molecular resonance | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/coherence-compression`** | Transformer & Video-DiT anatomy, `M7+M8` virtual-memory KV folding, `Gate 18` portable memory | `Apache-2.0` / `CC-BY-4.0` |
| **`project-89/llama.cpp-fold`** | Experimental C++/Metal GGUF runtime fork (`Fold-KV`) | `MIT` |
| **`project-89/geometry-of-consciousness`** | Falsifiable consciousness measurement framework & interactive web edition | `CC-BY-4.0` / `AGPL-3.0-only` |
| **`project-89/lohecore`** *(staging)* | Next-gen native product-fiber geometric sequence architecture | `AGPL-3.0-only` + Commercial Dual License |
