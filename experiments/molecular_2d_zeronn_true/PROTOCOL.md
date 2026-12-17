# M2D-L12 · True ZeroNN Language Geometry (Coherence Capital + Gauge + Fiber-Bundle) on 2D Positional Isomers

## Story Emerging from the Data (Pre-Registered Hypothesis)

Code inspection of `M2D-L4..L10` revealed that while the molecular manifold was
settled by our knob-free Coherence Capital law (`p = 1/2`), the language side
did **not** use Coherence Capital, directional speaking/listening fibers,
non-Abelian Procrustes gauge transport, Fiber-Bundle (`B ⊕ F`) decomposition, or
spherical nematic relaxation. Instead, it ran randomized SVD on a static 5-token
co-occurrence table followed by commutative bag-of-words word averaging.

Here we put our **actual pure-physics ZeroNN language manifold** (zero neural
networks, zero backpropagation, zero SGD, zero LLM weights) head-to-head against
that static SVD bag-of-words baseline on the exact same locked molecular and text
benchmarks — testing what changes when **both** manifolds obey Coherence Capital
physics and the language side preserves word order and live perturbation dynamics.

## Technical Details & Locked Protocol

**HYPOTHESIS · M2D-L12** · Locked prior to atlas settling or benchmark scoring.
All empirical results will be reported as **PRELIMINARY / EXPLORATORY**.
Strictly **zero neural networks, zero SGD, zero LLM weights/inference**.

### 1. Same-Physics Language Manifolds Built Without Neural Networks

* **Suite 1 — Locked `100M`-token Chemistry A & B draws (+ Broader Science A & B controls):**
  Exact same locked PMC corpora as `M2D-L6..L10` (`crosswidth_20261216/text/`,
  verified against locked manifest SHA-256 `f220c07b3ce0ef0588dcc95a6be32215be80909bb8b4e4cd5586e148b75f1667`).
  1. **Directed Jordan–Wielandt Coherence Capital (`CC_dirJW`, zero SVD, zero fixed-$\gamma$):**
     `zero_nn.sparse_coherence_capital.solve_sparse_directed_coherence_capital`
     (`p = 0.5`, `dim = 256` = `128D` speaking fiber $U_{\text{out}}$ + `128D`
     listening fiber $W_{\text{in}}$, `steps = 60`, `degree_norm = False`,
     verifying `monotone_legal = True`) on the directed window-5 shifted-PPMI
     coupling matrix (`shift_k = 5.0`).
  2. **Non-Abelian Orthogonal Procrustes Gauge Operators (`R_fwd, R_bwd in O(128)`):**
     `zero_nn.procrustes_gauge.fit_trigram_gauge_operators` (`K_op = 2,000` top
     frequency tokens, `min_count = 50`, `reg_lam_proc = 25.0`, explicit
     article-boundary sentinel `-1` so zero trigrams cross articles) fit for both
     forward (`U_out -> U_out`) and backward (`W_in -> W_in`) sentence transport,
     simultaneously producing matched `R_procrustes`, `R_abelian` ($SO(2)^{64}$),
     and `R_permuted` operator banks from identical sufficient statistics.
* **Suite 2 — Existing Locked `1B`-token Multi-Domain Coherence Capital Atlas:**
  `atlases/atlas_v2_1b_multidomain/atlas_manifold_v2.npz` (`z_cc_d512`, `p = 0.5`,
  `pr_jw = 173.85`, `monotone_legal = True`, `cc_cov_d512`, zero SVD) testing
  whether 10× broader non-biomedical text reduces *meta-analysis* polysemy.

### 2. Language Arms Compared Side-by-Side (GPT-2 Tokenizer Only for Segmentation)

1. `old_svd_bow` — Exact historical `L9/L10` static shifted-PMI SVD (4,096D) + SIF BOW
   replaying the locked `L4` pooled frequency weights (`20ab_{chemistry,general,physics}`)
   and locked `L9` reference support filter (`old_svd_bow_full_vocab` logged as a
   separate unrestricted diagnostic).
2. `cc_dirjw_sif` — True `CC_dirJW` (`0` SVD) + SIF pooling.
3. `cc_dirjw_frozen_bath` — True `CC_dirJW` + living frozen-bath Coherence Capital
   local energy relaxation (`mode="frozen_bath"`) using the exact active concatenated
   covariance `C_act = (Z_act^T Z_act) / N_act` (trace `= 1.0`, matching `1B` `cc_cov_d512`).
4. `cc_dirjw_ordered_uv` — True `CC_dirJW` + Tier-2 UV rotary positional phase
   (`mode="ordered_uv_phase"`).
5. `cc_dirjw_ordered_causal` — True `CC_dirJW` + Tier-2 strictly causal nematic
   Lohe rollout with directed $U_{\text{out}} \to W_{\text{in}}$ surprise weighting
   (`mode="ordered_causal"`).
6. `cc_procrustes_gauge_relax` — True `CC_dirJW` + bidirectional non-Abelian
   $O(128)$ Procrustes gauge transport (`alpha = 0.45`, Paper 4 locked default) +
   backtracking spherical nematic relaxation (`gamma_nem = 0.25`, `steps = 6`).
7. `cc_fiber_bundle` — Fiber-Bundle (`B ⊕ F`, `512D`) combining train-mean-centered
   Coherence Capital topic base $B$ with non-Abelian $O(128)$ Procrustes gauge
   syntax fiber $F$, alongside matched operator controls:
   `cc_fiber_bundle_abelian`, `cc_fiber_bundle_identity`, `cc_fiber_bundle_permuted`.
8. Baselines: `weighted_counts` (SIF one-hot counts) and `random_tokens` (16 seeds).

### 3. Five Pre-Registered Benchmarks (B1–B5) & Acceptance Gates

#### B1 · Breaking Figure 1's Bag-of-Words Wall (RAW Full Sentences, Zero Hand-Coded Roles)
* **B1a (Role-Swap Sanity):** Verify `"The cat chased the dog."` vs `"The dog chased the cat."`
  and `"The molecule contains fluorine and lacks chlorine."` vs reversed give exact
  `cos = 1.0` for BOW (`old_svd_bow`, `cc_dirjw_sif`) and strictly `< 1.0` for all
  order-sensitive ZeroNN arms (`ordered_uv`, `ordered_causal`, `procrustes_gauge_relax`,
  `fiber_bundle`).
* **B1b (Held-Out `L8` 768 Positional-Isomer Pairs — Raw Full Sentences):**
  Fit Procrustes strictly on 4,095 `L8` references (position-final prose). Score the
  **raw full same-word sentences** with NO manual role subtraction:
  * Forward clause order: `"The halogen is present at the [A] position and absent from the [B] position."` vs swapped.
  * Reversed clause order: `"The halogen is absent from the [B] position and present at the [A] position."` vs swapped.
  * **Honest syntactic-role check:** Report accuracy in BOTH clause orders separately!
    A method that only wins in one clause order and flips below `50%` in the reversed
    order tracks linear mention-position bias rather than clause-order-invariant role
    binding. **Gate B1:** Beat the provable `50.00%` BOW tie (`95% CI > 50%`) on raw
    forward full sentences AND report reversed-clause behavior transparently.

#### B2 · Molecular → True ZeroNN Familiar & Unfamiliar Wording (`L9` 900 Fresh Pairs)
* Same locked 4,095 `L8` refs → same 900 fresh `L9` positional-isomer pairs (1,800
  unseen molecules; exact `L9` individual + paired scoring, `k = 32` PCA + Procrustes).
* **Primary endpoint (`H_B2`):** Individual accuracy of `cc_fiber_bundle` (and
  `cc_procrustes_gauge_relax`) on `L9`'s 8 fresh unfamiliar triplets, alongside
  familiar labels positive control, `L10` 15 triplets, and `example` (*adjacent /
  separated / opposite*).
* **Controls:** `999` synchronized within-element reference permutations pooled
  across Chemistry A + B, contrast-specific *ortho/meta/para* label-swap
  counterfactuals, `fixed` molecular query edges projected through the live-reference
  rotation (matching historical `L9` query-sensitivity design), `desc` 15 scalar
  descriptors (reference-fitted PCA + Procrustes), `weighted_counts` (historical
  L4 pooled weights + L9 reference support), `cc_fiber_bundle_abelian`,
  `cc_fiber_bundle_identity`, `cc_fiber_bundle_permuted`, and Broader Science A/B.
* **Gate B2:** `cc_fiber_bundle` pooled individual unfamiliar accuracy clears `50%`
  (95% CI `> 50%`), clears all 3 pooled contrasts (`2-3`, `2-4`, `3-4`) `> 50%`,
  beats `old_svd_bow`, `weighted_counts`, and `desc` (paired CIs `> 0`), achieves
  synchronized pooled `p_perm <= 0.01`, and reverses `< 50%` under `swap`.

#### B3 · Text-Only Position Definitions (`M2D-L10` 15 Fresh Triplets)
* Evaluate every pure-physics ZeroNN arm on `100M` Chemistry A/B, `100M` Broader
  Science A/B, and `1B` Multi-Domain `CC_dirJW` using exact `M2D-L10` direct,
  frame-centered, paired, and leave-writer-and-family-out supervised scoring plus
  all 6 global label permutations (`O M P .. P M O`).
* **Gate B3 (exploratory 4-arm screen):** At least one of the four pre-specified
  order-sensitive ZeroNN arms (`100M` Chemistry pooled `cc_fiber_bundle`, `100M`
  Chemistry pooled `cc_procrustes_gauge_relax`, `1b_cc_ordered_uv_phase`, or
  `1b_cc_ordered_causal`) ranks `O M P` strictly 1st of 6 with all 3 labels `> 50%`
  and beats `weighted_counts`. Because four arms are screened, any pass is reported
  explicitly as exploratory.

#### B4 · 1D Ring-Metric Geometry (`ortho — meta — para` Without Synonym Matching)
* Measure whether the 3 site centroids satisfy the 1D ring-distance ordering
  `d(ortho, para) > max(d(ortho, meta), d(meta, para))` independently in:
  1. Pure molecular coordinates (`live`, `fixed`, and standardized `desc` control),
  2. Each true ZeroNN language manifold on familiar terms AND on `L9`/`L10` definitions.

#### B5 · Context-Settled Sense Disambiguation Diagnostic (Frozen-Coupling Insertion vs Living CLR `dK/dt ≠ 0`)
* From the raw `chemistry_a` & `chemistry_b` token streams (zero test definitions,
  zero labels), collect all occurrences of `ortho`, `meta`, and `para` within
  `±12` tokens of any of the 7 aromatic-ring cues (`ring`, `benzene`, `phenyl`,
  `aromatic`, `substituted`, `halogen`, `substituent`), **strictly masking ONLY
  the exact matched cue token spans** so no literal cue words leak while preserving
  unrelated subword pieces.
* Settle these 3 context-disambiguated query nodes into the frozen `CC_dirJW` bath
  (`0.0` anchor drift) under BOTH:
  1. **Frozen-coupling context insertion** (`insert_online_sparse_directed_coherence_capital`,
     fixed query-to-anchor pulls), and
  2. **Living CLR query-edge plasticity (`dK/dt ≠ 0`)** (`insert_living_clr_sparse_directed`,
     8 alternating Bessel CLR edge updates on top-25 context neighbors with relative
     edge motion `||ΔK|| / ||K||` logged).
* **Matched control:** Subsample the exact same number of occurrences uniformly at
  random from all corpus occurrences of each term (across 16 seeds) and settle them
  identically under both frozen-coupling and living CLR arms. Compare on `M2D-L10`
  definitions and `B4` ring-metric ordering.
