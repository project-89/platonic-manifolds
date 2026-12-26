# M2D-L21 Preregistration Protocol — One Giant 50,000-Molecule Universal ZeroNN Manifold Steering Broad Organic Chemistry & Surgical Isomers

- **Study ID:** `M2D-L21` (`molecular_2d_universal_manifold`)
- **Evidence Tier:** `HYPOTHESIS` *(empirical ceiling upon completion: `PRELIMINARY / EXPLORATORY`; zero neural networks, zero backpropagation, zero labels, and zero text in the 50,000-molecule universal manifold; frozen Apache-2.0 instruction-tuned language models evaluated strictly as external recipients of analytical geometric steering)*
- **Parent Chain:** `E7c` → `I5` → `M2D-L11..L19B` → `M2D-L20` → **`M2D-L21`**

---

## 1. Scientific Motivation & Core Hypothesis

Studies `M2D-L14` through `M2D-L20` isolated causal pure-physics molecular steering mechanisms (additive residual injection at 75% transformer depth, wording-blind frame transport, clause routing, and per-stratum swap diagnostics) on small, purpose-built 600-molecule manifolds spanning four curated chemical corners. **M2D-L21** zooms all the way out to test whether those exact mechanisms scale to **one single giant, uncurated, unsupervised 50,000-molecule universal PubChem manifold** — built strictly from unlabeled molecular bond graphs with zero labels, zero language, and zero neural networks — and steer two independent frozen 7B instruction-tuned language models (`OLMo-2-1124-7B-Instruct` and `Qwen2.5-7B-Instruct`) across **two simultaneous benchmarks on that exact same 50,000-molecule sphere**:

1. **Benchmark A — Broad 16-Way Organic Chemistry (`Aromaticity × Water Polarity × Nitrogen × Halogen`, chance `6.25%`):** Four universal physical-chemistry axes calibrated strictly separately on single-trait prompts (zero combined multi-trait calibration prose) and stacked on `400` completely unseen diverse organic molecules (`25` per each of `16` balanced cells, zero connectivity-key or Bemis–Murcko scaffold overlap with the `50,000` anchors, calibration, or historical `L1..L20`), evaluated in both 16-way forced choice (`1,600` molecule-template pairs/model across 4 unseen cyclic clause orderings) and greedy option-naming free generation (`160` stratified unseen molecules = `10`/cell).
2. **Benchmark B — Surgical Identical-Formula Twins on the *Exact Same* 50,000-Molecule Sphere (`Ring × Water × Positional Ring Layout`, chance `12.5%` 8-way / `50.0%` binary):** The exact sealed `M2D-L20` cohort (`600` calibration + `600` unseen identical-formula test twins, identical molecular formula and mass to `1.14 × 10⁻¹³ Da`, where 15D bulk descriptors sit at `50%` chance on ring position) dropped inductively onto the **50,000-molecule universal sphere** with no bespoke micro-manifold, evaluated on both 8-way forced choice (`2,400` evaluations/model) and option-naming direct free generation (`240` unseen twins, `40` `ortho/para` pairs).
3. **Factorized Living vs. Static Ladder (`univ50k_static` → `univ50k_settled_fixedq` → `univ50k_live`):** Every benchmark runs head-to-head across three factorized levels on the exact same `50,000`-node sparse bond graph:
   - **`univ50k_static` (`dK/dt = 0`, unsettled):** Approximate top-512 shifted-subspace spectral eigenvectors on $S^{511}$ + fixed $k = 32$ secular-sphere query insertion (`clr_steps = 0`).
   - **`univ50k_settled_fixedq` (`dK/dt = 0` at query, settled anchors):** Spectral alignment–dispersion ZeroNN settled anchors ($J_{\text{spec}}(Z) = I_\phi(Z)\sqrt{\mathrm{PR}(Z)}$) + fixed $k = 32$ secular-sphere query insertion (`clr_steps = 0`), isolating anchor settlement from query-edge CLR plasticity.
   - **`univ50k_live` (`dK/dt ≠ 0`, settled anchors + CLR query plasticity):** Identical ZeroNN settled anchors + 8-step alignment-coupled Bessel CLR query-edge adaptation (`solve_unit_sphere_quadratic_exact`).

**Scope precision:** Only the 50,000-molecule universal sphere and its inductive query projections are 100% wordless and label-free (zero neural weights, zero text, zero RDKit `CalcTPSA`/`MolLogP` lookups inside features). Cross-modal alignment into each frozen language model fits linear ridge maps on held-out single-trait calibration molecules against single-trait textual prototypes (`AXIS_CAL_PROMPTS`), changing zero language-model weights and exposing zero combined multi-trait prose or test molecules during calibration.

---

## 2. Frozen Models (Exact Pinned Checkpoints)

Native `bfloat16` (`attn_implementation="sdpa"`, `allow_tf32=False`), verified at runtime against all `7` pinned HuggingFace `safetensors` SHA-256 digests:

| Key | Model | Pinned HF Revision | Layers / Hidden | Primary Cut (75%) |
|---|---|---|---:|---:|
| `olmo7` | `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | `32` / `4096` | `cut24` |
| `qwen7` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `28` / `3584` | `cut21` |

---

## 3. Strictly Disjoint 50,000-Anchor Universe & Dual Evaluation Cohorts

- **Historical Exclusion Universe (Both Ordinary Murcko & Carbon-Skeleton Scaffolds):** All connectivity keys (`InChIKey[:14]`) from `M2D-L1..L20`, plus the union of **both** historical carbon-skeleton scaffolds AND freshly recomputed ordinary non-chiral Bemis–Murcko scaffolds from every molecule (both twins) in `L18`, `L19B`, and `L20` (`L20_CAL` + `L20_TEST`), are excluded from `Anchors_50K`, `Broad_CAL`, and `Broad_TEST`. Independent post-mining assertions verify exact `0` shared `InChIKey[:14]` AND exact `0` shared non-empty ordinary Bemis–Murcko scaffolds across `Anchors_50K`, `Broad_CAL`, `Broad_TEST`, `L18`, `L19B`, `L20_CAL`, and `L20_TEST`.
- **`Anchors_50K` (`50,000` uncurated organic molecules, `shard_001..shard_005`):** Deterministically sampled real organic molecules (`8 <= Heavy <= 34`, elements $\subseteq \{\text{C,N,O,S,P,F,Cl,Br,I}\}$, single component, **no polarity gap filter, no aromaticity filter, no family filter**). Deduplicated by canonical connectivity key (`InChIKey[:14]`). Sorted strictly by canonical graph SHA-256 prior to standardization and k-NN graph construction.
- **Benchmark A (`Broad_CAL` = `400` mols, `Broad_TEST` = `400` unseen mols, `shard_006..shard_015`):**
  - Balanced `2 × 2 × 2 × 2 = 16` cells × `25` molecules/cell per split across:
    - `arom`: aromatic (`>= 1` aromatic atom) vs. non-aromatic (`0` aromatic atoms; includes both saturated and unsaturated non-aromatic molecules such as alkenes/carbonyls).
    - `pol`: oil-loving nonpolar (`TPSA <= 45.0 Å²` & `MolLogP >= 2.2`) vs. water-loving polar (`TPSA >= 80.0 Å²` & `MolLogP <= 1.8`).
    - `nitro`: nitrogen-containing (`>= 1` atomic-number-7 N atom) vs. nitrogen-free (`0` N atoms; phosphorus atoms are allowed and do not count as nitrogen).
    - `hal`: halogenated (`>= 1` F/Cl/Br/I atom) vs. halogen-free (`0` F/Cl/Br/I atoms).
  - Strict disjointness: zero shared `InChIKey[:14]` and zero shared non-empty ordinary Bemis–Murcko scaffolds across `Anchors_50K`, `Broad_CAL`, `Broad_TEST`, `L18`, `L19B`, `L20_CAL`, and `L20_TEST`.
  - `Broad_FG_SUBSET`: deterministic stratified first `10` molecules/cell × `16` cells = `160` unseen test molecules (`4 × batch_size 40`).
- **Benchmark B (`L20_CAL` = `600` mols / `300` pairs, `L20_TEST` = `600` unseen mols / `300` pairs):**
  - Exact sealed `M2D-L20` compositional cohort (`l20_comp_cohort.json`, verified `cohort_sha256 == a6077a2fbb033a6f234397913795dc42a90969f6c2da77043c532bfc9835d180`), projected inductively onto `Anchors_50K` with zero bespoke micro-manifold. `L20_FG_SUBSET` = first `120` pairs (`240` molecules = `4 × batch_size 60`).

---

## 4. Universal 4-Scale Pure-Physics Bond-Graph Kernel & 50K Sphere (`D = 512`)

Every molecule graph $G$ is mapped strictly from canonicalized unlabeled atoms and bonds (verified atom-order permutation invariance `<= 1e-10` on random atom permutations) to a 4-scale pure-physics vector standardized solely on `Anchors_50K`:
1. **`B_elem` (32D):** Heavy-atom elemental fractions, `log1p` counts, periodic-table occupancy indicators (`N, O, S, Halogen`), aromaticity/sp3/double-bond ratios, and ring/heterocycle counts.
2. **`B_rc` (16D):** Aromatic 6-ring Pauling-EN normalized Laplacian spectrum and heteroatom-in-ring indicators (zero-filled when no aromatic 6-ring is present).
3. **`B_pol` (20D):** Pure atomic-graph Pauling electronegativity excess, bond-polarity L1/L2 moments, graph H-bond donor/acceptor counts, and normalized graph-Laplacian heat-kernel diffusion (`t ∈ {0.5, 2.0}`; zero `CalcTPSA`/`MolLogP` calls).
4. **`B_topo`:** L2-normalized atom-pair counts (`0.5`), topological torsion counts (`0.5`), global heavy-atom graph-distance/resistance spectra (`0.5`), and six-ring cyclic-arc harmonics (`1.2`).

Combined unit-block vector $\Phi(G) = [1.25\,B_{\text{elem}},\, 0.85\,B_{\text{rc}},\, 1.0\,B_{\text{pol}},\, 1.0\,B_{\text{topo}}]$ defines the exact sparse symmetric zero-diagonal (`exclude_self=True`, verified `diag == 0`) $k = 32$ cosine-RBF affinity graph $W_{ij} = \exp(-4 \max(1 - \cos(\Phi_i, \Phi_j), 0))$ over all `50,000` anchors (`2.5 × 10⁹` exact pairwise comparisons, zero ANN approximation) and normalized operator $K_{\text{norm}} = D^{-1/2} W D^{-1/2}$.

- **`univ50k_static` (`dK/dt = 0`):** Approximate top-`512` eigenvectors of $K_{\text{norm}}$ via deterministic shifted symmetric subspace iteration (`shift = 1.0`, `n_iter = 20`, `oversample = 64`; full 512-mode Rayleigh residuals `top16_max`, `all512_median`, `all512_max` logged in `lock.json`) projected onto $S^{511}$, with fixed $k = 32$ secular-sphere query insertion (`clr_steps = 0`).
- **`univ50k_settled_fixedq` (`dK/dt = 0` at query):** Exact sparse ZeroNN spherical settling (`<= 30` monotone Armijo Riemannian ascent steps maximizing the **spectral alignment–dispersion objective** $J_{\text{spec}}(Z) = I_\phi(Z)\sqrt{\mathrm{PR}(Z)}$ — distinct from Lean-proven free coherence capital $C_{\text{free}}$ — on all `50,000` anchors, actual `steps_run` logged) + fixed $k = 32$ secular-sphere query insertion (`clr_steps = 0`).
- **`univ50k_live` (`dK/dt ≠ 0`):** Identical ZeroNN settled anchors + 8-step alignment-coupled Bessel CLR query-edge adaptation on each query's `32` nearest anchor edges (`solve_unit_sphere_quadratic_exact`).
- **Flagship Random-Init Settling Trajectory (`flagship_50k_frames.json`):** Independent `D = 32` sparse ZeroNN settling from pure random Gaussian noise on $S^{31}$ over all `50,000` anchors (`40` steps, `12` saved frames), exporting a stratified `2,400`-molecule viewport across natural organic chemistry continents plus unseen broad and identical-formula twin landing points for offline visualization (never used for LLM steering).

---

## 5. Single-Axis Calibration, Controls, Preflight & Audit-Proof Evaluation

- **Wording Disjointness (`verify_broad_wording_safety`):** Automated checks enforce zero calibration-keyword leaks (`BROAD_CAL_LEAK_RE`) in **ALL** neutral prompts (`BROAD_FC_USER_PROMPT` AND all four `BROAD_AXIS_CAL_PROMPTS[*]["neutral_user"]`), all generic single-axis atlas clauses (`24` clauses for Benchmark A; `18` for Benchmark B), and all unseen evaluation templates (`broad_1..broad_4`, `comp_1..comp_4`), plus **exact `0` 2-gram and `0` 3-gram overlap** between generic atlas clauses and all unseen evaluation templates. Only the two intentionally option-naming direct free-generation prompts (`BROAD_FG_DIRECT_PROMPT`, `fg_comp_direct`) are exempt from `BROAD_CAL_LEAK_RE`.
- **Exact Norm-Matching & Stratified Orthogonal Shuffles:**
  - `stack_clause_routed` (`α = 0.50`, `τ = 10.0`, `γ_max = 4.0`) is primary for both Benchmark A (`4` axes, weight `4 G_a(t)`) and Benchmark B (`3` axes, weight `3 G_a(t)`).
  - `stack_add` matches per-`(molecule, token)` float32 L2 norm of `univ50k_live` under mixed absolute/relative tolerance `|‖v‖ − ‖v_ref‖| / max(‖v_ref‖, 1.0) <= 5e-6` (`stack_add_raw` logged unrescaled); `univ50k_static` and `univ50k_settled_fixedq` use the exact same `clause_routed` formula and calibration RMS standardization as `univ50k_live` without overriding their own per-molecule norms.
  - All `4` shuffle controls (`shuf_0..3`) use **exact class-stratified balanced zero-mean $\pm 1$ sign flips** (`50/50` `+1/-1` within every binary class and every surgical pair group, guaranteeing both exact `0.0` sample mean and exact `0.0` correlation with true calibration labels).
- **Mandatory Runtime Preflight Checks (Full Production Batch Shapes `B = 40` Broad / `B = 60` Surgical):**
  - **FC:** Using real routed `alpha = 0.0` and active `alpha = 0.50` deltas across all `40`/`60` rows: verify unpatched full-vs-tail `<= 1e-4`, active-alpha full-vs-tail `<= 1e-4`, zero-alpha tail-vs-unpatched `== 0.0`, and active-alpha displacement `> 1e-4`.
  - **FG:** At full production batch shapes (`B = 40` / `B = 60`, `8` generated tokens, `SDPBackend.MATH` on CUDA): verify `alpha = 0.0` hooked matches unpatched with **0 token mismatches**, measure the vanilla unhooked model's own BF16 cached-vs-uncached step-1 logit floor `unp_lg1_err`, and gate active-alpha KV-cached vs uncached parity strictly on `active step-1 max logit diff <= max(0.05, 2.5 * unp_lg1_err)` (exact `M2D-L20` BF16 1-ULP rule, since a single 1-ULP near-tie in greedy decoding cascades across remaining steps; exact row-exact and token-diff counts are logged transparently in `meta_*.json`).
  - **Device Assembly Parity:** When assembling per-batch steering displacements directly on GPU (`score_generic_tail_device`), preflight asserts `max |delta_device - delta_numpy| <= 1e-4` before scoring.
- **Dual Forced-Choice Reporting & Tie-Fair Baseline:**
  - Every forced-choice arm reports **both** baseline-subtracted (`prior_cal`) and raw unadjusted (`raw_lp`) joint & marginal accuracies, using **exact fractional tie credit** (`1/k_tied` across any candidates tied within `1e-12` of the maximum) so `unpatched` under `prior_cal` is a mathematically exact uniform zero-information baseline (`6.25%` Broad / `12.5%` Surgical on every single molecule, zero candidate-order artifact!), while `unpatched` raw preference (`raw_lp`) is ALSO tested explicitly in `A1`/`B1`.
  - Swap tables emit **full signed per-stratum shift matrices** (all `16` cells for Broad; all `4` `(chem, pol)` strata for Surgical), alongside pooled `net_drop`, `choice_flip_rate`, and `max_abs_stratum_shift`.
- **Audit-Proof Strict Free-Generation Parser:**
  - Strips comparative phrases (`"compared to/with ..."`, `"rather than ..."`, `"unlike ..."`, `"as opposed to ..."`, `"instead of ..."`, `"than ..."`) through dependent `with` phrases, stopping at finite-clause boundaries (`,`, `;`, `.`, `and`, `but`, `while`, `whereas`).
  - Handles explicit negation/absence idioms (including `"free of ..."`, `"non-nitrogen-containing"`, coordinated `"no X or Y"` lists), strips `"less <polarity>"` comparative qualifiers, excludes side-chain/exocyclic nitrogen from pyridine attribution, and rejects contradictions (`"conflict"` = `0.0` credit).
  - Conflict denominator is explicitly `total_conflict_trait_mentions / (n_axes * n_molecules)`.
  - Swap evaluation separately reports **both** `accuracy_drop` (`hits_live - hits_swap`, capturing total accuracy lost under swap) AND **true `polarity_reversal_rate`** (fraction of molecules where `live` answered correctly AND `swap` actively flipped to the opposite/rival valid label, excluding transitions to `"unknown"` or `"conflict"`), alongside explicit `to_unknown_rate` and `to_conflict_rate`.

---

## 6. Preregistered Decision Gates (`N_BOOT = 9999`, 95% CIs, Seed `20261226`)

- **Benchmark A (`Broad 16-Way`, chance `6.25%` joint / `50.0%` marginal, per model):**
  - **`A1` (16-Way Joint Signal):** `prior_cal` 16-way CI lower `> 15.0%` (`> 2.4×` chance), strictly beats `unpatched_raw_lp`, beats tie-exact zero-information `unpatched_prior_cal` (`6.25%`), beats replicate-wise `max_shuf`, and beats ALL `4` single-dial ablations (`only_A/P/N/X`, CI lower `> 0`).
  - **`A2` (4×4 Causal Swap Selectivity):** All `4/4` trait marginals (`A, P, N, X`) have CI lower `> 58.0%`, and all `4/4` single-dial swaps (`swap_A/P/N/X`) drop their target axis by `> +10.0 pp` (CI lower).
  - **`A3` (Raw Unadjusted Preference):** `raw_lp` 16-way CI lower `> 10.0%` (diagnostic transparency across both models).
  - **`A4` (Direct 4-Trait Free Generation, `α = 0.50`):** `exact_4of4` and `ge_3of4` both beat `unpatched` (CI lower `> 0`), `>= 3/4` single-dial swaps produce BOTH `accuracy_drop` CI lower `> +3.0 pp` AND strictly positive true `polarity_reversal_rate` (CI lower `> 0.0`), and per-trait-slot `conflict_rate < 0.05`.
- **Benchmark B (`Surgical 8-Way Twins on the SAME 50K Manifold`, chance `12.5%` joint / `50.0%` marginal, per model):**
  - **`B1` (8-Way Joint Signal on 50K Sphere):** `prior_cal` 8-way CI lower `> 25.0%`, strictly beats `unpatched_raw_lp`, beats tie-exact `unpatched_prior_cal` (`12.5%`), beats `max_shuf`, beats `only_C/P/L`, and `acc_L` strictly beats `desc_15d` (CI lower `> 0`).
  - **`B2` (3×3 Surgical Swap Selectivity on 50K Sphere):** All `3/3` trait marginals (`C, P, L`) have CI lower `> 52.0%` and all `3/3` single-dial swaps drop their target axis by `> +10.0 pp` (CI lower).
  - **`B3` (Direct Twin Free Generation on 50K Sphere, `α = 0.50`):** `exact_3of3` or `ge_2of3` beats `unpatched` (CI lower `> 0`), with `>= 2/3` single-dial swaps producing BOTH `accuracy_drop` CI lower `> +2.0 pp` AND strictly positive true `polarity_reversal_rate` (CI lower `> 0.0`), while reporting `ortho/para` both-correct pair flips at `α = 0.50` and diagnostic `α = 0.75`.
- **Factorized Living-vs-Static Honesty Gates (`G_LIVE`):** Paired 95% CIs on both Benchmark A (16-way) and Benchmark B (8-way) for:
  1. `univ50k_live - univ50k_static` (total living vs. static)
  2. `univ50k_settled_fixedq - univ50k_static` (isolated ZeroNN anchor settlement effect)
  3. `univ50k_live - univ50k_settled_fixedq` (isolated query-edge Bessel CLR plasticity effect, `dK/dt ≠ 0`)
  Each reported honestly as `LIVE_WIN`, `PARITY`, or `STATIC_WIN`.
