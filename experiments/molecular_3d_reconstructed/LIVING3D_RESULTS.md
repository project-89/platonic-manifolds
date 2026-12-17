# M3D-16 · Living 3D Intra-Molecular Coupling Dynamics & Nonlinear Atlas Settling on the 1,011-Drug Bridge

## Story Emerging from the Data

We tested two living-lattice ideas on the full 1,011-drug cohort, asking whether letting couplings evolve on their own improves how molecules group into pharmacological classes and align with language states. First, we let each atom inside every 3D drug molecule act as a living oscillator whose internal connections strengthen or weaken according to our free-capital law. Second, we lifted the cross-molecule settling rule out of the dormant weak-coupling regime that had limited earlier experiments, so new molecules could genuinely reorganize which reference drugs they rely on.

**All four preregistered tests returned honest nulls — and the controls showed us clearly why.**

Inside individual molecules, letting connections adapt freely without an outside anchor or binding partner worked cleanly mathematically, but it systematically eroded long-range 3D contacts while leaving tight local covalent bonds intact. Almost every contact across opposite ends of a molecule got attenuated below half its starting strength, which erased the whole-molecule 3D geometry that static and frozen versions preserved.

Between molecules, pushing the adaptive rule into its full nonlinear regime finally caused every single drug query to reorganize its neighborhood, often changing its top neighbor. Yet simply keeping the original neighbor ranking and applying the same sharper weights beat the reorganized neighborhood across drug classes and both language targets. When a molecule adapts against a frozen crowd with no external physical feedback, it drifts toward denser hubs instead of staying anchored to its own closest chemical match.

One encouraging exploratory pattern emerged from how 2D and 3D information combine. Replacing the naive concatenation used in M3D-02 with multiplicative Schur-product fusion flipped the 3D language alignment from a loss to a clear gain over additive combination, and gave the strongest exploratory jump on unfamiliar, name-stem-free drugs when paired with the full-range uniform 3D spectrum. Next, we should test that multiplicative fusion directly against a matched bond-path control and test living molecular dynamics that preserve long-range interactions instead of eroding them.

---

## Technical Details & Receipts

**M3D-16 · PRELIMINARY / EXPLORATORY · 17 December 2026.**
[Preregistration](LIVING3D_PROTOCOL.md) · [Lean 4 proofs](lean/LivingMolecule.lean) ·
[Pre-run R1 review](LIVING3D_REVIEW_R1.md) · [Pre-run R2 review](LIVING3D_REVIEW_R2.md) ·
[Post-run independent audit](LIVING3D_REVIEW_POST.md) ·
[Interactive comparison](../../results/molecular_3d_reconstructed/living3d01/comparison.html) ·
[Machine summary](../../results/molecular_3d_reconstructed/living3d01/summary.json).

### 1. Four Preregistered Co-Primary Decisions (`m = 4` Holm–Bonferroni, `α = 0.05`)

All four intersection-union composite decisions use the locked 1,011-drug cohort (`469` intact structure groups, `5` multi-ring-scaffold- and cluster-disjoint folds × `3` draws, `N = 768` ordered references, `max OOF ECFP4 < 0.40`). Conditional 95% bands use `4,000` group multinomial resamples (`seed = 20261215`); 1-sided paired group sign-flip p-values use `10,000` Rademacher draws (`seed = 20261217`), conditional on assumed groupwise sign symmetry and fixed fitted galleries.

| Decision | Primary Arm | Endpoint | Worst Mandatory Comparator | Min Δ (pp) | Raw `p` | `p_holm4` | Verdict |
|---|---|---|---|---:|---:|---:|---|
| **A1** | `schur_live_3d` | 768-label 27-class Macro Recall | `live_2d` | `−0.39` | `0.6734` | `1.0000` | **HONEST NULL** |
| **A2** | `schur_live_3d` | Qwen2.5-1.5B L14 Top-10 | `schur_live_2d_topo` | `−1.45` | `0.9854` | `1.0000` | **HONEST NULL** |
| **B1** | `nl_live` | 768-label 27-class Macro Recall | `nl_frozen` | `−0.43` | `0.9489` | `1.0000` | **HONEST NULL** |
| **B2** | `nl_live` | Qwen2.5-1.5B L14 Top-10 | `nl_linear_clr` | `−0.66` | `0.9552` | `1.0000` | **HONEST NULL** |

#### Gate A Component Breakdown (`schur_live_3d` minus mandatory controls)

| Mandatory Comparator | R768 Δ (pp) `[95% CI]` | R768 `p` | Qwen Top-10 Δ (pp) `[95% CI]` | Qwen `p` |
|---|---:|---:|---:|---:|
| `live_2d` | `−0.39` `[−2.19, +1.29]` | `0.6734` | `−0.43` `[−1.81, +0.96]` | `0.7474` |
| `schur_frozen_3d` (`dK/dt = 0`) | `+0.28` `[−0.89, +1.50]` | `0.3240` | `−1.19` `[−2.25, −0.08]` | `0.9835` |
| `schur_gain_3d` (norm-matched) | `+0.48` `[−0.28, +1.43]` | `0.1299` | `−0.59` `[−1.48, +0.29]` | `0.9204` |
| `schur_live_2d_topo` (bond paths) | `+0.17` `[−1.42, +1.62]` | `0.4148` | `−1.45` `[−2.85, −0.10]` | `0.9854` |

#### Gate B Component Breakdown (`nl_live` minus mandatory controls, Track B1 on 2D bath)

| Mandatory Comparator | R768 Δ (pp) `[95% CI]` | R768 `p` | Qwen Top-10 Δ (pp) `[95% CI]` | Qwen `p` | ZeroNN Top-10 Δ (pp) |
|---|---:|---:|---:|---:|---:|
| `nl_frozen` (`x₀`) | `−0.43` `[−1.18, +0.30]` | `0.8841` | `−0.00` `[−0.93, +0.98]` | `0.5202` | `−0.73` |
| `nl_gain` (norm-matched) | `−0.24` `[−0.88, +0.41]` | `0.7706` | `−0.40` `[−1.19, +0.42]` | `0.8408` | `−0.76` |
| `nl_saturated` (`K*`) | `+5.47` `[+3.51, +7.79]` | `0.0001` | `−0.10` `[−2.02, +1.84]` | `0.5430` | `+0.43` |
| `nl_linear_clr` (`R₀(x)→x/2`) | `−0.12` `[−0.95, +0.74]` | `0.6119` | `−0.66` `[−1.64, +0.29]` | `0.9179` | `+0.10` |
| `nl_rank_matched` (order-fixed) | `−0.41` `[−0.89, +0.06]` | `0.9489` | `−0.63` `[−1.34, +0.10]` | `0.9552` | `−0.66` |

---

### 2. Full Leaderboard Across Gate A, Track B1, and Track B2 (`1,011` drugs, `15` splits)

All values are percentages. `R768` / `R128` = 27-class macro recall with 768 / 128 labels; `Q10` / `Q1` / `Qswp` / `Qstr` = Qwen2.5-1.5B L14 Top-10, Top-1, balanced same-class swap (`26` classes, `5,752` pairs), and strict stem-free Top-10 (`n = 166`); `Z10` / `Zswp` = ZeroNN 1,024D Top-10 and swap.

| Arm | `R768` | `R128` | `Q10` | `Q1` | `Qswp` | `Qstr` | `Z10` | `Zswp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `live_2d` (M2D-01/M3D-02 parity) | 24.26 | 12.90 | 31.26 | 7.39 | 75.42 | 23.90 | 21.56 | 73.51 |
| `fixed_2d` (= `nl_frozen`, `0.0` diff) | 24.35 | 12.82 | 30.83 | 7.32 | 75.98 | 24.30 | 21.69 | 72.07 |
| `raw_2d` | 24.73 | 12.56 | 23.28 | 4.02 | 75.35 | 21.69 | 16.78 | 71.60 |
| **`schur_live_3d` (Gate A Primary)** | **23.87** | **12.91** | **30.83** | **7.29** | **75.31** | **25.30** | **21.23** | **72.33** |
| `schur_frozen_3d` | 23.59 | 12.69 | 32.01 | 7.81 | 75.85 | 26.10 | 21.27 | 71.36 |
| `schur_gain_3d` | 23.39 | 12.27 | 31.42 | 7.58 | 76.63 | 25.90 | 21.33 | 71.85 |
| `schur_static_k0_3d` | 23.34 | 12.70 | 32.18 | 7.72 | 76.26 | 25.70 | 21.36 | 71.22 |
| `schur_live_2d_topo` | 23.70 | 12.34 | 32.28 | 7.78 | 77.92 | 24.90 | 20.44 | 73.83 |
| `schur_live_3d_noq_init` | 23.94 | 12.68 | 30.83 | 7.85 | 75.32 | 24.90 | 20.97 | 70.84 |
| `schur_live_3d_qshuf` | 22.42 | 12.33 | 31.95 | 7.88 | 76.40 | 24.70 | 20.11 | 73.00 |
| `schur_uniform_3d` (exploratory) | 25.62 | 13.07 | 32.38 | 7.42 | 77.98 | 27.71 | 21.76 | 72.99 |
| `schur_sham` (placebo) | 22.34 | 12.71 | 30.00 | 7.02 | 76.12 | 24.30 | 20.67 | 71.79 |
| `add_live_3d` (M3D-02 `16:7` rule) | 24.43 | 12.42 | 28.45 | 7.02 | 74.79 | 22.69 | 19.12 | 70.89 |
| `add_live_2d_topo` (M3D-02 `16:7`) | 24.04 | 12.77 | 27.70 | 6.76 | 75.36 | 20.28 | 20.15 | 73.86 |
| `only_live_3d` (32D standalone) | 10.68 | 6.25 | 9.56 | 0.89 | 54.91 | 7.43 | 8.64 | 58.32 |
| `only_frozen_3d` (32D standalone) | 11.21 | 6.01 | 8.97 | 1.32 | 54.91 | 7.03 | 9.53 | 58.21 |
| `only_live_2d_topo` (32D standalone) | 8.93 | 4.86 | 10.65 | 1.12 | 57.29 | 7.03 | 9.69 | 66.87 |
| `only_uniform_3d` (32D standalone) | 12.74 | 6.35 | 9.20 | 1.02 | 51.24 | 7.03 | 7.81 | 55.90 |
| **`nl_live` (Gate B Primary)** | **23.92** | **12.67** | **30.83** | **7.32** | **75.43** | **24.30** | **20.97** | **73.22** |
| `nl_gain` | 24.16 | 12.76 | 31.22 | 7.42 | 75.15 | 24.10 | 21.73 | 73.69 |
| `nl_saturated` | 18.44 | 11.12 | 30.93 | 6.26 | 75.40 | 25.10 | 20.54 | 74.83 |
| `nl_linear_clr` | 24.04 | 12.97 | 31.49 | 7.78 | 75.95 | 24.10 | 20.87 | 74.42 |
| `nl_rank_matched` | 24.32 | 13.18 | 31.45 | 7.65 | 75.77 | 25.10 | 21.63 | 73.42 |
| `nl_no_feedback` | 23.90 | 12.77 | 31.03 | 7.32 | 75.64 | 24.10 | 21.33 | 73.29 |
| `fused_live3d_nl_live` (Track B2) | 20.16 | 11.02 | 28.06 | 6.33 | 70.64 | 23.09 | 19.72 | 67.44 |
| `fused_live3d_nl_frozen` (Track B2) | 20.86 | 11.29 | 27.30 | 6.46 | 70.31 | 21.08 | 19.85 | 67.27 |
| `fused_live3d_nl_gain` (Track B2) | 20.56 | 11.16 | 27.66 | 6.59 | 70.45 | 22.09 | 20.11 | 67.67 |
| `fused_live3d_nl_rank_matched` (B2) | 20.48 | 11.46 | 27.70 | 6.26 | 70.73 | 21.29 | 20.15 | 67.40 |
| `fused_topo_nl_live` (Track B2) | 18.98 | 10.59 | 28.35 | 6.53 | 71.87 | 22.89 | 19.45 | 69.02 |
| `fused_topo_nl_frozen` (Track B2) | 20.67 | 11.18 | 28.75 | 6.76 | 71.65 | 25.10 | 19.29 | 69.15 |

---

### 3. Mechanical Physics Diagnosis & Exploratory Findings

**Scale-1 physics (verified across all 1,011 molecules):**
- Exact discrete free-capital monotonicity held on `10/10` pilot molecules (`min_dF = +0.371272`, 48 vs 96 midpoint step refinement `ΔK = 4.945 × 10⁻⁴`, `ΔG = 1.168 × 10⁻⁴`), zero clipping, zero nonfinite values, minimum positive coupling `1.146 × 10⁻²⁹` (no clamping needed).
- **Distance-selective attenuation:** Median `PR / n` was `0.1138` (`live_3d`) vs `0.0500` (`frozen_3d`) vs `0.2271` (`live_2d_topo`). Across all supported pairs, median fraction attenuating below `0.5×` initial coupling was **`78.91%`** — and independent distance-stratified audit ([LIVING3D_REVIEW_POST.md](LIVING3D_REVIEW_POST.md)) established that attenuation hit **`2.22%`** of covalent bonds, **`48.35%`** of nonbonded contacts `< 4 Å`, **`81.65%`** at `4–6 Å`, and **`100.00%`** beyond `6 Å`. Median resonant weight share beyond `6 Å` fell from **`5.83%`** (frozen) to **`2.75%`** (live), explaining why `schur_live_3d` lost medium- and long-range 3D structure compared to `schur_frozen_3d`, `schur_static_k0_3d`, and `schur_uniform_3d`.
- Note on energy convention (R1 P2-1): all new living/control blocks use the preregistered total screened energy `E_int`, whereas legacy `uniform_3d` retains the archived `r3d_v1_physics.py` per-atom normalization in `D2`.

**Scale-2 physics (verified across all 15 splits):**
- Lifting query couplings into CLR's active nonlinear band (`scale_a = 63.24–64.05`, `x_med = 2.23`, `x_max = 6.04–9.31`, median Bessel nonlinearity **`34.33%`** vs `0.22%` previously, 16 vs 32 step refinement `Δx = 1.536 × 10⁻⁴`, `Δq = 8.133 × 10⁻⁶`) reordered neighbors on **100% of queries (`3,033/3,033`)**, decreased effective neighbor count in `98.58%`, and changed the top-1 neighbor in `40.19%`.
- Yet `nl_live` lost to `nl_rank_matched` on R768 (`−0.41 pp`), Qwen Top-10 (`−0.63 pp`), and ZeroNN Top-10 (`−0.66 pp`). Against `nl_frozen`, `nl_rank_matched` showed `−0.02 pp` (R768), `+0.63 pp` (Qwen), and `−0.07 pp` (ZeroNN) — confirming that unsupervised query reordering hurt, while sharpening alone had mixed, unestablished benefit.
- On Track B2 (fused sparse graph entering the 256D bath), the exploratory interaction `(fused_live3d_nl_live − fused_live3d_nl_frozen) − (fused_topo_nl_live − fused_topo_nl_frozen)` was `+0.99 pp` (`p = 0.0480`) on R768 and `+1.15 pp` (`[+0.20, +2.15]`, `p = 0.0128`) on Qwen Top-10, **but** both fused-bath trajectories sat `3–4 pp` below the `live_2d` bath (`28.06%` vs `31.26%` Qwen; `20.16%` vs `24.26%` R768) because the 25-NN graph built on `S_fuse` lost 2D scaffold precision.
- All 45 reference baths reached the 400-step budget without declaring convergence; results describe finite-horizon settling.

**Exploratory multiplicative fusion vs additive concatenation (strictly post-hoc / secondary):**
- `schur_live_3d` beat `add_live_3d` (M3D-02 `16:7` concatenation) by **`+2.37 pp`** (`[+0.38, +4.41]`, `p = 0.0112`) on Qwen Top-10 and **`+2.11 pp`** (`[+0.52, +3.77]`, `p = 0.0059`) on ZeroNN Top-10.
- `schur_uniform_3d` (archived M3D-02 LP096 uniform Debye+Charge fused via parameter-free Schur Kernel PCA) reached `25.62%` R768 (`+1.35 pp` vs `live_2d`, `[−0.35, +3.00]`; `+3.27 pp` vs `schur_sham`, `p = 0.0014`), `32.38%` Qwen Top-10 (`+1.12 pp` vs `live_2d`, `[−0.19, +2.59]`, reversing M3D-02's `−0.89 pp` loss; `+2.37 pp` vs `schur_sham`, `p = 0.0027`), and `27.71%` strict stem-free Qwen Top-10 (`+3.82 pp` vs `live_2d`, `[+0.65, +7.16]`, `p = 0.0171`).
- **Mandatory caveats:** `schur_uniform_3d` was outside the primary gates, **no matched `schur_uniform_2d_graph` control was run in M3D-16** (so spatial specificity vs bond-path Debye under Schur fusion remains untested), exploratory intervals are unadjusted, and the 1,011-drug cohort was previously studied.

### 4. Formal Verification, Replay & Custody

- **PROVEN (Lean 4) under stated mathematical premises:** [LivingMolecule.lean](lean/LivingMolecule.lean) compiled cleanly under Lean `4.31.0-rc1` with `-DwarningAsError=true`, `0 sorry`, and strictly `[propext, Classical.choice, Quot.sound]` across all 6 headline theorems (`orthogonal_init_escape`, `vector_free_capital_ascent`, `midpointN_permMat`, `interactionSpectrum_perm_invariant`, `rank_matched_conservation`, `rankMatched_eq_live_of_order_preserving`).
- **Tests:** All `131` tests across `test_*.py` (`6` new M3D-16 tests in `-B` and `-B -O` modes) passed.
- **Byte-exact reverse-order replay:** Running `living3d_run.py --verify living3d01 --reverse` under `python -B -O` reproduced `lock.json`, `features.json.gz`, `cohort.json`, all 15 split files `f0d0..f4d2.json.gz`, and `summary.json` byte-for-byte.
- **Resources (`resources.json`):** `841.46` s wall time (recorded phase), peak RSS `1,090,387,968` bytes, `2` CPU workers, `1` BLAS thread per worker, zero GPU/accelerators, zero network calls.
- **Provenance:**
  - Preregistration commit: `11da5bc29da71fc05bcfe15ab62ff4ba1a6f7cee`
  - Locked pre-run code commit: `fd2bb22ceec173b7c2b5daa815309b6a61eafe9c`
  - Pre-run bundle (`lock.json`) SHA-256: `22ce3acbe3cd61b80d0b8b8db9eabc0d2f42ad3a47218929039cbc73759aee0d`
  - Complete receipt manifest (`receipts.sha256`) SHA-256: `4340d91b0cd23b6cbf530ec2604607be829bee53110bc97f74ffadb1fccb83f2`
  - Machine summary (`summary.json`) SHA-256: `913705185ac30a009a3d19df515ae6bcb29cc74323333bd85a122af401b36272`
  - Interactive comparison (`comparison.html`) SHA-256: `27e82a380a145dfbd793d840730a309054c78493e267acc51215661ba9a008cb`

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
d=experiments/molecular_3d_reconstructed
r=results/molecular_3d_reconstructed/living3d01
pkg=experiments.molecular_3d_reconstructed
shasum -a 256 -c "$d/living3d_inputs.sha256"
(cd "$r" && shasum -a 256 -c receipts.sha256)
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean -DwarningAsError=true "$d/lean/LivingMolecule.lean"
for opt in "" "-O"; do
  uv run --offline --no-sync --with rdkit==2025.09.1 python -B $opt -m unittest "$pkg.test_living3d"
done
uv run --offline --no-sync --with rdkit==2025.09.1 python -B -m "$pkg.living3d_run" --summarize living3d01
uv run --offline --no-sync --with rdkit==2025.09.1 python -B -O -m "$pkg.living3d_run" --verify living3d01 --reverse
```
