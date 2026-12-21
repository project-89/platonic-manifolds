# Experiment R-J1 Panel 1 Pre-Run Adversarial Review Log (`APPROVED FOR PIN`)

Independent, cold-start, read-only cross-model pre-run adversarial reviews performed by **Codex (`codex / gpt-6.3-astra`, `reasoningEffort: high`)** prior to locking the clean `PIN` commit and executing any production worlds (`1100001..1100078`).

---

## Round 1 — `REVISIONS REQUIRED` (`1 P0 | 2 P1 | 3 P2`)

- **Reviewed candidate bundle SHA-256 (`14` files):** `1f562f671079ffb228f58e095049bc36efd6bdead87da915330b45260cb2a8c0`
- **Core physics & Lean 4:** Variational zero-clamp physics, autonomous zero-work Lyapunov balance (`Z_30`, `Z_42`, `demix_Z30`), and `12/12` Lean 4 declarations (`-B` and `-B -O`) all passed on Round 1.
- **Blocking findings resolved prior to Round 2:**
  1. **`P0-1` (Held clock vectors entered Phase 2 via rival permutation):** Under non-invariant random held splits, `Q_dec[rmap[site_i]]` copied `5/6` (`galois7`) and `6/6` (`mirror`) held clock vectors into Phase 2's rival branch.
     - *Resolution:* Replaced Gate 3's `galois7` (`12,12,6` cycle structure whose unique `6`-orbit formed a period-5 comb) with the exact bijective fixed-point-free Galois involution `galois11` (`n -> (11n + 5) mod 30`, `15` disjoint `2`-cycles, formally proven as `galois_affine_involution_fpf_z30` — `13` Lean 4 declarations total), matching `mirror`'s `15` disjoint `2`-cycles. Pre-determined a hole-free contiguous `S_seed = 7` block in canonical order (mapped via `w.perm`, zero dependence on `x_dec`) and sampled `3` random intact non-seed `2`-cycles (`6` sites) as `held_sites`, enforcing `rmap[held] == held` and `rmap[train] ∩ held == ∅` (`0/6` held vectors in Phase 1 or Phase 2 on either branch).
  2. **`P1-1` (Phase 1 received `sx_full` from the 17 new sites):** `fit_wave_fixed_state` previously took `sx_full = std(x_dec[tr_idx])`.
     - *Resolution:* With `sx_ref=None` in Phase 1, `fit_wave_fixed_state` derives the local step scale exclusively from `x_seed` via `a_local = median(diff(sort(x_seed)))`, yielding bit-exact `0.0` carrier difference under arbitrary perturbations of all `23` non-seed sites.
  3. **`P1-2` (Variational gradient check insensitive to `Phi_r(K)`):** The centered dilation direction left `dx / sx` scale-invariant, so omitting `Phi_r(K)` still passed.
     - *Resolution:* Added a shape-deforming training-only perturbation `d_shape` orthogonal to both translation (`1_tr`) and dilation (`x_tr - mu_tr`), reduced `dt_small = 1e-8`, and included `err_shape_dir` in `variational_env_grad_exact` (`<= 1e-5`).
  4. **`P2-1 / P2-2 / P2-3`:** Clarified `0.002 * eta_k` background drift prior to `T_k_ar_start = 26.0`, framed `post_hoc` as an independent fixed-geometry carrier-only diagnostic, qualified mirror-origin cancellation as an ideal symmetric-objective identity, and dispatched companion Wilcoxon to `"exact"` when untied and `"approx"` when tied magnitudes occur.

---

## Round 2 — `APPROVED FOR PIN` (`0 P0 | 0 P1 | 2 P2`)

- **Approved candidate bundle SHA-256 (`14` files):** `f021663475dd322f08aeb38aef4af463b3ac52c3b8eec6b132a83a32bedaff4b`
- **Foundation pinned HEAD:** `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`
- **Lean 4 source SHA-256 (`BlindWaveDemix.lean`):** `6468b51bf5290bd2dafecd6f032e5f5cb932ab55403184a43026290450cd3872`
- **Independent Round 2 verifications:**
  - `P0-1`: `0/6` held vectors in Phase 1 and `0/6` on each Phase 2 branch across settled DEV `1190003` and `1190005` for both `galois11` and `mirror`.
  - `P1-1`: `0.0` maximum carrier difference when perturbing all `17` new + `6` held sites.
  - `P1-2`: `err_shape_dir = 4.63263e-8` on the exact code vs `3.63619e-3` (`~364×` above `1e-5`) when `Phi_r(K)` is omitted in memory.
  - Autonomous `run_blind_demix` audit on DEV `1190001` over `[28.0, 38.0]`: `work_auto = 0`, `skew_err = 0`, `K_min = 2.988e-12`, `min_dF_post = +6.377e-5`, `balance_err = 1.438e-9`, `RK2 refine_ratio = 0.249787`.
  - Lean 4 `-B` and `-B -O`: `VERIFIED 13 declarations, 0 sorry, standard axioms only`.
  - Regression suite: `8/8` passed; `0`-byte diffs on all `28` locked `R-X16` and `R-X17` bundle files.
- **Recorded non-blocking `P2` notes (preserved verbatim in post-run documentation without modifying the approved `BUNDLE_FILES`):**
  1. **`P2-1` (Rank interpretation):** Phase 1 optimizes an unrestricted skew-symmetric matrix in `so(8)` on `7` rank-deficient seed observations (whose linear span has rank `7 < 8`); interpret Gate 3/4 recovery as dimensional recovery from rank-deficient `7`-site observations rather than a constrained `SO(7)` Lie-subalgebra projection.
  2. **`P2-2` (Explicit Phase-2 schedule constants):** Phase-2 mobility and widening constants are locked in hashed `physics.py` (`demix_eta_k_wave = 1.0`, `demix_T_lock_end = 6.0`, `demix_T_rg_end = 24.0`, `demix_T_blend_end = 28.0`, `demix_T_end = 38.0`).
