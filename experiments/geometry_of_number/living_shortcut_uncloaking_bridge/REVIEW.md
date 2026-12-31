# Pre-Run Adversarial Review Log — Experiment `R-J19` (`living_shortcut_uncloaking_bridge`)

**Auditor:** Independent cold-start cross-provider referee (`claudeAgent / claude-opus-5-6`, `effort: high`).
**Pinned Foundation Commit:** `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`.
**Approved Pre-Run Bundle SHA-256:** `7c93aab3eb1afd89bd06dc8277f77f4aca06a4fabb8fcc3b548ccf70b2a51aae` (12 locked files; zero registered confirmatory seeds touched prior to `PIN`).

---

## Round 1 — `REVISIONS REQUIRED` (`0 P0 / 7 P1 / 8 P2`)

- **Audit summary:** All Lean proofs compiled and core physics reproduced cleanly, but 4 full confirm-size referee runs failed overall due to mid-tear Gate 1 timing, `L = 32, deg = 0.45` finite-size shoulder, incomplete `ell = 64` slit tearing under `R-J18` rates, a vacuous constant-only tolerance check, Theorem 9(2) mismatch against positive-floor additive clipping, Lean coverage/wording overclaims, and missing Gate 3 frozen-accuracy & random-partition baselines.
- **Author repairs verified before Round 2:**
  1. `P1-1`: Renamed integrator accurately to `evolve_graph_split_euler` (first-order symmetric split-step Euler), moved Gate 1 RK2 comparison to operating horizon `T = 40.0` (`<= 0.01`), and accepted `bal_qtr <= 1e-5` alongside `rk2_ratio <= 0.15`.
  2. `P1-2`: Extended `L = 32` horizon to `T = 160.0` (`T_BRIDGE_L32`), kept strict `100%`-mean uncloaking at `L = 64, 128` (`deg = 0.45`) and `L = 32` (`deg = 0.25`), applied `>= 80%` per-world rule at `L = 32, deg = 0.45`, and disclosed the `2/L` finite-size shift.
  3. `P1-3`: Diagnosed rare (~3%) metastable 4-row even-odd dimer stitching at `R-J18`'s slow-bond rates (`0.5/4.0`, DEV seed `711125`), upgraded Gate 4A to `R-J19`'s unified bond-led rates (`η_K = 1.0, η_θ = 0.5, T = 80.0`) paired directly against the `R-J18` (`0.5/4.0, T = 65.0`) baseline, and dropped the fragile `> 0.005` short-horizon clause.
  4. `P1-4`: Replaced the constant-only tolerance check with 100%-empirical crossing measurements (`gate2a_frozen_cross` over `n_e ∈ {1, 2, 4, 8, 16}` for `deg_frozen_05(L)` and expanded `G2A_DEG_GRID` for `deg_living_05(L)`).
  5. `P1-5`: Replaced Theorem 9 with `noise_model_snr_and_clipped_seam_saturation`, keeping coarse readout and multiplicative per-bond SNR laws and proving exact Kirchhoff `O(1/L)` drop saturation under positive additive-noise clipping `k_floor > 0`.
  6. `P1-6`: Added the explicit Courant–Fischer `lam2` bound directly inside Theorem 8 (`10/10` verified `-B -O` and `-B`), removed inaccurate `deg_total = 2 * d_cross` keys, logged empirical `cross_edge_frac`, and scoped Theorems 4 & 5 honestly as conservative sufficient conditions (`0.2521` and `5.464`).
  7. `P1-7`: Added `mod_low_rand_init` random balanced 50/50 partition control to Gate 3, scored and reported `acc_frozen` alongside `acc_living`, bumped `n_g3 = 5` in DEV smoke for 4-test Holm validity, and reframed Gate 3 honestly as label-free living amplification and self-verification of a median-split Fiedler cut.
  8. Addressed `P2` items: `200` coarse-readout draws and `>= 2.0×` multiplicative ratio growth in Gate 4B, derived seeds kept inside `[710k..749k]` / `[750k..799k]`, proof SHA verified in `score.py`, hard-coded `work_auto` removed from invariants.

---

## Round 2 — `APPROVED FOR PIN` (`0 P0 / 0 P1 / 6 P2`)

- **Disposition:** **`APPROVED FOR PIN`** on locked bundle `7c93aab3eb1afd89bd06dc8277f77f4aca06a4fabb8fcc3b548ccf70b2a51aae` (all 7 `P1`s independently verified resolved; 0 new `P0`/`P1` defects).
- **Independent verification highlights:**
  - `check.py` (`-B -O` & `-B`): `10/10` declarations, `0 sorry`, standard axioms only.
  - Unit tests (`-B -O` & `-B`): `7/7` pass, zero local path leaks.
  - Independent `DOP853` solve with referee's own RHS: `3/3` worlds uncloaked (`G/G_hom ~ 1e-7`); cutting `dt` `4×` flipped `0/40` paired classifications.
  - Fresh confirm-size off-split blocks (`+40M`, `+50M`): `2/2 PASS` (`4/4` gates, `37/37` checks, `6/6` invariants each), matching author's `3/3 PASS` (`+10M`, `+20M`, `+30M`) = `5/5` confirm-size passes (`1,990` worlds).
  - Targeted referee probes (`1,716` jobs): `106/106` `L=32 deg=0.45`, `114/114` `L=64`, `38/38` `L=128`, `4/4` out-of-protocol `L=256 deg=0.85`, `150/150` unified slits (`ell=16,32,64`), `120/120` `mod_low` cleaved, `0/120` random-init, `0/120` subcritical, `0/120` wall, `0/80` ER null.
- **Recorded non-blocking `P2` guardrails (carried verbatim into final reporting):**
  1. `K*` prose typo (`1.4742702965...` vs actual computed `1.4742699695...`) — code uses exact computed value; report exact `1.474270` in final write-up.
  2. Report empirical tolerance growth (`tol_128 / tol_32`) honestly as consistent with `O(L²)` rather than a measured power-law exponent (since `>= 8×` allows `~L^1.5` and `L = 32` living crossing is depressed by finite size).
  3. Leftover minor header/docstring phrasing ("Exact" on Thms 4–5 docstrings and "Strang-Split" section header in `physics.py`) left untouched to preserve the approved bundle SHA.
  4. Bootstrap resampling seed `799_001` is shared across smoke/confirm (resamples finished rows only; zero leakage).
  5. `work_auto = 0.0` metadata remains un-scored in `summary.json`.
  6. Gate 4B additive-noise ratio at `L = 128` (`>= 2.0`) had the tightest margin (`~2.48–2.77`, ~0.1% bootstrap tail risk).
