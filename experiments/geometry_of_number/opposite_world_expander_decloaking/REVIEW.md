# Pre-Run Independent Adversarial Review Log — Experiment `R-J20`

- **Experiment:** `R-J20` (`opposite_world_expander_decloaking` + `opposite_world_expander_decloaking_proof`)
- **Independent Referee:** Cold-start `Claude Opus 5.6` (`effort: high`)
- **Locked Pre-Run Bundle SHA-256 (12 files):** `cd7ac88ebc2d1354d0630975dcac68b2eaeb545619d31a37b1aca7c94dc99445`
- **Final Pre-PIN Status:** **`APPROVED FOR PIN`** (`0 P0`, `0 P1`, bounded 2-round pre-run review)

## Round 1 — Full Scientific, Formal & Code Audit

- **Verdict:** `CHANGES REQUESTED (0 P0, 2 P1)`
- **Verification Executed by Referee:** `check.py` (`-B -O` & `-B`: `10/10` declarations, `0 sorry`, standard axioms only), `unittest` (`-B -O` & `-B`: `7/7 OK`), `--print-bundle-sha`, `--smoke --workers 8` (`PASS 4/4 gates, 37/37 checks, 6/6 invariants`), zero local path leaks, off-split probes (`>= 10_850_000`, never touching sealed seeds `850_000..899_999`).
- **Findings & Resolutions:**
  1. **`P1-1` (Gate 4 stronger static baselines & honest framing):** Referee demonstrated that on a noise-free flat 2D sheet, a one-pass local triangle-holonomy check (`Tr(holonomy)/D > 0.999`) classifies healthy edges with `F1 = 1.000` at every clutter level without dynamics, and unrounded row-normalized Connection-Laplacian projectors (`ranks D, 2D, 4D`) score substantially higher than polar-rounded top-`D` sync (with rank-`4D` overtaking Living at `6×` clutter).
     - **Fix:** Added `static_spectral_baselines_so` (`polar_D` + unrounded row-normalized `proj_D`, `proj_2D`, `proj_4D`) and `triangle_holonomy_baseline` (`fixed > 0.999`, oracle F1, AUROC) to `physics.py`, logged on every Gate 4 world in `run.py`, summarized in `score.py` `g4_metrics["by_dc"]`, removed `"Non-Reducible"` throughout, renamed Gate 4 to `gate4_heavy_clutter_living_vs_frozen_and_spectral`, explicitly scoped Gate 4 checks to Frozen `SO(8)` and Polar-Rounded Top-`D` Sync, and added an explicit noise-free static-solvability disclosure in `PROTOCOL.md`.
  2. **`P1-2` (Theorem 8(2) prose accuracy):** Referee noted that Lean Theorem 8(2) assumes unit drop `|v(src) - v(dst)| = 1` across each bypass edge (covering step potentials or direct pin-to-pin bypasses, not relaxed multi-hop series paths).
     - **Fix:** Reworded Theorem 8(2) accurately in `OppositeWorldExpanderDecloaking.lean`, `check.py` scope string, and proof `README.md`, polished Lean P2 wording notes (`~15.04×` / `~15.25×` Theorem-4 ratio, conditional corollary, `B_D ⊂ O(D)`), and regenerated `receipt.json`.
  3. **Adopted R1 `P2` Enhancements:** Added `commuting_so2x4_D8` (`SO(2)^4 ⊂ SO(8)` Abelian maximal-torus control at `D = 8, dc = 24`) as the 4th Gate 3B control arm (`n_g3b = 5` DEV / `6` confirm, Holm-4 sum-permutation test), logged Gate 2 Frozen phase accuracy (`acc_frz`), renamed `exact_one_sided_sum_perm_p`, tested `R_u1_cf` specifically on `[0, 6]`, removed duplicate/hard-coded invariants (`5` non-duplicated structural invariants), and hardened `split_u1_K_err <= 5e-2` and `g4_dc32` `liv_g_rel_mean <= 0.25` (`median <= 1e-3`).

## Round 2 — Final Pre-PIN Verification

- **Verdict:** `CHANGES REQUESTED (0 P0, 1 P1)` — explicitly **conditional `APPROVED FOR PIN` without a third referee round** upon applying the single `P1-3` fix.
- **Confirmed Resolved:** `P1-1` (`Resolved`), `P1-2` (`Resolved`), `commuting_so2x4_D8` (`Sound`), Lean (`10/10` `-B -O` & `-B`), unit tests (`7/7`), zero path leaks.
- **New Finding & Resolution:**
  1. **`P1-3` (Gate 3A zero-floor tie at `D = 6` and `D = 8`):** Strict `>` between `D = 6` and `D = 8` caused a false `FAIL` whenever both `D = 6` and `D = 8` hit exact `0.0` clutter survival (`P ≈ 0.21` over 48 off-split worlds/arm).
     - **Fix:** Updated `_check_g3a_clutter_monotone` in `score.py` to enforce strict `>` across `D = 2 > 3 > 4 > 6` and `>=` from `D = 6` to `D = 8` (alongside the separate `D = 8 <= 0.005` check), updated `PROTOCOL.md`, fixed the stale `score.py` docstring (`5 structural invariants`), and added unit-test coverage in `test_07`.
  2. **Key `P2` Scientific Insight Recorded:** Referee verified in an off-split torus scaling test (`SO(2)^4`, `SO(2)^16`, `SO(2)^32`) that the mechanism is trace-variance concentration (`E[c²] = 1/D²` on `SO(D)` vs `1/D` on `SO(2)^(D/2)`), which full `SO(8)` achieves at `D = 8` whereas a commuting torus requires `D = 64` (`SO(2)^32`). Recorded accurately in `PROTOCOL.md`.
- **Pre-PIN Final Verification:** Re-ran `check.py` (`-B -O` & `-B`: `10/10`), `unittest` (`-B -O` & `-B`: `7/7`), `--print-bundle-sha` (`cd7ac88ebc2d1354d0630975dcac68b2eaeb545619d31a37b1aca7c94dc99445`), and path-leak grep (`NO_PATH_LEAKS_OK`).
