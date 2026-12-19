# M3D-21 (`cavity01`) — Round-1 Pre-Run Adversarial Audit & Remediation Log

- **Auditor:** Independent cross-provider audit (Astra, `codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, strictly read-only & outcome-blind)
- **Preregistration Commit 1:** `3d663303ae704688fb9f9379a5fa7116be3bf1d8`
- **Round-1 Snapshot SHA-256:** `2fceeac364208faf15cd7f02ed9f5de771a1b731df5b6ae49e9cf571c0b39400`
- **Round-1 Verdict:** `NO-GO` (`0 P0 · 1 P1 · 4 P2`)
- **Confirmatory Execution Status:** Unopened (zero predictive outcomes computed on `D1`, `D2`, or `D3`)

---

## Findings & Exact Remediations

### 1. P1 — Required sham trajectories bypassed 512-step refinement certification
- **Root cause:** `run_sham_trajectories` in `cavity_physics.py` passed `refine=False` unconditionally, allowing confirmatory shams in `H1`, `H2`, `H3`, and `H5` to bypass the locked `256` vs `512` refinement tolerance check (`dx <= 1e-4`, `dE <= 1e-7`).
- **Fix applied:**
  - Updated `run_sham_trajectories` (`cavity_physics.py`) to default to `refine=True`, pass `refine` and `refine_steps` directly to `evolve_cavity_clr`, and enforce `res["certified"] and ((not refine) or res["refine_checked"])`.
  - Passed `refine=refine` / `refine=True` for every confirmatory and switching sham call in `cavity_transfer.py`, and recorded `all_refine_checked`, `max_refine_dx_inf`, and `max_refine_dE` in every `cav_sham` and `switch_sham` diagnostic receipt.
  - Added regression assertions in `test_cavity.py` requiring `certified`, `refine_checked`, `refine_dx_inf <= 1e-4`, and `refine_dE <= 1e-7` on every sham trajectory.

### 2. P2 — Switching `t = 0` parity verified only the first sham
- **Fix applied:** Extended the `t == 0` switching parity guard in `cavity_transfer.py` (`_run_switch_direction`) to verify every enumerated sham trajectory (`switch_sham_0..15`) against `wrong_env_frozen` within `1e-12`.

### 3. P2 — Integration diagnostics omitted accepted bisected substeps & set `refine_checked` prematurely
- **Fix applied:**
  - Moved extrema accumulation (`max_budget_err`, `min_amp`, `min_d`, `max_cond`, `max_euler_res`, `min_pot_step`) directly inside the accepted-substep branch of `advance_substep` (`cavity_physics.py`).
  - Initialized `nom["refine_checked"] = False` in `evolve_cavity_clr` and set `nom["refine_checked"] = True` only when the refinement integration actually executes; added regression assertion in `test_cavity.py` verifying collapsed trajectories report `refine_checked=False`.

### 4. P2 — Holm boundary convention differed from historical M3D-20 (`< ALPHA` vs `<= ALPHA`)
- **Fix applied:** Standardized `cavity_summary.py` to the historical inclusive convention (`<= ALPHA`) matching `pauli_summary.py`, and added exact-boundary unit tests (`p_raw = 0.01000`, `p_holm5 = 0.05000`) in `test_cavity.py`.

### 5. P2 — Spectral PRESS assumed a simple nullspace for the constant eigenvector
- **Fix applied:** Replaced eigenvector-overlap removal in `fit_kridge_loocv` (`cavity_physics.py`) with an explicit Householder orthonormal basis `_mean_zero_basis(n)` of `1^perp` (`Q^T Q = I`, `1^T Q = 0`), diagonalizing `Q^T K Q` strictly inside `1^perp` while preserving the final Float64 Cholesky parity check at `lam*`. Added rank-1 and zero-kernel regression tests in `test_cavity.py`.

---

## Implementation Lock Notes Documented from R1
- Additional deterministic local-curvature step bisection guards in `cavity_physics.py`: `LOCAL_STEP_TOL = 3e-5`, `LOCAL_REL_TOL = 2e-3`, and intermediate midpoint stage `check_cond=False` (with exact SPD Cholesky enforcement on every midpoint stage and exact `eigvalsh` spectral conditioning `cond2 < 1e12` on every accepted step).
- `D2` separate appearance-language secondary width locked at `WIDTH_D2_LANG = 32` (below `D2` ZeroNN reference rank `54`).
- `D3` `465`-row generic-scaffold-disjoint sensitivity retains the fixed `536`-candidate gallery while restricting scored queries to the `465` generic-scaffold-disjoint rows.
