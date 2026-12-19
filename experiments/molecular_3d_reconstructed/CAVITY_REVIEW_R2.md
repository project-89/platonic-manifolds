# M3D-21 (`cavity01`) — Round-2 Pre-Run Independent Verification Audit Log

- **Auditor:** Independent cross-provider audit (Astra, `codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, strictly read-only & outcome-blind)
- **Preregistration Commit 1:** `3d663303ae704688fb9f9379a5fa7116be3bf1d8` (byte-identical)
- **Lean 4 Companion SHA-256:** `d5a24c6ae626fd05df1a4861dff9f554367d3cbc48ca312b6433af6a889bee86` (`9/9` theorems, `0 sorry`, standard axioms only)
- **Audited 10-File Snapshot SHA-256:** `17f379cacbf48cf28a0cea4c7e49df2b07dc017bb1dbb56374fa21802c6108fe`
- **Round-2 Verdict:** **`GO`** (`0 P0 · 0 P1 · 1 P2`)
- **Confirmatory Execution Status at Lock:** Unopened (zero held-out predictive scores computed)

---

## Round-1 Remediation Verification

| R1 Finding | R2 Verification |
|---|---|
| #1 (P1) Sham refinement certification | **Resolved.** All confirmatory and switching shams enforce 512-step refinement certification and locked tolerances (`dx <= 1e-4`, `dE <= 1e-7`), recording `all_refine_checked`, `max_refine_dx_inf`, and `max_refine_dE`. |
| #2 (P2) Switching `t = 0` parity | **Resolved.** Both switching directions verify all 16 sham trajectories against `wrong_env_frozen` at `t = 0` within `1e-12`. |
| #3 (P2) Accepted-substep diagnostics | **Partially resolved (non-blocking P2 retained below).** Accepted bisected substeps are accumulated in-loop and collapsed trajectories report `refine_checked = False`. |
| #4 (P2) Holm boundary convention | **Resolved.** Raw and Holm-5 decisions consistently use historical inclusive `<= ALPHA`, verified by exact-boundary unit test. |
| #5 (P2) Spectral PRESS nullspace basis | **Resolved.** Explicit Householder orthonormal basis of `1^perp` handles rank-deficient PSD kernels cleanly, verified by rank-1, zero-kernel, and Cholesky parity tests. |

## Non-Blocking Residual P2 Caveat Preserved at Lock
- In `cavity_physics.py`, `min_pot_step` is initialized to `0.0` (so strictly positive minimum increments report `0.0` while any negative step down to `-ASCENT_TOL` is captured accurately), and `cav_shadow` evaluates gradients at start and endpoint rather than intermediate steps (limiting `max_euler_res` coverage on the shadow control). Neither affects ascent enforcement, refinement certification, or any confirmatory decision. Retained unmodified to preserve the exact audited 10-file snapshot SHA-256 `17f379cacbf48cf28a0cea4c7e49df2b07dc017bb1dbb56374fa21802c6108fe`.

## Pre-Lock Checks
- Unit tests (`test_cavity.py`): `5/5 PASS` under `-B` and `-B -O` (including all 25 input digests, 3,751-key exclusion universe, all 19 cohort SHA-256 seals, and outcome-blind chart ranks).
- Absolute workstation path leaks: `0`.
