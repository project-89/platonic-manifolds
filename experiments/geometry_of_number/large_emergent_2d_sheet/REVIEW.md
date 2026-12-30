# Independent Pre-Run Adversarial Audit Record — Experiment `R-J18`

## Round 1 — Cold-Start Adversarial Audit (Opus 5.6, `claude-opus-5-6`, `effort: high`)

- **Disposition:** **`REVISIONS REQUIRED`** (`0 P0 / 5 P1 / 11 P2`)
- **Bundle Audited:** `7bd53f7e94f8bff3218b6efdcc07ac9e9a660c195e9a38908556e179f80847a7`
- **Summary:** Core 2D coupled living physics, Gauss continued-fraction Bessel ratio, Jacobi-PCG shortcut solver (`<= 7.1e-12` vs LU), and confirmatory-scale referee probes (`L = 256` `Schur >= 0.9992`, `128×128` noisy zoom `40/40` in both noise units, `64×64` coarse DtN `~26,000×`) passed with `0 P0`. Five `P1` defects were raised:
  - `P1-1`: Gate 3B compared adaptively zoomed Schur against un-zoomed coarse Rigid (matched zoomed Rigid achieved `1.0000002` parity on single-column cuts).
  - `P1-2`: Lean Theorem 2 required `|circ| >= π`, slightly above simulated `2 A_0 <= 3.14`, and "deductively unavoidable tearing" overstated instantaneous negative drift.
  - `P1-3`: Ten structural/algebraic/design-control identities were counted in the empirical score tally.
  - `P1-4`: Lean docstrings/README/scope overstated Theorems 5, 7, 8, and 9 relative to their exact formal statements.
  - `P1-5`: Gate 2 at `L = 256` had `4` worlds with `1` noise draw (`6.9%` chance failure risk on the `0.15` AUROC margin).

### Author Fixes Applied Before Round 2
- **P1-1:** Scored Gate 3B apples-to-apples coarse-only Schur vs coarse-only Rigid (`err_rigid_mean / err_schur_coarse_mean >= 1000×`, renamed `g3b_2d_dtn_coarse_schur_beats_coarse_rigid_by_1000x`), added matched 1-slab zoomed Rigid (`lam1_rigid_zoomed`, `err_rigid_zoomed`), and disclosed zoomed parity in `PROTOCOL.md` & unit tests.
- **P1-2:** Weakened Lean Theorem 2's hypothesis to `13/5 <= |d1 + d2 - d3 - d4|` (`2.60`, proving `cos(13/20) < 4/5` via `Real.cos_bound` in Theorem 1) and narrowed the conclusion wording to instantaneous negative `Foundation.CLR` drift on at least one edge.
- **P1-3:** Separated all 10 structural/algebraic/design-control identities into `summary["structural_invariants"]`, leaving `40` scored numerical/empirical checks (`7 + 13 + 10 + 10 = 40`), and replaced the two variational/zero-baseline Gate 2 Holm contrasts.
- **P1-4:** Aligned docstrings, `README.md`, `check.py` scope, and `PROTOCOL.md` verbatim with Lean Theorems 2, 5, 7, 8, and 9; regenerated `receipt.json` (`10/10` verified `-B` and `-B -O`).
- **P1-5:** Raised `L = 256` to `6` worlds and averaged Gate 2 noisy AUROCs over `G2_NOISE_DRAWS = 25` preregistered matched draws per world with separate independent random streams for fixed-absolute (`seed + 700000`) and fixed-relative (`seed + 710000`) noise.
- **P2 cleanups:** Labelled the split-step integrator first-order and compared against an independent unsplit RK2 reference (`dt = 0.005`); removed all `assert`s in Python in favor of `raise ValueError`; added full threshold parity and caveats to `PROTOCOL.md`; blocked `--confirm` from overwriting a non-empty archive directory.

---

## Round 2 — Final Pre-Run Verification (Opus 5.6, `claude-opus-5-6`, `effort: high`)

- **Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 5 P2`)
- **Locked Bundle Digest (`pre_run_bundle_sha256`):** `b4f2e6462e89ab506a1039e841d69943d008fa2f73f2a955b06508ca2cd7663a`
- **Resolution:** All 5 Round 1 `P1` items verified **Resolved** (`10/10` Lean declarations `-B`/`-B -O`, `6/6` unit tests `-B`/`-B -O`, `DEV --smoke` `4/4` gates / `40/40` checks + `10/10` structural invariants `PASS` in `31.61s`, `40` DEV / `81` CONFIRM unique disjoint seeds, zero path leaks, clean Foundation pin `e62d4f1b...`).
- **Non-blocking `P2` write-up guardrails preserved for post-run docs (locked bundle untouched):**
  1. In Gate 2's paired `noisy_abs_sep_*` Holm contrasts, shared noise draws cancel in the difference (`<= 2.2e-16`), so cite them as noise-free separation contrasts while citing the 25-draw noisy AUROCs as the noise-robustness evidence.
  2. In Gates 3A & 4A finite slits, the two end plaquettes have flux `A_0 ≈ 1.5 < 2.6`, so Theorem 2 covers every *interior* seam plaquette (and every seam bond touches at least one covered interior plaquette).
  3. `g1_thm2` tests the implementation of Lean Theorem 2 (numerical/solver verification, not independent empirical evidence).
  4. In Gate 3A noise-free zoom, disclose that `Living-Fourier` also achieves `100%` noise-free recovery alongside `Living-Schur` and `Living-Rigid`.
  5. Gate 3B's `err_rigid / err_schur_coarse` ratio grows with severing depth as `λ_1^(fine) → 0`; frame it as coarse Rigid missing the soft mode rather than a universal constant factor.

---

## Replay Determinism Incident & Fresh Unseen-Seed Re-Pin (`PIN-v2`)

- **Incident (`PIN-v1 = 4d98aba8`, `ARCHIVE-v1 = 1f5d1bdd`):** The initial sealed confirmatory run on seeds `500,000..599,999` completed in `120.82s` with **`PASS` (`4/4` gates, `40/40` empirical checks, `10/10` structural invariants)**, but bit-exact `--replay-verify` failed on `summary.json` due to a `8.89e-21` (1 ULP) difference in Gate 3B's `lam1_fine` caused by `scipy.sparse.linalg.eigsh` using ARPACK's unseeded default starting vector `v0`. All other gates (`G1`, `G2`, `G3A`, `G4A`, `G4B`) verified bit-exact deterministic.
- **Transparent Remediation (zero physics, math, or threshold changes):**
  1. Preserved all 4 `v1` receipts untouched in git history (`1f5d1bdd`) and moved them via `git mv` to `results/geometry_of_number/large_emergent_2d_sheet_v1_unseeded_eigsh/` (zero bytes deleted).
  2. Passed explicit deterministic `v0 = np.random.default_rng(seed + 860000).standard_normal(L_fine.shape[0])` into `eigsh` in `physics.py` and added a bit-exact repeat check to `test_g3b_coarse_win_and_zoomed_parity`.
  3. Permanently retired `500,000..599,999` (guarded in `assert_disjoint_splits`) and rotated `CONFIRM` to a brand-new unseen seed pool `600,000..699,999` for clean `PIN-v2` → `ARCHIVE-v2` execution and `-B -O` / `-B` bit-exact replay verification.

