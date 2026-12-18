# R-X10 Replay and Independent Verification Instructions

All confirmatory runs, summary checks, and genuine bit-exact trajectory replays bind strictly to the locked pre-run commit `c1c547582d22460c8b12f78e5b4a5ba91b50b27f` and pinned Foundation commit `9cc45d6908cbe4944e436631ac2f9acaf7e82a65`.

## 1. Verify the 33-Declaration Lean 4 Proof Packet

Check out Foundation at `9cc45d6908cbe4944e436631ac2f9acaf7e82a65` (with built `.lake` artifacts, Lean `v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`) and verify both standard and optimized Python modes:

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/faithful_crystal_proof/check.py --foundation ../foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/faithful_crystal_proof/check.py --foundation ../foundation
```

Expected output (both runs): `PASS 33 Lean 4 declarations verified (0 sorry, standard axioms only)`.

## 2. Run Dual-Mode Unit, Conservation, Statistical, and Causality Tests

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -W error -m experiments.geometry_of_number.faithful_crystal.test_faithful_crystal
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B -O -W error -m experiments.geometry_of_number.faithful_crystal.test_faithful_crystal
```

Expected output (both runs): `ALL 9/9 R-X10 UNIT TESTS PASSED` with zero warnings (covering `A_4`/`S_4` Cayley tables, production-seed isolation across all 184 seeds, InfoNCE $O(D)$ invariance and gradient finite differences, Bessel GL quadrature and Cayley orthogonality, living free-capital ascent and conservation, causal step-1250 fork and literal restoration identities, snapshot betrayal shock restoration, consistent mean-null statistical inference edge cases, exact corrupted `A_4 → Z_3` and `S_4 → Z_2` quotient shadow detection, and consistent monotone regularized IRLS Procrustes ascent).

## 3. Strict Execution-Pin Check and Genuine Full Bit-Exact Replay

Because subsequent archive and documentation commits advance `main` beyond the locked source pin, check out the exact locked commit in a sibling worktree *outside* `coherence-lattice/` and point `--check` and `--replay` at the committed raw archive:

```sh
git worktree add --detach ../coherence-worktrees/rx10-pin-c1c5475 c1c547582d22460c8b12f78e5b4a5ba91b50b27f
cd ../coherence-worktrees/rx10-pin-c1c5475

ARCH=/path/to/platonic-manifolds/results/geometry_of_number/faithful_crystal/run
PY=/path/to/platonic-manifolds/.venv/bin/python

# Fast locked execution-pin manifest + exact report recomputation (-B and -B -O)
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -m experiments.geometry_of_number.faithful_crystal.run "$ARCH" --check
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -O -m experiments.geometry_of_number.faithful_crystal.run "$ARCH" --check

# Genuine full bit-exact trajectory replay (-B -O; reruns dev selection + all 102 NPZ archives + JSON reports)
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -O -m experiments.geometry_of_number.faithful_crystal.run "$ARCH" --replay
```

## 4. Verify Archive Digests

```sh
cd results/geometry_of_number/faithful_crystal
shasum -a 256 -c SHA256SUMS
```

- **Locked source commit (`PIN`):** `c1c547582d22460c8b12f78e5b4a5ba91b50b27f`
- **Pre-run source bundle SHA-256 (13 files):** `9fd8084665235ab17868fb689f6bb74f2e9c7078a4adba7acfcaa98fa1f7e8e4`
- **Immutable raw archive commit:** `eb320615f008ec1f937cbccc4a47db33b2513793` (`107` files: `102` `.npz` archives, `4` `.json` receipts, `receipts.sha256`)
- **Raw `receipts.sha256` SHA-256:** `35989c46e6d200e696e3f9f0341be3802ccc29261429e85e036e225221824201`
- **Archived `report.json` SHA-256:** `2cc13bd2283484998de6c2f81c1c3f24d36deb8e2abbc81e881c797197d8b43d`
- **Runtime recorded in `run/runtime.json`:** `2755.43 s`, `peak_rss_native = 194,871,296` bytes (`Python 3.11.7`, `NumPy 2.4.6`, `SciPy 1.17.1`, `darwin/arm64`).
- **Confirmed genuine full deterministic replay (`-B -O` from detached `rx10-pin-c1c5475` worktree, `38m51s`):** `PASS locked genuine full deterministic replay (102 NPZ archives + JSON reports bit-exact)`.
