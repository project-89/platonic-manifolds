# R-X9 Replay and Independent Verification Instructions

All confirmatory runs, summary checks, and genuine bit-exact trajectory replays bind strictly to the locked pre-run commit `58f047e87d1ca597741a89c04e088c2f4c75cad1` and pinned Foundation commit `8ba896d6a1a05bea18e46e680930f38a9d06ddd2`.

## 1. Verify the 39-Declaration Lean 4 Proof Packet

Checkout Foundation at `8ba896d6a1a05bea18e46e680930f38a9d06ddd2` (with built `.lake` artifacts, Lean `v4.31.0-rc1`, Mathlib `d568c8c09630de097a046763c17b9ea99f95f950`) and verify both standard and optimized Python modes:

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/arith_clash_proof/check.py --foundation ../foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/arith_clash_proof/check.py --foundation ../foundation
```

Expected output (both runs): `PASS 39 Lean 4 declarations verified (0 sorry, standard axioms only)`.

## 2. Run Dual-Mode Unit, Conservation, Statistical, and Causality Tests

```sh
.venv/bin/python -B -m experiments.geometry_of_number.arith_clash.test_arith_clash
.venv/bin/python -B -O -m experiments.geometry_of_number.arith_clash.test_arith_clash
```

Expected output (both runs): `10/10` checks pass (including production-seed isolation guard, exact Cayley orthogonality, Bessel GL quadrature accuracy, CLR 4/r death-line checks, matched causal fork invariants, and statistical inference checks).

## 3. Strict Execution-Pin Check and Genuine Full Bit-Exact Replay

Because subsequent archive/documentation commits advance `main` beyond the locked source pin, check out the exact locked commit in a sibling worktree *outside* `coherence-lattice/` and point `--check` and `--replay` at the committed raw archive:

```sh
git worktree add --detach ../coherence-worktrees/rx9-pin-58f047e 58f047e87d1ca597741a89c04e088c2f4c75cad1
cd ../coherence-worktrees/rx9-pin-58f047e

ARCH=/path/to/platonic-manifolds/results/geometry_of_number/arith_clash/run
PY=/path/to/platonic-manifolds/.venv/bin/python

# Fast locked execution-pin manifest + exact report recomputation (-B and -B -O)
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -m experiments.geometry_of_number.arith_clash.run "$ARCH" --check
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -O -m experiments.geometry_of_number.arith_clash.run "$ARCH" --check

# Genuine full bit-exact trajectory replay (-B -O; reruns dev selection + all 65 NPZ archives + JSON reports)
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -O -m experiments.geometry_of_number.arith_clash.run "$ARCH" --replay
```

## 4. Verify Archive Digests

```sh
cd results/geometry_of_number/arith_clash
shasum -a 256 -c SHA256SUMS
```

- Locked source commit (`PIN`): `58f047e87d1ca597741a89c04e088c2f4c75cad1`
- Pre-run source bundle SHA-256: `575ea19c5b62072f6cab7b829525db567700c46062715736f99b1b6e72fdc5a5`
- Immutable raw archive commit: `d9edc9a05417847f9bc2b5d9d949a4df6577e321` (70 files: 65 `.npz` archives, 4 `.json` receipts, `receipts.sha256`)
- Raw `receipts.sha256` SHA-256: `6d8863a059359ec3b9153d289a4ed265c8a21a925b574787033423ce0967a8d5`
- Runtime recorded in `run/runtime.json`: `1445.5 s`, `peak_rss_native = 204062720` bytes (Python `3.11.7`, NumPy `2.4.6`, SciPy `1.17.1`, `darwin/arm64`).
- Confirmed genuine full deterministic replay (`-B -O` from detached `rx9-pin-58f047e` worktree): `PASS locked genuine full deterministic replay (65 NPZ archives + JSON reports bit-exact)`.
