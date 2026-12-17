# R-X8 Replay and Independent Verification Instructions

All confirmatory runs, summary checks, and genuine bit-exact trajectory replays bind strictly to the locked pre-run commit `8e4bc3914d683401f304b1b97924c220f50fb05d` and pinned Foundation commit `bd996ab3879e9ecc0c87df4bdaac0313d886297e`.

## 1. Verify the 31-Declaration Lean 4 Proof Packet

Checkout Foundation at `bd996ab3879e9ecc0c87df4bdaac0313d886297e` (with built `.lake` artifacts) and verify both standard and optimized Python modes:

```sh
PATH="$HOME/.elan/bin:$PATH" python3 -B experiments/geometry_of_number/river_flood_proof/check.py --foundation ../foundation
PATH="$HOME/.elan/bin:$PATH" python3 -B -O experiments/geometry_of_number/river_flood_proof/check.py --foundation ../foundation
```

Expected output (both runs): `PASS 31 Lean 4 declarations verified (0 sorry, standard axioms only)`.

## 2. Run Dual-Mode Unit, Conservation, Statistical, and Causality Tests

```sh
.venv/bin/python -B -m experiments.geometry_of_number.river_flood.test_river_flood
.venv/bin/python -B -O -m experiments.geometry_of_number.river_flood.test_river_flood
```

## 3. Strict Execution-Pin Check and Genuine Full Bit-Exact Replay

Because subsequent archive/documentation commits advance `main` beyond the locked source pin, check out the exact locked commit in a sibling worktree *outside* `coherence-lattice/` and point `--check` and `--replay` at the committed raw archive:

```sh
git worktree add --detach ../coherence-worktrees/rx8-pin-8e4bc39 8e4bc3914d683401f304b1b97924c220f50fb05d
cd ../coherence-worktrees/rx8-pin-8e4bc39

ARCH=/path/to/platonic-manifolds/results/geometry_of_number/river_flood/run
PY=/path/to/platonic-manifolds/.venv/bin/python

# Fast locked manifest + exact report recomputation (-B and -B -O)
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -m experiments.geometry_of_number.river_flood.run "$ARCH" --check
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -O -m experiments.geometry_of_number.river_flood.run "$ARCH" --check

# Genuine full bit-exact trajectory replay (-B -O; reruns dev selection + all 35 NPZ archives + JSON reports)
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$PY" -B -O -m experiments.geometry_of_number.river_flood.run "$ARCH" --replay
```

## 4. Verify Archive Digests

```sh
cd results/geometry_of_number/river_flood
shasum -a 256 -c SHA256SUMS
```

- Locked source commit (`PIN`): `8e4bc3914d683401f304b1b97924c220f50fb05d`
- Pre-run bundle SHA-256: `bdc9ffb6218a6b3c63584b353116f1ec2c6e4de168bf71cb7db4f3e4a5057ad1`
- Raw archive commits: `c79b85d2b42b2b84ced3b83540dac633ac398b3f` (JSON) and `5e7796e78ef0a1b336527f7bf9ea27b9614fd8d3` (35 `.npz` archives)
- Raw `receipts.sha256` SHA-256: `b61d34e46a10278fc3ecffa04ff71635fbf94a384deca118790e0f5c1d5d20da`
- Runtime recorded in `run/runtime.json`: `399.16 s`, `peak_rss_native = 436813824` bytes.
