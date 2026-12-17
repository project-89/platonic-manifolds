# Replay the missing-member test

Start with the original design. The experiment and its replay use separate copies. The later explanation and illustration can be checked without changing either copy.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** From the Platonic Manifolds root use CPython 3.11.2 with NumPy 2.3.5 and SciPy 1.17.0 on Darwin arm64 for the recorded byte replay. The source lock includes all files in both original design folders. Use fresh archives as shown. Changes to platform metadata or numerical libraries may change bytes. The timing logs are outside the byte comparison.

```bash
set -euo pipefail
g=experiments/geometry_of_number
d=$g/role_blind
z=results/geometry_of_number/role_blind
p=python3
pin=bdba7e33eb8c71e6947f790038589eda4bf5ec77
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for flag in -B -O; do
  "$p" -B "$flag" -m unittest experiments.geometry_of_number.role_blind.test_blind
done
repo="$PWD"; work=$(mktemp -d); echo "$work"
m=experiments.geometry_of_number.role_blind
for stage in run replay;do
  mkdir "$work/$stage-src"
  git archive "$pin" "$d" "$g/living" |tar -x -C "$work/$stage-src"
  (
    cd "$work/$stage-src"
    flag=-B; if test "$stage" = replay;then flag=-O;fi
    "$p" -B "$flag" -m "$m.run" "$work/$stage" --repo "$repo" --pin "$pin" > "$work/$stage-time.json"
    "$p" -B -O -m "$m.run" "$work/$stage" --check
    (cd "$work/$stage" && shasum -a 256 -c receipts.sha256|tail -1)
    cat "$work/$stage-time.json"
  )
done
diff -qr "$work/run" "$work/replay"
echo 'Byte replay passed'
diff -qr "$work/run" "$repo/$z/run"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
"$p" -B -m "$m.figure"
```

For a rescore without new simulations use the following commands. The second replays the separate full-table calculation and checks the comparison page.

```sh
python3 -B -O -m experiments.geometry_of_number.role_blind.run results/geometry_of_number/role_blind/run --check
python3 -B -O -m experiments.geometry_of_number.role_blind.figure
```

### Reading the archive

**PRELIMINARY / EXPLORATORY.** See the [source lock](../../../results/geometry_of_number/role_blind/run/lock.json), [report](../../../results/geometry_of_number/role_blind/run/report.json) and [whole archive inventory](../../../results/geometry_of_number/role_blind/SHA256SUMS). Load arrays with `numpy.load` and the default pickle prohibition.

- `run/{live,frozen,fine}.npz` records oscillator and bond states, release forces, capital and external clamp work. The three probe classes have zero, one and two other sites clamped high.
- `run/d{dim}_{seed}.npz` contains the key. Entry `ids[k-1]` renames the positive bit mask k. The last column of `roles` gives the union. The rows of `events` have the same order with their members sorted. `outputs` records the union at the original root and then at each alternative root.
- Files with suffix `_1`, `_2` or `_3` preserve the observed rows for each nested budget. `lookup` maps a pair to the visible third site or −1. Read each symmetric grid once, above its diagonal. In `live`, `fine`, `frozen`, `direct` and `pair` the value −1 means already visible or unanswered. `votes` counts witnesses. Check arrays compare explicitly summed readings with response classes. The scoring groups are reconstructed from the hidden file only after prediction.
- `_trade` uses the first seed at each size. It adds the original and alternative withheld events as `old` and `new`.
- The [post hoc checker](figure.py) uses direct incidence of the full table under the first naming. [Full-table counts](../../../results/geometry_of_number/role_blind/full.json) are outside the precommitted run. Only the partial-mask report enters the [chart](../../../results/geometry_of_number/role_blind/comparison.html).

**PROVEN (Lean 4) under the stated premises.** Follow the [original proof replay](../role_blind_proof/README.md) and the [later extension](../overcompletion/README.md) in a prebuilt Foundation environment. These checks concern the mathematical rule. The numerical trajectories and the implementation have separate empirical checks.
