# Reproduce the connection and memory tests

The first calculation asks whether supporting a connection helped the same clocks settle. The second asks which of two histories a disturbance reveals. Each trial is kept, including harmed starts, ties and any incomplete resolutions. You can recompute both verdicts directly from the saved measurements.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Use CPython 3.11.7, NumPy 2.4.6, SciPy 1.17.1 on Darwin arm64 for same-stack byte comparison. Run from the Platonic Manifolds root. The source archive includes the existing simulator and pre-run specifications. The lock rejects any byte or file list change. Use new destinations. Timing and peak memory are kept outside the deterministic scientific files.

```sh
set -eu
export PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
repo="$PWD"
pin=1d1fa21162d92f0407f6b7aa0c647f3500e7562a
n=experiments/geometry_of_number
m=experiments.geometry_of_number.trace
z="$repo/results/geometry_of_number/trace"
work=$(mktemp -d)
mkdir "$work/src"
git archive "$pin" "$n/living" "$n/trace" | tar -x -C "$work/src"
(cd "$z" && shasum -a 256 -c SHA256SUMS)
python3 -B -m "$m.inspect_results" "$z"
cd "$work/src"
python3 -B -m unittest "$m.test_memory" "$m.test_weak"
python3 -B -O -m unittest "$m.test_memory" "$m.test_weak"
python3 -B -m "$m.run" "$z/run" --check
python3 -B -m "$m.run" "$work/run" --repo "$repo" --pin "$pin" > "$work/run_time.jsonl"
python3 -B -O -m "$m.run" "$work/replay" --repo "$repo" --pin "$pin" > "$work/replay_time.jsonl"
python3 -B -O -m "$m.run" "$work/replay" --check
diff -qr "$work/run" "$work/replay"
diff -qr "$work/run" "$z/run"
```

**PRELIMINARY / EXPLORATORY · Files.** Source SHA-256 covers the sorted indented JSON file-hash mapping in `lock.json`, including its final newline. The two JSONL logs give elapsed seconds and peak resident bytes cumulatively by stage. The NPZ files are arrays readable with `allow_pickle=False`.

- For weak starts see [WEAK.md](WEAK.md). The common prefix ends just before the intervention. Branches include the instant just after support and both deadlines. The fixed comparison includes the initial state. Keys `x` and `k` have axes checkpoint, draw, site or row. `target_row` and `other_row` are prospective. `risk` is the primary subset. `match` marks where the equal-capital comparison was possible.
- For mirrored histories see [PROTOCOL.md](PROTOCOL.md). Axes of `pulses` are event, stream, product row. Streams are adjacent pairs. `event` records both ends of every inter-event leg. `wash` begins just after the last pulse. In `wN_ARM_x` the wait index N ranges from 0 to 4. Axes are read time, probe (quiet, +.02, −.02, +.01, −.01), stream and site. Replace `x` by `k` for bonds. `F`, `tau` and `rate` omit the last axis. Every read arm begins at its own starting state. The controls beyond natural and reset are run at N=2.
- [Inspection code](inspect_results.py) checks the post hoc summaries and interactive figure. It does not change locked decisions. To regenerate them use `--write` on a fresh directory containing a copy of `run/`.
