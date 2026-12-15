# M2D-I4 · CUDA replay

**PRELIMINARY / EXPLORATORY** · The size comparison reuses the development
set. The Colab session ran from a clean checkout of `6b3d7d1` with
the portable numeric bundle locked at `7a31726`. No GPU is needed for
recomputing scores, effect intervals or the local versus CUDA comparison.
The frozen [protocol](PROTOCOL.md) specifies the order, readouts, controls
and bootstrap. The 14B point is the prespecified optional extension.
There was no 32B run.

## Recalculate from the downloads

From the repository root with the [I4 environment](../molecular_2d_triples/REPLAY.md)
and no other checkout on the Python import path, run

```sh
set -e
x=experiments.molecular_2d_gpu
r=results/molecular_2d_gpu/cuda
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -m "$x.verify_cuda" "$r"
python -O -m "$x.verify_cuda" "$r"
python -m "$x.independent_cuda" "$r"/qwen-{1.5,0.5,3,7,14}.zip
python -m "$x.winners" "$r"
python -m "$x.view_cuda"
python -m unittest "$x.test_report" "$x.test_colab" "$x.test_cuda"
python -O -m unittest "$x.test_report" "$x.test_colab" "$x.test_cuda"
```

The ZIPs are the original Colab downloads. Read them in execution order
(1.5B, 0.5B, 3B, 7B, 14B). Each contains the raw `scores.npz`, checkpoint
metadata `run.json` and cumulative `progress.json`. [Verification](verify_cuda.py)
checks the input and score digests, token order, site, hardware consistency,
revision and causal checks. It recalculates all intermediate and final
summaries. A single bootstrap draw carries every drug in a set, every
arm and every checkpoint. The 63 donor decisions per model thus contribute
21 resampling units.

[Backend comparison](compare.py) contrasts **CUDA with the original MLX
run** on 1.5B. It is separate from the earlier local PyTorch MPS versus MLX
comparison in the parent directory. Raw comparisons use three supplied
names. The gain readout subtracts the unpatched log score per candidate
before ranking. The [switch diagnostic](winners.py) was added after the
first downloads. It counts how often a patch actually changes the selected
name relative to the unpatched prompt. Ties within 1e−6 count separately.
This analysis is descriptive and carries no additional decision rule.

## How the GPU run was launched

**PRELIMINARY / EXPLORATORY** · One Colab A100 session, default four
complete triples per batch, BF16, no CPU offload or quantization.
The invocation below describes the paid run. It is unnecessary for offline
verification. Each checkpoint runs in a new process with its own weight
cache, downloads its ZIP to local storage and then yields to the next size.

```sh
python3 experiments/molecular_2d_gpu/colab.py run "$OUT" --through 14 --gpu A100 --minutes 40
```

Use a fresh external output path. Run the checks on the returned ZIPs
with `python -m experiments.molecular_2d_gpu.verify_cuda "$OUT" --write`
to materialize the summary and parity report. The [launcher](colab.py)
requests shutdown in its cleanup block. Numerical reproducibility across
accelerators and library builds is empirical. Archive timestamps and
runtime telemetry vary between sessions.
