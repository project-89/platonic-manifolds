# Molecular 2D · Qwen2.5 GPU size pilot

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · CUDA pilot complete** · [Full results](CUDA_RESULTS.md)
and [interactive control comparison](../../results/molecular_2d_gpu/cuda/sizes.html).
On one A100, the direct 2D route matched 34/63 states at 7B and 30/63 at
14B. The 14B ZeroNN bridge ranked 30/63 names first against 22/63 with
unrelated donors and 27/63 through a Gaussian code bridge. The comparison
with Gaussian codes and the direct route's control-adjusted scaling
intervals include zero. [Replay all five archives](CUDA_REPLAY.md).

**PRELIMINARY / EXPLORATORY** · The original I4 comparison changed model
family along with size. This pilot changes the size of a frozen Qwen2.5
base checkpoint while keeping the molecules, tokenizer, intervention rule,
map width and scoring fixed. It uses the same development panel. It cannot
separate capacity from all differences in architecture or pretraining.

**PRELIMINARY / EXPLORATORY · Local portability check** · With the original
1.5B checkpoint, PyTorch on Apple Silicon and MLX picked the same nearest
state and highest raw name for each of 63 live molecular queries. Both
matched 24 states and ranked 23 correct names first. After subtracting
the unpatched host's preferences, both got 24 correct but agreed on 60
winners. Other arms changed as well. These are counts from 21 matched
triples with three donor roles per set. Rerun every size on the same
backend before comparing sizes. The local result establishes portability
of the assay at this checkpoint. It does not test scaling on NVIDIA GPUs.

[Notebook](../../notebooks/molecular_2d_qwen_colab.ipynb) ·
[Upload bundle](../../results/molecular_2d_gpu/m2d_i4_gpu.zip) ·
[Protocol](PROTOCOL.md) · [Model snapshots](models.json) ·
[Local report](../../results/molecular_2d_gpu/mps_report.json) ·
[Backend comparison](../../results/molecular_2d_gpu/parity.json) ·
[Review](REVIEW.md) · [SHA-256](../../results/molecular_2d_gpu/receipts.sha256)

**PRELIMINARY / EXPLORATORY · Reproduction** · The clean input replay
reproduced the ZIP byte for byte. A second [PyTorch run](../../results/molecular_2d_gpu/replay.json)
and a [run with the notebook's Transformers 4.57.6](../../results/molecular_2d_gpu/transformers4.json)
on the same Mac both reproduced the entire score archive byte for byte.
The latter used Accelerate 1.12.0, Hugging Face Hub 0.36.0 and Tokenizers
0.22.2. The runtime measurements are separate. The notebook format and
code cells passed local validation. Six tests passed under normal and
optimized Python, including mocked session success and timeout paths.

## Running on Colab

There are two entry points. Each uses the same 9.5 MiB bundle, derived
from the [I4 inputs](../molecular_2d_triples/README.md). It contains
only the needed coordinates, token arrays, controls, protocol and code.
The SHA-256 is
`ec63431aecd2aadcf6bd4d471f44467336ef88ae54ef53d12b57a0b37f6c667d`.
A session consumes compute units. Only launch within the approved budget.

- **Interactive notebook.** Open the local notebook in Colab and select
  a BF16 GPU. Upload the bundle when prompted. The initial selection is
  1.5B only. Choosing 7B runs the 1.5B bridge first, then 0.5B, 3B and
  7B. A completed checkpoint saves scores, metadata and the cumulative
  report as a separate ZIP. Retain each download. Disconnect the runtime
  after downloads complete.
- **Colab CLI.** From the repository root, use the existing ADC setup
  and a fresh output location. For example, the following explicitly
  requests a single L4 session with a 30-minute execution limit.

```sh
python3 experiments/molecular_2d_gpu/colab.py run "$OUT" --through 7 --gpu L4 --minutes 30
```

The CLI uses a unique session, uploads the same bundle, downloads each
result before launching the next size and requests shutdown in a finally
block. It never cycles through other assignments. The limit covers setup,
downloads and inference. A network failure or hard process termination
can interrupt shutdown. Check `colab --auth=adc sessions` after interruption.
The interactive notebook and CLI require an available GPU and network
access to the public pinned checkpoints. Neither path makes a Git push.

**HYPOTHESIS · Resource planning** · Require native BF16 support on the
selected accelerator. The code checks free memory against actual shard
bytes plus 4 GiB and disk space against shard bytes plus 3 GiB. This is
a lower bound. Allow room for activations and framework memory. The 7B
weights occupy about 14.2 GiB. At 14B they occupy about 27.5 GiB and at
32B about 61.0 GiB. Use a larger runtime for these optional extensions.
Each model gets its own process and temporary weights directory. There
is no automatic quantization or CPU offload.

## Reproducing the bundle and report

Use the [I4 preparation environment](../molecular_2d_triples/REPLAY.md)
for `PREP`. Supply the pinned 1.5B snapshot directory as `QWEN`.
Use a separate PyTorch environment for `TORCH`. The local reference
versions are in [run.json](../../results/molecular_2d_gpu/qwen-1.5-mps/run.json).
Execute the following from the root with an external scratch directory.
Keep unrelated project checkouts off the import path.

```sh
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
x=experiments.molecular_2d_gpu
r=results/molecular_2d_gpu
(cd "$r" && shasum -a 256 -c receipts.sha256)
"$PREP" -m unittest "$x.test_report" "$x.test_colab"
"$PREP" -O -m unittest "$x.test_report" "$x.test_colab"
src=$PWD
work=$(mktemp -d)
git clone -q --local --no-hardlinks . "$work/pm"
cd "$work/pm"
git switch --detach 7a31726
"$PREP" -m "$x.prepare" "$work/m2d_i4_gpu" "$QWEN"
cmp "$work/m2d_i4_gpu.zip" "$src/$r/m2d_i4_gpu.zip"
cd "$src"
"$TORCH" "$work/m2d_i4_gpu/ladder.py" 1.5 "$work/qwen" --device mps --local "$QWEN"
"$PREP" -m "$x.report" "$work/qwen" --output "$work/report.json"
"$PREP" -m "$x.compare" "$work/qwen" --output "$work/parity.json"
```

For a CUDA run, unpack each completed ZIP into its own directory. Pass
those directories together to `python -m experiments.molecular_2d_gpu.report`.
The report refuses different bundles, backends, library sets and duplicate
sizes. Read the largest-minus-smallest contrast only for the sizes actually
completed. The 1.5B run can also be passed to `compare`.

The score NPZ contains the 63 held-out subject spans, state cosine matrices
and I3-style paired cosines for 20 arms, and per-token answer likelihoods
for 22 arms. The last two score matrices are placeholders for the unpatched
and named decoder calls and excluded from state scoring. The model sees
one donor at a time. Reference answers are used for teacher-forced
evaluation. These are forced choices, not generated drug names.
