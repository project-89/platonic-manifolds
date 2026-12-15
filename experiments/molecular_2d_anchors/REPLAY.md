# Reproducing the alignment sweep

## Offline replay

**PRELIMINARY / EXPLORATORY.** Reuse the existing score receipts. The full analysis does not need GPU access, credentials, model weights or an atlas download. The 7B result now stores its 768 reference states as well as the 903 evaluation states.

From the leaf repository use Python 3.11 with NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.9.1, NetworkX 3.4.2 and tokenizers 0.23.3. These versions reproduce the author environment on Apple silicon. Keep the linear algebra libraries single-threaded. The original I5 and I1 inputs must also be checked out.

```sh
m=experiments.molecular_2d_anchors
r=results/molecular_2d_anchors
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m unittest "$m.test_projection" "$m.test_measure" "$m.test_report"
python -B -m "$m.report" "$r"
python -B -m "$m.independent" "$r" > "$work/switches.json"
cmp "$work/switches.json" "$r/switches.json"
python -B -m "$m.view" "$r/report.json" "$work/comparison.html"
cmp "$work/comparison.html" "$r/comparison.html"
```

[report.py](report.py) reads all the saved matrices, recalculates split credit and the group bootstrap, and checks the saved summary. It compares the actual GPU choices and cosines to the 768-pair baseline and the independent CPU fits. The original per-token decoder outputs are in the new ZIP. A strong model preference for one name earns exactly one third if it ignores the donor. The raw name endpoint scores each complete supplied candidate, without using a text generation heuristic.

### Recompute all cosine scores

Use a clean checkout and the same environment as above. The committed pre-measurement code is at `9e2d7b0`. Later checkouts also record their current commit in the regenerated lock. Keep the outputs outside the checkout. The archive, 2D geometry, 768 reference identities, original split and held-out features are pinned. The older dataset directory name includes 3D. We read only the 14-character connectivity keys from that file.

```sh
python -B -m "$m.measure" atlas "$r" "$work/atlas"
python -B -m "$m.measure" state "$r" "$work/state"
cp "$r/qwen-7.zip" "$work/"
python -B -m "$m.report" "$work" --write "$work/replay.json"
cmp "$r/report.json" "$work/replay.json"
```

[measure.py](measure.py) uses precomputed inner products for speed. The refit uses only the retained training submatrix to estimate its means and principal directions. On Qwen, native test vectors keep their full centered norm when projected for scoring. ZeroNN uses within-chart cosine, matching the original assay. The two domains have separate score definitions. Compare the shape of the curves within each assay.

### Raw files

- `atlas/n*.npz` and `state/n*.npz` hold one block per paired count. Each arm's scores have shape paths × 301 triples × 3 donors × 3 target names. Arrays `index` and `swap` hold row numbers in the frozen reference order, `*_length` gives each projected query norm before renormalization, and `*_rank` gives the supported rank. The refit and shuffle are absent for one pair.
- `anchor.zip` contains the original GPU inputs, immutable setup and code. `qwen-7.zip` contains the environment, SHA-256 record, 768 reference and 903 query states, decoder arms, exact candidate tokens, per-token log probabilities, first predictions and native-space scores.
- `report.json` stores means as fractions, path scores and path standard deviations. Each contrast interval is a percentile range across whole-label resamples of paired path means. Within a draw every retained triple has equal weight. The intervals are descriptive and conditional on sampled paths. No multiple-testing decisions are made. The decoder's single shuffle is paired to its first path only.
- `comparison.html` is a self-contained view. [Lean scope and replay](lean/README.md) and [scientific checks](REVIEW.md) are separate from numerical replay.

### GPU provenance

The original [I5 runner](../molecular_2d_replication_gpu/REPLAY.md) used Qwen2.5-7B base, BF16, block 7, 16 triples per batch and six subject slots on a Colab L4. [bundle.py](bundle.py) reuses that pinned runner and its original checkpoint and prompt IDs. The only runner change saves reference activations in place of the prior residual table. [projection.py](projection.py) supplies the new interventions. The protocol and uploaded bundle were locked at `554c2a6`. The local runner uses a clean checkout. Rebuilding the input archive is optional and does not start a GPU.

```sh
python -B -m "$m.bundle" "$work/anchor.zip"
```

The Colab CLI lost its execution stream before the checkpoint job started. The same verified run script was restarted as a subprocess on that same instance, with no change to weights, inputs, kernels or scoring. The archive SHA and ZIP integrity were checked before shutdown. An additional GPU run would spend compute and is unnecessary for the offline workflow.

ChEMBL 37 source subset and derived data retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [source and selection record](../molecular_2d_replication_gpu/PROTOCOL.md).
