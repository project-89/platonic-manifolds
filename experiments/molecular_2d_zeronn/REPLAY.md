# Replaying M2D-L2

**PRELIMINARY / EXPLORATORY** · Start in Platonic Manifolds. The archived
language rows suffice for all scores. The study uses no model weights,
activations, service calls, generation or hidden-state files. Reproduction
needs NumPy, SciPy and RDKit, with the original versions recorded in
`raw/cohort.json`. Preserve the BLAS library and platform for byte parity.

## Language inputs

[Atlas preparation](ATLAS.md) is separate from the molecular sweep. The
source fixtures are the 1B atlas, the partial 9.2B count checkpoint and
the M2D-L1 token store. The full, local spectral archive contains both
768D and 1,024D vectors for all 50,257 tokens. It omits the other atlas
components. Never install it over a complete atlas. The tracked
[subset](atlas_rows.npz) contains just the needed vocabulary rows.
[Origin](origin.json) records the derivation and hashes. To regenerate
the text inputs, use the clean atlas preparation commit and the archived
binaries at their original digests.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 PYTHONHASHSEED=0
experiment=experiments.molecular_2d_zeronn
here=experiments/molecular_2d_zeronn
results=results/molecular_2d_zeronn
tmp=$(mktemp -d)
src=$PWD
git clone --quiet --local --no-hardlinks . "$tmp/pm"
git -C "$tmp/pm" switch --detach ca7d3ec
(cd "$tmp/pm" && python -m "$experiment.atlas" \
  "$src/atlases/atlas_v2_10b_multidomain/counts_checkpoint.npz" \
  "$src/atlases/atlas_v2_1b_multidomain/atlas_highdim_v2.npz" "$tmp/language")
cmp "$tmp/language/atlas_rows.npz" "$here/atlas_rows.npz"
```

Data from the ChEMBL Database. Original [terms and attribution](https://chembl.gitbook.io/chembl-interface-documentation/about)
and [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) apply
to chemical data and mechanism derivatives. [M2D-L1](../molecular_2d_alignment/REPLAY.md)
documents the frozen GPT-2 token IDs, mechanism masking, parent-record
join, eligibility and phrase aggregation.

## Direct experiment from frozen rows

Use the same environment variables and shell variables as above. The
clone can start directly from this lock without the count archive.
The working directory stays at the results commit. The post hoc
query-group sensitivity calculation is included in that commit.

```sh
git -C "$tmp/pm" switch --detach 41f9711cfb45d2c912d52a28e18911a0b8543d56
(
  cd "$tmp/pm" || exit 1
  shasum -a 256 -c "$here/inputs.sha256"
  python -m unittest "$experiment.test_direct"
  python -O -m unittest "$experiment.test_direct"
  python -m "$experiment.study" "$tmp/direct" --workers 4
)
diff -rq "$results/raw" "$tmp/direct"
(cd "$results" && shasum -a 256 -c receipts.sha256)
python -m "$experiment.analyze" "$results/raw" | cmp - "$results/summary.json"
python -m "$experiment.contrast" "$results/summary.json" | cmp - "$results/contrast.json"
python -m "$experiment.sensitivity" "$results/raw" | cmp - "$results/sensitivity.json"
```

**Interpretation.** The full trial keys are task/target/control.
`spec768` and `capital512` are the historical 1B views. `u2` and
`w2` are 1,024D PMI factors at lag two, `u1` and `w1` are 2,048D
at lag one. `prefix768` and `prefix1024` are from the partial 9.2B
archive. For `tokens0`…`tokens4` use independent random codebooks.
`noise` randomizes the molecule, `shuffle` refits across the entire
training sample and `within` refits inside class. Aggregate by averaging
the five seeds for each randomized control. No fitted charts or pair
identities are pooled between folds.

`ahead` and `tied` are the counts ahead of and tied with the matching
item. The matching item is in the tied count. Retain cosine at seven
decimals but calculate all outcomes before rounding. Swaps use 2 for
a correct assignment, 0 for a swapped one and 1 for a tie. Use upper
triangle order with the protocol filters. `cka` is measured in the
original unaligned coordinates, `same_class` is its exact conditional
permutation mean. Both are per held-out fold and include same-group rows.

`sensitivity.json` reports post hoc Top-10 conditional bands. Average
paired differences within molecule across draws and control seeds. Resample
469 groups 4,000 times with seed 20261214 and divide each replicate by
its resampled query count. Report 2.5th and 97.5th percentiles. These
exclude refitting uncertainty and correction for multiple comparisons.
Changing language targets can also change their inherent difficulty.

## Verification record

**PRELIMINARY / EXPLORATORY** · Two independent processes ran the
entire molecular sweep from the same clean scoring lock and the same
frozen vocabulary slice. All 17 raw files, the summary and the
control contrasts matched byte for byte. See [timings](../../results/molecular_2d_zeronn/logs/)
and [replay checksums](../../results/molecular_2d_zeronn/replay.sha256).
The large atlas preparation ran once. All 15 sets of ranks, ties and
same-class decisions for the 1B 768D spectral view also matched the
[previous direct arm](../../results/molecular_2d_alignment/full/)
at `256/direct/1b_768`. The independent [post-run audit](REVIEW_POST.md)
recomputed the main aggregates. Its scope ends before the post hoc
diagnostic below.

## Post hoc decomposition

Use the same variables, keep the working directory on the results
commit and leave the cloned checkout clean. The diagnostic recomputes
molecular queries only, then checks its class term and total against
the original raw scores for every fold, draw, task and matched codebook.

```sh
git -C "$tmp/pm" switch --detach 6be4e8f7e97e297f27c73f93f21be0c29ece32c5
(
  cd "$tmp/pm" || exit 1
  shasum -a 256 -c "$here/inputs.sha256"
  (cd "$results" && shasum -a 256 -c receipts.sha256)
  python -m "$experiment.residual" "$tmp/residual.json" --workers 4
)
cmp "$results/residual.json" "$tmp/residual.json"
(cd "$results" && shasum -a 256 -c replay.sha256 && shasum -a 256 -c residual.sha256)
```
