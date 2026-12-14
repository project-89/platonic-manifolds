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
