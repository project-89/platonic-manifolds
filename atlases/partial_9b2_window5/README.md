# Window-5 spectral atlas from the partial 9.2B-token checkpoint

**PRELIMINARY / EXPLORATORY** · The incomplete multidomain run had
9,200,205,696 tokens. Its archived window-5 counts sufficed to reconstruct
both spectral widths for M2D-L2. The last literature and reflective prose
steps were missing. Do not report these results as a finished 10B atlas.

The local archive `spectral_prefix.npz` is derived and excluded from Git.
It contains `train_sha256`, the smoothed unigram distribution `p1`, and
two float16 arrays `z_spec_d768` and `z_spec_d1024`, each with 50,257 rows.
Both widths share a single randomized SVD. It contains no other atlas
views. The SHA-256 of the archive is
`45115d02c6e72e24f6fce5c851a5b49e9d4b8c67e828e4fcc9926b265ef5c404`.

[Provenance](../../experiments/molecular_2d_zeronn/origin.json) ·
[Preparation and replay](../../experiments/molecular_2d_zeronn/REPLAY.md) ·
[Tracked rows needed for the experiment](../../experiments/molecular_2d_zeronn/atlas_rows.npz) ·
[Molecular study](../../experiments/molecular_2d_zeronn/README.md)
