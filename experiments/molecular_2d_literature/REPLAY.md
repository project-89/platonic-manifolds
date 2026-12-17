# Replaying the article and molecular family comparison

## Story Emerging from the Data

Start with the saved ranks to see whether changing the reading material
or growing the library helped the same structures. Rebuilding from
scratch also tests how the journal samples, molecular split and maps
were constructed. Those steps take longer and require the source data.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · M2D-L5. Run from Platonic Manifolds in
Bash or Zsh. The original run used arm64 macOS 15.6.1, Apple clang 17,
Accelerate, Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.9.1,
PyArrow 26.0.1, tokenizers 0.23.3, tiktoken 0.14.0, pyahocorasick 2.3.1
and pytest 9.2.0. Match the numeric libraries and toolchain for byte
identity. No GPU or language model is needed.

### Recompute from tracked receipts

~~~sh
set -e
set -o pipefail
export PYTHONHASHSEED=0 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
root=$PWD
m=experiments.molecular_2d_literature
r=results/molecular_2d_literature
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m pytest -p no:cacheprovider --import-mode=importlib -q experiments/molecular_2d_{literature,domain,matrix,subspace,multiview,aspects}
python -B -m "$m.analyze" "$r/raw" "$work/analysis"
diff -qr "$r/analysis" "$work/analysis"
python -B -m "$m.report" "$work/analysis" "$work/comparison.html"
cmp "$r/comparison.html" "$work/comparison.html"
~~~

For each NPZ key, axis zero indexes adaptive edges, fixed edges and
shuffled reference pairs. Axis one follows query order within the panel.
The last axis gives the number ahead, number tied including the true
candidate, correct cosine, number ahead locally, and number tied locally.
Top-k credit is the fraction of the tie group within k, clipped to [0,1].
The local choice set includes the true description and five rivals selected
by descriptor distance. The small source-change test has no local subset.
The paired interval uses the same molecule in every condition, averaging
text draws before resampling within each candidate panel. The grid's live
rows also copy geometry diagnostics from the accompanying JSON files.
Those diagnostics require the actual embeddings to recompute.

### Rebuild from the sources

Use the [matrix](../molecular_2d_matrix/),
[L3A](../molecular_2d_subspace/REPLAY.md),
[L3B](../molecular_2d_multiview/REPLAY.md),
[L3C](../molecular_2d_aspects/REPLAY.md),
[L3D](../molecular_2d_replication/REPLAY.md)
and [discussion](../molecular_2d_domain/REPLAY.md) replays to recover the
historical inputs. The last of these supplies the fixed word weights and
the maps for the historical check. Set these shell variables to their
respective absolute cache directories. Each output needs a fresh path.
Keep snapshots outside the repository. Continue in the same shell.

~~~sh
: "${base:?matrix root}" "${sub:?L3A complete}" "${mv:?L3B root}"
: "${asp:?L3C extended}" "${rep:?L3D paired}" "${old:?discussion root}"
git clone --local --quiet --no-checkout . "$work/locked"
cd "$work/locked"
git switch --detach c658227
mkdir "$work/source"
rev=648b8cfc93953ca0663a9c96a8d842a91b98fb64
url=https://huggingface.co/datasets/common-pile/pubmed/resolve/$rev/data
for i in 14 15
do
  curl -fsSL --max-time 1500 "$url/000${i}_pubmedcentral.jsonl.gz?download=true" |
    python -B -m "$m.acquire" "$i" "$work/source/$i"
  cmp "$root/$r/source/$i.json" "$work/source/$i/source.json"
done
git switch --detach 6310d68
python -B -m "$m.panel" "$base" "$sub" "$mv" "$asp" "$rep" "$old/panels" "$work/panel"
cmp "$root/$r/panel/manifest.json" "$work/panel/manifest.json"
git switch --detach c3593de
tok=$base/gpt2_tokenizer.json
python -B -m "$m.corpus" "$old/panels" "$work/panel" "$tok" "$work/source" "$work/text"
cmp "$root/$r/text/manifest.json" "$work/text/manifest.json"
git switch --detach 61cca45
python -B -m "$m.build" "$work/text" "$old/panels" "$work/panel" "$tok" "$work/banks"
cmp "$root/$r/banks/manifest.json" "$work/banks/manifest.json"
git switch --detach 3d04371
python -B -m "$m.score" "$work/banks" "$old/panels" "$work/panel" "$old/banks" "$tok" "$work/raw"
diff -qr "$root/$r/raw" "$work/raw"
~~~

The source receipts pin the original compressed bytes. The retained local
article pools include author and license metadata. The stage directories
in the repository contain checksums for files kept locally as well as for
tracked data. Article lists are ordered triples of PMC identifier, digest
of the filtered normalized article before truncation, and token count used.
The final article of each prefix can be partial. Each bank entry in
[setup.json](../../results/molecular_2d_literature/banks/setup.json)
hashes the entire fitted matrix and active token IDs before retaining the
evaluation rows, all token frequencies and fitted singular values. The
retained matrix slice suffices for scoring. Compiled helpers are excluded
from the manifests. The original local cache keys are literature_20261216
and domain_20261216.

### Extra diagnostics and print figure

The extra checks are independent of the locked decision. Start at the
current leaf root with the variables from the tracked replay. The figure
uses Matplotlib 3.11.2. The compact article ID lists are compressed for
storage. Decompression restores the bytes hashed in the text manifest.

~~~sh
cd "$root"
python -B -m "$m.sensitivity" "$r/raw" "$work/sensitivity.json"
cmp "$r/post/sensitivity.json" "$work/sensitivity.json"
python -B -m "$m.figure" "$r/analysis" "$work"
cmp "$r/scaling.pdf" "$work/scaling.pdf"
cmp "$r/scaling.png" "$work/scaling.png"
~~~

For the two checks requiring actual coordinates, continue after rebuilding
the sources.

~~~sh
cd "$work/locked"
git switch --detach d1cac7a
python -B -m "$m.oracle" "$work/banks" "$old/panels" "$work/panel" "$old/banks" "$tok" "$work/raw" "$work/oracle"
diff -qr "$root/$r/oracle" "$work/oracle"
git switch --detach ad9e820
python -B -m "$m.overlap" "$work/banks" "$old/panels" "$work/panel" "$old/banks" "$tok" "$work/raw" "$work/overlap.json"
cmp "$root/$r/post/overlap.json" "$work/overlap.json"
~~~

### Formal scope and local replay

**PROVEN (Lean 4)** · Use the pinned Foundation source with a matching
local build of Mathlib and Foundation.Meta. Set f to that checkout.
The checks run Lean on stdin and do not modify Foundation.

~~~sh
cd "$root"
: "${f:?Foundation at 6c11e65e3b7e018e47bd25559e6f657146140a76}"
python -B experiments/molecular_2d_subspace/lean/check.py --foundation "$f"
python -B experiments/molecular_2d_literature/check_lean.py "$f" > "$work/procrustes.json"
cmp "$r/procrustes.json" "$work/procrustes.json"
~~~

The original pinned worktree lacked compiled Mathlib. The rerun used a
clean snapshot of the pinned files with the existing local build cache.
The toolchain, manifest, Foundation.Meta source and PlatonicProcrustes
source were byte-identical across the two revisions. The source already
printed axiom lists for other declarations. The first square proof
checker expected just its own list and stopped. The revised checker
also checks every declaration printed upstream against the allowlist.
The initial logs are retained locally. No proof statement changed.

### Verification record

**PRELIMINARY / EXPLORATORY** · Repeated fresh panel and article
preparation produced identical manifests. Rebuilding all 12 maps from
the screened tokens reproduced every full-matrix digest and all 26
tracked bank manifest entries. Two scoring passes reproduced the raw scoring records, 1,170-row analysis, geometry
ceilings and post hoc diagnostics byte for byte. Every earlier English
panel rank and tie count was checked against the discussion study
on all three query arms of the four reused maps. The cosine tolerance
was 1e−6. The independent [review](REVIEW.md) used its own rank
calculations. The raw rows in commit d4348d1 reproduced the analysis,
paired comparisons, interactive page, PNG and vector PDF byte for byte.

An initial sparse checkout omitted earlier experiment imports. Expanding
it to include the experiment tree restored those dependencies before
scoring. The first test replay from the sparse checkout omitted a
historical L3C fixture. Restoring that result directory produced
47 passing tests, matching the intact developer checkout. All 67 entries
in the tracked checksum list passed. The full clone instructions above
include these inputs.

| Stage | Local pin | SHA-256 |
| --- | --- | --- |
| Source selection | c658227 | See the two compressed-source digests in [acquire.py](acquire.py) |
| Fresh panel | 6310d68 | d61c20c35a824768cbbd1cc9a77a496bef3aecb15939c0d938b048c27bccf503 |
| Screened text | c3593de | 6465ce4e3ed24665ea7320b6e97995ef3c68cb471cde0e2d350d860822f5c1cc |
| Language maps | 61cca45 | 0cd46dd059ee003003947b37a9d283d13f6c1abafd531b565ee140ecce97d6e2 |
| Raw scoring | 3d04371 | fd2cc2890cf0b41fbd4656483a80b7c44a26efd75518919fb25dc50f48729f13 |
| Analysis | 3d04371 | ae7bb42ed503d0b1a767e5270fc4aa3aecd289d767c6bf3df297dfc096b83e87 |
| Rotation ceiling | d1cac7a | 95f673555f7b49be6700fd95c87e4c8f9a79ba9bc4c5619b7f8bf05a704da1d3 |
| Post hoc count projection | ad9e820 | 37485cdbe773cf471d0e7d1b4c65bb8e5aa09e6f4ed2d19740d4cb632f5a29ec |
| Tracked results | d4348d1 | aaf6800d3d842142d47dc4c672f5726f51c853d9cb6f0068b7c1725710108feb |

The panel through rotation rows hash each stage's manifest.json.
The count projection hashes post/overlap.json. The final row hashes
[receipts.sha256](../../results/molecular_2d_literature/receipts.sha256).
