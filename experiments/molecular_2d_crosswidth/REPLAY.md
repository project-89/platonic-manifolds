# Replay the width and editorial transfer experiments

## Story Emerging from the Data

The shortest replay starts with the rank of each molecule's description.
It checks every comparison without downloading any articles. Going back
to the original structures and published descriptions also lets you
check how examples were chosen and how each map was built.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Run in Bash or Zsh from the leaf
repository. The original CPU run used Apple Silicon, Apple clang 17,
Accelerate, Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.9.1,
tokenizers 0.23.3, tiktoken 0.14.0, pyahocorasick 2.3.1, PyArrow
26.0.1, pytest 9.2.0 and Matplotlib 3.11.2. Byte identity depends
on the numeric stack, compiler, fonts and compression libraries.

### From the ranks, without a network connection

~~~sh
set -e
set -o pipefail
export PYTHONHASHSEED=0 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
root=$PWD
m=experiments.molecular_2d_crosswidth
r=results/molecular_2d_crosswidth
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B -m pytest --import-mode=importlib -q -p no:cacheprovider experiments/molecular_2d_{crosswidth,literature,domain,matrix,subspace,multiview,aspects}
python -B -m "$m.analyze" "$r/raw" "$r/selection" "$work/analysis"
diff -qr "$r/analysis" "$work/analysis"
python -B -m "$m.recheck" analyze "$r/permutations" "$work/permutations.json"
cmp "$r/permutations.json" "$work/permutations.json"
python -B -m "$m.descriptive" "$work/analysis" "$work/descriptive.json"
cmp "$r/descriptive.json" "$work/descriptive.json"
python -B -m "$m.neighbors" analyze "$r/neighbors" "$work/neighbors.json"
cmp "$r/neighbors.json" "$work/neighbors.json"
python -B -m "$m.report" "$work/analysis" "$work"
for item in comparison.html transfer.pdf transfer.png
do
  cmp "$r/$item" "$work/$item"
done
~~~

Raw NPZ keys give width and panel. Width zero denotes weighted counts.
Arrays index arm (adaptive edges, fixed edges, permuted calibration),
query, then number ahead, tie size including the true match, and true
score. A tie receives the fraction of its positions within the cutoff.
A panel named from_chebi uses ChEBI references to rank the other
source. The permutation archive indexes observed order first, then
999 random orders. The compressed arrays retain individual Top-10
credits. Grid rows import the geometry diagnostics from the recorded
JSON. Recomputing those diagnostics requires embeddings.

The neighbors archive stores test fingerprint similarities, molecular
and text Gram matrices and the full live and shuffled score matrices.
Its lock specifies method order, source direction and arm. Text has
shape method × direction × molecule × candidate. Scores insert an
arm axis after direction. Each full-matrix rank and tie count was
checked against the primary receipt. The diagnostic recomputes
centered alignment on each indicated subset. All retrieval ranks
still use the original candidate pool.

### From source inputs

Follow [the L5 replay](../molecular_2d_literature/REPLAY.md) through
article acquisition and molecular preparation, including its earlier
dependencies. The shell variables base, sub, mv, asp and old are as
there. Set repl to the L3D root containing paired and pubchem. Set lib
to the L5 cache containing source and panel. Set web to the archived
Wikipedia directory containing raw and smiles.txt. Each path should be
absolute. The local archive keys are crosswidth_20261216/wiki,
literature_20261216 and domain_20261216. Use a fresh output directory.

~~~sh
git clone --local --quiet --no-checkout . "$work/locked"
cd "$work/locked"
b=$work/rebuild
mkdir "$b" "$b/wiki"
tok=$base/gpt2_tokenizer.json
git switch --detach c0fe0b9
python -B -m "$m.panel" "$base" "$sub" "$mv" "$asp" "$repl" "$lib" "$old/panels" "$b/panel"
git switch --detach 8766b06
cp -R "$web/raw" "$web/smiles.txt" "$b/wiki"
python -B -m "$m.wiki_acquire" prepare "$b/wiki" "$base" "$sub" "$mv" "$asp" "$repl/paired" "$lib" "$b/panel"
python -B -m "$m.wiki_acquire" fetch "$b/wiki"
git switch --detach 7c42c12
python -B -m "$m.screen" "$lib/panel" "$b/panel" "$b/wiki" "$b/screen"
python -B -m experiments.molecular_2d_literature.corpus "$old/panels" "$b/screen" "$tok" "$lib/source" "$b/text"
git switch --detach 8766b06
python -B -m "$m.selection" "$base" "$sub" "$mv" "$asp" "$repl" "$lib/panel" "$old/panels" "$b/panel" "$b/screen" "$b/selection"
git switch --detach 61f5ec5
python -B -m "$m.build" "$b/text" "$old/panels" "$b/screen" "$tok" "$b/banks" 2
for item in panel wiki screen text selection banks
do
  cmp "$root/$r/$item/manifest.json" "$b/$item/manifest.json"
done
args=("$b/banks" "$old/panels" "$lib/panel" "$b/panel" "$b/screen" "$b/selection" "$old/banks" "$tok")
git switch --detach 9aaa633
python -B -m "$m.score" "${args[@]}" "$b/scores"
python -B -m "$m.analyze" "$b/scores" "$b/selection" "$b/scores_analysis"
git switch --detach 56fdcc6
python -B -m "$m.recheck" simulate "${args[@]}" "$b/scores" "$b/permutations"
python -B -m "$m.recheck" analyze "$b/permutations" "$b/permutations.json"
git switch --detach b986875
python -B -m "$m.neighbors" matrices "${args[@]}" "$b/scores" "$b/neighbors"
python -B -m "$m.neighbors" analyze "$b/neighbors" "$b/neighbors.json"
cd "$root"
python -B -m "$m.archive" archive "$b" "$b/archive"
cp -R "$b/neighbors" "$b/neighbors.json" "$b/archive/"
python -B -m "$m.descriptive" "$b/archive/analysis" "$b/archive/descriptive.json"
python -B -m "$m.report" "$b/archive/analysis" "$b/archive"
python -B -m "$m.archive" seal "$b/archive"
diff -qr "$r" "$b/archive"
~~~

### Source and credit boundary

The [Common Pile PMC](https://huggingface.co/datasets/common-pile/pubmed)
shards and [L5](../molecular_2d_literature/REPLAY.md) filter supply the
journal samples. The gzip lists expand to ordered PMC IDs, filtered
document hashes and token counts. The last document may be truncated.
The six bank receipts cover the complete fitted dictionaries in active
token order, and the local archives contain the evaluation slices.
Only ranks, derived data, credit records, identifiers and hashes are
distributed here. The stage manifests also cover local-only material.

[ChEBI](https://www.ebi.ac.uk/chebi/about) release 258 is credited under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The NCI Thesaurus passages use the earlier [PubChem source snapshot](../molecular_2d_multiview/REPLAY.md).
The [Wikipedia Chemical Structure Explorer](https://github.com/cheminfo/wikipedia)
index links titles to structures. The saved [inventory](../../results/molecular_2d_crosswidth/wiki/inventory.json)
pins the revision. English Wikipedia contributors supplied the article
introductions under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
subject to [page-specific credits and terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use/en).
We extracted at most two introductory sentences and masked subjects
and known names. See the [revision links and credits](../../results/molecular_2d_crosswidth/wiki/credits.json).
The [TextExtracts API](https://www.mediawiki.org/wiki/Extension:TextExtracts)
returns current introductions. Omitting the archived web copy performs
a new acquisition. An article revision link alone cannot guarantee the
original rendering or API bytes. The tracked blind labels permit replay
of selection, not regeneration of reader judgments.
