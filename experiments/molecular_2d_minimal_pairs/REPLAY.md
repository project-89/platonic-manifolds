# Replaying the one-atom comparison

## Story Emerging from the Data

Start with each molecule's scores to reconstruct the decision. You
can also check how the published structures were paired, whether
the sentences really share the same tokens, and why exchanging the
clauses can erase the answer.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · All empirical tests run locally on
CPU. Use the same environment as [L6](../molecular_2d_crosswidth/REPLAY.md),
including Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.9.1,
PyArrow 26.0.1 and tokenizers 0.23.3 with Accelerate on Apple Silicon.
Byte equivalence can depend on the math libraries, compiler and fonts.

### Tracked data

From the leaf repository in Bash or Zsh with a prebuilt sibling
Foundation tree for [the Lean replay](lean/README.md), run the
following commands. The empirical replay is independent of Lean.

~~~sh
set -e
set -o pipefail
export PYTHONHASHSEED=0 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
root=$PWD
m=experiments.molecular_2d_minimal_pairs
n=experiments/molecular_2d_minimal_pairs
r=results/molecular_2d_minimal_pairs
work=$(mktemp -d)
(cd "$r" && shasum -a 256 -c receipts.sha256)
python -B "$n/lean/check.py"
python -B -m pytest -p no:cacheprovider --import-mode=importlib -q "$n" experiments/molecular_2d_{crosswidth,literature,domain,matrix,subspace,multiview,aspects}
python -B -m "$m.analyze" "$r/raw" "$r/panel" "$work/analysis"
diff -qr "$r/analysis" "$work/analysis"
python -B -m "$m.wording" analyze "$r/wording" "$work/wording.json"
cmp "$r/wording.json" "$work/wording.json"
python -B -m "$m.report" "$work/analysis" "$work"
for f in comparison.html assignment.png assignment.pdf
do
  cmp "$work/$f" "$r/$f"
done
~~~

Panel rows carry PubChem IDs, SMILES, connectivity keys, multiring
scaffold, substitution and similarity. The independent RDKit check
can be rerun from these rows. The query NPZ follows flattened pair
order. The direct NPZ gives zero-based test indices and group codes
in lock order. Direct scores index edge variant, test pair and
question. The three question columns correspond to the three known
element contrasts. Select the matching column using the group code.

Other NPZs have one field per wording and reader. Axes index
adaptive, fixed and reference-shuffled fits, test pair, then member
in ascending atomic number. Entries are the true-minus-rival scores
of the two queries, with opposite truth signs. Sum the last axis to
recover the correct-minus-crossed assignment margin. The permutation
field contains twice the individual pair credit by trial and pair.
The null distribution averages draws within trial and then pairs.
The grid records the count control once because it is shared
across article draws. All ties count half for accuracy. The both-right
measure requires two strict wins.

### Rebuild from the structures

Follow the [previous source replay](../molecular_2d_crosswidth/REPLAY.md)
to recover the original cache directories. Use its variable names
for base, sub, mv, asp, repl, lib and old. Set xw to the L6 root that
contains banks, panel and wiki. Keep the paths absolute and all
outputs outside the repository. The L7 local cache key is
minimal_pairs_20261216.

The [PubChem structure export](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data)
is pinned to its original revision. The historical matrix supplies
shard 001. The code checks the bytes of all four shards. We read
only CID and SMILES from those data files. English reference prose
and systematic names come from the existing frozen reference tables.

~~~sh
mkdir "$work/source"
rev=d4240af10be3a99139ae33e240afcd1807dcb52d
url=https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/resolve/$rev/data
for j in 002 003 004
do
  curl -fsSL --retry 2 "$url/shard_$j.parquet" -o "$work/source/shard_$j.parquet"
done
git clone --local --quiet --no-checkout . "$work/locked"
cd "$work/locked"
git switch --detach 5958cae
python -B -m "$m.panel" "$base" "$sub" "$mv" "$asp" "$repl/paired" "$lib" "$xw" "$work/source" "$work/panel"
cmp "$work/panel/manifest.json" "$root/$r/panel/manifest.json"
git switch --detach 9c2263d
python -B -m "$m.score" "$work/panel" "$xw/banks" "$old/panels" "$old/banks" "$base/gpt2_tokenizer.json" "$work/raw"
diff -qr "$work/raw" "$root/$r/raw"
git switch --detach 7ab4bb6
python -B -m "$m.wording" simulate "$work/panel" "$xw/banks" "$old/panels" "$old/banks" "$base/gpt2_tokenizer.json" "$work/raw" "$work/wording"
diff -qr "$work/wording" "$root/$r/wording"
cd "$root"
~~~

Compiled helpers are local to each rebuild and excluded from
manifests. The panel manifest is itself pinned by the score driver.
The formal result is conditional on additive pooling. It does not
certify the Python code, molecules, language dictionaries or results.
