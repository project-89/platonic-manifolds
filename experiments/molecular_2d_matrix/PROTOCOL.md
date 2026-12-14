# M2D-06A · Cross the molecular size and width grid

**PRELIMINARY / EXPLORATORY** · Program 4B development run. This uses
one nested sample, one initial stream and one fixed query panel per task.
The old drug cohort has already been examined. No confirmatory inference.

**HYPOTHESIS** · More structure context improves held-out correspondence
at fixed paired examples and map width. Additional dimensions may improve
this relationship when the pairing and alignment can use them. Report the
whole surface, retain negative contrasts and avoid selecting a ceiling
from the last improvement. A high hit rate alone cannot establish isometry.

## Frozen inputs

1. [Systematic names](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC),
   revision `d4240af10be3a99139ae33e240afcd1807dcb52d`, data/shard_001.parquet.
   These names expressly describe chemical structure. The first 512 eligible
   rows with distinct multi-ring scaffolds are test queries. The next
   100,000 eligible rows form the nested training graph and matching pool.
2. [English descriptions](https://huggingface.co/datasets/liuganghuggingface/pubchem-mol-text),
   revision `3314680bb34241083e5edf9cc1c6b87c0be6e934`, pubchem.csv. Keep
   distinct text beginning with “The molecule ”. Shuffle with seed 891214,
   then take 256 distinct multi-ring queries and 4,096 external references.
   Repeated phrases, chemical names and formulaic language can remain.
3. The [ChEMBL development cohort](../molecular_2d_scaling/README.md)
   supplies 768 references and 203 queries from fold 0, draw 0. Reuse
   that split including any within-fold connectivity duplicates.

[Input preparation](prepare.py) selects ChEMBL, prose, then systematic
names. Filter new compounds to a single fragment and 6–50 heavy atoms,
deduplicate connectivity against all 1,011 previous main molecules and
earlier selections. Exclude exact multiring scaffolds and ECFP4 Tanimoto
≥0.40 against earlier queries including all queries for each task before
its references are chosen. Require distinct normalized texts on each
new panel. Use no language target to compute the chemical kernel.
External panels do not join the graph, including their training rows.
Fit separate maps. No query updates the graph or another query.

## Molecular fit before any retrieval

Cross 1,280, 5,000, 10,000, 50,000, 100,000 structures with widths
128, 256, 512, 1,024, 2,048. An overcomplete representation at 1,280
nodes cannot use 2,048 independent axes. For each prefix, fit descriptor
scales solely on the graph. Scan every candidate using the E7c weighted
kernel, omit the self edge, keep 25 per row with ties by ascending
index, symmetrize anchor edges by maximum and degree normalize. Use
directed normalized edges for all insertions. Compare 16 complete neighbor
rows per graph with independent exhaustive NumPy/SciPy scores. Verify
query similarities against all anchors.

Use the same nested Gaussian stream at every size and width. Smooth
twice by I+K, then normalize each row. Maximize I·√PR on unit spheres
using [preconditioned Riemannian L-BFGS](../molecular_2d_solvers/iterative.py)
with two transported curvature pairs, Armijo acceptance, sparse products
and float32 state. Fix the budget at **12 accepted steps** per graph
and width. Stop early for relative force ≤1e−5 or failed line search.
Report every objective, gradient and PR. A finite trajectory has no
stationarity guarantee. The frozen bath supports a live query through
eight CLR edge updates and a matched frozen query control. Freeze
language scoring separately before opening any retrieval results.

[Lean results](lean/README.md) · [Scoring](SCORING.md)
