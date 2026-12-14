# Can a bond graph give away the name?

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Give the geometry two bond graphs and two
names from the same pharmacological class. Which name goes with which graph?
On 62 validation molecules, the adaptive method matched the correct assignment
73.21% of the time when each class had equal weight. A fixed graph scored
73.61%. The raw input profiles already scored 72.30%.

The risk for a molecular paper is that chemical families and naming conventions
track each other even inside a class. A method can distinguish molecules using
precisely the resemblance that makes names informative. This diagnostic
measures that resemblance. It cannot establish molecular function, language
model steering, or an advantage for adaptation.

## Reproduce the development run

Use the [original E7c data](README.md) and [probe](probe_e7c_name_alignment.py)
from the root of this repository. No model downloads are needed. The result
file is created exclusively. Retain it for comparison with the
[original pair margins](../../results/e7c_name_alignment_dev.json).

```sh
out="$(mktemp -d)/name-alignment.json"
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with rdkit==2025.9.1 \
  python experiments/zero_nn_e7_frontier/probe_e7c_name_alignment.py --out "$out"
shasum -a 256 -c results/e7c_name_alignment_dev.json.sha256
cmp "$out" results/e7c_name_alignment_dev.json
```

The receipt includes the input and driver hashes, library versions, split IDs,
per-class scores, every eligible pair and the signed margin for every method.
Small numerical differences across BLAS or platform builds can affect byte
equality. The [tests](../../tests/test_e7c_molecules.py) recompute the summary,
check membership, reverse the assignments and test query isolation.

## Design

**PRELIMINARY / EXPLORATORY** · The 203 training molecules determine the anchor
graph, descriptor normalization, name vocabulary and orthogonal maps. Only the
62 validation molecules enter scoring. The 143 historical test rows are
excluded before feature construction. This reuses a previously explored cohort.

1. Construct the two-dimensional graph from stored SMILES using the E7c
   fingerprint and descriptor mixture. Separately encode each name as a
   profile of neighbours among training names using character 3–5-grams,
   train-fit TF-IDF and the historical normalized top-25 kernel. Exclude
   self-edges on training rows. Only the second view sees names.
2. Use [train-fit PCA and orthogonal Procrustes](../../zero_nn/procrustes.py)
   in 32 dimensions. All Capital methods share the same training map.
   Cross-view pairing supplies supervision. The representation itself is
   constructed analytically without a neural network.
3. For each same-class pair of distinct connectivity blocks, compare the sum
   of cosine scores of the correct assignment with the swapped assignment.
   Give ties half credit, then average within each class and across all 12
   classes. No keywords, language models or decoded text enter scoring.

**ALGEBRAIC IDENTITY** · If the two projected molecular vectors are
`xᵢ, xⱼ` and name vectors are `yᵢ, yⱼ`, the margin is
`(xᵢ − xⱼ) · (yᵢ − yⱼ)`. Any common class offset cancels. A pure class lookup
ties by construction. The 50% row below is a sanity check.

## Which couplings moved?

**PRELIMINARY / EXPLORATORY** · The [Coherence Capital solver](../../zero_nn/coherence_capital.py)
built 128-dimensional training anchors at `p = 1/2`, seed 42. It reached its
400-step limit. We use the finite iterate without claiming convergence.
Only the validation molecule's couplings to its training neighbours evolve.
Each Euler step recomputes the inserted unit vector with the current weights,
then updates every query edge by

```text
cᵢⱼ = ⟨zᵢ, zⱼ⟩
dKᵢⱼ/dt = cᵢⱼ I₁(Kᵢⱼ)/I₀(Kᵢⱼ) − 2 Kᵢⱼ/25
```

This is a proposed use of the scalar aligned U(1) CLR law on a similarity
graph. The 25 neighbours set the coordination parameter, with unit rate and
time horizon. The query-to-anchor cosine varies at each step. The
[fixed-alignment Lean result](../../docs/PLATONIC_FOLLOW_UPS.md#what-lean-establishes)
does not prove convergence of this update. Anchors stay fixed and queries
never exchange state. The gain-only diagnostic rescales the initial row to the
final live row norm, retaining its original direction. It uses the live run
and is not an independent predictor.

| Method | Class-balanced assignment | Tier |
| --- | ---: | --- |
| Live CLR, 8 steps | 73.21% | PRELIMINARY / EXPLORATORY |
| Live CLR, 16 steps | 73.21% | PRELIMINARY / EXPLORATORY |
| Capital, frozen query edges | 73.61% | PRELIMINARY / EXPLORATORY |
| Gain only | 73.77% | PRELIMINARY / EXPLORATORY |
| Fixed supercritical control, all present edges at the positive equilibrium for c = 1 | 66.55% | PRELIMINARY / EXPLORATORY |
| Static E7c Lohe, γ = 10 | 73.57% | PRELIMINARY / EXPLORATORY |
| Static Nyström, t = 1/2 | 72.98% | PRELIMINARY / EXPLORATORY |
| Static normalized 2D input profile | 72.30% | PRELIMINARY / EXPLORATORY |
| True class only | 50.00% | ALGEBRAIC IDENTITY |

**PRELIMINARY / EXPLORATORY** · The 8-step update moved the edge matrix
by 24.93% in relative Frobenius norm. Halving the step size changed the result
by 0.29% in that norm and left all assignment decisions unchanged. Only three
decisions changed from frozen Capital. Of 194 overlapping pairs, 105 are
antibiotics, several classes have just one pair, and only eight pairs have
two names without listed stems. These are descriptive results with no
independent-pair significance test, model selection or new confirmatory credit.

The next experiment should target a separate representation, hold class and
name resemblance fixed, and keep raw graph and gain-only controls.
See the [two follow-up studies](../../docs/PLATONIC_FOLLOW_UPS.md).
