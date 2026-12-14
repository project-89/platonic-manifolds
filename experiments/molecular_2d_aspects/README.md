# M2D-L3C · Do structure and function occupy different molecular directions?

**PRELIMINARY / EXPLORATORY** · Program 4B · 14 December 2026

## Story Emerging from the Data

When two sources described the same aspect of a molecule, they agreed
more about which other molecules were similar. On the same 45 held-out
compounds, the 2D graph tracked descriptions of structure more closely
than descriptions of function. The gap depended on the comparison.
Weighting and counting tokens reproduced the text effect, and matching
similar compounds reversed the ordering for one source.

We could find a molecular direction that all four language views favored.
It was almost parallel to the leading direction of molecular variation.
It tracked heteroatom count on new molecules. Yet most of the original
neighborhood agreement remained when we removed that direction. Picking
four directions specifically from functional descriptions gave virtually
no average advantage on new functional descriptions. The evidence
supports shared variation. Distinct functional and structural coordinates,
isomorphism and corpus-specific transfer remain open.

[Interactive comparison](../../results/molecular_2d_aspects/aspects.html) ·
[Protocol](PROTOCOL.md) · [Pre-run audit](REVIEW.md) · [Independent recomputation](REVIEW_POST.md) ·
[Lean](lean/README.md) · [Replay](REPLAY.md) · [Roadmap](../../docs/MOLECULAR_2D_ROADMAP.md)

## What the scores measure · PRELIMINARY / EXPLORATORY

For each view, take the same compounds, compare every pair, remove row
and column effects by U-centering, then measure the cosine between the
resulting lists of pair similarities. This is neighborhood agreement
(CKA). It can be negative. It is neither percent accuracy nor a rotation
of one molecule into a word. All 2D queries used the same 100,000-anchor,
512D graph and eight live CLR updates. The anchor bath reached its
12-step budget without demonstrated convergence. Text used the fixed
[9.2B-token 1,024D ZeroNN atlas](../../atlases/partial_9b2_window5/README.md).
No LLM participated. Fixed query edges are a baseline.

### Agreement between ChEBI and the NCI Thesaurus

| Common 45, descriptive CKA | Structure × structure | Function × function | Structure × function | Function × structure | Full definitions | Same minus crossed |
|---|---:|---:|---:|---:|---:|---:|
| ZeroNN | .155 | .100 | .093 | .011 | .141 | +.076 |
| Weighted counts | .165 | .092 | .070 | −.030 | .243 | +.108 |

ChEBI comes first. Removing one molecule at a time left the ZeroNN
same-topic advantage between +.052 and +.100. Neither topic improved
uniformly over the full definitions. The joint [upper bound](../molecular_2d_multiview/lean/README.md)
on the mean agreement any one profile can attain against both sources
is .760 for structure and .742 for function on these atlas encodings.
The median topic advantage was +.109 for eight Gaussian dictionaries
and +.091 for eight frequency-reassigned dictionaries. Shared tokens
remain a plausible explanation.

### 2D molecules against the two text sources

| Common 45, descriptive CKA | ChEBI structure | NCIt structure | ChEBI function | NCIt function |
|---|---:|---:|---:|---:|
| Live graph × ZeroNN | .178 | .162 | .049 | .100 |
| Fixed edges × ZeroNN | .175 | .162 | .047 | .097 |
| ECFP4 Tanimoto × ZeroNN | .240 | .122 | .026 | .096 |
| Live graph × weighted counts | .164 | .178 | .018 | .170 |
| Live graph × ZeroNN, matched differences only | .304 | −.134 | −.038 | .117 |

The first row averages .170 for structure and .075 for function.
Couplings moved by .332 relative to their starting norm, yet the raw
agreements stayed within .004 of the fixed baseline. Only 15 disjoint
matched pairs remained. In this harder comparison ChEBI favored
structure and NCIt favored function. **Hold** all claims of generality.

### Which molecular directions transfer?

We fit four separate sets of molecular directions on **138 earlier
molecules**. Each set maximizes successive cross-covariances with
one source and one topic. For example, use ChEBI to select molecular
directions, project unseen 2D structures, and evaluate against NCIt.
Then swap sources. For each target, subtract the score from using the
other topic's directions. The test text stays fixed. This is a paired
linear analysis, separate from the unprojected comparison above.

| Four directions, gain in CKA | ChEBI → NCIt | NCIt → ChEBI | Mean | Shuffled fit 5th–95th percentiles of mean |
|---|---:|---:|---:|---:|
| Structure, common 45 | +.0006 | −.0241 | −.0117 | −.0595 to +.0611 |
| Function, common 45 | −.0354 | +.0363 | +.0004 | −.0682 to +.0592 |
| Structure, separate 87 | +.0288 | −.0160 | +.0064 | −.0560 to +.0525 |
| Function, separate 35 | +.0394 | +.0223 | +.0308 | −.1076 to +.0797 |

The expected two-way preference failed. At exploratory rank two the
common-set mean gains were +.0548 and +.0355. One functional direction
reversed on the separate set, and fixed couplings behaved similarly.
This rank was one of six examined. Never substitute it for the primary
rank. The [summary](../../results/molecular_2d_aspects/analysis/summary.json)
includes every rank, all controls, the 16 axis labels, their held-out
correlations and opposite-source scores.

### Shared molecular variation · post hoc

At rank four, the mean squared overlap of the two structural subspaces
was .429 and that of the two functional ones was .364. **All six**
overlaps, including crossed topics, exceeded their respective 95th
percentiles among 199 joint fit shuffles. These reference percentiles
are descriptive. They prompted a [separate calculation](POSTHOC.md).

We selected one unit direction maximizing mean squared projection
into the four spaces on the fit set. Its mean retention was .925
(range .856–.957, shuffled median .656). It had absolute cosine .944
to the first molecular principal component. The weighted-count fit
reached .975 retention and fixed edges .925. Retention describes one
chosen vector inside fitted molecular spaces. It says nothing by itself
about how accurately a molecule maps to language.

Heteroatom count had the largest absolute fit correlation among 15
descriptors (r = .463). On the 45 unseen molecules r = .462. That
descriptor already contributes to E7c. Removing the shared direction
left structural agreement at .174 and .160 and functional agreement
at .043 and .098. The remaining directions carry much of the signal.
See the [full decomposition](../../results/molecular_2d_aspects/shared/common.json).

**PROVEN (Lean 4)** · Rotating bases inside fixed subspaces preserves
their overlap. If a single unit direction has mean squared retention q
across four subspaces, every retention is at least 4q − 3. These are
[geometric identities and inequalities](lean/README.md). The choice of
direction, measured scores and interpretation are empirical.

### Limits and next test · PRELIMINARY / EXPLORATORY

All 167 held-out identities were absent from the earlier cohorts.
The four sets have disjoint multi-ring scaffolds. Historical analogs
remain common. In the 45, 36 had a scaffold seen earlier, 42 reached
ECFP4 similarity .40 to earlier matrix, L3A or ChEMBL molecules, and
seven reached .40 to a fit molecule. NCIt structural openings had a
median of nine tokens versus 41 for ChEBI. The separate 87 and 35 have
different composition. Only the separate structure set had at least 16
matched pairs. Neither supplement can replace the common test.

**HYPOTHESIS** · The next useful test is on new scaffolds and
independent wording. Match gross composition first. Ask whether a
fixed low-rank contrast between structural and functional directions
survives removal of the leading molecular component and beats counts,
fingerprints, fixed edges and joint shuffles in both source directions.
Require replication before calling the difference topic-specific.
