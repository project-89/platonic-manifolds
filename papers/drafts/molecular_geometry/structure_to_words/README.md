# From Molecular Graphs to Words

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Numerical evidence](evidence.json) · [Draft record](paper.json)

A structure helps narrow the search for its description even when the examples and answers come from different sources. The advantage fades against a close relative. When we explicitly teach the position of an atom, a graph can identify which sentence describes its location even though the alternatives have the same formula. Exchanging the position words in the examples reverses most decisions. On new molecules the map still recognizes those labels. When the answers express the same relations in other words, it usually chooses the same sentence for both molecules. The difficulty persists even when we hand the reader the correct position word and remove molecules entirely. Other labeled descriptions help, but simple word counts do better. The next question is whether richer chemical context helps the reader interpret a label when we withhold its definition.

This paper asks what a graph can distinguish among candidate texts. [A Molecule Without Its Name](../MANUSCRIPT.md) asks whether a projected vector changes a frozen model's behavior. The questions require different controls and different outcomes. This draft keeps those claims separate. It adds no observations to the intervention study.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** No neural model supplied retrieval features or predictions. Two runs of the same AI model family screened new editorial text pairs for a shared fact before scoring. Each molecular query excludes text. The final diagnostic uses text alone. Fitting the map requires paired references, and scoring requires candidate texts. A shortlist hit, a correct forced assignment and two correct independent choices measure different capabilities.

| Evidence | Protocol | Archived observations | Full replay |
|---|---|---|---|
| Earlier text comparison | [L4](../../../../experiments/molecular_2d_domain/PROTOCOL.md) | [Ranks](../../../../results/molecular_2d_domain/raw) | [Instructions](../../../../experiments/molecular_2d_domain/REPLAY.md) |
| Fresh families and text scale | [L5](../../../../experiments/molecular_2d_literature/PROTOCOL.md) | [Ranks](../../../../results/molecular_2d_literature/raw) | [Instructions](../../../../experiments/molecular_2d_literature/REPLAY.md) |
| Editorial transfer and width | [L6](../../../../experiments/molecular_2d_crosswidth/PROTOCOL.md) | [Ranks](../../../../results/molecular_2d_crosswidth/raw) · [Rivals](../../../../results/molecular_2d_crosswidth/neighbors) · [Permutations](../../../../results/molecular_2d_crosswidth/permutations) | [Instructions](../../../../experiments/molecular_2d_crosswidth/REPLAY.md) |
| Halogen assignment and spelling | [L7](../../../../experiments/molecular_2d_minimal_pairs/PROTOCOL.md) | [Margins](../../../../results/molecular_2d_minimal_pairs/raw) · [Edited names](../../../../results/molecular_2d_minimal_pairs/wording) | [Instructions](../../../../experiments/molecular_2d_minimal_pairs/REPLAY.md) |
| Position at fixed composition | [L8](../../../../experiments/molecular_2d_positions/PROTOCOL.md) | [Structure](../../../../results/molecular_2d_positions/direct) · [Language](../../../../results/molecular_2d_positions/raw) · [Decisions](../../../../results/molecular_2d_positions/analysis/decision.json) | [Instructions](../../../../experiments/molecular_2d_positions/REPLAY.md) |
| New words for the same sites | [L9](../../../../experiments/molecular_2d_wording/PROTOCOL.md) | [Wording](../../../../experiments/molecular_2d_wording/prompts.json) · [Margins](../../../../results/molecular_2d_wording/raw) · [Decisions](../../../../results/molecular_2d_wording/analysis/decision.json) | [Instructions](../../../../experiments/molecular_2d_wording/REPLAY.md) |
| Labels and definitions without molecules | [L10](../../../../experiments/molecular_2d_text_only/PROTOCOL.md) | [Definitions](../../../../experiments/molecular_2d_text_only/prompts.json) · [Cosines](../../../../results/molecular_2d_text_only/raw) · [Scores](../../../../results/molecular_2d_text_only/analysis/grid.json) | [Instructions](../../../../experiments/molecular_2d_text_only/REPLAY.md) |

The [nearest-rival analysis](../../../../experiments/molecular_2d_crosswidth/README.md) and [spelling intervention](../../../../experiments/molecular_2d_minimal_pairs/WORDING.md) are post hoc. The systematic-name diagnostic cannot substitute for the failed primary English test. The two calibration sets differ in reference structures and insertion status. The spelling intervention holds the systematic structures fixed.

The position study uses the same inserted reference structures under both calibrations. The generated sentences explicitly supply a site label derived from the graph. The site-word swaps were specified before scoring. Each contrast has its own refit. The [paired reversal recount](../../../../results/molecular_2d_positions/transitions.json) is post hoc. The two article draws reuse the same held-out pairs. Weighted counts were close and the joint requirement to beat all text controls failed.

The new-wording study retains those labeled examples. Two AI writers from one model family drafted eight sets of alternatives. A separate reader [screened each sentence](../../../../experiments/molecular_2d_wording/screen.json) without the key or scores. The texts were written for the test. They share some expressions and cannot be treated as independent samples of natural language. The adjacent, separated and opposite triplet was a separate diagnostic. Restoring missing answer tokens [preserved all earlier decisions](../../../../results/molecular_2d_wording/familiar.json).

On the same 900 new pairs, individual accuracy fell from 71.67% with familiar labels to 48.95% with new wording. The paired drop was 22.72 points [21.16, 24.30]. The conditional interval resamples whole scaffolds within the nine contrast and element cells. It holds the descriptions and article samples fixed. The one-sided permutation test instead shuffles reference pairings within element and refits each rotation (p = .829). The two article samples landed on different sides of chance. The test failed to establish transfer. The data also leave a systematic reversal unsupported.

The text-only study compared a sentence containing the correct label with definitions in the full ZeroNN text space. Three AI writers from one model family supplied 15 new sets. A [blinded AI reader](../../../../experiments/molecular_2d_text_only/screen.json) recovered every intended site. Repeating the labels gave 100% accuracy. With fresh definitions, chemistry won 85 of 180 direct comparisons (47.22%). No writer exceeded half in either article draw. The correct global mapping ranked fourth of six in both draws. Every comparison reuses one of three meanings. The [design review](../../../../experiments/molecular_2d_text_only/REVIEW.md) explains why these decisions cannot be treated as independent trials.

A separate supervised comparison replaced each query with an average of labeled definitions from other writers and other description styles. Chemistry reached 56.11%, weighted counts 62.22% and random token vectors 61.39%. The same word types retain the same random vectors in queries and answers, so shared wording can still help. This comparison cannot establish direct transfer from a position label.

**ALGEBRAIC IDENTITY.** The [SVD derivation](../../../../experiments/molecular_2d_literature/ORACLE.md) concerns the mean cosine of unit directions under a test-informed orthogonal fit. It gives no bound on top-ten hits.

**PROVEN (Lean 4).** The [clause proofs](../../../../experiments/molecular_2d_minimal_pairs/lean/README.md) cover additive pooling and explicitly supplied roles. The [assignment proofs](../../../../experiments/molecular_2d_positions/lean/README.md) cover common answer preferences, exact equality of supplied features and the difference between forced assignment and independent choices. The [wording proofs](../../../../experiments/molecular_2d_wording/lean/README.md) give exact credit for shared strict choices and explain the balance between joint successes and joint errors. The [text-only proofs](../../../../experiments/molecular_2d_text_only/lean/README.md) cover assignment contrasts, the six label mappings, mean comparison credit and the lower bound on the inclusive permutation tail. These results concern score arithmetic. They make no claim about floating-point execution, tokenizer behavior or empirical transfer.

### Rebuild and check

From the Platonic Manifolds repository, run the following commands. The table replay needs only Python and NumPy. It verifies the draft receipt pins and source checksum lists, then compares its results to [the snapshot](evidence.json) without overwriting it. The PDF build reuses the checked-in molecular drawings.

~~~sh
paper=papers/drafts/molecular_geometry/structure_to_words
python3 -B "$paper/reproduce.py"
sh "$paper/build.sh"
~~~

The script recomputes retrieval rates, paired intervals, centerings, closest-rival wins, permutation probabilities, assignment margins and wording reversals from archived per-query ranks, scores, similarities or permutation rows. It averages the archived per-fit cosine diagnostics and the 48 matched direction cosines before and after reference projection. For L10 the replay reads the query-by-definition cosine matrices, recomputes wins under every global mapping and separates direct comparisons from supervised examples. The mapping initials stand for ortho, meta and para in query order. The restoration check reads the archived counts of changed decisions. Follow the L9 instructions to rerun the original fits. Recomputing the singular values themselves requires the original coordinates. In the snapshot, rates appear as fractions. Interval triples give the estimate, lower bound and upper bound. The null and cosine ranges instead contain two endpoints. The source scripts remain authoritative for cohort construction, all secondary endpoints and the original decision rules.

The checks used Python 3.11.7, NumPy 2.4.6 and pdfLaTeX from TeX Live 2024 with Latin Modern, microtype, amsmath, amssymb, geometry, fancyhdr, graphicx, booktabs, xcolor and hyperref. The optional redraw uses RDKit 2025.09.1. Lean verification uses an existing prebuilt Foundation checkout and the pinned Lean 4.31.0-rc1 environment. Rebuilding external datasets requires the archived source snapshots described in the study guides.

~~~sh
python3 -B "$paper/draw.py"
sh "$paper/build.sh"
python3 -B experiments/molecular_2d_minimal_pairs/lean/check.py
python3 -B experiments/molecular_2d_positions/lean/check.py
python3 -B experiments/molecular_2d_wording/lean/check.py
python3 -B experiments/molecular_2d_text_only/lean/check.py
~~~

### Data and credit

Figure 1 uses PubChem CIDs [43663917](https://pubchem.ncbi.nlm.nih.gov/compound/43663917) and [43663914](https://pubchem.ncbi.nlm.nih.gov/compound/43663914) from the [pinned structure export](https://huggingface.co/datasets/hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC/tree/d4240af10be3a99139ae33e240afcd1807dcb52d/data). The [redraw script](draw.py) chooses the shortest first structure string among held-out fluorine/chlorine pairs without reading scores. Figure 2 uses CIDs [114963343](https://pubchem.ncbi.nlm.nih.gov/compound/114963343) and [13488619](https://pubchem.ncbi.nlm.nih.gov/compound/13488619) from the same export. Among held-out 2/4 comparisons we minimized heavy-atom count, breaking ties by CID pair.

The source guides identify [Stack Exchange discussions](https://huggingface.co/datasets/HuggingFaceTB/stackexchange_2025_md/tree/fe382c48856f4eae5d8402cd4aa9be55ee1e1ee0), [Common Pile PMC articles](https://huggingface.co/datasets/common-pile/pubmed/tree/648b8cfc93953ca0663a9c96a8d842a91b98fb64), [PubChem descriptions](../../../../experiments/molecular_2d_subspace/REPLAY.md), [ChEBI](https://www.ebi.ac.uk/chebi/about) release 258 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and [NCI Thesaurus via PubChem](../../../../experiments/molecular_2d_multiview/REPLAY.md). English Wikipedia contributors supplied article leads under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [revision-specific credits](../../../../results/molecular_2d_crosswidth/wiki/credits.json) and [masking and source terms](../../../../experiments/molecular_2d_crosswidth/REPLAY.md#source-and-credit-boundary).

The byline and license follow the companion draft pending owner confirmation. The draft record is outside the public paper registry. No intervention-paper review or external audit transfers to this manuscript.
