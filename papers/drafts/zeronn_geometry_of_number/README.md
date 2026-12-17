# When Numbers Are Words

*An internal research draft from the Geometry of Number program.*

We tested whether a language map brings numbers with a shared factor closer together. The test held the numbers and the gaps between them fixed. Neither the original map nor the version with changing local connections showed a reliable preference. Writing the numbers in English exposed a different effect. Giving words their positions back let us tell every name apart, but the map still struggled to tell which amount was closer. Our next test would repeat the comparison on independent text with a reader that explicitly represents place value.

[Illustrated PDF](main.pdf) · [Manuscript](MANUSCRIPT.md) · [Evidence](evidence.json) · [Verification](REPLAY.md) · [Original interactive comparison](../../../results/geometry_of_number/comparison.html)

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · Working draft.** The paper asks which numerical relationships cosine similarity exposes in one fixed ZeroNN spectral dictionary. It does not compare a language model with a number manifold. The public catalog and any publication status remain subject to owner review. The current manuscript follows the [earlier language work](../../the_platonic_manifold/README.md) and the [number program](../../../docs/geometry_of_number/PROGRAM.md).

### Reading the evidence

Start with the first ring in Table 1 and follow the same six integers through both columns. The repeated endpoint and gap terms cancel before any adjustment. Table 2 reports the primary and control measurements. Table 3 is a post hoc study of an English readout, using a different rendering and the same source dictionary. The anonymous arithmetic control has a separate input, supplied law and target. It supplies no independent replication of the language result.

| Evidence · PRELIMINARY / EXPLORATORY | Design and implementation | Observations and checks |
|---|---|---|
| Input provenance | [Corpus checkpoint](../../../atlases/partial_9b2_window5/README.md), [decomposition](../../../experiments/molecular_2d_zeronn/ATLAS.md), [tokenization](../../../experiments/geometry_of_number/setup.py) | [Pinned inputs](../../../results/geometry_of_number/inputs/pre.json), [phrase strings and rings](../../../results/geometry_of_number/inputs/panel.json), [saved token rows](../../../results/geometry_of_number/inputs/rows.npz) |
| R-B · Common factors, adaptive update and original boundary check | [Protocol](../../../experiments/geometry_of_number/PROTOCOL.md), [packing](../../../experiments/geometry_of_number/rings.py), [measurement](../../../experiments/geometry_of_number/measure.py), [screen](../../../experiments/geometry_of_number/report.py) | [Plain digits](../../../results/geometry_of_number/language/plain.npz), [English phrases](../../../results/geometry_of_number/language/words.npz), [all views](../../../results/geometry_of_number/language/report.json) |
| R-C · Post hoc gap and length controls | [Design](../../../experiments/geometry_of_number/POSITION.md), [enumeration](../../../experiments/geometry_of_number/position.py) | [Cases and margins](../../../results/geometry_of_number/position/raw.npz), [counts, scores and collisions](../../../results/geometry_of_number/position/report.json) |
| R-D · Post hoc token order intervention | [Design](../../../experiments/geometry_of_number/ORDER.md), [slots and scrambles](../../../experiments/geometry_of_number/order.py) | [Pairs, margins and separation flags](../../../results/geometry_of_number/order/raw.npz), [results by intervention](../../../results/geometry_of_number/order/report.json) |
| R-A · Independent mathematical setup | [Protocol](../../../experiments/geometry_of_number/anonymous/PROTOCOL.md), [solver](../../../experiments/geometry_of_number/anonymous/study.py), [exact check](../../../experiments/geometry_of_number/anonymous/exact.py) | [Table completion](../../../results/geometry_of_number/anonymous/report.json), [arithmetic review](../../../experiments/geometry_of_number/anonymous/REVIEW.md) |

**PRELIMINARY / EXPLORATORY.** The [original replay guide](../../../experiments/geometry_of_number/REPLAY.md) identifies the source and archive revisions, Python versions and array layouts. The [review record](../../../experiments/geometry_of_number/REVIEW.md) preserves the length confound, independent reconstructions and scope cautions. Neither the original replay nor the draft requires rebuilding the entire text corpus. Reconstructing the dictionary from the source corpus is a distinct task.

### Scope of the formal statements

| Source · PROVEN (Lean 4) | Checked declarations used | What remains empirical |
|---|---|---|
| [Rotation](../../../experiments/geometry_of_number/ring_rotation/Rotation.lean) | `ring_isometry`, `nearer_isometry` | Whether any proposed alignment really acts as a shared linear isometry on the tested unit vectors |
| [RingContrast](../../../experiments/geometry_of_number/lean/RingContrast.lean) | `matched_ring_cancel` | The measured contrasts and all surviving pair interactions |
| [Position](../../../experiments/geometry_of_number/lean/Position.lean) | `pooled_permutation`, `pooled_error_bound`, `hundreds_units_error` | Token boundaries, the observed number of equal bags, numerical precision and slot separability |
| [PrimeSymmetry](../../../experiments/geometry_of_number/lean/PrimeSymmetry.lean) | `invariant_prime_pairs` | A text map need not obey invariance under all multiplicative bijections of natural numbers |

The original statements are in the namespace `GeometryOfNumber`. Each result is conditional on the premises in its source. The prebuilt Foundation environment supplies the pinned toolchain for local checks. These receipts do not imply that Foundation has incorporated every declaration or that Lean verified the empirical computations.

- [Original data manifest](../../../results/geometry_of_number/receipts.sha256) SHA-256 `14bd1bfeb92ae786f914176c4ec65c3defe990a7c53407d2ddde5c638f3a0dff`
- [Original formal receipt](../../../experiments/geometry_of_number/lean/receipt.json) SHA-256 `1a9676b33bfcf7ce8b5aef39aac428a3051e4ccfde3c41eb994c8df1577445dc`
- [Isometry receipt](../../../experiments/geometry_of_number/ring_rotation/receipt.json) SHA-256 `2fa002a0f1dc48e91aae4eab64df379daf4effe91d35be886072ce5bfdf3304f`

### Verification before circulation

**PRELIMINARY / EXPLORATORY.** [Paper-level reproducer](reproduce.py) · [Recomputed evidence](evidence.json) · [Evidence checksum](evidence.sha256). Retain the failed factor screens and the limitations on the post hoc English comparison when extracting any summary. No external preregistration, independent corpus replication, cross-model steering or arithmetic decoding benchmark is claimed.

### Internal review

**PRELIMINARY / EXPLORATORY.** The [independent review](audits/r1.md) prompted three clarifications. We distinguished the penalized objective from mean similarity, documented the realized gap range and described the all-zero solution in the shuffled control. Section 5 incorporates that final wording after review. The [draft manifest](paper.json) uses provisional group credit pending author confirmation. The working PDF and manuscript are for internal review.
