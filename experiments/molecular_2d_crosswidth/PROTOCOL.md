# M2D-L6 · Do wider maps carry information between authors?

## Story Emerging from the Data

When we let a language map keep more dimensions, it became easier
to find descriptions from the same collection. We want to know how
far that improvement extends and whether it survives a change of
writer. We will show the system examples from one source and ask a
new molecular structure to find its description in another. Some
descriptions use the same terms. The harder question is whether the
ordering survives when the two writers share fewer words.

## Technical Details & Receipts

**HYPOTHESIS** · Prospective scoring lock following
[L5](../molecular_2d_literature/README.md). Preparation and blinded
eligibility review precede the lock. No L6 retrieval outcomes have
been examined. All findings remain **PRELIMINARY / EXPLORATORY**.

### Keep the representations and the test separate

Use the [L5](../molecular_2d_literature/PROTOCOL.md) 100k molecular
graph, 512D coordinates, finite 12-step anchor solve that missed
convergence, 25 edges per query, 8 live CLR updates and a fixed-edge
control. Reuse its fingerprints, MACCS keys and computed descriptors
including QED. No held-out prose enters the molecular coordinate.
No LLM supplies a feature, map or prediction. Eligibility review
uses two AI readers at the text-selection stage only.

Rebuild the L5 journal samples with all previously screened descriptions
and all new masked candidate passages added to the normalized five-word
overlap screen, including rejected candidates. Keep the journal filter,
tokenization, sorting, hash splitting, deduplication and fixed L4 pooled
word weights. The new masks can change article membership. Two disjoint
100M draws of chemistry and broader science, plus the original
within-article permutation of each chemistry draw, give six banks.
Article frequency exposure is exactly matched within each shuffle
comparison. It can differ across the two journal groups.

Use a single larger fit of the same static spectral ZeroNN estimator
per bank. Keep the forward window of five, shift five, four iterations,
seed 42, rank 2,048. Pack both directional halves. Re-evaluate 512,
1,024, 2,048, 3,072 and 4,096 dimensions by taking equal prefixes
from the two halves, normalizing as in L5. Changing randomized rank
changes even the narrower prefixes. Compare only within this grid.
Use one intersection of supported vocabulary across all six banks
and all widths, including the weighted one-hot counts control.

### Targets

* **English** repeats the previous 512 L5 queries with 4,096 calibrated
  reference pairs and 128 fitted dimensions. Each panel ranks 256
  anonymous subject descriptions. This is a width extension on previously
  scored molecules. It cannot independently replicate the L5 width trend.
* **NCIt** uses the original 138 L3C references and new molecular
  identities. Remove any multiring scaffold shared with those references.
  Some test structures share families with other older panels.
  Compounds with fewer than two rings receive no scaffold label.
* **Wikipedia** uses the historical L3C fit molecules with an eligible
  pair of ChEBI and Wikipedia texts. Test only previously unseen
  multiring scaffolds, excluding prior molecules through L5 and the
  NCIt candidate set. The Wikipedia Chemical Structure Explorer must
  link one article title and structure, with a matching full InChIKey
  in ChEBI. This does not guarantee that the article describes only
  that exact stereoisomer or salt.

The two editorial panels are separate. Require distinct credit,
anonymous subjects, filtered known aliases, a minimum of six words,
no identical six-word passage and word-set Jaccard below 0.5. Remove
duplicate connectivity keys, normalized descriptions and repeated
nonempty multiring scaffolds within each panel in fixed hash order.
On the new pairs and the new Wikipedia reference texts, require both
blind readers to identify a concrete shared fact directly in the
passages. Reject generic similarities, suspected subject aliases and
garbled or mismatched descriptions. A positive pair can express
additional facts or share a class word. This is partial fact overlap.
The two readers are separate runs of the same model family.
Labels and scores never select axes or change the held-out ranking.
Wikipedia references without a positive review and the simpler
Wikipedia candidates are outside the scored experiment.

### Decision rules

Fit a centered PCA and one orthogonal rotation with reflections on
reference pairs alone, separately for each target system. For each
editorial panel use 32 axes and both directions. Fit on ChEBI, then
rank the other source, and reverse. Each query ranks all test texts
in its target source. Keep the full centered target norm as in L5.
Ties within 1e−10 split credit. Each panel has its own chance level.
Use one locked permutation of calibration labels and fixed query
edges as controls. Keep all candidate pools fixed across methods.

Top-10 is primary. Use differences in hit credit within molecule.
Average draws and the two reciprocal directions before resampling
molecules 9,999 times with replacement. For English, resample within
each of the two candidate panels. Use percentile 95% intervals,
conditional on these references, maps and candidates. Avoid treating
directions or text draws as independent molecules.

1. **Continued width gain.** Compare 4,096D against 2,048D using
   intact chemistry. Require positive differences in both English
   panels in both draws and a positive lower pooled interval.
   Apply the same rule to the two directions per editorial panel.
   A general width claim needs all three panels. Report the other
   widths without choosing a replacement endpoint.
2. **Transfer.** At 4,096D test chemistry against shuffled reference
   pairs. Require both directions positive in both draws and a
   positive lower pooled interval separately for each editorial
   source. Require both panels for replication across writers.
3. **Specificity.** Conditional on replicated transfer, require those
   same criteria against each of broader science, shuffled chemistry
   words and weighted counts on both editorial panels. Do not
   promote an isolated favorable contrast.

There is no multiple-testing correction or population-level discovery
claim. All gates are conjunctions. Report Top-1, mean fraction of
rivals beaten, unfitted U-centered CKA, matched weighted-count
alignment, the old panels separately and fixed edges. As diagnostics,
retain the lower half by within-pair word-set Jaccard and the subset
below 0.40 fingerprint similarity to every fitted reference, without
shrinking the candidate pool. Compare same-source readouts where
both fit and test wording come from the same editor. Check mean
cosine ceilings in the projected coordinates and distinguish any
test-only rotation from prediction. No readout is selected on scores.
