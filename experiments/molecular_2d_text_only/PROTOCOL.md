# How much of the position relationship is in the text?

## Story Emerging from the Data

Does a sentence naming a chemical position favor a description of its
meaning over a close alternative? We will remove molecules entirely.
If familiar words work but new wording fails, the molecular translation
cannot be the only source of difficulty. We will also give the reader
other descriptions of the same relation to see whether plain language
can supply a better starting point.

## Technical Details & Receipts

**HYPOTHESIS · M2D-L10** · Local lock before any new outcome calculation.
All measurements remain **PRELIMINARY / EXPLORATORY**. This is a
diagnostic of static ZeroNN text representations. No molecular rows,
insertion, coupling changes, supervised rotations, neural inference
or label tuning. No claim about adaptive dynamics follows.

### Fixed material and readout

Use the restored L6 language tables verified in L9. Keep 4,096 dimensions,
the two disjoint 100M-token chemistry article draws, the common available
vocabulary and L9 weights. Require complete answer and query token
support in both draws across chemistry, broader science and scrambled
chemistry. Retain two separately normalized spectral halves, concatenate
with equal weights, sum token vectors with weights 1e−4/(1e−4+p) and
normalize. The frequency p uses the three historical L4 reference
distributions with the same smoothing. GPT-2 tokenization starts with a
space. Every table scores the same text. Use weighted one-hot counts
and the mean over 32 seeded random token tables at matching width with
independent unit directions per half as controls.

Use the exact familiar L9 sentences “The halogen is present at the
[term] position.” for ortho, meta and para. Evaluate a fresh panel
of 15 triplets from [three isolated AI writers](prompts.json) of the
same model family. They had no scores, original prompts or access to
the study data. Before the blind screen, clarify the intervening site
in A1, simplify possessives in A4 and remove a duplicate wording in
C3. The [blind reader](screen.json) identifies ring distances from all
shuffled sentences alone. No exact earlier sentence or label token
piece is permitted. Writers may reuse motifs and vocabulary. These
are fresh evaluation sentences, potentially similar to published text.
No definition is a new physical system.

### Primary and gates

* **Primary.** For each query and each new triplet, compare the cosine
  of its correct definition with each of the other two. Average the
  six individual comparisons per triplet, then equally across triplets
  and article draws. Win above a 1e−10 margin, half for absolute
  difference at or below tolerance. No additional calibration.
* **Familiar control.** Compare each familiar query with “The groups
  are in the [term] position.” under the same rules. Require greater
  than half in each chemistry draw. Identical labels directly help this
  control. If it fails the primary is inconclusive.
* **Transfer.** Require individual accuracy above half for each writer
  in each chemistry draw and for each label pooled. Require the
  intended mapping to beat all five alternatives strictly in each draw.
  Additionally require pooled accuracy above weighted counts and the
  average random table. Otherwise record a failure of the proposed
  consistency criterion. A claim specific to chemistry also requires a
  positive gain over broader science and scrambled chemistry separately
  in each draw.
* **Balanced label null.** Enumerate all six global mappings of query
  labels to definition slots. Apply one mapping to every triplet and
  draw together, recomputing which slot is correct and which two are
  rivals. Include the observed identity. Report its rank, all scores
  and fraction at least as high. This is a descriptive reference under
  global relabeling. Its minimum possible inclusive tail is 1/6. There
  is no .05 significance claim. Reusing the same three meanings in
  different sentences cannot manufacture independent label permutations.
  Report all writer-by-draw cells without binomial or scaffold intervals.

### Diagnostics fixed before scoring

* Keep independent decisions distinct from assigning each pair once.
  For labels i and j the paired margin is (query_i − query_j) dotted
  with (definition_i − definition_j). Check against the four-score
  difference. Report the three pair types, direction cosine, and
  individual three-way nearest-description accuracy with shared credit
  for ties. Include the all-three assignment by exhaustive matching.
  A tied optimum gives identity 1/k credit if it shares the maximum
  total cosine with k−1 other assignments within 1e−10. Otherwise
  identity gets zero. Use the same tolerance on three-way ties.
* Compare the original sentence with a bare term (pool its actual
  token pieces). Also subtract the mean over the three labels within
  each frame and cosine-normalize the remaining query and definition
  vectors. This removes the mean
  direction, though shared wording can still affect normalized vectors. Report the
  prior L9 eight triplets separately and validate the prior full-space
  direction cosines. Check the exact earlier example separately. Score
  the bare ortho/para vs adjacent/opposite binary comparison explicitly.
* As a supervised text-only diagnostic, replace the query by a unit
  centroid of definitions of that label written by other writers in
  other frame families. Families are site/neighborhood (A1,A3,B1,B5,
  C1,C4), route length (A2,A4,B2,B4,C2,C5), and diagram (A5,B3,C3).
  Each test triplet excludes its entire family and writer from the
  prototypes. Use equal weights on the other eligible examples.
  The definition labels are now known for those examples.
  These results cannot replace the primary.
* Count occurrences of each label's complete, lowercase, space-prefixed
  token sequence in the unshuffled source draws, rejecting alphabetic
  continuations and crossing article boundaries. Count hyphen followers
  and nearby literal tokens for ring, benzene, phenyl, aromatic,
  substituted, halogen or substituent within twelve tokens on either
  side. This is a narrow lexical check, not a sense classifier. Exclude
  all corpus text from the archive. The counts cannot prove why a
  direction is or is not present.

Conditional next step: if direct transfer clears the gates, test its
persistence after text projection before attempting a separate fresh
molecule experiment. Otherwise investigate the text bottleneck first.
