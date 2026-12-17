# Review of the one-atom experiment

## Story Emerging from the Data

A reader can prefer one element in almost every answer. Asking for
both individual choices as well as the best pairing makes that
preference visible. A second issue is that an atom change alters
many properties at once. A successful pairing can reflect a simple
physical difference such as mass. The checks below constrain the
interpretation of the measurement.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Summaries of read-only AI reviews.

* **R1, design and selection.** No blocking finding. Pairs are
  ordered by atomic number. We added sign tests for exchanging
  query order and for exchanging candidate order. The grid reports
  the two member accuracies separately by substitution. Chlorine
  can occupy either position. A mass-ordering rule could be perfect
  for these pairs by construction. The two answers also tell the
  system which substitution to test.
* **R2, implementation.** The single-query gate had inadvertently
  required positive point estimates separately in each draw as
  well as positive lower limits. Before scoring we restored the
  locked lower-limit criterion for both directions. The primary,
  specificity criteria and shared calibration permutations agreed
  with the plan. No further pre-run rounds.
* **Post-run recount.** A separate reviewer used the saved molecular
  coordinates and raw score margins without importing study helpers.
  Adaptive control assignments were 722/723, or 1/723 after reversing
  the query order alone. Fixed edges gave 721/723. No selected key
  or scaffold overlapped the matrix cohort. All neighbors came from
  the original 100,000 anchors. The English result was 682 correct
  assignments over 1,446 draw-by-pair rows with 713/999 permutations
  at least as high. Both sentence orders tied on all pooled scores.
  The 1,075 correct chemistry assignments for systematic references
  and 1,179 for broader science also matched. The two reference
  sources have zero connectivity keys in common. Reference status
  and molecular population both change with source.
* **Reproduction.** Selection, structural queries, primary scoring,
  permutations, systematic spelling edits, and analyses ran twice
  from their respective locked commits. The derived artifacts were
  byte-identical, excluding machine-local compiled helpers. This
  reused the L6 language maps and prior anchor state. It did not
  refit the maps or repeat the anchor solve. These checks support a
  reproducible exploratory measurement, with no upgraded audit tier.
