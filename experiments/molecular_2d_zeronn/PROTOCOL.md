# M2D-L2 · Can a 2D molecule find its ZeroNN language representation?

**HYPOTHESIS** · A query specified by 2D connectivity will rank its own
corpus-derived language vector higher than controls that destroy either
the input structure or the pairing. Use **no language model, activations,
hidden-state cache, logits or generations**. A fixed byte-pair vocabulary
indexes tokens. No name, class or text enters the chemical features.

**PRELIMINARY / EXPLORATORY** · This is a development study on M2D-L1
rows. Lock code and inputs before scoring. No selection of a winning
target, independent-trial p-values, inference about 10B, inference of
isometry or claim of biochemical validation.

## Inputs and operators

- Use 1,011 molecules and the 469 structure groups of M2D-01. Repeat its
  five folds and three training draws, 768 paired references per fit.
  Exclude shared connectivity, shared multi-ring scaffolds and ECFP4
  similarity ≥0.40 across folds. All test rows count.
- Use the same E7c mixture, 256D p=½ Capital bath, 400-step cap, eight
  query-only CLR steps and matched static control. Retain stop diagnostics.
  R=256 for names, also R=64 on each real view. Train-only centering,
  PCA, row normalization and orthogonal alignment. Rank lifted predictions
  against **complete** training-centered target vectors. A 1,024D target
  uses all 1,024 coordinates when scored. 768 paired anchors cannot
  identify 1,024 centered directions. No width search.
- [Atlas provenance](ATLAS.md). The prespecified large-corpus target
  is the 1,024D window-5 spectral representation from the **partial** 9.2B
  checkpoint. Use the 768D nested view and the archived 1B 768D spectral
  and 512D Capital targets. Also test each actual outgoing U and incoming
  W 1B PMI factor separately, lag two at 1,024D and lag one at 2,048D.
  Keep the individual charts distinct. Normalize token rows and use the
  M2D-L1 token IDs and SIF rule with each corpus's own unigram frequencies.
- Secondary target is the [masked mechanism text](../molecular_2d_alignment/mechanisms.json)
  for 910 covered rows. Pool each phrase, normalize, then normalize the
  mean. Use covered references, R=64 and only distinct phrase sets
  for same-class swaps. Do not claim unique retrieval from repeated text.

## Readouts and controls

1. Primary endpoint is **Top-10 among 202–203 held-out names**. Retain
   Top-1, cosine and within-class assignment for different structure groups.
   Use M2D-L1 fractional cutoff ties and half credit on assignment ties
   at 1e−12. Pool test rows per draw. Pool assignment decisions within
   class and average represented classes equally. Average the three
   draws, which reuse test molecules.
2. At the main target, 1B U lag two and 1B window-5, independently
   shuffle paired training rows both globally and inside class five times
   then refit. Use the split seed ×100 plus 0…4. Hold the evaluation
   targets unchanged. Also replace the molecular input with independent
   unit Gaussian directions per molecule, generated in 256D from seeds
   20262715…19. Reuse those controls across folds. Require gains over
   both global shuffle and random input to credit molecular correspondence.
   A within-class shuffle keeps class associations and tests specificity.
3. Repeat with five independent 1,024D random **token** codebooks,
   seeds 20262215…19, preserving token identity and the large corpus
   SIF weights. Pair each with its matching independent noise input as
   a fourth cell. Random word pieces retain spelling and shared terminology.
   Target changes can alter difficulty. Withhold a corpus-specific gain
   when random token controls reproduce the performance. Withhold a CLR
   advantage if the fixed query is competitive.
4. **No fitted rotation.** Compare the full raw held-out query and text
   Grams within fold via linear CKA using hollow U-centered matrices.
   Also compute the exact average after permuting query identities
   within pharmacological class. For each ordered class block average
   over all off-diagonal entries, using the fixed Frobenius norms.
   This is a diagnostic on paired identities. It includes same-group
   rows within the test fold. Average equally across folds and draws.
   Shared classes or wording may explain association. No exchangeability
   or independent sampling claim follows from this comparison.
