# Can structure order similar molecules by hydration?

## Story Emerging from the Data

Our earlier result depended heavily on one small group. Here we ask whether molecules with similar structures still have similar hydration measurements in a separate sample, and whether a rule fitted to words can rank those molecules before seeing their measurements. A fixed verbal scale might merely repeat a simple ordering rule. We will compare it with that rule directly. A failure would favor investigating what information the molecular representation retains before attempting another language alignment.

## Technical Details & Receipts

**HYPOTHESIS** · I5P tests continuous hydration on structures previously screened and never scored in the earlier hydration studies. Archive the existing data and scoring implementation before examining results. The analysis is exploratory. It uses local CPU only. No LLM, explicit numerical wording or test-molecule name enters any map. All evaluation scores are calculated for every structure before test measurements, sources or bands are supplied for scoring.

### Sample

**PRELIMINARY / EXPLORATORY** · Rebuild the I5M direct inventory without the melting requirement. Use the inherited Sander M and UFZ type 1 filters, negative values and provenance. Remove all I5M candidate keys in addition to its historical exclusions. Group by connectivity, require one full identity, all extremes within a single I5G band and a range at most 1 kcal/mol. Take the median of retained citation summaries and table entries. Source membership is Sander only, UFZ only or both. Overlap can reflect the same underlying study.

The broad panel has 234 structures. Apply the I5L greedy structural screen in sorted key order against the 96 I5G fit molecules, all I5L and I5M panel rows and earlier accepted queries. Exclude ECFP4 similarity ≥0.70 and shared nonempty multi-ring scaffold. The strict panel has 73 structures. This cannot guarantee chemical independence.

- **Primary** · Strict, grouped by source membership and the four negative I5G bands split at −6, −4 and −2 kcal/mol. Require at least four members, leaving 68 in nine cells.
- **Sensitivity** · Strict using the three I5O bands (drop the −6 cut), broad using the four bands, and strict grouped by source alone for coarse order. Use the same minimum size. These overlap. No melting conditioning is possible here.

### Independent measurements

**HYPOTHESIS** · Preserve the I5O 512D molecular chart. Queries adapt 25 edges over eight updates against an unchanged 100,000-structure bath. The first endpoint is centered kernel alignment (CKA) between adaptive chart and measured scalar. Hollow and U-center within each cell. Concatenate upper triangles and normalize once. Record each cell's contribution and every leave-one-cell-out sum without renormalizing. Controls use frozen edges, normalized ECFP4, descriptors standardized on references, mass and calculated logP.

The second endpoint asks whether a single structure predicts a relative hydration ordering through the standalone 1,024D ZeroNN atlas. Use the original 48 I5G FreeSolv reference pairs. Center, apply reference-only PCA and normalize the molecular coordinates (32D, or all 14 varying directions of standardized descriptors). Fit the partial polar alignment between normalized pair differences for each I5K training wording A–D. For each held-out wording E–H, take its fixed unit vector pointing from band 0 to band 3, from most to least favorable negative hydration. The projection of a query onto this contrast after mapping is its score. Average all 16 scores without test rescaling. A higher score predicts a higher, less favorable free energy. No test-specific prompt, known answer choices or evaluation band enters prediction.

For every pair within a cell compare the predicted ordering with the continuous values. Skip measurement ties within 1e−10 and give predicted ties within 1e−10 half credit. Average pairs within each cell and then cells equally. Report a descriptive sensitivity excluding differences whose observed ranges overlap or are separated by less than 0.5 kcal/mol. This is a check against close measurements, without an experimental uncertainty model.

**PRELIMINARY / EXPLORATORY** · Use the same rank test for fixed edges, ECFP4 and descriptors through the atlas. On the live chart compare the atlas with a scalar band-order fit, weighted token counts, eight Gaussian dictionaries and eight frequency-matched token permutations. Average the eight accuracies per family after scoring. Include unfitted higher mass and higher logP as higher-energy guesses. Report cosines of the atlas and ordinal directions, and the observed agreement of their pair decisions. These are checks on the interpretation of a successful ranking.

### Decision

**HYPOTHESIS** · Seed 891751 in listed panel order. Permute whole molecular identities within each cell, using the same 999 draws for every comparator plus identity. Require each primary endpoint above its baseline (0 CKA or 50% ranking), above the shuffled mean and upper tail ≤0.05 counting identity and ties within 1e−12. Also require both to stay above baseline after dropping any one cell. For ranking also require the genuine fit to beat its mean and pass the same tail screen relative to the original I5G 999 within-reference sign swaps, keeping the evaluation fixed. Report the joint test and its individual failures.

To support added information from the atlas, also require positive paired accuracy differences passing the same within-cell reassignment screen against ordinal, counts and each random family. This screen assesses the no-association null. It does not test equality of two informative predictors. No general superiority, isometry or causal steering claim follows. Other comparisons are descriptive. No selection between panels.
