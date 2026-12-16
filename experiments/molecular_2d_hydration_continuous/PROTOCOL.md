# I5O · How much geometry survives inside a property band?

**HYPOTHESIS** · If 2D molecular relationships and language both carry measured distances more finely than the three-level descriptions, the molecular neighborhood, a numerical measurement and its independent descriptions should agree even among molecules sharing both original bands. Look for a consistent relationship across both physical properties before fitting any alignment.

**PRELIMINARY / EXPLORATORY** · This is a new analysis of existing measurements. Lock before measuring the new endpoints. Do not change charts, atlas, token weighting, axes or wording in response to results. No LLM, reference alignment, PCA, supervised readout or interpolation enters the comparison. Natural language here means independently encoded explicit numerical statements. This tests a specific representation of quantities and does not establish understanding or prediction of a hidden value.

## Panels and inputs

- Start with unique structures in the [I5M](../molecular_2d_hydration_balance/README.md) direct panel, pooled across the two original tasks, giving 50 molecules. Use the 18 additional direct candidates absent from both earlier scoring and gap checks as an unscored secondary panel. They were previously screened. Separately use the 160 unique indirect structures. Exclude previously unpaired FreeSolv. No combining estimates across panels, which differ in selection and measurement method.
- The 512-dimensional primary molecular queries are unchanged. Their 25 couplings adapted over eight updates against the 100,000-structure bath. Fixed edges, standardized descriptors and mass are controls. Use the unrounded archived values for melting point and hydration free energy. Evaluate each property separately. Preserve scalar differences before any normalization. No compound names, source tags or measurements enter the molecular chart.
- Render each value to two native decimal places, then convert that same displayed quantity exactly from Celsius to kelvin or from kcal/mol to kJ/mol. Use both numerals and English number words in each unit, retaining fixed decimal places. All four formats have equal weight. Precision of presentation does not certify precision of the underlying measurements.
- Use the 9.2B-token 1,024D standalone ZeroNN atlas, I5M inverse-frequency weights, unit-normalized phrase sums, weighted token counts, eight Gaussian dictionaries and eight frequency-matched permutations. The atlas pools tokens without retaining order. All controls see the identical strings. No phrase distance is constructed from a measurement gap. [Lean controls](lean/README.md) explain the risk of artificial interpolation.

## Three comparisons

Put molecules into the original nine joint cells. Use only cells with at least four molecules for the primary comparison, leaving 47 direct, 12 additional direct and 160 indirect structures. All members of one cell share the same three-level description. Their category-only kernel is zero after centering.

1. Compare adaptive molecular similarity with the linear kernel of the measured scalar.
2. Compare independently encoded description similarity with that scalar kernel.
3. Compare adaptive molecular similarity with description similarity.

**PRELIMINARY / EXPLORATORY** · For each linear Gram matrix, remove its diagonal and U-center inside each cell, ignoring cross-cell entries. Concatenate the upper triangles and normalize once to unit length. The inner product is centered kernel alignment (CKA). For squared Euclidean distances, U-centering removes both single-molecule norm terms, leaving the same comparison up to a common scale and sign. Larger cells can contribute more. Report cell contributions and the sum after omitting the largest cell, without rescaling. Use all rows with one block for a separate unrestricted description, including comparison with the original three numerical bands.

For 999 seeded draws permute molecule indices within cells, never individual edges. Permute one side only. For link 1 permute the molecular kernel, for link 2 the scalar kernel, and for link 3 the molecular kernel. Paired controls share the same draws. The four formats and dictionary seeds are averaged as scores before assessing tails. Keep the formats separate in the report. Matching inside cells preserves band membership but changes the original pairing design. Treat all tails as descriptive reassignment screens.

## How much is explained by simple alternatives?

**HYPOTHESIS** · Remove linear components in edge space separately within each cell before permutations. Project the normalized scalar kernel off its within-cell midrank kernel. This asks about spacing beyond linear rank. Project the molecular kernel off four scalar kernels from mass, its square, its cube and heavy-atom count. Project each normalized language kernel off the corresponding weighted token-count kernel. Retain original scale after subtraction. Report the three comparisons between the resulting residuals. These adjustments do not exclude every possible confound.

- A positive screen requires a positive observation above 1e−12, greater than the swap mean, and an upper tail ≤0.05 among 1,000 values including the observation. Count ties within 1e−12. For the primary raw finding require all three links to pass on each direct property.
- For added evidence beyond these controls also require all three adjusted links, positive paired screens for both language links against counts and both random dictionary families, and positive raw atlas agreement in both unit systems for both language links. These are conjunctions. Exploratory individual comparisons do not establish familywise discoveries.
- As a descriptive check, for each anchor compare every pair of other molecules in its cell with unequal measured gaps. Score whether the nearer one by squared vector distance has the closer physical value. Allow half credit for ties within 1e−10, excluding physical ties at that tolerance. Average first per anchor and then equally across eligible anchors. The triplets overlap and are not independent trials.
