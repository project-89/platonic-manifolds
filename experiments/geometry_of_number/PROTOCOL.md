# Does the language atlas preserve shared factors?

## Story Emerging from the Data

A map can recognize nearby numbers without knowing how multiplication works. We will pair the same numbers in different ways, keeping the gaps exactly the same. If shared factors matter, the map should put pairs with those factors closer together. We will also test whether changing the strengths of local connections improves that ability.

A separate check asks what happens when the nearer choice crosses a boundary in written notation. If the choice reverses while the true distances stay the same, the representation depends on how we write the numbers. Neither test can identify a universal number manifold by itself.

## Technical Details & Receipts

**HYPOTHESIS · R-B** · Test for preferential similarity of pairs sharing a factor, then for an incremental benefit of adaptive couplings. The endpoint is cosine contrast on whole disjoint rings. This study uses a frozen language map as the measuring instrument and control. No LLM, externally supplied factorization vector, zeta zero, product fit or molecular query enters a representation. Natural text can contain multiplication tables, quantities, years, prices, product codes and explicit arithmetic. Its exposure to these strings is unknown. This is a probe of representation. It cannot establish a causal origin in mathematics.

### Selection before inspecting vectors

**PRELIMINARY / EXPLORATORY** · Use the same partial 9.2B-token window-5 ZeroNN spectral archive as the earlier temperature study. Preserve the 1,024-dimensional dictionary with normalized incoming and outgoing halves. Pool using token weights 0.0001/(0.0001+p), L2 normalize each sum. The full view order is in [setup.py](setup.py). Each view encodes all 900 integers 100 through 999. Native digits without a preceding space are primary. A leading space, English words, spaced digits, bare printed Celsius, kelvin, Fahrenheit and reflected temperatures are sensitivity checks. For temperatures print two decimals, using offsets +273.15, 1.8x+32 or reflection −x. The transforms preserve neighbor ordering. The physical units themselves are omitted. Factors always refer to the underlying integers. Interpretation of factors in translated units is diagnostic only.

- A ring has six distinct vertices x, x+a, x+a+b, x+a+b+c, x+b+c, x+c. Alternate edges around it, starting with the first pair. Every first-side gcd is at least 7 and coprime to 30. Each opposite edge is coprime. The two matchings contain the same endpoints and multiset of absolute gaps. Every score of the form f(i)+f(j)+g(|i−j|) cancels [in Lean](lean/RingContrast.lean). Interaction terms can survive.
- Require three distinct absolute steps from 7 through 180 with x minimal. Use seed 891800 and 64 randomized greedy passes, retaining the first longest packing at each stage. No identities repeat between rings. The tokenizer-only census yielded 26 rings where both plain and leading forms have one token, then 24 further plain single-token rings, then 16 more allowing splits. The 50 single-token plain rings are primary. Their plain count overlaps are identically zero. Other panels share the same measurements across views. No pooling of independent-sounding replications.
- Each ring contributes the mean similarity of its three shared-factor pairs minus the mean of its other three. Retain every edge and every triple margin. For adjustment, regress similarities on simple pair effects using only pairs among the 504 integers absent from all rings. The 16 columns in [measure.py](measure.py) include absolute log ratios and their squares, gap, gap squared, log gap, endpoint sum, log token frequency interactions, token length difference, matching digit positions, squared count of matches, weighted token overlap and an intercept. Use least squares with cutoff 1e−10. No factor indicators. Report the residual contrast and the raw one. This removes specified pair effects only. The bath is transductive and the adjusted score is a sensitivity control.
- For a codebook control, shuffle token vectors within consecutive blocks of 32 in the used vocabulary sorted by frequency. Keep token weights, strings and counts. Average the eight per-ring contrasts from seeds 891801 through 891808 before forming the paired advantage. Preserve every seed.

### Dynamics and controls

**HYPOTHESIS** · The frozen bath consists of the 900 unit directions per view. Each query couples independently to its nearest 25 other directions by dot product, with seeded tie ordering independent of labels. All words and numbers are available as neighbors. No response changes another query's bath. The star model probes selective smoothing on fixed support. This is a restricted vector experiment inspired by the [existing molecular CLR update](../molecular_2d_matrix/insertion.py). The full lattice and transfer to other substrates remain open.

**ALGEBRAIC IDENTITY** · In dimensionless units let A(K) = log I₀(K), where I denotes the modified Bessel function. With fixed unit bath vectors z, unit query q, and cⱼ = q·zⱼ, define the star capital as

$$F = \sum_j [A(K_j)c_j-K_j^2/25].$$

The exact best response is q = unit(Σ A(Kⱼ)zⱼ) for nonzero field. At fixed q the partial derivative in each bond is cⱼ I₁(Kⱼ)/I₀(Kⱼ) − 2Kⱼ/25. Start with K=1, update simultaneously by that derivative times 0.125, and recompute q after each of 16 steps. Fixed boundary and support, no external drive after initialization. Save initial and per-tick capital and motion. Monitor the minimum increment. No theorem about discrete ascent or learning is assumed. The original direct vector selects the neighbors but contributes no additional field.

**PRELIMINARY / EXPLORATORY** · Use seeds 891820 through 891827 for tie order and within-query final K permutation. Fixed uniform weights at 1 and any positive common weight (including each star's final mean) give the same normalized direction. Verify that identity and inverse restoration. Compare with this frozen solution, final weights randomly reassigned on the same support, and the direct atlas. Every readout uses the same immutable inputs. No repeated sequence or path-dependent memory claim. Direct and frozen solutions use less computation.

### Decisions fixed before readout

**HYPOTHESIS** · For each required score take the sign of each ring contrast or paired difference. Ignore ties within 1e−12 in the one-sided binomial sign screen. Require mean above 1e−12 and upper tail at most .05. Ring orientation is deterministic, and text and bath are shared. The fair-sign distribution is a descriptive reference only. No population significance or independent corpus inference is intended.

- Shared factor screen requires the plain direct atlas and its advantage over the permuted dictionary to pass on both raw and adjusted contrasts.
- Adaptive gain screen requires the plain living response and each of its advantages over direct, frozen and reassigned to pass raw and adjusted.
- No other view or subset may rescue a failed screen. Record each failed screen as an honest null for its stated claim. Secondary descriptive choices compare ±10 versus ∓20 around every hundred boundary 200…900 from ten starting positions on each side. Translate all three numbers 40 units into the same hundred for a paired control. Give ties within 1e−12 half credit. Report each boundary and the equally weighted average. These overlapping comparisons are descriptive.

For every view, crossing and interior designate the **source integer** groups. Unit conversion can change which written digits cross a hundred. This comparison cannot isolate a pure units effect.
