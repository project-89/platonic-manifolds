# When Numbers Are Words

*Does ZeroNN language geometry bring numbers with a common factor closer together?*

Working draft · Geometry of Number program · Project 89 · December 2026

## Abstract

Can the geometry of a language distinguish an arithmetic relationship from the way numbers appear in text? We arranged the same numerals into alternative pairings with exactly the same numerical gaps. In one pairing the numbers shared a factor. In the other they were coprime. A spectral map built from text showed no consistent preference for the shared factors. The local objective rose as connections adapted, yet the test for a stronger factor preference still failed. We then found a different regularity in English number names. Moving a comparison across a hundreds boundary often reversed which candidate appeared closer. Preserving word order separated every name in our sample, yet the preference for the numerically nearer candidate remained weak across boundaries. These results distinguish three properties of a representation that are easy to conflate. It can preserve identity, reflect numerical distance, or expose shared factors. Each requires its own test.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · The primary test used 50 disjoint sets of six single-token numerals. The mean cosine difference favoring a common factor was −0.00675, positive in 20 sets. After adjustment it was −0.00190, positive in 21. The direct and adaptive tests both failed their prespecified criteria. In a post hoc analysis, preserving token order separated 900 of 900 English names, yet cosine selected the closer number on only 14.2% of comparisons in which that choice crossed a hundreds boundary, averaged across gaps. [Evidence and replay](REPLAY.md).

## 1. What would a shared geometry have to preserve?

Suppose a representation puts 103 close to 206. One number is twice the other. The two numbers might also appear in similar lists, dates, page references or identifiers. How would we know whether the geometry favors the arithmetic relation?

In [*The Platonic Manifold*](../../the_platonic_manifold/main.pdf), we compared representations obtained from language by different routes. Alignment addresses whether corresponding items occupy similar configurations. Here we ask what particular relationships one such configuration already expresses. We use ZeroNN, a construction of token coordinates from text counts without training a neural network. We inspect a spectral instance directly. No language model, cross-space fit or factorization of the input integers supplies the coordinates.

**ALGEBRAIC IDENTITY.** This distinction matters for interpreting an alignment result. For unit vectors \(u,v\) and a common orthogonal map \(Q\),

\[
\langle Qu,Qv\rangle=\langle u,Q^\top Qv\rangle=\langle u,v\rangle .
\]

**PROVEN (Lean 4).** A single linear isometry applied to all unit directions preserves the [six-term contrast and the signed difference between two candidate similarities](../../../experiments/geometry_of_number/ring_rotation/Rotation.lean). The claim concerns the same three or six vectors before and after the transformation. A projection that discards dimensions, a change of metric or a decoder trained on numerical labels could change the result. Thus a weak cosine preference puts a limit on one interpretation of alignment. It leaves open what a different reader could recover.

Prior work has separated comparisons of numerical size from recognizing equivalent notations [Naik et al., 2019](https://aclanthology.org/P19-1329/). Probes fitted to embeddings can also recover magnitudes or perform arithmetic [Wallace et al., 2019](https://aclanthology.org/D19-1534/). A representation can even encode numerical distance by construction [Sundararaman et al., 2020](https://aclanthology.org/2020.emnlp-main.384/). We test an untrained similarity rule on a relation that cuts across distance. Holding the difference between two integers fixed, does a shared factor make their written forms more similar?

## 2. A comparison that uses each numeral twice

**HYPOTHESIS.** The mean cosine between numerals sharing a factor should exceed the mean for coprime pairs after matching both the identities of the numerals and their absolute differences. The effect should also exceed that of a dictionary in which we permute the token vectors within frequency groups. The [language protocol](../../../experiments/geometry_of_number/PROTOCOL.md) fixed the primary test before reading out the scores.

### 2.1 A worked example

**PRELIMINARY / EXPLORATORY.** Table 1 uses the [first recorded ring](../../../results/geometry_of_number/inputs/panel.json). Each side uses all six exactly once. Reading across the table keeps the numerical distance fixed.

**Table 1. Two ways to pair the same six numerals.** Cosines come from the [plain-digit archive](../../../results/geometry_of_number/language/plain.npz). GCD denotes greatest common divisor.

| Gap | Shared-factor pair | GCD | Cosine | Coprime pair | Cosine |
|---:|---|---:|---:|---|---:|
| 21 | 119 and 140 | 7 | 0.61233 | 206 and 185 | 0.82444 |
| 37 | 185 and 222 | 37 | 0.68801 | 140 and 103 | 0.77627 |
| 103 | 103 and 206 | 103 | 0.68755 | 222 and 119 | 0.48605 |

The doubled pair wins its comparison. The other two comparisons more than offset that advantage. The mean difference for the set is −0.03296. One such example explains the score. The decision uses all selected sets.

### 2.2 What the comparison removes

Arrange the six values in a ring,

\[
(x,\ x+a,\ x+a+b,\ x+a+b+c,\ x+b+c,\ x+c).
\]

For similarity \(s\), let \(s_i\) denote the similarity of entry \(i\) to the following entry, closing the ring at the first. The contrast is

\[
D=\frac{(s_1+s_3+s_5)-(s_2+s_4+s_6)}{3}.
\]

**PROVEN (Lean 4).** For any real functions \(f,g\), every term of the form \(s(u,v)=f(u)+f(v)+g(|u-v|)\) contributes exactly zero to \(D\). Each endpoint appears once with each sign. Each absolute step does too. The [formal proof](../../../experiments/geometry_of_number/lean/RingContrast.lean) establishes cancellation for arbitrary steps. The empirical design separately checks that every odd edge has GCD at least 7 and coprime to 30, and that every even edge has GCD 1. This excludes shared factors divisible by 2, 3 or 5.

The cancellation allows arbitrary effects of a single endpoint or a gap, provided they enter additively. A pair of numbers used together in a distinctive context can still have a high cosine. So can a pair whose digit patterns interact. We use a second analysis to address some of those effects.

### 2.3 The text map and the sample

**PRELIMINARY / EXPLORATORY.** We used a [partial multidomain archive](../../../atlases/partial_9b2_window5/README.md) with 9,200,205,696 tokens. It includes mathematics and proof text. Exposure to particular arithmetic facts is unknown. The archive lacks the final planned literature and reflective prose stages. The [construction](../../../experiments/molecular_2d_zeronn/ATLAS.md) uses window-5 counts and a shifted positive pointwise mutual information matrix, following the family of factorizations studied by [Levy and Goldberg, 2014](https://papers.nips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html). A rank-512 randomized singular value decomposition supplies incoming and outgoing coordinates. We normalize the halves separately and concatenate them with equal weight into a 1,024-dimensional unit vector.

The [input archive](../../../results/geometry_of_number/inputs/rows.npz) contains all 1,302 token rows needed across eight renderings of integers 100 through 999. We tokenize with the GPT-2 vocabulary. Each phrase is the normalized sum of token vectors weighted by \(10^{-4}/(10^{-4}+p)\), where \(p\) is the token's smoothed unigram frequency. This weight cancels in a normalized single-token numeral.

We constructed rings using arithmetic and token lengths before inspecting similarities. The design allowed distinct absolute steps from 7 to 180. Selected steps ranged from 7 to 179. The [selection algorithm](../../../experiments/geometry_of_number/rings.py) retained the longest packing from 64 randomized greedy passes per stage, with seed 891800. It found 26 disjoint rings whose vertices each fit in a single token with and without a leading space, then 24 more requiring a single token only for plain digits, then 16 allowing splits. The **primary panel** consists of the first 50 rings written as digits without a leading space. These use 300 distinct numerals. They are a selected subset of three-digit integers. The other renderings and rings are sensitivity checks.

### 2.4 Controls and decision rule

**HYPOTHESIS.** For each ring we compare the original dictionary with the mean of eight variants. Each variant permutes vectors within consecutive groups of 32 tokens ordered by frequency, preserving the original strings and token weights. For the adjusted analysis we fit a separate linear regression of pair similarity for each representation using only pairs among the 504 integers absent from all 66 rings. We subtract the predicted similarity from each test edge before computing \(D\). The [16 terms](../../../experiments/geometry_of_number/measure.py) include numerical gap and log ratio, digit matches, endpoint sum, frequency effects, token length, token overlap and an intercept. The fit uses no factor indicator. Some unmeasured interactions may remain.

For a contrast to pass, its mean must exceed \(10^{-12}\) and its one-sided fair-sign binomial upper tail must be at most 0.05. Values within \(10^{-12}\) of zero are ties and leave the sign count. We require both \(D\) and the paired advantage over the permuted dictionary to pass in both raw and adjusted analyses. The rings share a corpus and were selected by an arithmetic rule. The sign calculation is a descriptive decision criterion. It supplies no population significance claim.

## 3. Does local adaptation expose a preference?

**HYPOTHESIS.** If adaptation preferentially strengthens connections useful for recognizing shared factors, a locally adapted vector should improve the contrast over the direct vector, uniform connections and a reassignment of its own final connection strengths. All three advantages and the adapted contrast itself must pass the same raw and adjusted screens.

For each query, take the 25 most similar other vectors among the 900, resolving score ties by a seeded permutation. Keep their directions \(z_j\) fixed. The query direction \(q\) and the strengths \(K_j\) of its connections can change. We use the dimensionless objective

\[
 F(q,K)=\sum_{j=1}^{25}\left[\log I_0(K_j)\langle q,z_j\rangle-K_j^2/25\right],
\]

where \(I_\nu\) denotes the modified Bessel function of the first kind.

**ALGEBRAIC IDENTITY.** For fixed strengths and a nonzero field, the maximizing unit direction is the normalized sum of the neighbors weighted by \(\log I_0(K_j)\). Starting with \(K_j=1\), use this direction to update all strengths together,

\[
K_j \gets K_j + 0.125\left[\langle q,z_j\rangle\,I_1(K_j)/I_0(K_j)-2K_j/25\right].
\]

Recompute the direction after each of 16 updates. Uniform fixed strengths give the normalized unweighted neighbor sum. Reassignment permutes the final strengths within the same neighborhood and recomputes the direction. This preserves selective weighting while breaking its association with particular neighbors. All variants use the same initial support. The supporting vectors and their membership remain fixed. Test and adjustment numerals can occur in one another's neighborhoods.

### 3.1 The primary test fails

**PRELIMINARY / EXPLORATORY.** Neither the direct nor the adaptive criterion passed. Table 2 gives the [recorded ring means and signs](../../../results/geometry_of_number/language/report.json). A positive paired difference need not mean a preference for shared factors. In particular, both the original and the permuted dictionary had negative raw means.

**Table 2. Mean common-factor contrast and paired differences.** Counts give positive rings out of 50. No listed contrast had a tie. Raw and adjusted values use the same rings.

| Representation or paired difference | Raw mean | Positive | Adjusted mean | Positive |
|---|---:|---:|---:|---:|
| Direct | −0.006750 | 20 | −0.001902 | 21 |
| Permuted dictionary | −0.014930 | 21 | −0.007838 | 25 |
| Direct minus permuted | +0.008180 | 27 | +0.005936 | 27 |
| Uniform neighbors | −0.004362 | 22 | −0.002562 | 25 |
| Reassigned strengths | −0.004425 | 22 | −0.002631 | 23 |
| Adaptive | −0.004425 | 22 | −0.002626 | 24 |
| Adaptive minus direct | +0.002324 | 24 | −0.000723 | 22 |
| Adaptive minus uniform | −0.000064 | 19 | −0.000063 | 19 |
| Adaptive minus reassigned | −0.000001 | 24 | +0.000005 | 24 |

Across all 900 plain numerals the mean local objective rose from 4.55 to 13.32. Every observed update increased it. Yet adaptation beat uniform weighting on only 19 of the 50 raw ring contrasts. The objective rewards agreement with an existing neighborhood subject to the cost of maintaining its connections. A larger value can accompany little change in the particular arithmetic relation under test. This experiment does not establish an absence of arithmetic information elsewhere in the representation.

## 4. Changing how we write the same distances

**PRELIMINARY / EXPLORATORY · Prespecified secondary check.** Consider 199. Its distance to 209 is 10. Its distance to 179 is 20. Translate the three values down by 40 and the choice becomes 159 against 169 and 139. The distances are unchanged, but the closer candidate now shares the hundreds word with the anchor.

We repeated this comparison on both sides of each boundary from 200 to 900, with ten anchors per side. In English words the nearer candidate lost all 160 crossing comparisons and won all 160 translated comparisons. Plain digits selected the nearer number in 71 and 107 cases respectively. These overlapping comparisons are descriptive. In the English test the nearer candidate differed from the anchor in token length on every crossing and on no translation. The original comparison cannot separate the effects of length, shared wording and place value.

### 4.1 Holding length fixed

**PRELIMINARY / EXPLORATORY · Post hoc.** We expanded the design to every in-range triplet \((x,x\pm d,x\mp 2d)\) for integer \(d\) from 1 through 33. Among 56,034 comparisons, neither candidate crossed a hundreds boundary in 29,106, the nearer candidate crossed in 8,976, and the farther one crossed in 17,952. Each gap gets equal weight within a category. Ties within \(10^{-12}\) count half. For English word sums, the corresponding gap-averaged scores were 54.8%, 16.1% and 83.4%.

We then required the same token length for all three phrases and matched the inside and nearer-crossing comparisons by gap, orientation, anchor hundred and length. Only 96 strata survived, with 496 inside and 240 crossing cases. They covered gap 20 and gaps 22 through 26. **No matched comparison survived at gap 10.** The equal-stratum means were 49.2% inside and 20.2% crossing. This [restricted comparison](../../../results/geometry_of_number/position/report.json) shows a boundary effect where length is matched. It cannot explain the original complete reversal by itself.

### 4.2 Restoring order repairs identity

The phrases *one hundred twenty three* and *three hundred twenty one* use the same four tokens in different places. A weighted sum treats the two phrases alike whenever the contribution of each token depends only on its identity.

**PROVEN (Lean 4).** The [permutation theorem](../../../experiments/geometry_of_number/lean/Position.lean) applies to every deterministic reader of such an exact commutative sum, including a later normalization. A common scalar prediction for 123 and 321 must miss at least one by at least 99. The theorem specifies the token boundaries. The tokenizer and floating-point calculations are checked separately.

**PRELIMINARY / EXPLORATORY · Post hoc.** Among 900 English names we found 324 pairs with the same token multiset and 252 singleton names. There are only 576 distinct multisets. Under a uniform prior, any deterministic reader of the multiset alone can identify at most 64% of the names. This ceiling follows from counting possible inputs. It does not assume that all different multisets produce different vectors.

We kept every token vector and its weight. Instead of adding them, we placed the vectors in four consecutive slots, in reading order, padding unused slots on the right with zeros, then normalized the whole vector. We padded the sum control to the same dimension. A second control randomly permuted the occupied slots independently within each phrase, averaging over eight seeds.

**Table 3. Accuracy of choosing the closer value by cosine, in English.** The first two columns weight gaps equally. The last two weight only common length-matched strata equally. [Post hoc readout study](../../../results/geometry_of_number/order/report.json).

| Readout | Inside | Nearer crosses | Matched inside | Matched nearer crosses |
|---|---:|---:|---:|---:|
| Weighted sum | 54.8% | 16.1% | 49.2% | 20.2% |
| Ordered slots | 55.2% | 14.2% | 41.9% | 7.8% |
| Scrambled slots | 50.9% | 37.9% | 49.2% | 45.0% |

Ordered slots resolved all 324 collisions. All 900 vectors were distinct at the specified squared-distance threshold of \(10^{-10}\). Both the sum and the ordered slots scored lower on nearer-crossing cases than on interior cases at every one of the 33 gaps. The [magnitude criterion](../../../experiments/geometry_of_number/ORDER.md) required the ordered representation to exceed 50% and both controls on all four columns. It failed. Giving a word a position lets a reader distinguish two names. A comparison of corresponding positions still need not assign the arithmetic role of hundreds or units to those words.

## 5. Why recovering products is a separate result

**PRELIMINARY / EXPLORATORY · Analytic control.** Can multiplication facts themselves determine unseen answers? In a [separate anonymous table](../../../experiments/geometry_of_number/anonymous/PROTOCOL.md) we hid the names of 255 nonzero vectors with four exponents in the range 0 through 3. Each valid product added the exponents without leaving the box. The solver received anonymous triples and the rule that a product must add its operands' coordinates. It counted a prediction only if exactly one candidate was forced by every solution of the visible equations.

Across eight masks with 4,096 visible facts each, the solution space had dimension four on each mask. The solver recovered all 4,096 held-out answers pooled across masks. Shuffling the visible outputs while preserving counts yielded zero unique correct answers. The shuffled equations admitted only the all-zero assignment, so all candidates tied. The masks reuse one underlying table. The [exact integer replay](../../../experiments/geometry_of_number/anonymous/exact.py) checks the answers independently of the numerical solver.

**ALGEBRAIC IDENTITY.** Every invertible linear transformation of a solution preserves its sums. Such transformations can change angles and distances. Accurate completion alone cannot identify a preferred metric.

**PROVEN (Lean 4).** There is a related symmetry on the full natural numbers. A pair score invariant under every multiplicative bijection must take one common value on all pairs of distinct primes ([`invariant_prime_pairs`](../../../experiments/geometry_of_number/lean/PrimeSymmetry.lean)). That theorem assumes invariance. It imposes no such symmetry on a corpus, whose history of usage distinguishes particular primes. Neither the finite control nor the infinite symmetry theorem predicts the sign of the observed common-factor contrast.

## 6. What can we conclude from an alignment?

In this text map, numerals did not consistently favor pairs with a shared factor when every endpoint and absolute gap was held fixed. The increase in the local objective did not establish a stronger preference for shared factors. In English, an intervention that removed every observed identity collision still left numerical proximity highly sensitive to the wording around a hundreds boundary.

The design has several limits. It uses one partial corpus and one tokenizer. Its matched comparison selects unusual factorizations and cannot remove every interaction between the paired numerals. Its adaptive intervention can reweight only neighbors that were already present. The English follow-ups reuse the same data and concern a different representation from the single-token primary test. They illustrate how a reader can change the result. They do not explain the factor result.

**HYPOTHESIS · A discriminating replication.** Select matched rings on a second corpus using token lengths alone after fixing the arithmetic rules. Freeze a method that explicitly combines the roles of number words and compare it with the ordered slots on held-out hundreds and unseen gap sizes. Report the common-factor and numerical-distance results independently. A reader that succeeds at one task has yet to demonstrate the other.

The distinction is consequential for studies of shared representations. A rotation can carry the existing relationships of a language map into another coordinate system. To learn which relationships those are, we must ask questions that the map could get wrong.

## Reproducibility

The [study guide](README.md) links each result to its protocol, raw data, independent check and formal statement. [Replay instructions](REPLAY.md) describe the paper-level verification. All empirical claims here remain **PRELIMINARY / EXPLORATORY**. The Lean results apply to their mathematical premises. No theorem certifies the numerical implementation or establishes a universal geometry of arithmetic.
