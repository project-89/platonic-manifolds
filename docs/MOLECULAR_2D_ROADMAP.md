# Program 4B · 2D molecular geometry

**Research roadmap · 18 December 2026 · Platonic Manifolds**

## Story Emerging from the Data

**M2D-L14 broke the `100%` same-choice steering trap on frozen `Qwen2.5-7B` — delivering our first pre-registered single-molecule live causal steering passes into a blank prompt (`Gates S3-topo` and `S4-A` PASS at `cut14`, with exploratory `cut21` reaching `87.33%` individual / `96.67%` paired and `10.50% / 2.56%` swap), while all six broad Format B full-sentence steering gates (`S1`, `S2`, `S4-B`, `S5`) failed.**

Adding the centered-plane topological molecular displacement directly onto the untouched neutral hidden state (`h_neutral + 1.0 * Delta_h`, zero test-set centering, exact batch-shape-matched `0.0` parity) passed all 13 pre-registered checks at `cut14` on Format A `unfamiliar_primary` (`Gate S3-topo` PASS: `61.83% [59.83, 63.89]` ind / `71.00% [68.22, 73.78]` ass, `same_choice = 54.3%`, swap `34.89% / 26.67%`), while subtracting only a single zero-molecule `mu_origin` pass from `M2D-L13`'s replacement patch jumped to `76.67% [75.33, 78.00]` ind / `83.22%` ass (`Gate S4-A` PASS, swap `22.39% / 12.89%`, `same_choice = 40.9%`), directly confirming the calibration-mean offset diagnosis. Exploratory Format A depth checks climbed to `87.33%` ind / `96.67%` ass (`same_choice = 23.6%`, swap `10.50% / 2.56%`, `familiar_control` `64.39% / 75.89%`) at `cut21`, while both `cut18` (`69.39% / 52.89% / 58.28%` ind) and multi-layer `ml_14_20` (`71.00% / 56.06% / 63.17%` ind) steered all three Format A sets simultaneously with swap reversals. Conversely, Morgan `cut14` (`S3-morgan`: `57.06% / 62.00%`) narrowly missed its CI thresholds, all six Format B pooled 8-set full-sentence gates (`S1`, `S2`, `S4-B`, `S5`: `48.6%–51.8%`) failed (shared-prefix dilution remains an open hypothesis: token-0 branching `b4` hit `62.22% / 68.00%` at `cut21`, yet shared-prefix `a3` also reached `55.28% / 64.22%` at `cut18`; unit-dose `oracle_add_exact` paired assignment stayed `37.5%–54.2%`, while `cut21` `α=4` `oracle_add_unit` hit `60.42% / 66.67%`, and 3-row oracle passes carry an unmatched batch-3 vs. tile-60 BF16 caveat), and available static additive controls showed no established benefit from live query plasticity.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · [M2D-L14 origin-preserving differential causal steering](../experiments/molecular_2d_zero_mean_steering/README.md)** ·
Pre-registration lock `8152a2c0fa` (bit-exact `0.0` tail-layer execution commit `262b994532`, `batch_size = 60`, `LAM_DIFF = 0.05`, `Qwen/Qwen2.5-7B` `d149729398`) · Exact `M2D-L13` disjoint splits (`5,955` scaffolds, `7,815` keys, `900` fresh `L9` pairs) · Independent cold-start Astra recount matched `25,429/25,429` entries (`7.89e-15` max diff, `111/111` checks, `2/9 PASS, 7/9 FAIL`).
* **PASS (`2/9` pre-registered gates, zero test-set centering):**
  * **`Gate S3-topo` (Format A `cut14`, `topo_live__add`, `prior_cal`):** `61.83% [59.83, 63.89]` ind / `71.00% [68.22, 73.78]` ass, `same_choice = 54.3%` (`2-3/2-4/3-4 = 51.0/63.0/71.5%`), swap `34.89% / 26.67%` (`+26.94 pp`), beating all 4 shuffles (`+14.08 pp`), `desc_15d` (`+11.11 pp`), and `topo_live__replace` (`+11.83 pp`, `100%` same-choice). `topo_static_full__add` (shared frozen anchors) matched at `63.78% / 71.33%`.
  * **`Gate S4-A` (Format A `cut14`, `topo_live__replace`, `mu_cal`):** `76.67% [75.33, 78.00]` ind / `83.22% [81.11, 85.33]` ass, `same_choice = 40.9%` (`50.8/88.5/90.7%`), swap `22.39% / 12.89%` (no static replacement arm run for `S4-A`; Morgan `replace` `mu_cal`: `63.78% / 71.44%`, swap `35.39% / 27.56%`).
* **Exploratory Format A depth/multi-layer findings (non-gating):** `cut21` `topo_live__add` reached `87.33% [85.61, 89.00]` ind / `96.67% [95.22, 98.00]` ass (`same_choice = 23.6%`, `91.0/75.3/95.7%`, swap `10.50% / 2.56%`, `familiar_control` `64.39% / 75.89%`; `topo_static_full__add` `88.89% / 97.33%`; `morgan_live__add` `71.33% / 79.22%`; `desc_15d` `50.44%`; shuffles `49.50%`, `54.39%`); both `cut18` (`69.39% / 52.89% / 58.28%` ind) and `ml_14_20` (`71.00% / 56.06% / 63.17%` ind) steered all three sets simultaneously with swap reversals.
* **FAIL (`7/9` pre-registered gates — honest negatives):** `S3-morgan` at `cut14` (`57.06% [55.00, 59.11]` ind / `62.00% [58.89, 65.11]` ass, swap `41.89% / 34.89%`, narrowly missed CI lower bounds); all six Format B pooled 8-set full-sentence gates (`S1`: `50.22% / 50.88%`, `S2`: `50.46% / 50.72%`, `S4-B`: `48.57% / 47.35%`, `S5-cut18`: `51.39% / 54.44%`, `S5-cut21`: `51.76% / 54.47%`, `S5-ml14_20`: `50.90% / 52.74%`), where `b4` reached `62.22% / 68.00%` (swap `38.94% / 38.44%`) at `cut21` and `a3` reached `55.28% / 64.22%` (swap `44.17% / 35.89%`) at `cut18` (shared-prefix dilution remains an open hypothesis; 3-row oracle passes had unmatched batch-3 vs. tile-60 BF16 shapes).
[Protocol](../experiments/molecular_2d_zero_mean_steering/PROTOCOL.md) ·
[Summary JSON](../results/molecular_2d_zero_mean_steering/summary.json) ·
[SHA-256 receipts](../results/molecular_2d_zero_mean_steering/receipts.sha256).

**PRELIMINARY / EXPLORATORY · [M2D-L13 composition cancellation, topological ring geometry, clause-local gauge & early steering](../experiments/molecular_2d_composition_cancellation/README.md)** ·
Pre-run lock `2ed90a3168` (parity-check alignment `64f55a80a3`) · `5,955` disjoint scaffolds, `7,815` disjoint keys.
* **PASS (`4` gates):**
  * **`Gate B4-v2` (2D Topological + Resistance Coherence Capital `topo_256d_live`):** `centroid_meta_between = True` (`d_OM=0.896, d_MP=0.707, d_OP=0.988`), `pair_meta_between = True` (`1.308 / 1.157 / 1.401`), direct `L9` structural `99.22%` ind / `100.00%` (`900/900`) paired (`topo_256d_fixed` `99.28% / 100.00%`, shared frozen anchors).
  * **`Gate B2-v2` (Pure-Physics ZeroNN `cc_procrustes_gauge_relax` + `pair_diff_l8_960`, rank-2 familiar-plane bridge, `0` NNs / `0` LLM weights):** Primary 512D `58.36% [57.82, 58.90]` ind / `62.62% [61.64, 63.53]` ass on `L9` (`2-3/2-4/3-4 = 64.4/54.2/56.4%`, `L10 = 57.08/61.54%`, swap `41.51%/36.19%`, synchronized pooled `p_perm = 0.001 / 0.001`, same-arm gain `+8.63 pp` ind / `+12.89 pp` ass over `old_svd_bow` `49.73%`); descriptive `topo_live` variant (no archived permutation array): **`64.65% [64.31, 64.98]` ind / `70.51%` ass** (`L10 = 60.93% / 68.53%`), beating `old_svd_bow` (`49.73%`), `desc_15d` (`50.21%`), and `Qwen2.5-1.5B` (`45.97%`).
  * **`Gate A2` & `Gate A2b` (`Qwen2.5-7B` `L21`, rank-2 familiar-plane bridges `pair_diff_l8_960` and `stripped_pos_only_3`, single unseen molecule):** Primary 512D `pair_diff_l8_960` `59.52% [58.95, 60.09]` ind / `65.11% [64.29, 65.89]` ass (`swap = 39.83%/35.46%`, `p_perm = 0.001`); `stripped_pos_only_3` `59.33% / 64.93%` (`p_perm = 0.001`); descriptive `topo_live` variant (no archived permutation array): **`67.51% [67.25, 67.76]` ind / `69.38%` ass** (matching `66.67%` oracle). End-to-end static `static_full` (`59.91%` / `58.59%`) and `topo_static_full` (`67.49%` / `64.65%`) matched living query CLR.
* **FAIL (honest negatives):** `Gate A1` high-rank 32D `recipe_subtracted_prose` (`52.67%` vs `52.39%` `matched_full_prose_whitened`; descriptive `topo_live` `56.12%`); `Gates B1-v2` (`clause_local_pairwise` unsupervised `cos(cat,dog)=0.418, diff_cos=+0.9994` scored `45.57%/34.11%` fwd & `45.57%/33.53%` rev due to `R_absent = I`; explicit `-1` negation hit `71.52%/95.31%` fwd & `71.94%/95.44%` rev yet **failed to outperform** matched `permuted_signed_neg` `72.72%/95.05%`, diff `−1.20 pp [−2.28, −0.13]`); all primary `cut7` steering gates `C1/C2/C2b` failed (`7B cut7` `ORACLE_3` = `50.00%/100.00%` with `r_f3 = 1.1742 > baseline 0.8610 / L11 0.8540` and high same-choice bias; `7B cut14` diagnostic `pair_diff_l8_960` reached `69.67%` paired vs `28.56%` swap at `100%` same-choice / `50.00%` ind). Astra cold-start audit: `PASS (0 P0, 0 P1)`.
[Protocol](../experiments/molecular_2d_composition_cancellation/PROTOCOL.md) ·
[Summary JSON](../results/molecular_2d_composition_cancellation/summary.json) ·
[SHA-256 receipts](../results/molecular_2d_composition_cancellation/receipts.sha256).

**PRELIMINARY / EXPLORATORY · [M2D-L12 true ZeroNN (Coherence Capital + Gauge + Fiber-Bundle)](../experiments/molecular_2d_zeronn_true/README.md)** ·
Zero neural networks, zero SGD, zero LLM weights. Rebuilt all four locked `100M`
`crosswidth` draws via monotone-legal Directed Jordan–Wielandt Coherence Capital
(`p = 0.5`, `pr_jw = 97.5–98.3`, `0` SVD) plus `2,000` non-Abelian $O(128)$
Procrustes gauge operators (`orth ≤ 3.93e-14`), alongside the `1B` multi-domain
Coherence Capital atlas (`z_cc_d512`) and exact historical `L9/L10` replay (`old_svd_bow`
reproduced `71.67% / 94.22% / 48.95%` and `47.22% / 39.44% / 56.11%` to 4 decimals).
**Gate B1 (`raw same-multiset sentences`) PASSED** (`cc_fiber_bundle` `56.35%` ind /
`76.04%` ass, `cc_procrustes_gauge_relax` `58.92% / 84.24%`, `1b_cc_ordered_uv_phase`
`66.86% / 90.89%` vs. exact `50.00%` BOW tie), while reversed-clause checks showed
direction-dependent mention-order sensitivity (forward-preferring arms flipped below
`50%` reversed, whereas recency-ramped `ordered_causal` flipped from `5.60%` forward
to `94.53%` reversed). **Gate B2 (`L9` unfamiliar wording) FAILED**: `cc_fiber_bundle`
reached `51.45%` `[51.12, 51.78]` (`swap` `48.95%`), beating `old_svd_bow` (`+2.50 pp`)
and `weighted_counts` (`+2.53 pp`), yet missed both the `2–4` contrast threshold
(`48.33%` vs. `53.42%` `2–3` and `52.60%` `3–4`) and synchronized pooled `p_perm = 0.130`. **Gate B3
(`L10` text-only) FAILED**: `cc_procrustes_gauge_relax` jumped `+21.67 pp` over SVD BOW
to `61.11%` (rank `1/6`) on centered definitions and `cc_dirjw_ordered_uv` (`55.00%`)
and `1B` `CC_dirJW` (`54.44%`) ranked `1/6` raw, but `para` stayed `< 50%`. B4 showed
the 512D fingerprint molecular manifold places `meta` and `para` closest (`0.324`) with
`ortho` as the outlier (`0.544 / 0.492`). B5 living CLR (`dK/dt ≠ 0`, `clr_motion = 0.033–0.034`,
`0.0` anchor drift) did not beat matched random-context subsamples.
[Protocol](../experiments/molecular_2d_zeronn_true/PROTOCOL.md) ·
[Summary JSON](../results/molecular_2d_zeronn_true/summary.json) ·
[SHA-256 receipts](../results/molecular_2d_zeronn_true/receipts.sha256).

**PRELIMINARY / EXPLORATORY · [M2D-L11 2D positional isomers in frozen LLM inner layers](../experiments/molecular_2d_llm_positions/README.md)** ·
Rotated the locked 512D Coherence Capital molecular manifold (4,095 `L8` refs → 900
fresh `L9` pairs) into frozen `Qwen2.5-7B` and `Qwen2.5-1.5B` (BF16, exact causal
parity `0.0`). **All three primary gates at locked `L14` / `cut14` FAILED** on both
models. Depth diagnostics isolated the mechanism: (A) `Qwen2.5-7B` text-only `L10`
centered accuracy climbed from `45.56%` (`L7`) → `57.78%` (`L14`) → **`70.00%` (rank `1/6`,
`O/M/P = 76.7 / 70.0 / 63.3%`) at late `L21`**; (B) molecular→LLM alignment strongly
recovered familiar *ortho/meta/para* labels at `L14` (`85.00%` ass / `63.33%` ind,
`p_perm = 0.001`, reversing to `17.33%` under label swap; `1.5B` `87.56% → 8.44%`),
while unfamiliar `L9` wording stayed at `50.31%` (`L14`, `p_perm = 0.478`) and reached
only `51.90%` (`L21`, `swap` `49.30%`, `live - swap = +2.60 pp`); (C) live causal steering `oracle_familiar` succeeded at **`cut7` (`75.00%`
prior-calibrated unfamiliar, `83.33%` familiar)** while failing at `cut14` (`33.33%`),
whereas `live` molecular steering stayed near chance (`49.56%` `cut14`, `49.69%`
`cut7`), leaving composition interference inside the 32D calibration subspace as an
open hypothesis for a dedicated ablation.
[Protocol](../experiments/molecular_2d_llm_positions/PROTOCOL.md) ·
[Summary JSON](../results/molecular_2d_llm_positions/summary.json) ·
[SHA-256 receipts](../results/molecular_2d_llm_positions/receipts.sha256).

**PRELIMINARY / EXPLORATORY · [M2D-L10 text only](../experiments/molecular_2d_text_only/README.md)** ·
Direct transfer failed at 85/180 (47.22%) on 15 new sets of definitions.
The intended mapping ranked fourth of six in each chemistry sample.
All decisions reuse three meanings. With labeled definitions from
other writers and other explanation styles, chemistry reached 56.11%
against 62.22% for weighted token counts. No molecule, rotation or
LLM inference entered these scores.
[Interactive results](../results/molecular_2d_text_only/comparison.html)
· [Companion paper, §8](../papers/drafts/molecular_geometry/structure_to_words/main.pdf).

**PRELIMINARY / EXPLORATORY · [M2D-L9 unfamiliar wording](../experiments/molecular_2d_wording/README.md)** ·
Across 900 fresh pairs the same map gave 71.67% individual accuracy
on familiar terms and 48.95% on eight new wording sets (p = .829
against shuffled fits). The suggested adjacent / separated / opposite
example gave 44.86%. For the primary the same sentence won twice
85.66% of the time. All 85 answer tokens were represented. The
full-space text contrast cosine averaged −0.0026. The study failed
the prespecified transfer criterion.
[Interactive results](../results/molecular_2d_wording/comparison.html)
· [Updated manuscript, §7](../papers/drafts/molecular_geometry/structure_to_words/main.pdf).

**PRELIMINARY / EXPLORATORY · [M2D-L8 positional isomers](../experiments/molecular_2d_positions/README.md)** ·
The direct structural control ordered 751/768 pairs. Using identical
4,095 reference structures, generated site labels gave 95.25% paired
assignment, 73.01% individual accuracy and 46.16% both correct.
Exchanging reference labels reduced assignment to 5.08%. The same
original calibration gave 47.01% with digit answers. Weighted counts
reached 94.79% on position words. The chemistry-specific criterion
failed. [Interactive comparison](../results/molecular_2d_positions/comparison.html)
· [From Molecular Graphs to Words](../papers/drafts/molecular_geometry/structure_to_words/main.pdf)
· [Paper replay](../papers/drafts/molecular_geometry/structure_to_words/README.md).

**PRELIMINARY / EXPLORATORY · [M2D-L7 one-atom pairs](../experiments/molecular_2d_minimal_pairs/README.md)** ·
On 723 held-out pairs the primary English assignment failed at 47.16%
versus 50% chance. The separate labeled structure control reached
722/723. Systematic reference names reached 74.34% for chemistry
and 81.54% for broader science. Targeted reference spelling swaps
reduced chemistry to 15.28% in a post hoc check. Independent
accuracy with original systematic names was only 57.26%.
[Paper note](../papers/drafts/molecular_geometry/ONE_ATOM.md) ·
[Interactive comparison](../results/molecular_2d_minimal_pairs/comparison.html).

**PRELIMINARY / EXPLORATORY · [M2D-L6 transfer across sources](../experiments/molecular_2d_crosswidth/README.md)** ·
At 4,096D the chemistry map placed the right description in the
Top-10 at 31.25% on 88 ChEBI ↔ NCIt pairs and 14.96% on 137
ChEBI ↔ Wikipedia pairs. Shuffled calibration reached 9.66% and
8.03%. Weighted counts reached 32.39% and 14.23%. Transfer met
the locked rule. Chemistry specificity and general width gains
failed. Only the earlier English sets cleared the last doubling
(+1.66 points). A post hoc check against the nearest structure gave
53.81% and 45.41% wins versus 53.89% and 51.40% under shuffled
calibration. [Paper note](../papers/drafts/molecular_geometry/AUTHOR_TRANSFER.md)
· [Inspect the comparison](../results/molecular_2d_crosswidth/comparison.html).

**PRELIMINARY / EXPLORATORY · [M2D-L5 literature and width](../experiments/molecular_2d_literature/README.md)** ·
On 512 new structures, chemistry gave 15.14% Top-10 at 100M tokens and
1,024D versus 15.53% for broader science, 15.53% for shuffled chemistry,
18.36% for weighted counts and 4.88% with shuffled reference pairs.
The primary missed by −0.39 points (paired interval −2.54 to +1.66).
From 256D to 2,048D chemistry gained 4.59 points. Increasing text from
10M to 100M with fixed vocabulary changed it by −1.56 points. The pooled
200M sample gave 14.65%. Even a rotation allowed every test answer
reached only 0.542 full-direction cosine in the primary chemistry maps.
[Paper note](../papers/drafts/molecular_geometry/LANGUAGE_SCALE.md) ·
[Inspect the two axes](../results/molecular_2d_literature/comparison.html).

**PRELIMINARY / EXPLORATORY · [M2D-L4 subject and scale](../experiments/molecular_2d_domain/README.md)** ·
At 10M tokens and 1,024D, structure-only queries after reference calibration
found the right English description in the Top-10 of 256 at 17.97% for
chemistry versus 15.31% for general discussions. The paired gain was +2.66
points (conditional 95% interval +0.71 to +4.61). Weighted counts reached
16.21% and the gain over counts remains uncertain. Direct similarity
alignment was weak and nearly unchanged. The cross-source and systematic
name comparisons did not favor chemistry. No LLM entered this test.
[Compare targets and widths](../results/molecular_2d_domain/comparison.html) ·
[Decision](../results/molecular_2d_domain/analysis/decision.json).

**PRELIMINARY / EXPLORATORY · [I5P direct hydration](../experiments/molecular_2d_hydration_external/README.md)** ·
On 68 eligible strict structures, within-source and within-band alignment
was 0.1192 (tail 0.008), with fixed edges at 0.1202. No single group or pair
of omissions erased the sign. ZeroNN ranked 54.17% (tail 0.215) versus
56.91% for rank alone. Both endpoints passed on the overlapping broader
panel of 231, with no demonstrated advantage over rank. The queries supplied
structure alone. The comparison no longer conditions on melting point.
[Compare the panels](../results/molecular_2d_hydration_external/comparison.html).
**PROVEN (Lean 4)** · [Fixed word contrasts](../experiments/molecular_2d_hydration_external/lean/README.md)
reduce to one direction in the processed chart.
**HYPOTHESIS** · Test local reference-based predictions against a single
global direction with the same reference labels and held-out chemical families.

**PRELIMINARY / EXPLORATORY · [I5O continuous properties](../experiments/molecular_2d_hydration_continuous/README.md)** ·
Within the same two property bands, 2D geometry tracked hydration chiefly
in one group of 12. Standalone ZeroNN tracked printed melting points.
Neither property linked structure, measurement and language across all
three comparisons. Removing property words and units left 71.2% correct
temperature choices versus 71.5% with full sentences in a post hoc check.
This reanalysis used 47 direct molecules. A separate 12 previously unscored
candidates gave no complete result. I5P tests direct hydration alone.
[Inspect the comparisons](../results/molecular_2d_hydration_continuous/comparison.html).
**PROVEN (Lean 4)** · [Linear interpolation](../experiments/molecular_2d_hydration_continuous/lean/README.md)
would guarantee proportional squared gaps for arbitrary distinct endpoints.
**HYPOTHESIS** · Hold physical gaps constant and vary digit boundaries,
offsets and notation on unseen ranges to isolate how ZeroNN represents numbers.

**PRELIMINARY / EXPLORATORY · [I5N shared and separate rotations](../experiments/molecular_2d_hydration_split/README.md)** ·
On the same I5M direct pairs, separating the maps left melting at 7/16
and moved hydration from 8/18 to 11/18. The paired swap tails were 0.640
and 0.097. Both reference scores rose while both mean test margins fell.
Targeted swaps and random partitions gave little evidence of interference.
The stricter hydration match repeated three of the same corrections.
[Compare decisions](../results/molecular_2d_hydration_split/comparison.html).
**PROVEN (Lean 4)** · [Separate optima](../experiments/molecular_2d_hydration_split/lean/README.md)
can fit better while predicting worse.
**HYPOTHESIS** · Finer differences could be hidden by three-level wording.
I5O tests this within bands, with limited additional direct data.

**PRELIMINARY / EXPLORATORY · [I5M balanced mass and calibrated wording](../experiments/molecular_2d_hydration_balance/README.md)** ·
Of 233 distinct test molecules across three sources, 50 belonged to the
primary direct panel. With equal mass agreements and reversals in every
held band, text-calibrated ZeroNN got 7/16 melting and 8/18 hydration
pairs right. The original wording got 8/16 and 13/18. Two ranks got
12/16 and 10/18. Neither direct unfitted comparison passed. The larger
indirect panels showed neighborhood agreement, which disappeared after
removing band equality and order. [Compare sources and gap checks](../results/molecular_2d_hydration_balance/comparison.html).
**PROVEN (Lean 4)** · [Mass order controls](../experiments/molecular_2d_hydration_balance/lean/README.md)
force strictly monotone mass rankings to 50% within balanced strata.
Nonlinear mass rankings can escape the bound.
**PRELIMINARY / EXPLORATORY** · I5N isolated map choice on these exact
comparisons. Replication with a fresh direct sample remains open.

**PRELIMINARY / EXPLORATORY · [I5L hydration and melting](../experiments/molecular_2d_hydration_multi/README.md)** ·
Holding one band fixed, unfitted adaptive 2D and ZeroNN had neighborhood
agreement on melting (0.27085) and hydration (0.32041). Random codes
matched the raw pattern. Removing equality and order left 0.00066
and 0.00028, with swap tails 0.037 and 0.460. A shared supervised map
assigned 7/20 melting pairs and 13/13 hydration pairs to unseen wording.
Two numerical ranks gave 16/20 and 12/13. Higher mass alone ordered
19/20 melting pairs. [Inspect both tests](../results/molecular_2d_hydration_multi/comparison.html).
**PROVEN (Lean 4)** · [One specified band alone](../experiments/molecular_2d_hydration_multi/lean/README.md)
imposes a 75% ceiling on equally weighted reciprocal tests. One scalar
encoding both bands escapes the premise and reached 79.81% empirically.
**PRELIMINARY / EXPLORATORY** · I5M tested the proposed mass balance
and text-only scale calibration on separate molecular panels.

**PRELIMINARY / EXPLORATORY · [I5K fixed molecular input, new language](../experiments/molecular_2d_hydration_language/README.md)** ·
With new wordings on the 39 I5J indirect pairs, the supervised descriptor
map gave both ZeroNN and Qwen 32/39. Order alone gave 31/39. Both beat
random token dictionaries, but neither cleared the comparison with order
or weighted counts. The adaptive chart gave ZeroNN 23/39 in a follow-up.
Without any fitted alignment, adaptive molecular and ZeroNN neighborhood
CKA was 0.05362 here and 0.08062 on I5I. Removing same-band agreement
left 0.00604 and 0.01143, with swap tails 0.306 and 0.006.
[Compare the two questions](../results/molecular_2d_hydration_language/comparison.html).
**PROVEN (Lean 4)** · [Language controls](../experiments/molecular_2d_hydration_language/lean/README.md)
explain why all 24 permutations average to half credit and why a
normalized scalar difference encodes only order.
**PRELIMINARY / EXPLORATORY** · I5L tested this prediction on new
structures with a second physical measurement and unseen wording.

**PRELIMINARY / EXPLORATORY · [I5J descriptor subtraction](../experiments/molecular_2d_hydration_residual/README.md)** ·
On 39 fresh indirect pairs, ordinary descriptors matched Qwen descriptions
on 32/39, including 15/16 reversals of logP order. Adding the residual
left all choices unchanged or lost one disputed pair, depending on removal
method. Standalone ZeroNN went from 25/39 to 23/39 or 24/39. Fixed and
adaptive joint maps made the same choices. Five direct comparisons remain
separate. Matching allowed one heavy atom of difference.
[Inspect the comparisons](../results/molecular_2d_hydration_residual/comparison.html).
**PROVEN (Lean 4)** · [Descriptor projections](../experiments/molecular_2d_hydration_residual/lean/README.md)
separate reference orthogonality from generalization. Removing a fixed
slope span cannot expand distances before normalization.
**PRELIMINARY / EXPLORATORY** · I5K tested this same descriptor input
under new phrasings, ordinal labels, shuffled meanings and random codes.

**PRELIMINARY / EXPLORATORY · [I5I four-wording replication](../experiments/molecular_2d_hydration_families/README.md)** ·
The supervised Qwen map matched 29/43 new indirect hydration pairs
(68.80% weighted, swap tail 0.043), including 15/20 reversals of
calculated logP order. All four wording omissions retained positive
gain. The distant subset gave 13/22 (tail 0.063) and direct measurements
gave 4/7 separately. Only the Sander pairs shared a citation by design.
UFZ paired source categories. The adaptive inputs gave 50.10% on
standalone ZeroNN. Ordinary descriptors reached 79.58% with Qwen and
69.29% with ZeroNN. [Compare the controls](../results/molecular_2d_hydration_families/comparison.html).
**PROVEN (Lean 4)** · [Deleting one wording](../experiments/molecular_2d_hydration_families/lean/README.md)
isolates its contribution to the signed mean. A positive full mean can
arise from three of twelve routes.
**PRELIMINARY / EXPLORATORY** · I5J tested the incremental contribution
with two reference-only removal methods and matched fixed edges.

**PRELIMINARY / EXPLORATORY · [I5H size and logP matching](../experiments/molecular_2d_hydration_matched/README.md)** ·
Both joint tests were inconclusive. Qwen assigned 14/19 and 15/19 new
Henry-derived hydration pairs correctly with the original wordings.
The corresponding reference-swap tails were 0.055 and 0.023. Fresh
wordings gave 12/19 and 8/19. Fixed edges equaled or exceeded adaptive
accuracy. Six logP ties came from one family. The three new FreeSolv
pairs and 33 rematched earlier pairs remain separate. [Compare the wordings](../results/molecular_2d_hydration_matched/comparison.html).
**PROVEN (Lean 4)** · [Balanced order](../experiments/molecular_2d_hydration_matched/lean/README.md)
forces half credit for exact monotone scalar ranking when the two
strict directions have equal weight. Continuous margins remain open.
**PRELIMINARY / EXPLORATORY** · I5I tested the follow-up with source
matching, a limit on repeated scaffolds and a fixed wording average.

**PRELIMINARY / EXPLORATORY · [I5G measured hydration and wording](../experiments/molecular_2d_hydration/README.md)** ·
A supervised map fitted on 48 size-matched pairs assigned a second
wording of FreeSolv energy bands correctly to 89 of 121 new pairs
in Qwen. The reverse direction scored 75/121. Both cleared the
locked margin criterion. With both energies negative the scores were
58/83 and 43/83. Standalone ZeroNN reached 71/121 and 77/121,
falling to 42/83 and 45/83 on the restricted subset. A simple
calculated logP ordering scored 104/121. Frozen edges matched or
exceeded adaptive accuracy. [Explore the controls](../results/molecular_2d_hydration/comparison.html).
**PROVEN (Lean 4)** · [Wording and span](../experiments/molecular_2d_hydration/lean/README.md)
explain how arbitrary labels can work within a scale and tie after
switching to an orthogonal one.
**PRELIMINARY / EXPLORATORY** · [I5H](../experiments/molecular_2d_hydration_matched/README.md)
tested this prediction with matched logP, favorable transfers,
additional wordings and a shared ordinal comparator.

**PRELIMINARY / EXPLORATORY · [I5F anonymous physical descriptions](../experiments/molecular_2d_properties/README.md)** ·
A 2D query identified the correct Qwen appearance description on 114/192
same-state choices with 96 paired references. The primary mean margin
improved by 0.04936 [0.01816, 0.08257] over shuffles preserving the
liquid–solid distinction. Accuracy was 59.38% versus 49.80%. ZeroNN
improved its margin yet reached 50.52% accuracy. Fixed edges and direct
fingerprints each reached 57.81% with Qwen. Descriptors alone at 12D
reached 60.42%. A post hoc restriction to identical form words reduced
Qwen accuracy to 54.72% on 53 pairs. [Inspect the queries](../results/molecular_2d_properties/comparison.html).
**PROVEN (Lean 4)** · [Four-query margins](../experiments/molecular_2d_properties/lean/README.md)
separate the group-mean contrast from within-state discrimination.
**PRELIMINARY / EXPLORATORY** · [I5G](../experiments/molecular_2d_hydration/README.md)
tested this prediction with two verbal scales of experimental free
energy for a common physical process, gas-to-water transfer.

**PRELIMINARY / EXPLORATORY · [I5E fixed-span orientation](../experiments/molecular_2d_orientation/README.md)** ·
The 195 same-stem pairs gave an inconclusive primary Qwen margin difference
of +0.00163 [−0.00238, +0.00573] after full spelling subtraction.
In a separate post hoc comparison, the same 376 molecular predictions
identified their names more often against rivals from a different naming
family. Raw Qwen accuracy rose from 45.48% to 59.97% and ZeroNN from
51.33% to 59.84%. Fixed edges and Gaussian token vectors also showed gains.
Reference-only calibration favored much smaller spelling adjustments
than the original full subtraction. [Explore the controls](../results/molecular_2d_orientation/comparison.html).
**PROVEN (Lean 4)** · [Orientation invariance](../experiments/molecular_2d_orientation/lean/README.md)
explains how a change of pairing can alter signed margins while preserving
the projected geometry.
**HYPOTHESIS** · The anonymous property prediction was tested on
[reported physical appearance in I5F](../experiments/molecular_2d_properties/README.md).

**PRELIMINARY / EXPLORATORY · [I5D local differences](../experiments/molecular_2d_differences/README.md)** ·
With 96 paired references, selecting for nearby molecular differences raised
held-out five-neighbor retention from 41.46% to 45.82% on 1,037 drugs.
On the 777 three-way queries, Qwen changed from 36.29% to 35.65% and
ZeroNN from 35.14% to 33.85%. Both paired intervals include zero.
The primary prediction missed. In a post hoc check, 470 within-triple pairs
retained more molecular separation and only 239 improved Qwen's summed margin.
[Explore both panels](../results/molecular_2d_differences/comparison.html).
**PROVEN (Lean 4)** · [Pair scatter](../experiments/molecular_2d_differences/lean/README.md)
explains why the selector uses normalized local differences. The
[margin identity and counterexample](../experiments/molecular_2d_differences/lean/ROTATION.md)
show why two more widely separated predictions can both become wrong.
**HYPOTHESIS** · The fixed-span orientation test was run in
[I5E](../experiments/molecular_2d_orientation/README.md).

**PRELIMINARY / EXPLORATORY · [I5C fresh contrasts](../experiments/molecular_2d_contrasts/README.md)** ·
For 165 fresh drugs matched on class and both token lengths, the locked
96 anchors raised Qwen name-state retrieval from 49.47% to 52.73% and
ZeroNN from 43.36% to 47.27%. Both intervals include zero. Direct ECFP4
reached 57.58% on Qwen. Of 165 donors, 124 had historical structural
neighbors. Among 123 donors facing different alternatives, greater spelling
distance produced opposite changes in the two spaces within class.
**PROVEN (Lean 4)** · [Name margins](../experiments/molecular_2d_contrasts/lean/README.md)
explain how higher coverage can reverse a correct ranking even under
perfect full alignment. [Explore the example](../results/molecular_2d_contrasts/comparison.html).
**HYPOTHESIS** · The equal-cost comparison of local differences and individual
coverage was tested in [I5D](../experiments/molecular_2d_differences/README.md).

**PRELIMINARY / EXPLORATORY · [I5B selected anchors](../experiments/molecular_2d_coverage/README.md)** ·
At 96 paired references, choosing structures for coverage raised held-out squared
projection from 41.16% to 43.92% on 822 stem-matched drugs. Qwen state retrieval
moved from 37.48% to 36.86% and ZeroNN from 35.91% to 36.01%. On the separate
81 class-matched drugs, Qwen rose from 43.31% to 51.85% and ZeroNN from 40.38%
to 50.62%. Direct ECFP4 reached 54.32% on Qwen with those same references.
[Explore both groups](../results/molecular_2d_coverage/comparison.html).
**PROVEN (Lean 4)** · [Greedy coverage](../experiments/molecular_2d_coverage/lean/README.md)
orders one-step reductions in ambiguity for a fixed source chart.
**HYPOTHESIS** · Test whether the class-panel lead survives matching on spelling
in a new cohort. Fix [the 96 references](../results/molecular_2d_coverage/anchors_96.csv)
and compare the same donors against different distractor sets.

**PRELIMINARY / EXPLORATORY · [I5A anchor halving](../experiments/molecular_2d_anchors/README.md)** ·
Holding the 100,000 molecular nodes fixed, the 7B state match fell from
44.65% with 768 named pairs to 39.64% at 384, 37.48% at 96 and 33.63%
at three (33.33% chance). ZeroNN also approached chance. At 96 the two
decoder draws averaged 35.34% against 35.16% at 768. This does not establish
equivalence. [Explore](../results/molecular_2d_anchors/comparison.html).
**PROVEN (Lean 4)** · [Anchor ambiguity](../experiments/molecular_2d_anchors/lean/README.md)
bounds disagreement off the observed span independently of accuracy.

**PRELIMINARY / EXPLORATORY · [I5 fresh replication](../experiments/molecular_2d_replication_gpu/README.md)** ·
The 7B signal transferred to new molecules. Across 822 drugs matched
by exact USAN stem field and Qwen length, live structure matched 44.65%
of named states against 33.97% for shuffled fits. Both randomized
comparisons cleared correction. The spelling residual scored 30.41%.
Raw names improved by 15 choices. Fixed and ECFP4 comparisons remain
inconclusive. A separate 81-drug ATC check favors fingerprints.
The 14B ZeroNN replication remains pending.
[Inspect 7B](../results/molecular_2d_replication_gpu/seven/comparison.html) ·
[Without an LLM](../results/molecular_2d_replication_gpu/bridge/comparison.html).

**PROVEN (Lean 4)** · [Both wrong-donor swaps](../experiments/molecular_2d_replication_gpu/lean/README.md)
average to (1 − accuracy)/2 when all three roles share one credit
matrix. The swaps and the chance test supply one piece of evidence.

**PRELIMINARY / EXPLORATORY · HOLD** · [I4 CUDA size sweep](../experiments/molecular_2d_gpu/CUDA_RESULTS.md)
completed all five Qwen2.5 checkpoints through 14B. At 7B and 14B
the correct 2D donor improved hidden-state matching over two randomized
controls. Fingerprints matched one more state at each size. The 14B
ZeroNN route picked 30/63 names against 22/63 for each randomized
control and 27/63 for the Gaussian bridge. The pilot leaves a specific
benefit of ZeroNN unresolved. [Compare the five models](../results/molecular_2d_gpu/cuda/sizes.html).

**PRELIMINARY / EXPLORATORY · HONEST NULL** · [M2D-I4](../experiments/molecular_2d_triples/README.md)
compared the same molecular patch against two spelling rivals. None of
four direct or ZeroNN changes cleared Holm. The live paired name effect
of +0.431 nats per token included +0.364 from changing the rival rows.
The fixed donor contributed +0.068 [−0.102, +0.245]. The earlier state
advantage for distant names did not repeat. [Inspect the 21 triples](../results/molecular_2d_triples/triples.html).

**PROVEN (Lean 4)** · [Seven rival-margin results](../experiments/molecular_2d_triples/lean/README.md)
show why changing rivals cancels the donor's own score and what a
chemical-distance tolerance can bound under a sensitivity assumption.

**PRELIMINARY / EXPLORATORY · HOLD** · [M2D-I3](../experiments/molecular_2d_names/README.md)
did not reproduce the I2 name-state bias on 18 spelling-matched pairs.
Live state assignment reached 44.44%, mean direction cosine −0.00013.
The actual-name ZeroNN control paired all 54 model–pair observations
correctly. No molecular route passed the corrected screen. All 68 donors
were new to paired interventions and previously used as unlabeled
structures. Only five primary pairs had distinct mechanism phrases.
[Inspect the matching](../results/molecular_2d_names/names.html).

**PROVEN (Lean 4)** · [Five matching identities](../experiments/molecular_2d_names/lean/README.md)
explain why exact feature matches cancel their additive contribution,
and why approximate spelling overlap requires extra sensitivity bounds.

**PRELIMINARY / EXPLORATORY** · [M2D-I2](../experiments/molecular_2d_sites/README.md)
found a usable intervention site. The early full name span scored 79.44%
on 60 validation pairs. On 27 other pairs a real native patch scored 76.54%
on mechanisms and its reconstruction through 256D scored 65.43%. Direct
live molecular transfer scored 45.68% and the ZeroNN bridge scored 56.79%.
Neither cleared its controls. [Compare positions and transfers](../results/molecular_2d_sites/sites.html).

**PROVEN (Lean 4)** · [Nine I2 declarations](../experiments/molecular_2d_sites/lean/README.md)
cover patch masks, nested substitution and the retained-lift calculation.
They do not imply that overwriting more positions improves the outcome.

**PRELIMINARY / EXPLORATORY** · [M2D-I1](../experiments/molecular_2d_intervention/README.md)
returned to frozen language models. Holding broad class fixed, the live
2D patch scored 49.16% on 119 mechanism assignments across three models.
Its ZeroNN bridge reached 49.58% and a matched random code reached 51.96%.
Even the actual named prompt's colon state scored just 57.70% against
80.11% with the full name in context. Preserve the class-steering result
separately. [Inspect each swap](../results/molecular_2d_intervention/intervention.html).

**PROVEN (Lean 4)** · [Donor contrasts](../experiments/molecular_2d_intervention/lean/README.md)
cancel additive answer and donor effects. A shared class patch ties
on this endpoint under deterministic scoring.

**PRELIMINARY / EXPLORATORY** · [M2D-L3D](../experiments/molecular_2d_replication/README.md)
failed the two-direction preference test on 688 unseen multi-ring
scaffolds. The one structural advantage repeated before wording control
and reversed in panel B afterward. Removing the top molecular component
and refitting did not rescue it. The two directions used separate sets
of test compounds. Zero eligible new scaffolds had all four passages.
[Compare both panels](../results/molecular_2d_replication/replication.html).

**PROVEN (Lean 4)** · [Component removal](../experiments/molecular_2d_replication/lean/README.md)
has a rank-one effect on ordinary and matched Grams. A readout already
orthogonal to that direction is unchanged by removing it on test rows.

**PRELIMINARY / EXPLORATORY** · [M2D-L3C](../experiments/molecular_2d_aspects/README.md)
separated structural and functional statements for the same molecules.
The live graph agreed more with structure (.170) than function (.075)
across 45 unseen identities. Matching reversed that ordering for NCIt.
Selecting four topic-specific directions on 138 prior compounds gave
inconsistent gains across sources. One direction was strongly represented
in all four spaces and tracked heteroatom count. Weighted counts produced
even stronger shared projection. [Inspect transfer by rank](../results/molecular_2d_aspects/aspects.html).

**PROVEN (Lean 4)** · [Overlap and four-way retention](../experiments/molecular_2d_aspects/lean/README.md)
are invariant to the choice of orthonormal bases in fixed subspaces.
A mean squared retention q for one unit direction puts a lower bound of
4q − 3 on every one of the four retentions. These results concern the
score and leave its empirical interpretation open.

**PRELIMINARY / EXPLORATORY** · [M2D-L3B](../experiments/molecular_2d_multiview/README.md)
compared 2D structure, systematic names, ChEBI, NCI Thesaurus and
computed properties for 310 distinct compounds across three panels.
Descriptions agreed more for the same molecule than matched alternatives.
Their neighborhood agreement reached just 0.085 in the 32-molecule
primary panel. Weighted counts led the atlas on all three primary
structure and prose links. Twelve matched pairs fell short of the 16
required for statistical interpretation. [Compare all ten links](../results/molecular_2d_multiview/multiview.html).

**PROVEN (Lean 4)** · The [joint bound](../experiments/molecular_2d_multiview/lean/README.md)
requires agreement of at least 0.62 between two unit profiles if a
third profile reaches 0.90 with each. **PRELIMINARY / EXPLORATORY** ·
The primary language profiles cap the mean at 0.737. Changing only
the molecular side leaves this ceiling in place.

**PRELIMINARY / EXPLORATORY** · [M2D-L3A](../experiments/molecular_2d_subspace/README.md)
tested 1,536 new scaffolds. Neither English half retained a reliable
association after six wording controls. In 32D the most favorable
rotation, even given every answer, reached mean cosines of 0.529 and
0.520. The fixed spaces failed the approximate isometry test. Correct
systematic names still had a large advantage over mismatched names.
See the [panel comparisons](../results/molecular_2d_subspace/subspaces.html).

**PROVEN (Lean 4)** · The [panel bound](../experiments/molecular_2d_subspace/lean/README.md)
extends the single-pair obstruction to mean squared errors across a
whole panel, with an optional symmetric weighting of pairs.

**PRELIMINARY / EXPLORATORY** · [M2D-06A](../experiments/molecular_2d_matrix/README.md)
tested 25 molecular manifolds against a fixed 1,024D ZeroNN language
atlas, without an LLM. At a fixed 768 pairs and 128D map, growing the
256D graph from 1,280 to 100,000 structures cost 6.84 percentage points
of systematic-name Top-10. Increasing the pair count on the larger
graph then added 19.73 points. The highest observed result was 472/512
at 512D with a 512D map and all pairs. A direct neighbor vote got 468.
At 2,048D a longer fit recovered 199 hits. The [matrix](../results/molecular_2d_matrix/matrix.html)
leaves both a universal width ceiling and a language-specific benefit open.

**PROVEN (Lean 4)** · [Isometry and insertion](../experiments/molecular_2d_matrix/lean/README.md)
give a worst-row error bound from paired angles, a perfect-retrieval
counterexample and the fixed-field minimum under exact premises.
**PRELIMINARY / EXPLORATORY** · The strongest retrieval setting still
has a worst-row error of at least 0.574 for any single linear isometry
of the original unit vectors. Test shared subspaces separately.

**PRELIMINARY / EXPLORATORY** · [M2D-L2](../experiments/molecular_2d_zeronn/README.md)
removed LLMs entirely. A 2D query found its correct name in the first
ten candidates 21.56% of the time on a 1,024D ZeroNN atlas built from
9.2B tokens. Random molecular rows gave 5.26%. Random word-piece vectors
retained 21.98% with real structures. A second comparison used no fitted
rotation. After subtracting class-pair means and weighted token overlap,
the atlas retained a small positive association for names in every fold.
This [post hoc result](../experiments/molecular_2d_zeronn/RESIDUAL.md)
needs a new cohort and stronger spelling controls.

**PRELIMINARY / EXPLORATORY** · [M2D-L1](../experiments/molecular_2d_alignment/README.md)
held the 256D molecular geometry and 768 training pairs fixed. Widening the
alignment from 16 to 256 raised Qwen layer 14 Top-10 from 15.13% to 31.06%.
Going through the ZeroNN text atlas reached 28.72%. Adding unpaired
structures alone gave no reliable benefit. Random codes for the same word
pieces remained competitive. The paper needs to distinguish recoverable
structure–text correspondence from a benefit specific to language context.
The [post hoc full-space check](../results/molecular_2d_alignment/full.json)
kept all candidate vectors fixed. Qwen 14 Top-10 still rose from 15.33%
to 31.26% while mean cosine fell. The real ZeroNN and random token
intermediates gave 864 and 863 hits respectively over 3,033 repeated
decisions. Measure retrieval and angular error separately.

**PRELIMINARY / EXPLORATORY** · [M2D-01](../experiments/molecular_2d_scaling/README.md)
found that extra dimensions helped class recall more on larger molecular graphs. Most
of the improvement came from access to more labels. Direct similarity
still won on average, and a drug's spelling gave the strongest within-class
name assignment. The paper's central question is **which information about
a molecule survives projection and transfers to an unseen structural family?**

**PRELIMINARY / EXPLORATORY** · [M2D-03](../experiments/molecular_2d_solvers/README.md)
separated numerical convergence from retrieval. Preconditioned L-BFGS
met tolerance in 104 of 120 fits. Gradient ascent met it in none. Yet
only five of 3,033 primary decisions changed. Measure the effect of
width on voting separately from its effect on the objective.

**PROVEN (Lean 4)** · [The new molecular results](../experiments/molecular_2d_geometry/lean/README.md)
give two reasons to inspect each stage. A direction-only readout can erase
a distinction carried by length. The current CLR query update cannot
restore an edge lost when the graph was built. Any gain from a new edge
requires a separate mechanism for changing the neighborhood. Report that
mechanism and its cost explicitly.

[Paper brief](PLATONIC_FOLLOW_UPS.md) · [M2D-02 study](../experiments/molecular_2d_geometry/README.md) ·
[Formal sources](../experiments/molecular_2d_geometry/lean/) ·
[Foundation and Core survey](../experiments/molecular_2d_geometry/lean/survey/README.md) ·
[3D handoff](../experiments/molecular_2d_scaling/R3D_HANDOFF.md)

## Experiments and decisions

The first three studies and M2D-L1 through L2 use previously inspected data.
M2D-06A adds two new development panels. M2D-L3A uses six new query
sets drawn from the same sources. M2D-L3B adds two credited sources
of prose for each compound. The remaining parts of M2D-04
through 07 and M2D-L3 are **HYPOTHESIS**. These briefs identify the comparisons to lock, with
no confirmation data opened or implied. The owner of each experiment is
the 2D molecular track in Platonic Manifolds. The research desk coordinates
registration. Foundation and Core own their respective source proofs.

### M2D-01 · Size and width · PRELIMINARY / EXPLORATORY

Complete. [Review and receipts](../experiments/molecular_2d_scaling/REVIEW_POST.md)
cover 375 fits and 60 longer fits, five group-disjoint folds and three
training draws. Graph size and label count must remain separate axes.
The positive-spectrum diagnostic was added afterwards. In the widest
768-structure corner no run met tolerance, even with the longer cap.
Retain fixed-budget results and measure convergence separately.

### M2D-02 · Representation and loss · PRELIMINARY / EXPLORATORY

Complete. [Readout study](../experiments/molecular_2d_geometry/README.md)
and [independent review](../experiments/molecular_2d_geometry/REVIEW_POST.md).
The largest E7c drop with 128 labels preceded projection, when direct
scores became profile cosine (−1.99 points). Settling recovered 1.35
points relative to the initial pull. Live query adaptation gave no
consistent advantage. All 90 fits hit their 400-step cap.

[Protocol](../experiments/molecular_2d_geometry/PROTOCOL.md) locked at
`cfb1675`. Compare the E7c mixture, ECFP4, MACCS, topological atom pairs,
bond-weighted heat traces and an equal mixture. Fix the 768 training rows
and 128D chart per draw. Follow direct, profile, sparsification, degree
weighting, pull, settled reference and live query scores, plus neighbor
retention and cutoff ties. A tie-heavy representation requires a
tie-sensitivity check before selecting it. The scalar control and
directional readouts should stay side by side in the next study.

### M2D-03 · Which solver preserves molecular neighborhoods? · PRELIMINARY / EXPLORATORY

Complete development comparison. [Direct term](../experiments/molecular_2d_solvers/PROFILE_PROTOCOL.md)
and [solver matrix](../experiments/molecular_2d_solvers/SOLVER_PROTOCOL.md).
The primary recall and radius tests were null. At higher label coverage,
radius helped the E7c angular comparison but still trailed direct similarity.
The atom-pair resolvent at 128 labels is a secondary lead, vulnerable to
multiple comparisons and graph ties. Keep direct voting and freeze any
future selection on inner scaffold folds. No model was promoted.

**Original design.** Carry E7c and atom pairs forward as predeclared
development inputs. The atom-pair result changed with label coverage.
Test sensitivity to top-25 and tenth-neighbor ties under reindexing
before drawing a solver comparison. Preserve identical seeds across
methods and retain every row when label coverage is sparse.

**First test.** Separate direct matching from similarity to a neighborhood
before changing the solver. A training row's zero diagonal lets a stronger
direct match help a competitor in the profile ranking. Compare direct,
profile, profile plus a direct term set from training rows, and a permuted
direct term. Keep the graph untouched. The [ranking proofs and controls](../experiments/molecular_2d_geometry/lean/survey/README.md#the-first-test-in-m2d-03)
give the exact flip threshold. Measure how often it matters independently
of the downstream chart. Use Core's bounded linear recovery test to
distinguish inaccessible score vectors from a poor choice of vote.

On the same development splits cross both inputs with Capital p = ½ and 1, fixed and trace-matched
Lohe, diffusion Nyström, regularized whitening, a resolvent and Burg.
Include direct similarity. Retain per-molecule radius alongside direction
as a diagnostic and compare angular, radial and joint readouts with
equal selection budgets. Use identical leave-self-out references,
extension and neighbor-vote rules. Repeat the historical similarity-weighted
vote as a separate readout. Log numerical rank, actual gradients, stop
reasons, wall time and memory. Test two step caps on identical initial
states before attributing a difference to the objective.

Check Capital and self-tuned Lohe forces at the identical state with
the additional mean penalty disabled. Count continuous Tanimoto and
Hodgkin–Richards on the same dot products as one unweighted ranking.
Their weights may affect a weighted vote differently.

Include a preconditioned Riemannian L-BFGS comparison on the same
objective if the gradient check passes. Adapt the Rung 2.4 solver idea
to the product of unit spheres with row retraction and tangent transport.
The Stiefel constraint would change the feasible set. Report cost per
gradient evaluation and equal-time results. A step cap alone gives no
diagnosis of stiffness.

**Decision.** Freeze solver and controls on inner scaffold folds. Keep
the raw baseline as the preferred classifier if held-out gains are
unresolved. A larger participation ratio alone earns no performance claim.

### M2D-L1 · Does scaling transfer to language? · PRELIMINARY / EXPLORATORY

The first three studies used 27-class retrieval to diagnose the molecular
graph. Only M2D-01 tested a language target, through a fixed 16D alignment
to BioMedBERT with 128 paired rows. [M2D-L1](../experiments/molecular_2d_alignment/README.md)
places **held-out language retrieval** first. Separate molecular graph size,
molecular width, paired correspondence count, orthogonal map width, language
corpus and text width. Preserve the actual Qwen layer and prompt. Reuse
the same ZeroNN text frame on both legs of a composed alignment.
[Kernel checks](../experiments/molecular_2d_alignment/lean/README.md) give
sufficient conditions on the two errors. The frozen text and model
measurements do not enter molecular graph construction.

### M2D-L2 · What does molecular geometry share with language alone? · PRELIMINARY / EXPLORATORY

Complete. [Direct study](../experiments/molecular_2d_zeronn/README.md) ·
[Interactive controls](../results/molecular_2d_zeronn/direct.html) ·
[Independent audit](../experiments/molecular_2d_zeronn/REVIEW_POST.md) ·
[Lean results](../experiments/molecular_2d_zeronn/lean/README.md).
On the same partial 9.2B corpus, widening the language view from 768D to
1,024D raised Top-10 by 2.18 points. Widening the rotation from 64D to
256D at 1,024D raised it by 4.78. At 768D the 1B and 9.2B corpora were
close. The two 1B 1,024D lag-two views scored 22.88% and 23.41%.
Do not infer a corpus scaling law from different domain mixes.

### M2D-L3 · Does the remaining similarity generalize? · HYPOTHESIS

**M2D-L3A · PRELIMINARY / EXPLORATORY** · Complete for the fixed
graph and atlas. [Results](../experiments/molecular_2d_subspace/README.md) ·
[Independent review](../experiments/molecular_2d_subspace/REVIEW_POST.md) ·
[Replay](../experiments/molecular_2d_subspace/REPLAY.md). Keep these
scaffolds out of future confirmation. Hold the corpus-specific claim.

**M2D-L3B · PRELIMINARY / EXPLORATORY** · Complete for 32 primary,
34 simple and 244 separate coverage molecules. [Study](../experiments/molecular_2d_multiview/README.md) ·
[Review](../experiments/molecular_2d_multiview/REVIEW_POST.md) ·
[Replay](../experiments/molecular_2d_multiview/REPLAY.md). Both claims
remain on hold. The coverage set allows close neighbors in earlier studies.

**M2D-L3C · PRELIMINARY / EXPLORATORY** · Complete for 138 fit and
45 paired test identities, with separate structural (87) and functional
(35) checks. [Protocol](../experiments/molecular_2d_aspects/PROTOCOL.md) ·
[Review](../experiments/molecular_2d_aspects/REVIEW_POST.md) ·
[Replay](../experiments/molecular_2d_aspects/REPLAY.md). Topic agreement
beat crossed agreement but also appeared with weighted counts. Hold
the topic-specific claim. Only 15 common matched pairs. Reserve all
305 identities and their scaffolds against future confirmation.

**M2D-L3D · PRELIMINARY / EXPLORATORY** · Complete for separate
source cohorts, with 26 NCIt and 146 ChEBI pairs in each panel.
[Protocol](../experiments/molecular_2d_replication/PROTOCOL.md) ·
[Independent checks](../experiments/molecular_2d_replication/REVIEW_POST.md) ·
[Replay](../experiments/molecular_2d_replication/REPLAY.md). Hold
topic-specific transfer and advantages over lexical, fingerprint and
fixed-edge controls. Reserve all 688 identities and their multi-ring
scaffolds from future confirmation. Keep same-molecule replication open.

**M2D-L3E · HYPOTHESIS** · First establish feasibility of a genuinely
paired, similarly worded evaluation on new analog families. Require
two independently credited structural and functional passages on each
molecule, matched lengths and no target-family reuse across partitions.
Predefine the minimum useful effect and budget precision before scoring.
If the panel is unavailable, report the coverage gap and leave the
same-molecule question open. Keep the current rank fixed for replication.

Lock independent descriptions and fresh structural groups before scoring.
Separate the no-rotation comparison from prediction. Exclude within-group
pairs from the former and control class, drug-name stems, character
n-grams and repeated target families. Compare a family of random token
codes and an explicit weighted token-count baseline to the atlas.
For prediction use a common independent target across routes. Require
replication and an advantage over these controls before attributing
retrieval to corpus context. Hold the claim if either fails.

### M2D-I1 · Does a donor swap move the response within class?

**PRELIMINARY / EXPLORATORY · HOLD** · [Protocol](../experiments/molecular_2d_intervention/PROTOCOL.md)
and [results](../experiments/molecular_2d_intervention/README.md).
The [E7c](../experiments/zero_nn_e7_frontier/README.md) class effect
motivated a new intervention with two different mechanism phrases per
same-class pair. At the single midpoint site, the real molecular patch
failed to beat randomized donors and shuffled training correspondences.
No incremental CLR or atlas effect cleared the screen. This development
panel cannot stand in for the proposed fresh-scaffold comparison.

### M2D-I2 · Where can identity enter the recipient?

**PRELIMINARY / EXPLORATORY · Native pass, molecular hold** ·
[Protocol](../experiments/molecular_2d_sites/PROTOCOL.md) and
[results](../experiments/molecular_2d_sites/README.md). Calibration
selected the full name span after one quarter of the blocks. This site
retained at least half the intact prompt's gain above chance on
phrase-disjoint validation. The last name token performed similarly.
Retain the selected span for continuity. Do not claim a unique optimum.
A post hoc check paired live projections to the actual named residuals
in 58/81 comparisons at a mean direction cosine of only 0.03954.
Fingerprints reached 63/81. Keep the geometry check distinct from
preference for names or mechanisms and from E7c's generated classes.

### M2D-I3 · What survives name matching?

**PRELIMINARY / EXPLORATORY · HOLD** · [Protocol](../experiments/molecular_2d_names/PROTOCOL.md)
and [results](../experiments/molecular_2d_names/README.md).
The original 27-label inventory gave no usable outside matched mechanism
pairs. Match unambiguous three-character ATC groups, all three token
lengths, V3 stem sets, character length and overlap with reference names.
The 18 primary pairs additionally shared a letter trigram. Their live name
preference was 57.41% with seven correct and six reverse flips. The wider
34-pair set includes those 18. In a post hoc split, live state assignment
was 68.75% on the other 16 pairs, but only four ATC groups occur in both
sets. Keep these results separate from a fresh-sample test.

### M2D-I4 · Does the same donor survive a closer name match?

**PRELIMINARY / EXPLORATORY · HOLD** · [Protocol](../experiments/molecular_2d_triples/PROTOCOL.md)
and [results](../experiments/molecular_2d_triples/README.md). The
three-model assay on 21 triples had no corrected primary effects
(minimum adjusted p = 0.97562). Keeping the focal patch fixed gave
changes of +0.00378 in centered state cosine margin and +0.06763 in
name gain for live 2D. Five mechanism sets remain descriptive. The
phase-4-only subset gave no large shift in the live point estimates.
Only two triples were wholly new to I3.

**PRELIMINARY / EXPLORATORY · Post hoc** · Rotating all three drugs
through the donor role reduced live state identification from 50.79%
for designated donors to 38.10% overall. ECFP4 reached 45.50%. The
actual-name spelling-only map reached 98.41%. Live raw name choice
was 37.04% against 36.51% for unrelated donors. Use these figures
for design only.

### M2D-I4 scale pilot · Can a larger frozen recipient use the same patch?

**PRELIMINARY / EXPLORATORY · Complete** · [Portable assay](../experiments/molecular_2d_gpu/README.md)
and [Colab notebook](../notebooks/molecular_2d_qwen_colab.ipynb). One
A100 ran 0.5B, 1.5B, 3B, 7B and the 14B extension. The change in the
live advantage over unrelated donors between 0.5B and 14B was +11.11
percentage points for states [−6.35, +28.57] and +1.59 for raw names
[−6.35, +9.52]. The largest improvement in state matching came at 7B.
The raw 14B ZeroNN advantage over Gaussian codes was +4.76 points
[−3.17, +12.70]. No confirmed size law or separation from the Gaussian
bridge. This used I4 development data and did not test 32B.

### M2D-I5 · Can structure identify all members of a matched set?

**PRELIMINARY / EXPLORATORY · 7B complete, 14B pending** · The
[locked cohort and tests](../experiments/molecular_2d_replication_gpu/PROTOCOL.md)
preserve 301 fresh triples, including 274 stem and 27 ATC sets.
The original 7B state prediction replicated against both randomized
controls. Spelling adjustment, adaptive superiority and a unique
advantage of the intermediate ZeroNN chart remain unsupported.
Complete the six 14B comparisons on the same input archive when
a large Colab GPU is available. Preserve the 7B archive and apply
the full adjustment once both models exist. Defer 32B.

### M2D-I6 · What can structure add when spelling is known?

**HYPOTHESIS** · Compare a training-only spelling predictor with
a joint predictor that adds molecular coordinates to its residual.
Cross-fit calibration on references so target subtraction cannot be
tuned on the test cases. Give the fixed, fingerprint, Gaussian and
shuffled controls the same spelling information and fitting budget.
Use a fresh split by whole stem and scaffold. Score conditional
improvement in identity and actual raw winner changes separately.
Hold a chemistry-beyond-spelling claim if no corrected gain survives
both shuffled fits and the spelling baseline. Use direct and bridged
versions of the same molecular control to isolate the bridge. This is
a proposal and has no allocated GPU run.

### M2D-04 · Can a training spectrum choose width without labels?

**Next · HYPOTHESIS.** Test the spectrum rule on language retrieval, with class
recall as a diagnostic. Keep both label budgets and graph tie controls.
Score against one common target space as well as the width-matched PCA
task. Map predictions back to the original centered target coordinates
before computing retrieval, retaining projection loss. A wider map also
changes target separability in the width-matched task.
Use the relative force to check iterative convergence at each width.
Compare spectral controls on the same extension and record cases where
neighbor retention improves while class recall falls.

For every training graph compute the smallest d retaining 95% of squared
positive eigenvalue mass. Compare that width with half and double it,
the original fixed grid and a cost-matched width chosen on development
folds only. Include the leading stationary mode for the primary rule.
Report dropping it separately. Record exact clipping, ridge, mode floor
and truncation conventions. A disconnected graph can have several
stationary modes. No query data enter any spectral decision.

The Rung 2.4 [orthonormal frame bound](../experiments/molecular_2d_geometry/lean/survey/Rank.lean)
also covers frames that mix eigenmodes. For Lohe report the energy gap
to the full trace relaxation alongside gradient residuals. Enforcing
unit rows and finite rank can leave a gap even at a stationary point.

**Decision.** Before a new family is exposed, set a maximum tolerable
loss against the development-selected width and a minimum compute saving.
Report paired accuracy, rank, cost and convergence. Reject a predictive
width rule that fails either gate. The [proved upper bound](../experiments/molecular_2d_geometry/lean/Width.lean)
provides a check on spectral accounting. It cannot supply those margins.

### M2D-05 · Can adaptation recover lost information?

Compare immutable controls, query-only CLR, anchor-edge CLR and a distinct
arm that can propose new neighbors from training data alone. Fork from
the same bath before each independent evaluation. For a stream, preserve
causality and record the query order separately. Compare fresh against
stale insertions after any anchor move. Include fixed supercritical,
norm-matched and shuffled updates, equal-cost quiet settling and a
support-changing control with the same candidate budget. Log actual
accepted steps, edges, probe calls and timing. Check common rotations and
reflections, site permutations, equivalent atom indexings and alternate
SMILES traversals. Separate near-ties from changes in exact geometry.

Keep the final multiplier shuffle and add an alignment permutation at
each step within the active edges of each query. Record the covariance of
alignment with the edge response separately from nonlinear averaging.
The [Core and Foundation controls](../experiments/molecular_2d_geometry/lean/survey/README.md#other-tests-from-the-proof-inventory)
distinguish these mechanisms.

Cross the eight-step baseline and longer horizons with the original
top-25 graph, broader neighborhoods and a union of E7c, atom-pair and
ECFP4 neighbors. Match edge counts within each support comparison.
Vary support separately from the coordination parameter in the CLR law.
Test both clean inputs and controlled distractors. Track false accepts
at fixed coverage as well as recall. Finite-step attenuation preserves
positive edges under the proved law. Any explicit deletion or addition
must have its own control. The measured dense-profile drop occurs before
sparsification, so it cannot be assigned to the top-25 cutoff.

**Decision.** Withhold a plasticity claim unless it survives these matched
controls on new families. A change that depends on arbitrary ordering
fails the 2D invariance test. The directional history field is admissible
only in a separately defined time-dependent experiment.

### M2D-06 · Scale structures, labels and anchor selection independently

**M2D-06A · PRELIMINARY / EXPLORATORY** · Complete for one nested draw
at 1,280, 5k, 10k, 50k and 100k structures and a fixed language atlas.
[Replay](../experiments/molecular_2d_matrix/REPLAY.md) ·
[Independent review](../experiments/molecular_2d_matrix/REVIEW_POST.md) ·
[2,048D follow-up](../experiments/molecular_2d_matrix/REVIEW_DIAGNOSTIC.md).
No primary fit reached its stopping tolerance. Replicate 512D and 2,048D
with matched tolerances and new draws. Define any rule for removing weak
directions on training data and test it on unseen panels.

**M2D-L4 · PRELIMINARY / EXPLORATORY** · [Topic and width](../experiments/molecular_2d_domain/README.md)
crossed 1M, 10M and pooled 20M tokens with 256–2,048D language atlases
at fixed molecular geometry. The locked common-vocabulary English
shortlist comparison passed on two text draws and two previously
studied panels. Increasing tokens alone gave mixed results. L5 tests
fresh families and a larger independent journal collection.

**M2D-L5 · PRELIMINARY / EXPLORATORY** · [Literature scaling](../experiments/molecular_2d_literature/README.md)
reached two disjoint 100M draws per journal group and 200M pooled.
The primary, context and gated transfer criteria failed. The earlier
45-molecule ChEBI and NCIt panel favored chemistry in both directions,
with uncertainty spanning zero against broader science and counts.
The original aim of two independent fact-matched accounts per new
molecule and matching term frequencies across corpora remains open.

**M2D-L6 · PRELIMINARY / EXPLORATORY** · [Width and separate editorial sources](../experiments/molecular_2d_crosswidth/README.md)
tested shared facts in independently credited descriptions, with
blind review by two AI readers. Distinct authorship and identical
fact inventories are unverified. The largest NCIt fingerprint group
strongly affected raw alignment. Removing its 16 members reduced
CKA from .628 to .370. Counts, shuffled words and broad science
remain competitive. This limits the interpretation of shortlist
transfer as evidence for a common rotation.

**M2D-L7 · PRELIMINARY / EXPLORATORY** · [Same-word answers](../experiments/molecular_2d_minimal_pairs/README.md)
used constructed minimal sentences and independently verified
structures. Pure pooling tied in every case, as required by the
[conditional Lean identities](../experiments/molecular_2d_minimal_pairs/lean/README.md).
Even supplying the grammatical roles did not establish transfer from
ordinary prose. The systematic-name diagnostic changes both wording
and reference chemistry. The earlier aim of testing independent
natural passages under these constraints remains open.

**M2D-L8 · PRELIMINARY / EXPLORATORY** · The [controlled position
test](../experiments/molecular_2d_positions/README.md) passed the
structural, paired and individual requirements with explicit labels.
The targeted label exchanges were prespecified. A post hoc recount
found that 765/768 pair assignments reversed in both article draws.
[Four conditional Lean results](../experiments/molecular_2d_positions/lean/README.md)
separate common inputs, answer preferences and paired decisions.
[Receipts](../results/molecular_2d_positions/receipts.sha256) ·
[Review](../experiments/molecular_2d_positions/REVIEW.md).

**M2D-L9 · PRELIMINARY / EXPLORATORY** · The [matched test](../experiments/molecular_2d_wording/README.md)
held the examples, maps and molecular panel fixed across answer
wordings. Familiar terms worked again. Transfer to the independently
drafted alternatives failed. The two article samples fell on opposite
sides of chance. The matched loss of 22.72 points distinguishes a
wording effect from changing the underlying molecules.
[Review](../experiments/molecular_2d_wording/REVIEW.md)
· [Local score identities](../experiments/molecular_2d_wording/lean/README.md)
· [Receipts](../results/molecular_2d_wording/receipts.sha256).

**M2D-L10 · PRELIMINARY / EXPLORATORY** · The [language-only
test](../experiments/molecular_2d_text_only/README.md) used the
full 4,096-dimensional L6 tables on both 100M-token article draws.
The repeated-label control passed. No writer exceeded half in either
chemistry draw on fresh definitions. Bare terms and centered sentences
also failed to clear half overall. This isolates a limitation in the
text readout. It does not measure what fraction of L9's loss came
from the fitted rotation or the structure representation.
[Review](../experiments/molecular_2d_text_only/REVIEW.md)
· [Permutation limits](../experiments/molecular_2d_text_only/lean/README.md)
· [Receipts](../results/molecular_2d_text_only/receipts.sha256).

**M2D-L11 · HYPOTHESIS** · Do positions become distinguishable when
their names occur in passages about substituted rings? Before scoring,
check that enough distinct articles contain unambiguous uses of all
three terms. Lock a balanced sample by article, with blinded sense
checks and separate development and test articles. Compare the term
alone, the same term with a matched chemical context, and the context
with the term masked. Exclude direct definitions, position numbers
and positional synonyms from the context. Include swapped contexts,
weighted counts, random tokens, shuffled chemistry and broader science.
Use unseen definition sets with independent choices and a fixed
permutation of labels across all phrasings per shuffle. Require gains
over the term alone and the matched controls in both draws, for
each position. If the gain disappears under vocabulary controls,
retain the text bottleneck. If it holds, check the projection next
and use a separate molecular panel only after that. Keep reference
count, fitted rank and atlas scale separate.

**HYPOTHESIS** · Reproduce the [original text scale ladder](../papers/the_platonic_manifold/main.tex)
on the same molecular vocabulary. Use nested prefixes with a fixed domain
mix, fixed tokenizer and fixed random-token comparison. Vary text width
independently from molecular width. Extract matched frozen targets from the
original five recipient families on identical IDs and layers. Separate name
input from a curated, name-masked description task. Estimate the effect of
more unpaired structures at fixed paired anchors, then the effect of more
paired examples at fixed structure count and chart width. Evaluate direct
and composed rotations on the same held-out rows. Keep them distinct from
subsequent causal steering tests.

Reuse the five graph sizes for selection and distribution controls.
Fix a nested set of label budgets
including 128 and 768. Keep query groups identical and separately vary
the distribution of supplemental molecules. Deduplicate parent structures
and screen all previously exposed scaffolds before confirmation. Measure
coverage and leakage before computing any outcome. At smaller sizes,
compare sparse graph construction with exact neighbors, dense solver
output and readout parity. Budget the largest sizes from those runs.

Test Core's coarse-to-fine approach where score intervals cover every
candidate. Keep all candidates whose upper bounds reach the kth largest
lower bound. Recompute exact scores and compare the ordered top ten,
including cutoff ties. Measure the total cost against exhaustive search.

Compare uniform, farthest-point, k-means++ and log-determinant selection
in the downstream chart, with equal label and compute budgets. Any chart
requiring paired labels must charge those labels to the selection arm.
Report coverage per class, effective rank, search recall, cost and
structure-cluster uncertainty with refitting.

**Decision.** If a gain disappears at fixed supervision or after matching
the chemical mix, report the dependence. A graph enlarged only by
near-duplicates cannot establish broader chemical transfer.

### M2D-07 · The paper test on new families

Lock a previously unseen cohort and a second independent target task.
Preserve the [original eligibility and power plan](PLATONIC_FOLLOW_UPS.md#decisive-study--hypothesis).
Test disjoint same-class pairs after matching lexical features and
tokenization, with no previously seen generic scaffold or connectivity
block. Compare out-of-fold name/class residuals, a feature-sharing random
projection, raw 2D, each selected geometric arm and frozen controls. Refit
the entire chart under within-class permutations. Verify exchangeability
of the chosen units. If unavailable, limit the inference accordingly.
Track abstentions and retain every failed assignment.

**Decision.** Lock power, smallest useful paired effect, recipient family
and multiplicity correction before accessing confirmation outcomes.
No transfer claim beyond names without a positive adjusted held-out gain
over spelling and class. No claim that a language score verifies biological
function. A negative report remains publishable. Only then compare 3D
atomic fields against the same 2D rows and readout budgets.

## Findings that changed this roadmap

These are transfers of methods and controls. Only the molecular receipts
give evidence about molecules. Other branches are pinned for reproducibility.
No experimental branch was merged into the molecular checkout.

| Source · PRELIMINARY / EXPLORATORY | What survived the test | Consequence |
|---|---|---|
| [A2 novelty and D-optimal selection](../results/FINDINGS_LIVING_MANIFOLD_ENGINE_2026-11-29.md) | Raw novelty led projected surprise on all four molecular superclass folds. In a separate text task, selecting anchors in the downstream chart helped more than selection in the ambient chart. | M2D-02 tracks the neighborhood before and after each transformation. M2D-06 compares selection in the actual readout chart. |
| [Cohort B](../results/FINDINGS_COHERENCE_CAPITAL_LOHE_2026-11-29.md) and [eight-solver comparison](../results/FINDINGS_SPECTRAL_LOHE_NYSTROM_DUALITY.md) | At D=192 on 597 compounds, p=1 scored 41.32% and p=½ scored 37.98%. The p=1 contrast against direct similarity was inconclusive. The text-selected exponent differed from the strongest molecular result. | M2D-03 locks both exponents. Reconcile voting and out-of-sample extension rules before comparing studies. |
| [Nyström](../zero_nn/nystrom.py), [Burg and regularized extensions](../zero_nn/burg_resolvent.py), [spectrum](../experiments/molecular_2d_scaling/spectrum.py) | The three code paths can treat the stationary mode and nonpositive eigenvalues differently. | M2D-04 reports retained rank and leading-mode convention with each method. A solver name or diffusion time is insufficient. |
| [50M corpus controls](../results/results_corpus_scramble_ablation_50m.json) and [CLR denoising](../results/results_mode_l2_clifford_clr_denoising.json) | Shared random features retained language retrieval signal. Applying CLR to the 256D text readout did not improve static Top-1. | M2D-05 adds within-support shuffled updates. M2D-07 distinguishes random projection of shared molecular features from shuffled correspondence. |
| Living ZeroNN v15 · 5 of 8 tests passed | Isolated transplants and readout controls passed. The full order, matched relational donor and held-out prose gates failed. | Clone before reading. Change one state component at a time, and compare per-site measurements with pooled measurements on the identical trajectory. |
| Active geometric reader v16 · 3 of 6 passed | Noise robustness, frame and causality safeguards passed. The joint superiority, per-site efficiency and noisy matched-order gates failed. | A signed probe bank costs 2D+3 clone steps per read. Use it only for displacement-limited observation. Direct coordinates are available here. Keep proper and improper rotations and crossed-frame tests. |
| Core D2 · 32 worlds | Extra quiet recovered 109 of 128 familiar actions and active probes recovered 97. The active-superiority test failed. Both missed a novel order. | Measure quiet computation separately and measure false familiarity separately from correct ranking. M2D-02 matches the iteration cap only. M2D-05 needs a measured cost match. |

### Reproducible cross-branch references

The two Living ZeroNN receipts are on `research/living-zeronn`, at
`b0cb065472df746459bf1c963d114af1ad53f1fa` when inspected. Their branch
point `f0a7a51` predates the M2D-01 locks. Use the following branch-relative
references with `git show REV:PATH` in Platonic Manifolds.

- v15 lock `1e7fa11`, receipt `fa3172d:experiments/living_zeronn_perturbation/receipts/living_zeronn_confirmatory_20261214T064654Z_3057453bf8b5.json`.
  SHA-256 `a83dea9359c9bce9544859981548736a6b61cd177cf2f778ce26866e62510bfd`.
  The clone and perturbation interfaces are in `zero_nn/living_perturbation_sensor.py`.
- v16 lock `f83d804`, receipt `b0cb065:experiments/active_geometric_reader_v16/receipts/active_geometric_reader_v16_confirmatory_20261214T085144Z_9d5d127eeb91.json`.
  SHA-256 `4cb128beddb1758bd251f2c81b484993ed7ca6085804da7614445ece48633ad6`.
  See `zero_nn/active_geometric_reader.py`. The clean directional-field
  advantage occurred on one matched-unigram order task. A directed
  temporal bond is different from molecular stereochemistry.
- Core D2 is in `coherence-core` at `fe6cf40cce1350e2a32bbe45a7728be5f73e0b25`,
  `reflection/d2/README.md` and `reflection/d2/verification.json`.
  [Lean dependencies and limitations](../experiments/molecular_2d_geometry/lean/README.md)
  record both Foundation pins. An inverse requiring positively illuminated
  anchors and a nonzero tangent response applies only when those premises
  hold. A scaling trajectory or an accuracy claim is not a kernel theorem.

## Run and release policy

Lock each new protocol, family of contrasts, symmetric tuning budgets,
split hashes, executable revision and clean evaluation set before
measurement. Use a fresh independent pre-run scientific review and post-run
recomputation. Preserve failed runs and row-level decisions. Every
previously inspected molecule stays in development. A parameter chosen in
one task remains a hypothesis on another. The next paper requires new
structural families and independent statistical units. The 3D branch
takes its matched comparisons from the 2D results and awaits the validated
atomic-density export described in the handoff.
