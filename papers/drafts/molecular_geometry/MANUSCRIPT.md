# A Molecule Without Its Name

*Can a two-dimensional molecular graph steer a language model?*

Michael Sharpe · Project 89 / Green Loom Association

Working draft · v0.4.0 · December 2026

## Abstract

Can a language model recognize or act on a molecule from a vector built without words? We build each vector from a two-dimensional bond graph, withholding the query's name, description and class, and calibrate a linear map into a frozen model on other molecules. Across five models, injecting this vector elicited the donor drug's class in 34.68% of trials (wrong-class 2.03%, names 30.89%, class prototypes 41.01%). On 822 held-out drugs, it matched Qwen2.5-7B's name state in 44.65% of trials (chance 33.33%, shuffled 33.97%, fingerprints 40.88%), yet subtracting spelling erased the gain and choices rose by 15 net decisions. Removing names altogether, we moved one halogen around a fixed-formula benzene ring across 900 locked isomer pairs in Qwen2.5-7B: M2D-L14 passed 2/9 halfway-depth gates on Format A's primary triplet (61.83% additive; 76.67% origin-subtracted) while its alternate reversed (44.72%–45.00%) and all six Format B full-sentence gates failed (48.57%–51.76%). A prefix-length ablation (M2D-L15, 4/6 gates at layer 21) showed single-token steering attenuated after one shared token (79.11% to 51.37%, ρ = −0.90) and failed cross-position transfer (51.17%), whereas branch placement rescued 6/8 sets (70.94% / 81.19%; +18.72 points matched) while layer 14 failed (53.04%–53.25%). In M2D-L16 (6/6 gates, zero anchor refitting), 900 fresh unseen pairs gave fresh-panel replication with comparable performance in Qwen2.5-7B (80.54% immediate; 70.44% / 80.33% branch-aligned, 6/8 sets) and generalized to OLMo-2-1124-7B at layer 24 (79.56% immediate; 69.62% / 73.54% fresh, 69.41% / 73.60% locked, complementary 6/8 sets; 69.26% at layer 20) while directly measuring ~68°–76° inter-plane rotation across token positions; wording-blind colon steering stayed weak, a4 failed in both families, and static topology matched live insertion. Molecular graphs can causally steer unfamiliar full sentences across fresh molecules and a second model family when origin, composition and branch position are controlled.

## 1. Does the agreement begin with words?

Suppose we remove a drug's name from a question and leave a space where the name would have been. At that position inside a language model, we put a vector computed from the atoms and bonds of a molecule. What, if anything, can the model recover?

In *The Platonic Manifold* [1] we built a geometry of English from the relationships between words. We used coupled oscillators, without training a neural network. After fitting a rotation, we could use those coordinates to change factual answers in frozen language models. The network had arrived at useful relationships through gradient descent. We could reach some of the same relationships by another route.

That result left a question. Both routes started with words. Was the agreement a property of language, or was language recording relationships that could also be measured outside it?

A drug gives us two ways to begin the calculation. One side has a graph of atoms and bonds. The other has the state of a frozen model reading a drug name. We connect the two observations on reference drugs. Then we withhold the next name.

**Evidence status.** The historical class experiment is MEASURED (Audited). The drug-identity, scaling and positional-isomer causal steering studies are PRELIMINARY / EXPLORATORY. A shared geometry beyond language is the HYPOTHESIS under test.

---

## 2. What crosses from chemistry into language?

The Platonic Representation Hypothesis proposes that different systems can converge on a common account of the world [2]. Chemistry offers a revealing test. A molecule has a bond graph before anyone gives it a name. Yet people deliberately give related drugs related names [3]. Both a shared underlying structure and a human naming system could produce agreement. We therefore ask first whether information transfers, then which explanations survive the controls.

### Where language enters

**HYPOTHESIS.** If the relative positions of molecules carry information about the relative positions of their names, one map estimated from reference pairs should help on unseen structures. For each recipient we hold the map fixed across every test molecule.

![Figure 1. The information available at each step.](figures/transfer.png)

*Figure 1. The direct route. Reference names enter once to estimate a coordinate map. For a new molecule the source uses only graph-derived measurements. The prompt and the answers belong to the receiving experiment. A separate route in Section 6 adds a language atlas.*

We parse the chemical notation into a molecular graph. The source compares neighborhoods around atoms, the presence of specified substructures and numerical descriptors [4–6]. Its coordinates contain no drug-name tokens, prose embeddings or therapeutic labels. No neural network learns them. Human choices still matter. A substructure key encodes chemical knowledge, and some descriptors incorporate empirical properties of other drugs. Text-free construction does not imply freedom from human priors.

We compute a second set of coordinates by recording a model's hidden activations as it reads the reference names. We center each set, retain principal directions and fit the orthogonal transformation that best pairs corresponding rows. A query's structure then determines its projected vector under this fixed map. The map has seen named examples. A query name can still be statistically predictable from the structure.

### Three different questions

Can we change the class a model generates? Can we match the specific hidden state produced by one drug name? Can we change which name wins? An intervention can succeed on the first question by supplying a category. A vector can succeed on the second while the model keeps choosing the same answer. We measure each separately.

---

## 3. Can the graph change the answer?

**MEASURED (Audited) · Historical experiment E7c.** We began with 408 small molecules from ChEMBL [7]. A fixed molecular similarity graph supplied the source geometry. Each of five frozen language models contributed its own target states for the same 203 named reference molecules. We used 62 validation molecules for model selection and held out 143 for testing.

A trial used two drugs from different classes. The model read the sentence fragment “The pharmacological class of [base drug] is”. During the forward pass we replaced the hidden vector at the last token of the base drug with the mapped vector of the second drug, the donor. We then let the model generate up to eight tokens. A success required a synonym of the donor class and no match to the base class.

Only 32 test drugs were classified correctly by name in all five models. Falling short of 50 triggered the planned fallback. We kept drugs that at least four models classified correctly. That left 80 drugs and 79 donor–base pairs. All five models received each pair. The estimates therefore describe drugs the models largely knew.

![Figure 2. Generated class responses under four interventions.](figures/classes.png)

*Figure 2. MEASURED (Audited). All conditions use the same 79 pairs across five models. Accuracy is the fraction of 395 generated responses satisfying the donor-class rule. A wrong-class control changes the injected donor while holding the scoring target fixed.*

The correct donor raised success by 32.66 percentage points over the wrong-class donor (paired 95% interval 25.82 to 39.24). Success ranged from 8.86% on Qwen to 55.70% on Falcon. Four models favored the correct donor at p < 0.01 by two-sided McNemar tests. A control built from fragments of each drug’s name reached 30.89%. The difference from the molecular result was inconclusive (−2.78 to +10.63 points).

### How little information was enough?

We replaced each molecular coordinate with the nearest of twelve training-class centers, then refit the map. The training labels defined the centers. We chose the nearest by molecular similarity, without the test label. This coarse representation reached 41.01%, beating the full molecular representation by 6.33 points (secondary comparison, interval 1.01 to 11.65). The centers matched or beat the original coordinates on four of five models. Even swapping in a different molecule from the correct class gave an inconclusive difference across the 78 eligible pairs. To find out whether the vector carried finer information, we needed a question a class label could not answer.

---

## 4. Three structures, three names, one prompt

**PRELIMINARY / EXPLORATORY · Fresh experiment I5.** We changed the question from class to identity. Each test now included three drugs. Each drug supplied a molecular vector in turn, while the three possible names stayed fixed. A stem is a name fragment used to group related drugs. Within each primary triple we matched the recorded United States Adopted Names (USAN) stem field and the number of model tokens. The first such set in the locked file illustrates the task.

![Figure 3. The first stem-matched triple and its three interventions.](figures/triple.png)

*Figure 3. PRELIMINARY / EXPLORATORY. Names label the drawings for the reader. Rows give the source molecule. The highlighted entries are the largest scores in their rows. A larger log probability is better. The original prompt favored Lexofenac for all three donors.*

For Tifurac, the mapped vector was closest to the hidden state of its own name. Among the three answers, the intervention narrowly moved Tifurac ahead of Lexofenac. For Oxindanac, both comparisons favored Lexofenac. Only two of the three drugs won their own row. We include this set by file order, without selecting on performance.

### How the two measurements differ

We built a 512-dimensional geometry from 100,000 molecular anchors. A new molecule entered through its 25 nearest neighbors. Eight updates allowed its edge strengths to change while the anchor coordinates stayed fixed. We calibrated a 256-dimensional map using 768 other drugs paired with named prompts in Qwen2.5-7B [8].

For **state matching**, we compared the projected vector with the actual states of the three named prompts after block 7 of 28. For **name choice**, the model instead saw “Drug: unknown” followed by “Drug name:”. We replaced the six padded subject positions with the projection and scored each full candidate by mean log probability per token. The choices came from a supplied list. The model never had to generate a name from scratch.

---

## 5. Structure predicts a name state

**PRELIMINARY / EXPLORATORY.** The primary cohort contained 274 triples, comprising 822 held-out drugs across 100 recorded stem fields. Of all 903 test drugs including the smaller class panel, 536 had a close unlabeled anchor (Appendix B). Exposure during model pretraining is unknown. The molecular projection picked the correct hidden state 367 times out of 822 (44.65%). Each trial asked which name state lay closest to the projected vector. A method that always chose the same name within each triple would get exactly 274 right.

![Figure 4. Matching the original state and the part left after predicting it from spelling.](figures/states.png)

*Figure 4. PRELIMINARY / EXPLORATORY. Each dot is three-way accuracy. Lines are descriptive 95% intervals from resampling complete triples. The second panel changes the target by subtracting the predicted contribution of spelling. The same molecular predictions face both targets.*

Breaking the correspondence between reference molecules and their target states cost 10.68 percentage points (paired 95% interval 7.06 to 14.29). The gain survived correction, as did the comparison with cyclic swaps. The swap test is exactly a test against one third (Appendix C.1). Adaptive edges gained 2.19 points over fixed edges (descriptive interval 0.36 to 4.01) and 3.77 over a direct fingerprint map. Neither difference survived correction.

### Could spelling account for the match?

The hidden states were recorded while the model read each name. To estimate how much of that target spelling alone could predict, we gave a separate predictor the actual characters of each name. We fit its map only on the references. It identified 93.92% of the unmodified target states.

We then subtracted the spelling prediction from each native target and repeated the molecular comparison. The molecular score fell below the shuffled mean, 30.41% against 34.03% (difference −3.62 points, descriptive interval −7.15 to −0.06). The adjustment may overcorrect or remove information shared by chemistry and spelling. It provides no evidence of a surviving advantage and cannot tell us how much of the original effect spelling caused.

In a separate set of 81 drugs matched by a three-character therapeutic classification prefix, the molecular map reached 49.38% and the fingerprint control reached 60.49%. On these 27 triples the spelling adjustment also put the molecular score below shuffled fits, 18.52% against 37.04%.

---

## 6. What the model actually chooses

**PRELIMINARY / EXPLORATORY.** Matching a hidden state did little to change the model's preferred answer. On the 822 primary trials, the unpatched prompt chose 274 names correctly. Injecting the molecular vector raised the total to 289, or 35.16%. Looking at individual changes shows why the difference was small.

![Figure 5. Changes in the highest-ranked name after intervention.](figures/choices.png)

*Figure 5. PRELIMINARY / EXPLORATORY. Each assignment of a donor to a triple contributes one decision. All 822 transitions had unique winners. The 51 changes between wrong answers affect the model's choice without improving accuracy.*

The same intervention site could carry identity. Replacing the slots with the model's own state for the correct name yielded 99.76% accuracy. A prediction given the spelling reached 59.73%. Both controls use the answer. Shuffled molecular fits reached 32.39%.

The same answer won for all three donors in 189 of 274 triples. No triple had three correct winners. These results are descriptive. The 7B tests concerned state matching. The planned 14B name-choice test remains unmeasured.

### Does the signal reach a language atlas?

Does the molecular geometry match a language representation built without a neural network? We repeated the three-way comparison in a 1,024-dimensional ZeroNN atlas constructed from word-piece co-occurrences in a partial 9.2-billion-token corpus. Here the reference targets are pooled name vectors. No model activations or outputs enter this calculation. Panel construction still used Qwen token lengths.

| Target or comparison | Stem-matched, 822 | Class-matched, 81 |
| --- | ---: | ---: |
| Molecular graph to ZeroNN | 37.96% | 46.91% |
| Shuffled reference pairs, four fits | 32.51% | 30.25% |
| Fixed query edges to ZeroNN | 37.23% | 48.15% |
| Molecular graph to Gaussian codes, eight draws | 38.98% | 40.74% |

*Table 1. PRELIMINARY / EXPLORATORY. Each dictionary defines its own candidates. The Gaussian control keeps the tokenizer, shared pieces and frequency weights, assigning a random direction to each token.*

Correct pairing helped by 5.44 points over shuffled fits on the primary set. We could not distinguish the result from random token codes. The ZeroNN difference was −1.02 points (95% interval −4.15 to +2.17). A route through shared spelling remains plausible even when the molecular side never receives a word.

---

## 7. Does retrieval imply a shared shape?

**PRELIMINARY / EXPLORATORY · Scaling study.** A systematic chemical name often spells out much of a molecule's structure. It offers a useful extreme case. If we supply enough reference pairs, can the map retrieve these names? If so, must the two geometries have the same shape?

We crossed five nested PubChem samples [13] with five molecular widths from 128 to 2,048 on a single draw. We then varied the number of structures paired with systematic names and the dimension of the fitted map. The test asked whether the correct name ranked in the top ten among 512 candidates in the language atlas. Random ranking gives 1.95%.

| Molecular anchors | 768 paired names | One name per anchor |
| ---: | ---: | ---: |
| 1,280 | 57.23% | 61.52% |
| 5,000 | 52.54% | 67.77% |
| 10,000 | 51.37% | 69.73% |
| 50,000 | 54.69% | 75.00% |
| 100,000 | 50.39% | 70.12% |

*Table 2. PRELIMINARY / EXPLORATORY. Top-ten retrieval at 256 molecular dimensions and 128 map dimensions. The last column increases the pairing budget along with the graph. Additional pairs also change the principal directions fitted on the references.*

At fixed pairing budget, adding structures gave no consistent improvement. At 100,000 anchors, supplying all the names improved retrieval by 19.73 points. Widening both the molecule and the map to 512 dimensions brought it to 472 of 512 (92.19%), the strongest observed adaptive setting. Fixed edges found the same 472. A post hoc neighbor vote found 468. Random token codes found 480 in their own dictionary. None of the 25 primary fits reached the force tolerance of 0.00001 in 12 steps. Longer runs changed the apparent loss at 2,048 dimensions. The sweep establishes no universal ceiling. A wider representation may require a different solver budget.

### A direct test of the stronger geometric claim

**PROVEN (Lean 4).** Suppose a single linear isometry sends two unit molecular vectors within distances e and f of their paired unit language vectors. The two within-domain cosines can differ by at most e + f. Inner products are preserved by the map, and changing each endpoint contributes at most its displacement. Even perfect first-place retrieval can coexist with a violation of exact isometry.

**PRELIMINARY / EXPLORATORY.** In the strongest setting, two molecules had cosine −0.177 in the molecular space and 0.972 between their systematic names, a gap of 1.149. In one view the pair points in nearly the same direction. In the other it forms an obtuse angle. Any common isometry must therefore miss at least one original vector by at least 0.574 in Euclidean distance. Centering, projection and normalization change the question. They can reveal shared directions even when the original point clouds cannot coincide.

---

## 8. Can a one-atom move steer unfamiliar descriptions?

**PRELIMINARY / EXPLORATORY · Positional-isomer causal steering (M2D-L11, M2D-L13, M2D-L14, M2D-L15, M2D-L16).** To remove drug names, stems and composition cues, we held chemical formula and mass fixed and moved one halogen around a benzene ring across 900 locked, scaffold-disjoint L9 pairs in frozen Qwen2.5-7B (2–3, 2–4, 3–4), patching a blank prompt and scoring unfamiliar spatial continuations without ortho, meta, para or numbered labels (later extended to 900 brand-new unseen pairs and OLMo-2-1124-7B in M2D-L16).

M2D-L11 fitted a 32D map on 4,095 individual L8 references; blank-prompt replacement stayed at chance at cut14 (49.94% primary, 99.89% same-choice; 49.56% pooled, 88.44% same-choice) and cut7 (49.69% pooled, 68.28% same-choice; raw 50.00%, 100.0% same-choice). M2D-L13 switched to 960 within-scaffold L8 Morgan partner differences (pair_diff_l8_960) onto the rank-2 familiar plane; primary cut7 failed (0/3 gates, 47.00% / 46.89%), while diagnostic cut14 uncovered a paired reversal (69.67% vs 28.56% swapped) with individual accuracy pinned at 50.00% (100.0% same-choice) by default-label offset from replacing the neutral state with the calibration mean.

![Figure 6. Causal steering across positional-isomer gates, controls and depth.](figures/isomer_steering.png)

*Figure 6. PRELIMINARY / EXPLORATORY. Single-molecule accuracy on the 900 locked L9 isomer pairs in Qwen2.5-7B (Format A primary unfamiliar triplet vs Format B pooled sets; 95% CIs at cut14, Bonferroni 98.33% on secondary sites).*

M2D-L14 extended pair_diff_l8_960 steering to topology alongside Morgan across nine pre-registered gates (2/9 passed, 7/9 failed). On Format A's primary triplet at cut14, adding a unit-radius topological displacement onto the untouched neutral state (h + α Δh(x), α = 1.0) passed all 13 checks of **Gate S3-topo**: 61.83% [59.83, 63.89] individual, 71.00% [68.22, 73.78] paired, 54.3% same-choice, reversing under swap to 34.89% / 26.67% (+26.94 points) and beating sign-flip shuffles (+14.08), 15D descriptors (+11.11) and prior-calibrated replacement (+11.83, 100.0% same-choice). Subtracting one zero-molecule calibration-origin pass (mu-cal) passed all 13 checks of **Gate S4-A**: replacement individual accuracy rose from 50.00% to 76.67% [75.33, 78.00] while preserving its 83.22% [81.11, 85.33] paired assignment (0 paired decisions changed; common baseline cancels in pairs), 40.9% same-choice, swap 22.39% / 12.89% (+54.28; Morgan mu-cal 63.78% / 71.44%). **Gate S3-morgan** (57.06% / 62.00%, swap 41.89% / 34.89%) missed strict bounds (10/13). Static topology sharing frozen L8 anchors matched additive steering (63.78% / 71.33%; no static replacement arm ran for S4-A), tracing the gain to topology and origin control rather than query-time edge plasticity.

---

### Where single-token steering failed

**PRELIMINARY / EXPLORATORY.** Both pre-registered primary Format B gates (S1, S2) and all four co-primary/secondary Format B gates (S4-B, S5-cut18, S5-cut21, S5-ml14_20) — pooling eight independently authored full-sentence unfamiliar wording sets after a colon — failed across every cut and readout (48.57% to 51.76% individual; Table 3). Crucially, phrasing sensitivity also appeared inside Format A itself: on Format A's alternate unfamiliar triplet (“neighboring ring carbons…” / “ring carbons with…” / “ring carbons directly…”), the same three topological vectors reversed below chance: **44.72% individual / 41.22% paired** at cut14 additive, **45.00% / 40.78%** at cut14 replacement (mu-cal), and **44.06% / 42.11%** at cut21 additive.

| Gate and condition | Individual [CI] | Paired / Same | Verdict |
| --- | ---: | ---: | ---: |
| S3-topo · A primary cut14 topo add (prior-cal) | 61.83% [59.8, 63.9] | 71.00% / 54.3% | PASS |
| S4-A · A primary cut14 topo replace (mu-cal) | 76.67% [75.3, 78.0] | 83.22% / 40.9% | PASS |
| S3-morgan · A primary cut14 Morgan add | 57.06% [55.0, 59.1] | 62.00% / 57.9% | FAIL |
| S1 · B primary cut14 topo add (8 sets) | 50.22% [49.7, 50.8] | 50.88% / 77.5% | FAIL |
| S2 · B primary cut14 Morgan add (8 sets) | 50.46% [49.9, 51.0] | 50.72% / 77.5% | FAIL |
| S4-B · B co-primary cut14 topo replace (mu-cal) | 48.57% [47.8, 49.3] | 47.35% / 61.0% | FAIL |
| S5-cut18 · B secondary cut18 topo add (Bonf.) | 51.39% [50.7, 52.1] | 54.44% / 74.1% | FAIL |
| S5-cut21 · B secondary cut21 topo add (Bonf.) | 51.76% [51.1, 52.4] | 54.47% / 76.5% | FAIL |
| S5-ml14_20 · B secondary 4-layer add (Bonf.) | 50.90% [50.2, 51.6] | 52.74% / 77.8% | FAIL |

*Table 3. PRELIMINARY / EXPLORATORY. All nine pre-registered M2D-L14 gates on 900 locked L9 pairs in Qwen2.5-7B (zero test-set centering; 95% CIs at cut14, Bonferroni 98.33% CIs for S5). Format A gates score the primary unfamiliar triplet; the alternate Format A triplet reversed below chance at cut14 and cut21 (44.06%–45.00%).*

Format A's primary triplet branches immediately at token zero (“adjacent”, “carbons”, “opposite”), whereas Format A's alternate triplet shares three tokens (“ring carbons”) on contrast 3–4, and seven of eight Format B full-sentence sets share three to eleven opening tokens after the colon. Within Format B, the lone token-zero branching set (b4) reached 62.22% / 68.00% at cut21 (swap 38.94% / 38.44%), while a3 at cut18 reached 55.28% / 64.22% (swap 44.17% / 35.89%) despite eight shared tokens. Because Format A and Format B also vary prefix, calibration prompts and length, we next isolated shared prefix length directly in a controlled ablation (M2D-L15).

### Exploratory depth scaling and audit boundaries

**PRELIMINARY / EXPLORATORY (non-gating).** Extending Format A additive steering deeper (Bonferroni 98.33% CIs) drove cut21 topological steering on the primary triplet to 87.33% individual (85.61 to 89.00%) and 96.67% paired (95.22 to 98.00%), with 23.6% same-choice and swap reversal to 10.50% / 2.56% (static topology 88.89% / 97.33%; Morgan 71.33% / 79.22%; 15D descriptors 50.44%; shuffles 49.50% and 54.39%; familiar control 64.39% / 75.89%; alternate unfamiliar triplet 44.06% / 42.11%). Both cut18 (69.39% / 52.89% / 58.28%) and ml_14_20 (71.00% / 56.06% / 63.17%) steered all three Format A triplets above chance with swap reversals.

Three boundaries apply to M2D-L14. Calibration shuffles are independent ±1 sign flips across the 960 L8 pairs, not full reference permutations. Text-only oracles ran at batch size 3 versus batch size 60 for molecular arms (where BF16 drift reached 0.066 nats on Format A baselines), so M2D-L14 oracle rates serve only as qualitative ceilings (eliminated via matched batch-60 tiling in M2D-L15 and M2D-L16). Finally, M2D-L11 through M2D-L15 share the locked 900-pair L9 panel in a single frozen model, motivating fresh-panel and cross-family testing in M2D-L16.

---

### Why full sentences stalled, and how branch placement rescued them

**PRELIMINARY / EXPLORATORY · Prefix-length ablation (M2D-L15).** To test why single-token steering worked on Format A yet stalled on full-sentence Format B, M2D-L15 ran three blocks in frozen Qwen2.5-7B (BF16 d149729398, λ = 0.05, seed 20261219, 9,999 bootstrap draws), matching batch size 60 across all baselines, 3-row tiled oracles and 1,800-molecule arms (18/18 exact 0.0 parity checks, 0.0 tile spread, bit-exact match of all 54,000 Block 2 single-token scores to M2D-L14 Format B cut21). Four of six pre-registered gates passed (**P1**, **P2**, **P3**, **P5**) and two failed (**P4**, **P6**).

![Figure 7. Prefix-length decay, persistent-stream steering and branch-aligned rescue.](figures/prefix_branch.png)

*Figure 7. PRELIMINARY / EXPLORATORY. Left: Block 1 cut21 accuracy across three token-0-branching unfamiliar sets (d_prim, d_alt, d_num) as shared prefix length K increases on identical full sentences, comparing position-matched single-token patches, a fixed K=0 vector and persistent streaming (α = 1.0). Right: unmodified locked M2D-L9 sets (a1..b4) comparing Block 2 colon single on the full sentence (gray) to Block 3 branch placement on the diverging tail (teal: 6/8 passing overall, including b4 which already passed at the colon, plus pooled; rust: a2, a4 misses).*

In **Block 1** at cut21, appending a 10-token neutral clause before three token-0-branching unfamiliar sets (d_prim, d_alt, d_num) passed **Gate P1** (11/11) at K = 0: **79.11% [78.11, 80.11]** individual / **91.89% [90.85, 92.89]** paired (37.7% same-choice, swap 22.35% / 10.96%, +56.76 points), beating shuffles (+28.36), 15D descriptors (+28.54) and Morgan (+10.80 over 68.31%); K = 0 persistent streaming reached 88.17% / 94.74% (d_alt 98.3%). Sliding the position-matched patch backward across K = 0, 1, 3, 6 and 10 on identical full sentences passed **Gate P2** (4/4): accuracy attenuated sharply toward chance after one intervening token — **79.11%, 51.37% [50.19, 52.57], 47.56%, 48.02%, 47.20%** (paired 91.89% to 52.22%, 46.48%, 46.15%, 45.81%; K=0 minus K=10 = +31.91 points [30.39, 33.41], ρ = −0.90). Holding the K = 0 vector fixed reproduced the one-token drop (**79.11%, 52.94% [51.78, 54.15], 49.54%, 50.22%, 50.55%**), noting K = 1 retains a small residual above chance while the position-matched batch-60 oracle dipped (72.2% to 50.0% / 38.9% / 44.4%) before recovering to 72.2% at K = 10.

The **2 × 2 endpoint factorial** (single-token calibration vs. injection K = 0 or 10) isolated a second constraint: **cal K=0, inj K=0** scored **79.11%**, whereas **cal K=10, inj K=0** fell to **51.17% [50.06, 52.28]** individual (paired **50.85% [49.19, 52.52]**, oracle 50.0%), **cal K=0, inj K=10** scored **50.55%** (oracle 50.0%) and **cal K=10, inj K=10** scored **47.20%**. Cross-position transfer failed despite a small individual residual at cal K=10, inj K=0, showing position-dependent steering; token-role-dependent rotation or scaling remained a candidate explanation in M2D-L15 (measured directly in M2D-L16 below) because M2D-L15 metadata recorded calibration radii and singular values rather than inter-plane angles.

---

### Persistent stream, branch placement and depth bounds

**PRELIMINARY / EXPLORATORY.** We next tested two rescue mechanisms: broadcasting the colon-calibrated displacement across all post-prefix tokens without knowing continuation wording, versus placing a single-token patch at each set's branching stem with position-matched recalibration (Table 4).

| Gate and condition | Individual [CI] | Paired / Same | Verdict |
| --- | ---: | ---: | ---: |
| P1 · B1 cut21 K=0 single (3 sets, 11/11) | 79.11% [78.1, 80.1] | 91.89% / 37.7% | PASS |
| P2 · B1 cut21 K=0–10 decay (ρ=−0.90, 4/4) | 79.1% to 47.2% | 91.9% to 45.8% | PASS |
| P3 · B1 cut21 K=10 stream α=1 (12/12) | 62.93% [61.9, 63.9] | 71.93% / 44.5% | PASS |
| P4 · B2 cut21 Format B stream (a1..b4, 6/12) | 53.30% [52.8, 53.8] | 56.90% / 71.3% | FAIL |
| P5 · B3 cut21 branch-aligned a1..b4 (13/13) | 70.94% [70.4, 71.5] | 81.19% / 45.8% | PASS |
| P6 · Cut14 continuity (P6a / P6b, 0/2) | 53.04% / 53.25% | 54.78% / 58.43% | FAIL |

*Table 4. PRELIMINARY / EXPLORATORY. All six pre-registered M2D-L15 gates on 900 locked L9 pairs in frozen Qwen2.5-7B (batch-60 matched, 9,999 bootstrap draws; 95% CIs on P1–P5, Bonferroni 97.5% CIs on P6). P6 col. 3 reports P6a / P6b paired accuracy (same-choice 56.7% / 73.8%).*

On Block 1 at K = 10, persistent-stream broadcasting (h[:, patch_pos:, :] += Δh) passed all 12 checks of **Gate P3**: **62.93% [61.93, 63.89]** individual and **71.93% [70.63, 73.15]** paired accuracy (44.5% same-choice, swap 38.17% / 30.26%), gaining +15.72 points [14.18, 17.20] over K = 10 single-token. Internally, however, d_prim reversed to 40.33% while d_alt (70.94%) and d_num (77.50%) drove the pooled gain. Applied wording-blind at the colon across heterogeneous Format B sentences (**Block 2**, a1..b4), the same persistent stream failed **Gate P4** (6/12): **53.30% [52.80, 53.80]** individual and **56.90% [55.94, 57.86]** paired accuracy (swap 47.08% / 44.88%, +1.54 points over colon single 51.76%; matched batch-60 text oracle 50.00%), helping b4 (70.3%), a4 (60.4%), b1 (55.9%) and familiar (60.9%) while reversing a1 (45.1%), a2 (45.2%) and b3 (46.1%).

Changing zero characters of the eight locked M2D-L9 full-sentence sets (**Block 3**, a1..b4), moving the single-token patch to each set's three-way longest common opening stem and recalibrating there passed all 13 checks of **Gate P5**: **70.94% [70.42, 71.46]** individual and **81.19% [80.44, 81.96]** paired accuracy on diverging tails (swap 31.13% / 22.18%, 45.8% same-choice, 15D descriptors 50.38%, max shuffle 52.39% / 54.38%, beating Morgan 61.55% by +9.40 points), matching the batch-60 text-only exact oracle on individual accuracy (70.94% vs. 70.83%) and exceeding it on paired accuracy (81.19% vs. 75.00%). On the strictly matched full-sentence scoring window (full_mean_lp), branch alignment gained **+18.72 points [+18.02, +19.40]** (70.47% versus 51.76% colon single). Branch placement with position-matched recalibration brought five additional sets above both thresholds (individual > 55% and swap < 45%) — b3 (94.7%), a1 (86.4%), b2 (79.2%), b1 (70.7%) and a3 (69.4%) — so six of eight passed overall, including b4 (62.2%), which already branched at the colon, alongside controls example (85.3%) and familiar (95.1%). Two sets missed: a2 (53.7%, whose 2–3 contrast retains two shared tokens “ share a” and scored 50.0%) and a4 (51.1%, where 3–4 reversed to 31.0%). Note that P5 combines branch placement with position-matched recalibration rather than moving a fixed colon vector.

Historical halfway depth (cut14, Bonferroni 97.5% CIs) failed **Gate P6** (0/2): **P6a** Block 1 K = 0 scored 53.04% (swap 46.85% / 44.26%, K=0 minus K=10 = +1.61 points) and **P6b** Block 3 a1..b4 scored 53.25% / 58.43% (swap 46.09% / 42.32%). In the three passing cut21 conditions with static controls (P1, P3 and P5; no static decay sweep ran for P2), static topology (topo_static_full) matched live query insertion descriptively (79.69% on P1, 62.61% on P3, 70.46% on P5; both share frozen L8 anchors while partner and query rows differ under insertion). M2D-L15 still evaluates on the locked 900-pair L9 panel in a single frozen model.

---

### Fresh unseen molecules and a second model family

**PRELIMINARY / EXPLORATORY · Fresh-panel & cross-family generalization (M2D-L16).** Without refitting a single anchor of the frozen L8 4,095-anchor manifold (0.0 anchor drift), M2D-L16 built **L16_FRESH** — 900 brand-new isomer pairs (1,800 molecules, 900 unique scaffolds, 22 fresh PubChem shards, excluding all 125,652 historical keys and 78,068 scaffolds across M2D-L1..L9) — and tested two Apache-2.0 base model families at matched 75% depth (batch-60 matched, 27/27 exact 0.0 GPU parity checks, 60/60 bit-exact Qwen-to-L15 shared arrays): **Qwen/Qwen2.5-7B** (cut21) and **allenai/OLMo-2-1124-7B** [15] (Olmo2ForCausalLM, post-norm + QK-norm, cl100k BPE, 32 layers, d = 4096, 4T-token OLMo-mix-1124 + Dolmino-mix-1124 open training mix; without claiming proven zero-overlap web-corpus independence) at primary **cut24** and 62.5% diagnostic **cut20**. All six pre-registered gates passed (**G1–G6**, 65/65 checks; Table 5).

![Figure 8. Cross-family prefix-length decay and L16_FRESH full-sentence steering.](figures/cross_family.png)

*Figure 8. PRELIMINARY / EXPLORATORY. Left: OLMo-2 cut24 Block 1 accuracy on L16_FRESH across prefix length K, contrasting position-matched patches (teal), fixed K=0 vector (dark dashed, 79.0% at K=1) and K=0/K=10 streaming (rust squares). Right: L16_FRESH sets (a1..b4) comparing OLMo-2 colon (gray) to branch placement (teal: 6/8 overall, including 6/7 nonempty stems; rust: b4, a4 inverted; asterisks mark sets whose 2–3 contrast retains two shared tokens) against Qwen2.5 cut21 (open dark squares).*

**Fresh-panel replication with comparable performance in Qwen2.5-7B.** On unseen L16_FRESH at cut21, Block 1 K = 0 passed **Gate G1** (11/11: **80.54% [79.57, 81.50]** / **91.89% [90.85, 92.93]**, swap 22.70% / 11.26%, contrasts 74.2% / 87.4% / 80.1%, max shuffle 56.57%, descriptors 50.67%), tracking locked L9 (79.11% / 91.89%). Branch-aligned Block 3 (a1..b4) passed **Gate G2** (13/13: **70.44% [69.89, 70.99]** / **80.33% [79.53, 81.15]**, +17.90 points matched over colon 52.08%, same 6/8 sets including b4). This gives fresh-panel replication with comparable performance, not a formal equivalence proof of zero overfitting.

**Cross-family replication in OLMo-2-1124-7B.** At cut24, OLMo-2 passed all four gates: Block 1 K = 0 on L16_FRESH passed **Gate G3** (11/11: **79.56% / 89.52%**, swap 21.72% / 11.85%, contrasts 76.6% / 93.4% / 68.7%, d_prim 99.4%); position-matched decay passed **Gate G4** (4/4: **79.56%, 56.27%, 51.41%, 50.33%, 55.54%**, K=0 minus K=10 = **+24.02 points**, ρ = −0.70 despite the nonmonotonic K = 10 rebound); and branch-aligned a1..b4 passed closely on both L16_FRESH (**Gate G5**, 13/13: **69.62% / 73.54%**, +22.45 points matched over colon 44.94%, exceeding batch-60 oracle 68.75% / 70.83%) and locked L9 (**Gate G6**, 13/13: **69.41% / 73.60%**, +21.44 points matched). At 62.5% depth (cut20), OLMo-2 L16_FRESH branch steering held at **69.26% / 73.11%** (swap 31.88% / 28.16%, oracle 62.50% / 75.00%).

---

### Cross-family mechanics, plane rotation and standing bounds

**PRELIMINARY / EXPLORATORY.** Table 5 summarizes all six pre-registered M2D-L16 gates alongside the cross-family mechanistic contrasts and direct 2D inter-plane geometry measurements.

| Gate and condition | Individual [95% CI] | Paired / Swap | Verdict |
| --- | ---: | ---: | ---: |
| G1 · Qwen cut21 L16 B1 K=0 (11/11) | 80.54% [79.6, 81.5] | 91.89% / 22.7% | PASS |
| G2 · Qwen cut21 L16 B3 a1..b4 (13/13) | 70.44% [69.9, 71.0] | 80.33% / 30.5% | PASS |
| G3 · OLMo-2 cut24 L16 B1 K=0 (11/11) | 79.56% [79.0, 80.1] | 89.52% / 21.7% | PASS |
| G4 · OLMo-2 cut24 L16 K=0–10 (4/4) | 79.6% to 55.5% | ρ=−0.70 / +24.0 | PASS |
| G5 · OLMo-2 cut24 L16 B3 a1..b4 (13/13) | 69.62% [69.2, 70.0] | 73.54% / 30.9% | PASS |
| G6 · OLMo-2 cut24 L9 B3 a1..b4 (13/13) | 69.41% [69.0, 69.8] | 73.60% / 30.5% | PASS |

*Table 5. PRELIMINARY / EXPLORATORY. All six pre-registered M2D-L16 gates (65/65 checks PASS; batch-60 matched, 9,999 stratified bootstrap draws, 95% CIs, zero L8 anchor refitting). Col. 3 shows paired accuracy and swap individual accuracy (G4 reports Spearman ρ and K=0 minus K=10 individual points). Matched full-window gains: G2 +17.90, G5 +22.45, G6 +21.44 points.*

**Distinct cross-family mechanics and complementary breadth.** OLMo-2 is not a carbon copy of Qwen2.5. First, OLMo-2's fixed-K=0 vector survived across K = 1 (**78.98% / 90.96%**) and K = 3 (**58.22%**) before dipping slightly below chance at K = 6 (**48.77% [47.61, 49.94]**; Qwen2.5 dropped to 52.56% at K = 1 on L16_FRESH), and cross-position cal K=10 injected at K = 0 retained substantial signal (**68.89% / 80.59%**, swap 34.54%, oracle 66.7%, versus 49.59% in Qwen2.5). Second, K = 10 persistent streaming reversed below chance in OLMo-2 (**43.48% [42.69, 44.26]** individual / **41.48%** paired, swap 51.81%, versus 62.54% in Qwen2.5), whereas OLMo-2 Block 2 colon streaming retained modest signal (**55.07% / 56.93%**, swap 45.96%, oracle 52.08%). Third, branch placement produced a **complementary 6/8 breadth profile** across families (Figure 8B): in OLMo-2, **6 of the 7 nonempty-stem primary sets** (a1, a2, a3, b1, b2, b3 — led by a3 at 96.4% / 99.9% and b1 at 92.8% / 97.9%) passed the branch-aligned two-condition breadth criterion (5 newly crossed the 55% individual threshold since a1 already scored 58.11% on L16 and 57.44% on L9 at the colon, where no Block 2 single-token swap arm ran to evaluate two-condition breadth), whereas a4 (31.6%, swap 64.4%, four-token stem) and b4 (40.2%, swap 55.4%, empty stem) systematically inverted (controls: example 83.4%, familiar 99.1%).

**Directly measured 2D inter-plane principal angles.** Closing M2D-L15's open geometric question, direct SVD of orthonormal 2D calibration bases measures large position-dependent plane rotation in both architectures, alongside separate mean cosines between corresponding normalized centered site vectors. After one token (K = 0 vs K = 1), principal angles reach **40.4° / 50.9°** (mean centered 3-site cosine +0.700) in Qwen2.5 cut21 and **45.6° / 49.9°** (+0.667) in OLMo-2 cut24. By K = 3 (OLMo-2 71.3° / 73.7°, mean cosine **+0.301**; Qwen 77.0° / 79.4°, +0.205) and K = 10 (“on” vs “:”), rotation reaches **70.42° / 75.52°** (cos **+0.298**) in Qwen2.5 cut21 and **67.89° / 74.39°** (cos **+0.315**) in OLMo-2 cut24 (cut20: 67.41° / 67.77°, +0.379). Every primary nonempty Block 3 stem (a1..b3) rotates **58°–85°** from the colon basis (65.8°–78.5° Qwen, 58.2°–84.8° OLMo-2), whereas OLMo-2's familiar control rotates less (**43.32° / 53.31°**, +0.665; b4 at K = 0 is 0.00° / 0.00°, +1.000). Both models thus exhibit steep ~68°–76° rotation across syntactic positions despite nearly matching mean site cosines (+0.298 vs +0.315), leaving the causal basis of OLMo-2's stronger cross-position transfer open while confirming position-matched branch recalibration as the reliable full-sentence method tested here.

**Standing limitations.** Across all five passing conditions with static controls (G1, G2, G3, G5, G6), descriptive static topology (topo_static_full, sharing frozen L8 anchors while partner/query rows differ under insertion) matched live insertion (80.78% vs 80.54%, 70.66% vs 70.44%, 79.44% vs 79.56%, 70.26% vs 69.62%, 69.86% vs 69.41%). Wording-blind colon steering remained weak or inconsistent in both models (52.08% Qwen single; 44.94% OLMo-2 single; 55.07% OLMo-2 stream), and set a4 failed in both families (48.67% Qwen, 31.61% inverted OLMo-2).

---

## 9. How far beyond language?

A class prototype sufficed to change a generated drug class, and within shared stems the molecular advantage vanished after subtracting spelling. On fixed-formula isomers, canceling composition and preserving origin passed Format A's primary triplet (M2D-L14), while M2D-L15 isolated a position-dependent barrier (79.11% to 51.37%, ρ = −0.90) and rescued 6/8 sets via branch placement at cut21 (70.94% / 81.19%; cut14 failed). M2D-L16 (6/6 gates, zero anchor refitting) gave fresh-panel replication with comparable performance on 900 unseen pairs in Qwen2.5-7B (80.54%; 70.44% / 80.33%) and generalized to OLMo-2-1124-7B (cut24: 79.56%; 69.62% / 73.54% fresh and 69.41% / 73.60% locked, complementary 6/8 sets; cut20: 69.26%) while measuring ~68°–76° inter-plane rotation. Mechanics diverged (OLMo-2 fixed-K=0 survival 78.98% at K = 1, cross-position 68.89%, K = 10 stream 43.48%), static topology matched live insertion on G1–G3 and G5–G6, wording-blind steering stayed weak, and a4 failed in both families.

### Three explanations still fit

**HYPOTHESIS.** A map fitted on paired examples can exploit several kinds of agreement at once.

| Explanation | What would distinguish it? |
| --- | --- |
| Chemists name related drugs alike. | Spelling and shared word pieces should predict much of the match. |
| Models learn how structures are described. | Steering should persist on unfamiliar descriptions without identifying labels. |
| Both domains preserve common relations. | Directions should transfer wording-blind, across naming systems and into free generation. |

**PRELIMINARY / EXPLORATORY.** Spelling predicts drug-name states. Beyond names, a companion retrieval paper [14] and M2D-L14–L16 show that canceling composition and aligning origin and branch position steer 6/8 unmodified unfamiliar full-sentence sets across unseen molecules and a second model family. Yet steering stays position-dependent across ~68°–76° rotated planes, fails wording-blind from a single colon vector, fails on a4 in both families, and shows no live-over-static topology gain.

Text2Mol [9] studies retrieval; MolCA [12] trains a graph-to-LLM projector. We ask how far an analytic source and linear fit go. Similarity depends on allowed maps [10], and interventions depend on site, origin, prefix position and phrasing [11]. Shifting log probabilities shows causal leverage along a calibrated plane, not native basis recovery.

### A result that would change the interpretation

**HYPOTHESIS.** Test wording-blind steering without per-set branch calibration — via multi-position transport across rotated syntactic roles, multi-layer steering or free generation — and extend beyond benzene halogens to new scaffolds, 3D stereochemistry and non-English descriptions, comparing against shuffles, swaps, descriptors, fingerprints and static geometry.

If steering cannot bridge ~70° syntactic-role rotations without per-set recalibration or fails on new chemical relations, it remains a local branch-aligned channel. If it survives both, we can map which invariants hold across models.

The molecule contributed no words, though reference pairs still anchored a 2D plane between chemistry and text. A topological vector causally steers unmodified unfamiliar full sentences across fresh molecules and a second model family when origin, composition and branch position are controlled; wording-blind transport, free generation and live-over-static advantage remain open.

---

## Appendix A. Constructing the map

### A.1 Molecular measurements

**MEASURED (Audited) for E7c · PRELIMINARY / EXPLORATORY for I5.** Two-dimensional refers to connectivity. The source uses no conformer coordinates. Morgan fingerprints at radii two and three (ECFP4 and ECFP6, 2,048 bits each) encode local neighborhoods [4]. MACCS keys test specified substructures. We compare each binary vector by the fraction of bits in the union that are shared. Let the three similarities be T4, T6 and M. For a pair of standardized 15-component descriptor vectors a and b, the edge score is

**K = 0.45 T4 + 0.25 T6 + 0.20 M + 0.10 exp(−||a − b||² / 30).**

We standardize descriptors using the reference graph. They include weight, ring counts, polarity, predicted partition coefficient (MolLogP) and drug-likeness (QED). The latter terms use empirically informed quantities [5, 6]. A direct ECFP4 control uses the fingerprint without the graph optimization.

### A.2 What changes during insertion

**PRELIMINARY / EXPLORATORY.** In I5 we kept the 25 highest similarities per anchor, symmetrized by taking the larger weight and normalized by degree. Let Z have N unit rows and let K now denote this normalized coupling. The Coherence Capital objective multiplies tr(ZᵀKZ) by the square root of the participation ratio N² / ||ZᵀZ||², where the matrix norm is Frobenius. Neighbor alignment raises the first factor. Concentration into very few directions lowers the second.

The fixed anchor geometry used a budget of 12 Riemannian L-BFGS steps. For an incoming molecule we solved a local unit-sphere quadratic with the anchor coordinates held fixed. In the anchor covariance basis the solution has components bⱼ / (λⱼ + μ), with b the neighbor pull, λ the scaled spectrum and μ chosen to give unit norm.

Only the incoming edges adapted. With w an edge weight, c the current cosine and I the modified Bessel functions, each coherence learning rule (CLR) step adds (c I₁(w)/I₀(w) − 2w/25)/8 to w. We recomputed the position after updates. The measured relative edge change was 0.261. The fixed control skipped all eight updates. Neither procedure could add a neighbor outside the initial 25.

### A.3 What the paired fit can learn

**PRELIMINARY / EXPLORATORY.** For I5, project each centered view onto its first 256 reference principal directions and normalize each row. For paired matrices X and Y, an SVD of XᵀY = UΣVᵀ gives Q = UVᵀ minimizing ||XQ − Y|| over orthogonal maps, including reflections. Lift the predicted direction through the target basis and restore the reference mean radius and center. The two-stage route fits two maps on the same 768 references, first to a language atlas and then to the recipient. Section 6 stops after the first map.

---

## Appendix B. Sampling and inference

### B.1 Historical class experiment

**MEASURED (Audited).** E7c used a fixed-coupling Nematic Lohe baseline. Validation selected γ = 10 from three repulsion strengths and map widths 128, 128, 32, 96 and 96 for Falcon3-7B, Gemma-2-9B, Llama-3-8B, Mistral-7B and Qwen2.5-7B respectively. Patches used zero-based block indices 6, 12, 7, 9 and 8. We scored greedy completions using a fixed synonym list with negation checks. The wrong class excluded the base and target classes and matched the broader category when possible. Initial data cleaning used test-set leakage diagnostics before model evaluation. The 10,000 bootstrap draws retained all five recipients per pair. Pairs can share drugs. On 17 novel-scaffold pairs the graph reached 15.29%, a wrong class 2.35% and names alone 31.76%. Both contrasts were inconclusive.

### B.2 Fresh panel

**PRELIMINARY / EXPLORATORY.** From 16,784 ChEMBL 37 records with maximum phase at least one we required a single small molecule, 4–50 heavy atoms, 4–22 ASCII letters in the name and at most six Qwen tokens. We excluded 109,196 historical connectivity keys including all anchors. We also excluded historical drug names and IDs, shared multi-ring Murcko scaffolds and fingerprint similarity T4 of at least 0.40 to prior named panels, including the 768 references.

Of 3,503 eligible records, we took at most one per connected component (2,264 components using the same scaffold or similarity rule). We maximized complete Anatomical Therapeutic Chemical (ATC) prefix triples first, then stem triples. A field can list several stems. Two fields cover 60 of 274 triples. Matching does not ensure identical pharmacology. Of the 903 selected drugs, 536 still had T4 of at least 0.40 to an unlabeled anchor and 165 shared a qualifying scaffold with one. Pretraining overlap is unknown.

### B.3 Primary tests on the 274 stem triples

**PRELIMINARY / EXPLORATORY.** We used equal triple weights. For paired differences d with mean m, sum d − m within each stem. The standard error is the root sum of squares of these 100 sums times √(100/99), divided by 274. We used one-sided t tests with 99 degrees of freedom. Holm correction retained all 12 planned slots, treating the six unmeasured 14B tests conservatively as p = 1. The 10,000-resample percentile intervals use whole triples (seed 891685). They are descriptive and omit dependence across triples sharing stems.

| 7B comparison | Original state | Spelling residual |
| --- | ---: | ---: |
| Both cyclic donor swaps, averaged | 2.78 × 10⁻⁷ | 1.000 |
| Four shuffled reference fits, averaged | 1.81 × 10⁻⁵ | 1.000 |
| Fixed edges | 0.168 | Unplanned |
| Direct fingerprint | 0.421 | Unplanned |

*Table 6. PRELIMINARY / EXPLORATORY. Conservative upper bounds on adjusted p values. Each shuffle pairs every reference with a different target.*

---

## Appendix C. What the controls establish

### C.1 Why the donor swap is one test

**PROVEN (Lean 4).** Let each row of a three-by-three matrix distribute one unit of credit over the answers, splitting ties. Let A be average diagonal credit. The two cyclic reassignments of donors cover all six off-diagonal entries exactly once. Their mean score W is (1 − A)/2. Thus A − W = (3A − 1)/2. Beating this comparator means exceeding one third. These two statements supply one piece of evidence. A constant answer preference gets exactly one third. The theorem assumes row sums of one and certifies no empirical outcome.

### C.2 Development decisions and generalization

**PRELIMINARY / EXPLORATORY.** Before I5 we tried to tell apart two mechanisms within a class. Across three models and 119 pairs the midpoint molecular intervention selected 49.16% of assignments (descriptive interval 43.70 to 54.62%). A calibration study using the model's own named states led us to patch the full span after a quarter of the blocks. This site gave no clear molecular win. Neither a subsequent 18-pair spelling comparison nor a 21-triple study established reliable identity transfer under tighter matching.

A size pilot reused those 21 triples on five Qwen2.5 models from 0.5B through 14B parameters. On 63 donor assignments, the 14B route through ZeroNN ranked 30 names correctly against 27 with Gaussian codes. The difference was uncertain. This pilot motivated a separate 14B prediction on the new panel. Only the 7B recipient has run on that panel. The data establish no law relating recipient size to transfer.

### C.3 Choices, spelling and word pieces

**PRELIMINARY / EXPLORATORY.** We used frozen BF16 Qwen2.5-7B base weights. The host prompt places “Drug: unknown” and “Drug name:” on consecutive lines. Inputs right-align the subject in six positions using space padding. We flatten the six residual vectors for matching by centered cosine. Candidate names are teacher-forced, scoring the mean log probability of their tokens under the patched prefix. Tolerances for shared credit are 10⁻¹⁰ for cosine and 10⁻⁶ for log scores. A separate spelling predictor uses binary character unigrams, bigrams and trigrams including boundaries. Residual targets are the native vectors minus this prediction, normalized to unit length.

We added the standalone language comparison as a descriptive diagnostic before opening the 7B results. The ZeroNN atlas uses a five-token window on 9,200,205,696 tokens. We pooled GPT-2 word pieces with frequency weight 0.0001 / (0.0001 + p) for token frequency p. A random token dictionary assigns the same code to every occurrence of each word piece. It loses corpus geometry while retaining overlap between names. No language model scores this comparison.

---

## Appendix D. Positional-isomer causal steering

### D.1 Topological ring geometry and differential injection

**PRELIMINARY / EXPLORATORY.** M2D-L11 calibrated a 32-dimensional map on 4,095 individual L8 references. For M2D-L13 (historical Morgan source) and M2D-L14 (extending to topology), the 256-dimensional topological source combines 2,048-bit AtomPair fingerprints, a 12-bin halogen shortest-path histogram and 10 graph-Laplacian effective-resistance moments over 4,095 L8 anchors settled by Coherence Capital (static queries share these frozen L8 anchors). At each model cut, the three familiar calibration states define a centered rank-2 orthonormal plane B, mean μ and native radius r. Ridge regression (λ = 0.05) maps the 960 within-scaffold L8 partner differences onto plane differences; an unseen L9 query centers by the L8 mean and normalizes to a unit direction u. Additive steering updates the untouched neutral residual stream to h + α r B u (α = 1.0) and scores continuations against the unpatched neutral prompt. Replacement applies μ + r B u and compares scoring against the unpatched prompt (prior-cal) versus a single zero-molecule pass at μ (mu-cal).

Each continuation is scored by per-token mean log-probability minus its calibration baseline (unpatched or μ-origin). For a pair with active sites (a, b), molecule A's two-candidate margin is d_A = s(A, a) − s(A, b) and molecule B's is d_B = s(B, b) − s(B, a). Individual accuracy averages credit(d_A) and credit(d_B), paired assignment scores credit(d_A + d_B) (canceling any common additive baseline across the two molecules), and same-choice rates score 1 when d_A d_B < 0, with exact ties receiving 0.5 credit throughout.

### D.2 Panel disjointness, bootstrap inference and shuffles

**PRELIMINARY / EXPLORATORY.** The locked L9 isomer dataset partitions 5,955 unique Bemis–Murcko scaffolds and 7,815 unique connectivity keys with zero overlap across 4,095 L8 references, 960 L8 calibration pairs and 900 L9 test pairs (100 per halogen × contrast stratum), reused across M2D-L11 through M2D-L15 (and as the cross-family bridge in M2D-L16 G6). M2D-L16 constructed L16_FRESH — 900 brand-new pairs (1,800 molecules, 900 unique scaffolds, 100 per cell) selected deterministically by SHA-256 order from 22 never-previously-scanned PubChem shards (shard_020–shard_041, pinned revision d4240af10b), excluding all 125,652 historical connectivity keys and 78,068 Bemis–Murcko scaffolds across M2D-L1..L9 and embedding inductively onto frozen L8 anchors (0.0 anchor drift; L9 self-check max error 2.98 × 10⁻⁸ topological, 7.91 × 10⁻⁵ descriptors). All three experiments use 9,999 stratified whole-pair bootstrap draws (seeds 20261218, 20261219, 20261220; λ = 0.05; 95% CIs on primary gates, Bonferroni 98.33% for M2D-L14 S5 and 97.5% for M2D-L15 P6). Shuffles apply independent ±1 sign flips across the 960 L8 pairs rather than full permutations; contrast-conditioned swaps refit three label-exchanged regressions routed by contrast.

### D.3 Causal parity, cross-family checkpoints and principal angles

**PRELIMINARY / EXPLORATORY.** M2D-L14 through M2D-L16 ran frozen BF16 Qwen/Qwen2.5-7B (d149729398, SDPA, 28 layers, d = 3584); M2D-L16 added frozen BF16 allenai/OLMo-2-1124-7B (7df9a82518, Olmo2ForCausalLM, post-norm + QK-norm, cl100k BPE, SDPA, 32 layers, d = 4096, primary cut24 = 75%, diagnostic cut20 = 62.5%). Both tokenizers gave identical prompt boundaries (pb_len = 23, Block 3 stems K = 4, 7, 8, 4, 9, 11, 3, 0, 3, 7; a2 and b1 keep K = 2 “ share a” on 2–3) and exact 0.0 GPU parity (4 sites in L14; 18/18 checks in L15; 27/27 across qwen/cut21, olmo2/cut24 and olmo2/cut20 in L16). After L14's 3-row oracle drift (0.0658 nats), L15 and L16 matched batch size 60 across baselines, oracles and molecular arms (0.0 tile spread, 54,000-score L15/L14 parity, exact 0.0 b4 diffs across all three L16 conditions, 60/60 bit-exact Qwen-to-L15 shared arrays). L16 computed 2D principal angles θ1, θ2 = arccos(σ(B_aᵀ B_b)) from orthonormal bases and separately computed mean 3-site cosines from corresponding normalized centered site vectors (locked commit 42d702c414).

---

## References and research materials

[1] M. Sharpe. *The Platonic Manifold. Coherence Capital Ascent, Algebraic Unification, and Sub-Millisecond Zero-NN Alignment of Language Models.* Companion manuscript, Project 89. [Source](https://github.com/project-89/platonic-manifolds/tree/main/papers/the_platonic_manifold)

[2] M. Huh, B. Cheung, T. Wang and P. Isola. *Position: The Platonic Representation Hypothesis.* ICML, 2024. [Proceedings](https://proceedings.mlr.press/v235/huh24a.html)

[3] G. B. Karet. *How Do Drugs Get Named?* AMA Journal of Ethics, 2019. [Article](https://doi.org/10.1001/amajethics.2019.686)

[4] D. Rogers and M. Hahn. *Extended-Connectivity Fingerprints.* Journal of Chemical Information and Modeling, 2010. [Article](https://pubmed.ncbi.nlm.nih.gov/20426451/)

[5] S. A. Wildman and G. M. Crippen. *Prediction of Physicochemical Parameters by Atomic Contributions.* Journal of Chemical Information and Computer Sciences, 1999. [Article](https://doi.org/10.1021/ci990307l)

[6] G. R. Bickerton et al. *Quantifying the chemical beauty of drugs.* Nature Chemistry, 2012. [Article](https://doi.org/10.1038/nchem.1243)

[7] B. Zdrazil et al. *The ChEMBL Database in 2023: a drug discovery platform spanning multiple bioactivity data types and time periods.* Nucleic Acids Research, 2024. [Article](https://doi.org/10.1093/nar/gkad1004)

[8] Qwen Team. *Qwen2.5 Technical Report.* 2024. [Preprint](https://arxiv.org/abs/2412.15115)

[9] C. Edwards, C. Zhai and H. Ji. *Text2Mol: Cross-Modal Molecule Retrieval with Natural Language Queries.* EMNLP, 2021. [Proceedings](https://aclanthology.org/2021.emnlp-main.47/)

[10] S. Kornblith, M. Norouzi, H. Lee and G. Hinton. *Similarity of Neural Network Representations Revisited.* ICML, 2019. [Proceedings](https://proceedings.mlr.press/v97/kornblith19a.html)

[11] F. Zhang and N. Nanda. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.* 2023. [Preprint](https://arxiv.org/abs/2309.16042)

[12] Z. Liu et al. *MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Adapter.* EMNLP, 2023. [Proceedings](https://aclanthology.org/2023.emnlp-main.966/)

[13] S. Kim et al. *PubChem 2023 update.* Nucleic Acids Research, 2023. [Article](https://pubmed.ncbi.nlm.nih.gov/36305812/)

[14] M. Sharpe. *From Molecular Graphs to Words.* Companion working draft, Project 89. [Source](https://github.com/project-89/platonic-manifolds/tree/main/papers/drafts/molecular_geometry/structure_to_words)

[15] Team OLMo et al. *2 OLMo 2 Furious.* 2025. [Preprint](https://arxiv.org/abs/2501.00656)

### Data and code availability

The draft draws on the local [Project 89 repository](https://github.com/project-89/platonic-manifolds). It includes the experiment code, score archives, protocols, formal statements and reviews indexed in the reproduction guide. The class replay starts with saved hit vectors; pair identifiers and some secondary masks were absent from the archive. The fresh drug study and positional-isomer steering suite (M2D-L11, M2D-L13, M2D-L14, M2D-L15, M2D-L16) preserve tracked JSON receipts and locally archived score arrays. The draft bundle includes an offline replay verifying all pinned receipts and recomputing M2D-L14, M2D-L15 and M2D-L16 gates directly from raw log probabilities when archived locally, plus the source for every figure.

Molecular drawings were generated with RDKit from [ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/about) release 37. The ChEMBL subset and derived data are covered by [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). These experiments concern representations and offer no clinical guidance.
