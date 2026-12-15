# A Molecule Without Its Name

*Can a two-dimensional molecular graph steer a language model?*

Michael Sharpe · Project 89 / Green Loom Association

Working draft · December 2026

## Abstract

Can a language model recognize a drug from a vector built without words? We construct the vector from a two-dimensional bond graph, withholding the drug's name, description and class. We fit a map into a frozen language model using other molecules paired with their names. Across five models, injecting this vector elicited the donor drug's class in 34.68% of trials, against 2.03% for a wrong-class donor. The graph had no clear advantage over name features alone (30.89%). Class prototypes did better (41.01%). Could the vector distinguish individual drugs? In three-way tests on 822 held-out drugs, it matched the correct Qwen2.5-7B name state 44.65% of the time (chance 33.33%, shuffled pairs 33.97%). It showed no reliable advantage over a fingerprint baseline at 40.88%. Subtracting a spelling-based prediction from the target erased the advantage over shuffling. At the output, the intervention yielded a net gain of 15 correct choices in 822 trials. Molecular structure can steer a language model through a map learned from named examples. How much transfers beyond naming conventions remains open.

## 1. Does the agreement begin with words?

Suppose we remove a drug's name from a question and leave a space where the name would have been. At that position inside a language model, we put a vector computed from the atoms and bonds of a molecule. What, if anything, can the model recover?

In *The Platonic Manifold* [1] we built a geometry of English from the relationships between words. We used coupled oscillators, without training a neural network. After fitting a rotation, we could use those coordinates to change factual answers in frozen language models. The network had arrived at useful relationships through gradient descent. We could reach some of the same relationships by another route.

That result left a question. Both routes started with words. Was the agreement a property of language, or was language recording relationships that could also be measured outside it?

A drug gives us two ways to begin the calculation. One side has a graph of atoms and bonds. The other has the state of a frozen model reading a drug name. We connect the two observations on reference drugs. Then we withhold the next name.

**Evidence status.** The historical class experiment is MEASURED (Audited). The new identity and language comparisons are PRELIMINARY / EXPLORATORY. A shared geometry beyond language is the HYPOTHESIS under test.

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

## 8. How far beyond language?

A class prototype sufficed to change a generated class. Within groups sharing a name stem, a molecular vector could still help identify which name the model had read. But a name itself carries clues to chemistry. Even random token codes preserve the fact that two names share pieces.

### Three explanations still fit

**HYPOTHESIS.** A map fitted on paired drugs can exploit several kinds of agreement at once.

| Explanation | What would distinguish it? |
| --- | --- |
| Chemists name related drugs alike. | Spelling and shared word pieces should predict much of the match. |
| Models learn how drugs are described. | The effect should extend to descriptions that omit identifying words. |
| Both domains preserve common relations. | Some directions should transfer across independent naming systems. |

**PRELIMINARY / EXPLORATORY.** Spelling clearly predicts name states. Evidence beyond names is weaker. After adjustment for wording, the association between molecular and language neighborhoods had opposite signs on two panels of English descriptions. In another test, structural directions helped on both structural and functional descriptions. A clean separation of structure and function did not replicate.

Text2Mol [9] studies retrieval from text. MolCA [12] trains a projector connecting a graph encoder to a language model. We ask how far an analytic source and an orthogonal fit can go. Similarity depends on the transformations allowed [10]. Intervention results depend on site and score [11]. Changing the output by replacing a state cannot establish that the model normally computes the injected representation.

### A result that would change the interpretation

**HYPOTHESIS.** Hold out whole naming families and structural scaffolds together. Have independent writers describe experimentally documented differences between matched molecules without using names, class terms or identifying fragments. Lock the descriptions and recipient sites before collecting scores. Test whether exchanging the injected structures exchanges the model's preferred descriptions in a second naming system and a second model family.

Compare against shuffled fits, spelling, class centers, fingerprints, fixed couplings and random token codes. A loss of transfer when names and shared wording go away would favor the naming account. If transfer persists, ask which relationships remain invariant under the change of vocabulary.

The molecule contributed no words. Someone still had to teach the map which reference molecules went with which names. The open question is how much of what crossed that boundary would survive if we named the world differently.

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

*Table 3. PRELIMINARY / EXPLORATORY. Conservative upper bounds on adjusted p values. Each shuffle pairs every reference with a different target.*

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

### Data and code availability

The draft draws on the local [Project 89 repository](https://github.com/project-89/platonic-manifolds). It includes the experiment code, score archives, protocols, formal statements and reviews indexed in the reproduction guide. The class replay starts with saved hit vectors. Pair identifiers and some secondary masks were absent from the archive. The fresh study preserves individual scores and cohort assignments. The draft bundle includes an offline replay and the source for every figure.

Molecular drawings were generated with RDKit from [ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/about) release 37. The ChEMBL subset and derived data are covered by [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). These experiments concern representations and offer no clinical guidance.
