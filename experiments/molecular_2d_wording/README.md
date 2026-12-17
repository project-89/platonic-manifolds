# Same molecules, unfamiliar descriptions

## Story Emerging from the Data

We taught the map the terms chemists use for where an atom sits
on a ring. Could it recognize the same relationship expressed in
ordinary language? The familiar terms worked again on fresh molecules.
Changing just the answer sentences brought performance back to around
guessing. Even our suggested wording about adjacent and opposite
sites gave poor results.

For most pairs the reader chose the same new sentence twice. Also,
in the language map alone, changing a familiar label barely pointed
in the same direction as changing the corresponding description.
There is a language problem here even before the molecular map has
to find a match. The next step is to check whether a reader given
only text can pick out the same relationship across ways of saying it.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M2D-L9** · [Paper](../../papers/drafts/molecular_geometry/structure_to_words/main.pdf)
· [Interactive results](../../results/molecular_2d_wording/comparison.html)
· [Protocol](PROTOCOL.md) · [Exact alternatives](prompts.json)
· [Review](REVIEW.md) · [Replay](REPLAY.md).

### The positive control passed and vocabulary transfer failed

Individual accuracy fell by 22.72 percentage points on the same
molecules, with a paired interval of 21.16–24.30 points. The primary
score was 14,097/28,800 repeated decisions on 900 pairs. The two
article draws gave 50.39% and 47.51%. Each question offers two
positions. Chance is 50% for a single choice or a forced assignment.

| Wording | Individual % [95%] | Assignment % [95%] | Both right | Both wrong | Same choice |
|---|---:|---:|---:|---:|---:|
| Familiar words | 71.67 [70.17, 73.17] | 94.22 [92.67, 95.61] | 43.33% | 0.00% | 56.67% |
| **New wording, primary** | 48.95 [48.55, 49.34] | 48.02 [46.91, 49.13] | 6.12% | 8.22% | 85.66% |
| Writer A | 48.74 [48.27, 49.20] | 47.17 [45.93, 48.40] | 6.32% | 8.85% | 84.83% |
| Writer B | 49.16 [48.69, 49.61] | 48.88 [47.64, 50.11] | 5.92% | 7.60% | 86.49% |
| Suggested example | 44.86 [44.00, 45.75] | 32.61 [30.44, 34.78] | 2.44% | 12.72% | 84.83% |

Both writers were below half overall. The 2 vs 4 comparison failed
the group requirement. The fixed within-element shuffle differed
by just +0.48 points in favor of the real fit, with an interval
crossing zero. In the wider null, 828/999 refits reached or exceeded
the observed score (upper-tail p = .829, central 95% range
47.82–52.11%). The bootstrap interval below half conditions on the
chosen texts and fitted tables. It does not establish a reliable
inverse mapping across fits. No other endpoint replaces the primary.

### Controls and contrasts

| Representation or control | Individual | Assignment | Gain of primary, points [95%] |
|---|---:|---:|---:|
| Chemistry text | 48.95% | 48.02% | — |
| Broader science | 50.46% | 51.55% | -1.51 [-1.97, -1.06] |
| Word order scrambled | 50.08% | 48.94% | -1.14 [-1.63, -0.64] |
| Weighted token counts | 48.93% | 45.62% | 0.02 [-0.42, 0.45] |
| Random token vectors | 50.03% | 50.15% | -1.08 [-1.49, -0.67] |
| Fixed query edges | 48.95% | 48.22% | −0.003 [-0.15, 0.14] |
| Shuffled references | 48.47% | 46.69% | 0.48 [-0.06, 1.00] |

| Possible sites | Familiar, individual | New, individual | New, lower site | New, higher site | New, assignment |
|---|---:|---:|---:|---:|---:|
| 2-3 | 79.25% | 50.70% | 49.12% | 52.27% | 52.35% |
| 2-4 | 70.58% | 44.93% | 42.44% | 47.42% | 34.15% |
| 3-4 | 65.17% | 51.22% | 53.75% | 48.69% | 57.56% |

### Did the text itself preserve the distinction?

For each possible site pair we subtracted the two corresponding
sentence vectors in the same order, first with the familiar terms
and then with new language. For instance, a change from “ortho” to
“para” should resemble the change from “adjacent” to “opposite”
if the readout represents them similarly.

Across 8 triplets × 3 comparisons × 2 chemistry draws the full-space
direction cosines ranged from −0.0410 to +0.0366 (mean −0.0026).
After projection into the fitted text axes, their mean was −0.0416
(range −0.394 to +0.380). The columns compare text with text. This
diagnostic identifies weak agreement in this particular weighted
pooling of token vectors. It cannot establish a unique cause of the
failure or rule out relationships in other text representations.
[All direction cosines](../../results/molecular_2d_wording/analysis/cosines.csv).

### Every wording, including the separate example

| Triplet | Individual | Assignment | Same choice | Both correct |
|---|---:|---:|---:|---:|
| a1 | 45.39% | 34.39% | 82.44% | 4.17% |
| a2 | 49.00% | 48.72% | 83.22% | 7.39% |
| a3 | 47.33% | 42.89% | 88.56% | 3.06% |
| a4 | 53.22% | 62.67% | 85.11% | 10.67% |
| b1 | 46.86% | 42.22% | 84.39% | 4.67% |
| b2 | 47.44% | 42.61% | 88.56% | 3.17% |
| b3 | 51.33% | 55.94% | 87.00% | 7.83% |
| b4 | 51.00% | 54.72% | 86.00% | 8.00% |
| example | 44.86% | 32.61% | 84.83% | 2.44% |
| familiar | 71.67% | 94.22% | 56.67% | 43.33% |
full chemistry 48 -0.002558794300134245 22 -0.041012507306194525 0.03663661860295665
full general 48 -0.0003333077763535128 24 -0.027827381025170492 0.036981778588191204
full counts 24 1.7385676561792203e-06 16 -1.1324022644323647e-05 1.5591454555677834e-05
full scrambled 48 -0.003956905101537771 21 -0.036153560517138014 0.033065601014514105
full random 192 0.0003450526286095452 101 -0.04061103306327691 0.03939022557014015
chart chemistry 48 -0.04156599864658306 24 -0.393705490360238 0.3801920907182282
chart general 48 6.453245620711343e-05 22 -0.3282714602605444 0.3643729192928342
chart counts 24 -0.03633689403981799 10 -0.23692032040209496 0.2439422667938534
chart scrambled 48 -0.028599093966659165 21 -0.36242490002511596 0.3398193817832533
chart random 192 -0.002044572055558256 93 -0.47747323679391934 0.4415476498176315
### What the map saw

We used only the molecular graph to represent each test structure.
PubChem names supplied the search key and helped establish ground
truth. The independent check reconstructed each partner by moving the
terminal F, Cl or Br while preserving the parent and recorded stereo.
The largest difference in computed exact mass was below 2.28 × 10⁻¹³
Da. The selection covered 14 million records, including the unused
portion of the earlier source pool. We excluded 123,852 historical
connectivity keys and the corresponding recorded scaffolds. Every
comparison × element cell contains 100 new multiring scaffolds.
Each question offers two possible sites. The site of the second
attachment sets the reference point on the ring.

The molecular graph still uses the 512-dimensional solution on
100,000 anchors, stopped after 12 steps before its force tolerance.
The initial similarity combines ECFP4/6, MACCS and calculated features
including QED. Each incoming molecule has 25 neighbors and 8 adaptive
weight updates. The fixed-edge control leaves those weights unchanged.
The readout uses no neural model. On the language side we reused the
4,095 labeled L8 reference graphs and sentences and the two original
100M-token chemistry draws at 4,096 dimensions. We aligned 32 axes
with an orthogonal map allowing reflections. Restoring vocabulary
omitted from the earlier export left all historical familiar decisions
unchanged. [Details and checks](REVIEW.md).

### What counts as evidence

Within each question we score the affirmative alternatives directly.
A forced match adds correct-minus-rival scores for the two molecules.
A separate choice for each molecule gives credit before averaging.
Ties within 1e−10 earn half. All intervals resample 900 complete
scaffolds within the nine cells, 9,999 times. They condition on
the texts, fits and candidates. The two AI writers belong to the
same model family and share vocabulary. The eight triplets are
controlled probes, not eight new datasets or a random sample of
scientific writing. The suggested example is scored separately.

**PROVEN (Lean 4)** · [Four statements](lean/README.md) cover paired
credit arithmetic and identical projected candidates. When the map
strictly prefers the same sentence twice, one member must be wrong.
This leaves exactly half individual credit even if the correct
assignment wins. These statements do not certify the implementations
or the empirical outcome.

### Archive

**PRELIMINARY / EXPLORATORY** · Vocabulary restoration `876444b`,
selection and protocol `5dfe1cf`, scorer and analysis `325cd5f`.
[Decision](../../results/molecular_2d_wording/analysis/decision.json)
· [Raw margins](../../results/molecular_2d_wording/raw)
· [Grid](../../results/molecular_2d_wording/analysis/grid.csv)
· [SHA-256 list](../../results/molecular_2d_wording/receipts.sha256).

| SHA-256 receipt | Digest |
|---|---|
| Protocol | `bc5f26e2607a273e925689f33976e77bd2b528e73def612bfdd3e14d7f94d100` |
| Score lock | `e4905d080bb2f6409f70d37b311e585fb2b6fb064632c410679a4d8a745355e5` |
| Decision | `90fd04c9e0c5d76b0460307472dbc292c6d38933078101b8760eafb516391313` |
| Archive list | `34eac27ce1a88fe36159c56ee719120c7bdc9250d84398a00876d563fd461ac8` |
