# Can a molecular graph find its own description?

## Story Emerging from the Data

A molecule has a bond graph before anyone gives it a name. To see what
that graph can tell us about language, we removed the language model
from the experiment. We gave the system examples of other structures
paired with descriptions. We then asked it to find the description of
a new molecule using only its structure.

Two shuffles tell the story. When we mixed up which examples went
with which descriptions, most of the advantage over guessing vanished.
When we scrambled the words inside every chemistry paper used to build
the language map, the advantage survived. The examples carried useful
information across the two domains. Ordinary similarities between the
words in the descriptions could carry much of it.

A stronger test would ask the system to recognize the same facts when
an independent author describes them in different words. The small
sample where we could try this gave us a reason to pursue it.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Candidate follow-up for Section 7 of
[A Molecule Without Its Name](MANUSCRIPT.md), outside its locked evidence
and PDF. The following text could accompany the figure after review.

### How much of the signal depends on reading chemistry?

**PRELIMINARY / EXPLORATORY** · We held out 512 previously unscored
molecules, excluding identical scaffolds and close fingerprint neighbors.
Each query supplied a 2D graph represented by fingerprints and computed
descriptors. The correct English description began with an anonymous
subject. Structural terms remained visible. We fitted an orthogonal
map on 4,096 other molecules paired with their descriptions and ranked
256 candidates per query. No neural language model participated.

Chemistry discussions had previously improved Top-10 retrieval from
15.31% to 17.97% against general discussions. Applying those same maps
to new families gave 15.72% and 15.23%, respectively. We then compared
two disjoint samples of chemistry journal articles with equally large
samples from broader scientific journals. At 100M tokens per sample
and 1,024 dimensions, the chemistry map retrieved the correct description
in its first ten choices 15.14% of the time. Broader science gave 15.53%
(difference −0.39 percentage points, paired 95% interval −2.54 to +1.66).
The earlier advantage did not reproduce.

Shuffling the structure–description pairs used to estimate the map
reduced chemistry retrieval to 4.88%, near the chance rate of 3.91%.
Shuffling words within chemistry articles while preserving frequencies
and article membership yielded 15.53%. A weighted token-count map
under the same calibration reached 18.36%. The experiment therefore
shows that a structure-only query can recover information about its
description after paired calibration. It leaves open how much of that
information depends on the language used to describe a chemical family.

![Effect of text volume and language dimensions on held-out molecular retrieval](../../../results/molecular_2d_literature/scaling.png)

*Figure S1 · PRELIMINARY / EXPLORATORY.* **A** At fixed vocabulary
and width, adding articles gave no clear benefit. The two series
coincide at the first two sizes. The last point pools the two samples.
**B** At fixed text volume, keeping more dimensions helped even when the
words in each chemistry article were randomly reordered. For chemistry, widening from 256 to 2,048
dimensions raised Top-10 from 12.79% to 17.38%. The post hoc gain
was +4.59 points (paired interval +1.86 to +7.32). The dashed
horizontal line gives weighted counts, which have no atlas width.
**C** Paired differences averaged across article samples within each
molecule. Intervals resample molecules within panels of 256, conditional
on the fitted maps, article samples and candidate descriptions.
Panels A and B use different vocabulary restrictions at 100M.

**PRELIMINARY / EXPLORATORY** · What do the extra dimensions preserve?
In a post hoc check we compared how similar each pair of descriptions
was under the chemistry map and under weighted counts. The agreement
between these two sets of similarities rose from 0.372 to 0.658 as width
increased from 256 to 2,048. Over the same range, agreement between
structure and the chemistry map increased from 0.042 to 0.087. About
three quarters of this latter increase lay along the direction shared
with weighted counts. This geometric decomposition cannot assign a
fraction of the retrieval gain to any one cause.

### How close is the best possible rotation?

**PRELIMINARY / EXPLORATORY** · We allowed an orthogonal map to see
every correct test pairing. Even this optimistic calculation reached
a mean cosine of only 0.542 on the full reference-centered unit
directions and 0.441 in the normalized 128-dimensional projections.
The different limits refer to different coordinate spaces. They bound
mean agreement, with no corresponding bound on shortlist accuracy.
These representations can help rank candidates even when the full
point clouds remain far apart after the best rigid alignment.

### What would change the interpretation?

**HYPOTHESIS** · The most informative next comparison would keep facts
fixed and change the author and vocabulary. On 45 previously studied
compounds with descriptions from ChEBI and NCIt, chemistry led broader
science in both directions. The pooled exploratory gain was +5.00 points
(−1.11 to +11.67). These sources can also differ in facts. The sample
was small and the fresh primary test failed. A new paired panel should
compare both directions against counts and context shuffles, preserving
chemical content while reducing wording overlap.

[Vector figure](../../../results/molecular_2d_literature/scaling.pdf) ·
[Interactive chart](../../../results/molecular_2d_literature/comparison.html) ·
[Design and results](../../../experiments/molecular_2d_literature/README.md) ·
[Earlier discussion study](../../../experiments/molecular_2d_domain/README.md) ·
[Rotation calculation](../../../experiments/molecular_2d_literature/ORACLE.md) ·
[Reproduction guide](../../../experiments/molecular_2d_literature/REPLAY.md)
