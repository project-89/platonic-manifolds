# Interpreting the 2D molecule controls

**PRELIMINARY / EXPLORATORY** · The correspondence question can be
tested without a language model. Each row has a fixed 2D graph and a
separately measured text target. Fitting the rotation uses the identities
of paired examples. The molecular features, graph and held-out query
receive no text. Scoring asks where the true text lies among the other
candidates, so the list itself includes the correct text.

| Intervention | Preserved | Removed |
| --- | --- | --- |
| No fitted map, compare pairwise geometry | Row identities and within-view neighborhoods | Fitted cross-modal coordinates |
| Global training shuffle | Both sets of vectors and all query answers | Matched training identities, up to chance fixed points |
| Within-class training shuffle | Class correspondences, including singleton classes | Some finer identity information |
| Independent molecular rows | Width, number of references, target and fit code | Chemical information in the source |
| Random token vectors | Token IDs, reuse, counts, spelling, corpus weights | Distributional token coordinates |
| Replace both | Fit budget, target token reuse and weights | Chemical features and distributional token coordinates |

A random dictionary is consistent across every appearance of a token.
Two drugs sharing a suffix can still share a direction. An independent
random molecular row has no such connection to related structures.
The held-out answer set also changes when we switch text encoders, so
compare molecular controls within the same target first. A change between
target encoders alone cannot isolate the value of corpus information.

## Relationship to the original steering experiment

**MEASURED (Audited)** · In [E7c](../zero_nn_e7_frontier/README.md#what-the-experiment-measured)
the molecular input was derived from the donor's 2D structure. A
different map for each of five frozen models used 203 **named** training
prompts. On the held-out task, an internal activation of a base prompt
was replaced by the mapped structure vector. The score required the
donor class and excluded the base class. The original 79 eligible pairs
gave 34.68% against 2.03% for wrong-class donors. The comparison with
names (30.89%) was inconclusive and the label-informed centroid scored
41.01%. This is conditional evidence for class steering. It cannot
establish that the model recovered the donor's unique molecular identity.

The randomized intermediary in [M2D-L1](../molecular_2d_alignment/README.md)
was an offline retrieval comparison with frozen model vectors. It did
not intervene on those models or randomize the molecular source. M2D-L2
checks the source directly. No new generation or steering occurred.
