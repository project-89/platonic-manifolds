# Would a lucky shuffle change the picture?

## Story Emerging from the Data

A single mix-up of the examples can be unusually easy or hard to beat.
Keep the original decision as written. Also repeat the mix-up many times
to see where the real pairing falls. This comparison can tell us if the
pairing carries information even when several ways of reading the same
text work equally well.

## Technical Details & Receipts

**HYPOTHESIS** · Supplement specified during the spectral build, before
retrieval. No change to [the decision rules](PROTOCOL.md). Use the two
editorial panels, the 4,096D live-query readout and each of chemistry,
broader science, shuffled word order and weighted counts. For each
panel, draw 999 permutations uniformly with replacement (seeds 451901,
451902 in NCIt, Wikipedia order). Use one permutation across directions,
draws, methods and queries per replicate, refitting just the rotation.
Freeze the training PCA because permuting its rows preserves the training
distribution. Check identity ranks against the primary run. Save all
Top-10 credits by query, including ties.

Average within permutation across queries, directions and draws. Include
the observed ordering once in each one-sided randomization tail and use
Holm across all eight tests. These **PRELIMINARY / EXPLORATORY** checks
assume exchangeable reference labels under a complete correspondence
null. They do not condition away vocabulary, molecular family or class,
or independently replicate results. They cannot replace a failed gate.
