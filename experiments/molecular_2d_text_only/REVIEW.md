# Review of the text-only position test

## Story Emerging from the Data

Could the names fail to point to the right descriptions because the
descriptions themselves are unclear? A reader who saw the sentences
in shuffled order recovered every intended position. The harder
question is how much those sentences tell us about language in
general. Each one describes a relationship we have already asked
about. Agreement across different phrasings is useful evidence of
consistency, with very little room to test new meanings.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Two bounded pre-run reviews by the
same independent agent. Neither review inspected test scores.
The [blind screen](screen.json) used a separate AI reader. No human
annotation study was performed. The 3 AI writers and the reader do
not constitute a sample of independent human language users.

### R1 · Design, before scoring

> The design can test whether the language map connects familiar position names to descriptions of where atoms sit on a ring. I found no scientific blocker to running it. A positive result would support that connection for these wordings. A negative result would leave open whether the short prompts gave the words enough chemical context.

The referee flagged residual shared words after mean subtraction,
repeated motifs between writers, the six-mapping limit and ties in
joint assignment. The [locked protocol](PROTOCOL.md) specifies the
remaining ambiguity, supervised status of the prototype check,
inclusive reference and shared credit for tied optima.

### R2 · Verification, before scoring

> The revised design is ready to run. The code tests whether familiar position names favor the right descriptions, keeps the supervised comparison separate, and treats repeated wordings as checks on consistency. I found no scientific blocker.
>
> **HYPOTHESIS · R2 complete.** I verified the control gates, global permutations, tie credit, writer and family exclusions, and paired-margin algebra against the protocol. The minimum inclusive permutation tail remains 1/6. No scores computed or files changed.

The local [Lean checks](lean/README.md) address arithmetic premises.
The [synthetic tests](test_text.py) also cover an example in which
assignment is perfect and independent choices are exactly at chance.
