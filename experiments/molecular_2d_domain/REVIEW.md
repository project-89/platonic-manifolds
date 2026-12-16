# Scientific review of the chemistry comparison

## Story Emerging from the Data

A reviewer spotted a way the wording check could leave evidence of
spelling in the supposed context effect. We added an exact match for
the vocabulary each atlas used before opening the scores. A separate
reviewer then recomputed the gain from the saved ranks. Both checks
support a narrow conclusion about making the shortlist. Replication
on different writing and fresh molecules remains the priority.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · 16 December 2026. These are summarized
independent agent reviews. They do not confer audited status.

### Pre-score R1

No blocking issues in held-out ordering, reference-only fitting,
cross-source direction, disjoint thread draws or the primary comparison.
The initial wording adjustment used full token counts, which could
differ from the token support actually available in a particular
comparison. Retained the full six L3A controls and also projected out
the matching masked weighted-count cosine matrix. Both residuals must
be positive for the secondary screen. The matched residual on the
count control was at most 1.86e−16 in absolute value. The cross-source
tables suppress local metrics because no local distractor set was used
there. Scoring lock [protocol](PROTOCOL.md), commit dcdebfd.

### Independent post-run check

**PRELIMINARY / EXPLORATORY** · A second reviewer checked 50 raw
digests, the input and atlas pins, the scoring protocol and individual
query credits. Independent reconstruction of the paired 9,999-draw
interval and both decisions agreed. No blocking findings. The
[decision](../../results/molecular_2d_domain/analysis/decision.json)
has SHA-256
`0fbd888624d8389332c0509d71ed4f44bd4d32bcaaa985b9f70b8c9dae29340c`.

The four separate chemistry minus general gains were positive. The
conditional interval for Top-10 was +0.71 to +4.61 percentage points.
Weighted counts gave higher unfitted CKA and the advantage over their
Top-10 score was uncertain. First place, pairwise wins, systematic names
and cross-source retrieval did not improve. Common token availability
does not equalize per-token exposure, thread length or content. The
result measures this particular subject change and calibration protocol.
The same references and candidate sets are reused, so the interval
cannot quantify uncertainty across future collections of texts.
