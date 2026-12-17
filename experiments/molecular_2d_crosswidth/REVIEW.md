# What could fool this experiment?

## Story Emerging from the Data

A map can appear to recognize chemistry by recognizing the language of
a familiar chemical family. A second danger is giving the right answer
to the wrong molecule when a table gets sorted. We checked both the
family exclusions and the path from each structure to its answers.
The remaining risk is shared vocabulary and subject matter. A change
of editor alone does not remove either.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Two read-only AI reviews before retrieval.
The following are summaries. They do not qualify as a formal audit.

* **R1, cohort and split.** No blocking leakage found. The NCIt panel
  reuses some previously studied scaffold families. Only the Wikipedia
  set requires a previously unseen multiring scaffold for each query.
  Reviewed selection indices refer to the full masked lists. The
  Wikipedia query arrays already follow selected order. NCIt arrays
  retain the entire candidate set. The scorer uses the respective
  conventions and separately maps Wikipedia references into the old
  physical table. Keys, dimensions and panel membership are checked.
* **R2, scoring and statistics.** No blocking defect found. Each
  direction ranks only its own candidates. Directions and text draws
  are averaged within molecule before the paired bootstrap. English
  panels are distinct strata. One joint answer-fitted English ceiling
  is repeated in its two rows. Compare that value only to pooled
  English projected cosine. The ceiling concerns unit directions in
  the projections. It does not bound Top-10 retrieval or its full-norm
  scoring cosine.

### Text eligibility

Two separate AI readers of the same model family assessed the masked
pairs without retrieval scores. Each labeled a concrete common fact,
marked insufficient overlap with a dash, or marked an alias or
poor-quality text with LEAK. The selection requires two positive
decisions. It does not require the readers to pick the same fact.
These classifications are fallible, and readers can recognize some
molecules by description. The new passages, their labels and the
reviewers' explanations supply no molecular coordinate, transformation
or ranking feature. Selection changes the population being tested.

| Source pool | Masked | Both positive | Removed by uniqueness rules | Retained |
| --- | ---: | ---: | ---: | ---: |
| NCIt, test | 196 | 115 | 27 | 88 |
| Wikipedia, fit and test | 333 | 239 | 8 | 231 |

NCIt uses all 138 original L3C references, with no new overlap
requirement on the historical fit. Wikipedia retains 94 of 107 masked
references and 137 of 226 masked test candidates. The 1,095 remaining
simpler Wikipedia structures never enter the scoring pool. The NCIt
panel contains 28 structures below the multiring threshold, 53 with
a previously observed scaffold and 7 with an unseen multiring scaffold.
None shares a multiring scaffold with the calibration set.

| Diagnostic | NCIt | Wikipedia |
| --- | ---: | ---: |
| Median word-set Jaccard | 0.140 | 0.135 |
| Below 0.40 fingerprint similarity to every fit reference | 74/88 | 132/137 |
| Below 0.40 to both historical pools in the selection audit | 1/88 | 19/137 |
| Maximum similarity of 1 to the matrix pool | 6/88 | 1/137 |

A new connectivity key can collide in a finite fingerprint. The two
historical checks use the maximum of the recorded older and matrix
similarities. The [selection receipt](../../results/molecular_2d_crosswidth/selection/selection.json)
retains individual values. The protocol's distant subset concerns only
the fitted references. Neither panel establishes transfer to a region
of chemistry absent from all earlier materials.

[NCIt A](editor_a.json) · [NCIt B](editor_b.json) ·
[Wikipedia A](wiki_a.json) · [Wikipedia B](wiki_b.json) ·
[Decision rules](PROTOCOL.md) · [Supplementary shuffle](RECHECK.md)
