# M2D-I1 pre-run review · PRELIMINARY / EXPLORATORY

Independent cold-start agent reviews, round one, verbatim. The reviewers
split the work by scope. No blocking finding required a second round.

## Physical queries and pair selection

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** R1 found no blocking leakage or matching defect in selection or molecular extraction at `ff26cfa`. I reproduced all 119 pairs across 24 classes and 238 distinct structure groups. Each fold’s 768 training rows excluded the tested groups, connectivity keys and tokenized names. Maximum train–test ECFP4 similarity was 0.398. Query updates use only the query and pinned anchors.

Two limits matter. The 238 donors share 136 distinct mechanism phrases, so this tests within-pair discrimination. Only 27 pairs avoid both anchor scaffold overlap and anchor ECFP4 ≥0.40, including all 26 pairs in fold 0. Report this asymmetry and avoid a blanket novel-scaffold claim. Scoring was outside scope.

## Decoder, patch maps and scoring

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** R1 found no blocking defect in the patch site, donor mapping, candidate scoring or controls. I independently reproduced every token score for 23 synthetic unequal-length quartets across all 12 arms. All five folds excluded their tested donors, shuffled training correspondences had no fixed points, and replacement donors preserved each fold’s donor set while excluding both members of the original pair. A positive assignment contrast measures relative preference movement. Report actual preference reversals separately. No model outcomes were inspected.

## Independent post-run recomputation

Verbatim report from a separate agent using its own extraction of token scores.

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** The patch site carried some information from actual names. The molecular route showed no reliable within-class steering. Direct live mechanism assignment was 49.16% (95% pair interval 43.70–54.62%), with two correct preference reversals and one reverse among 357 model–pair comparisons. Native-state calibration reached 57.70%, and intact named prompts reached 80.11%. Both shared controls tied exactly throughout. All four live-versus-control intervals included zero. Only site calibration passed. The primary and incremental claims remain on hold.

Independent recomputation from raw token scores matched both tasks across all 12 arms and three recipients, including scores, mean contrasts, ties, reversal counts, 10,000-resample paired intervals, bridge differences and locked decisions. No author analysis code was imported.
