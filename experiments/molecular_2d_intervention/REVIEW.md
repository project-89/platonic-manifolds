# M2D-I1 pre-run review · PRELIMINARY / EXPLORATORY

Independent cold-start agent reviews, round one, verbatim. The reviewers
split the work by scope. No blocking finding required a second round.

## Physical queries and pair selection

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** R1 found no blocking leakage or matching defect in selection or molecular extraction at `ff26cfa`. I reproduced all 119 pairs across 24 classes and 238 distinct structure groups. Each fold’s 768 training rows excluded the tested groups, connectivity keys and tokenized names. Maximum train–test ECFP4 similarity was 0.398. Query updates use only the query and pinned anchors.

Two limits matter. The 238 donors share 136 distinct mechanism phrases, so this tests within-pair discrimination. Only 27 pairs avoid both anchor scaffold overlap and anchor ECFP4 ≥0.40, including all 26 pairs in fold 0. Report this asymmetry and avoid a blanket novel-scaffold claim. Scoring was outside scope.

## Decoder, patch maps and scoring

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY.** R1 found no blocking defect in the patch site, donor mapping, candidate scoring or controls. I independently reproduced every token score for 23 synthetic unequal-length quartets across all 12 arms. All five folds excluded their tested donors, shuffled training correspondences had no fixed points, and replacement donors preserved each fold’s donor set while excluding both members of the original pair. A positive assignment contrast measures relative preference movement. Report actual preference reversals separately. No model outcomes were inspected.
