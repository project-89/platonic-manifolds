Cross-check against `evidence.json` and the protocols is done; here is the review.

## Story Emerging from the Data

The draft tells an honest three-step story, and every headline number I checked matches `papers/drafts/molecular_geometry/evidence.json`. A text-free molecular query, passed through a name-supervised map, steers drug class and identifies a held-out name state. But the model's actual name choice barely moves, and the state advantage does not survive the spelling adjustment. So the evidence currently supports "structure predicts naming regularities", not geometry beyond language. The draft's closing says this well; the abstract and a few omitted comparators soften it.

**Highest-impact edits**

1. **Abstract, penultimate sentence overclaims.** "Correspondence with language can extend to a source built without words" reads as semantic. Suggest: "a map fitted on named reference molecules transfers to unseen structures; no advantage survived the spelling adjustment."
2. **Abstract omits the comparators that carry the interpretation.** Add:
   - three-way chance of 33.33%;
   - the name-only class control at 30.89% against 34.68%, with the H-E7c.2 gate failed;
   - the direct fingerprint map at 40.88% against 44.65%, not separable after correction.
3. **Section 6 lacks its positive control.** Patching the native state gives 99.76% name choice and the spelling-predicted vector gives 59.73%, so the site works. The molecular 35.16% is then a real small effect rather than a dead site. It is also only 2.8 points above shuffled fits (32.39%).
4. **The spelling residual is below shuffled fits, not merely null.** The stem set gives −3.62 points with an interval of −7.15 to −0.06; the class-matched set gives 18.52% against 37.04%. Below-chance accuracy points to over-subtraction, so say so and present this as the main surprise.
5. **Query versus map.** Replace "structure alone" in the abstract's question with "text-free query, name-supervised map", and "new drugs" with "held-out drugs". Bring forward from B.2 that 536 of 903 are near an unlabeled anchor and pretraining overlap is unknown.
6. **Living edges, stated evenly.** The +2.19 points has a descriptive interval excluding zero (0.36 to 4.01) but fails Holm. On the class-matched set the fingerprint leads by 11.1 points. Both facts belong in Section 5.

**Objections**

- **Section 7 sits outside the replay.** Its isometry theorem is in `experiments/molecular_2d_matrix/lean/Isometry.lean`, while `evidence.json` certifies only `tripleWrong_eq`. Cite the receipt or mark the scope.
- **Solver convergence is undisclosed.** `experiments/molecular_2d_matrix/README.md` reports that none of the 25 primary fits met the force tolerance.
- **Swap and shuffle are not two confirmations.** Appendix C.1 shows the swap test equals beating one third, so "both survived correction" in Section 5 should point to that.
- **Section 6 opening sentence is inverted.** The projection identifies the state; the model's state does not identify a molecule.

**Accessibility**

- Define "donor", "stem" and "three-way accuracy" at first use.
- Put a one-line plain-language verdict after each tier tag.
- Section 8's "three explanations" is the natural invitation to interpret; a small table of which control bears on which explanation would help readers weigh it.

No core defects found in the reachable summary maths. I did not rerun `reproduce.py`, and the Section 7, Section 8 and Appendix C.2 figures were checked only against the scaling README, not recomputed.
