# I5M · Scientific checks

## Story Emerging from the Data

**PRELIMINARY / EXPLORATORY** · Strict mass order is neutral by design. The first reviewer spotted another shortcut. Large mass gaps are more common among pairs in which mass order works. Before any molecular outcomes, we added alternative matches balancing signs within held band and absolute gap bins. The second reviewer verified the scoring and additional matching. Neither found a blocking defect. These separate R1 reviews covered different parts of the experiment.

### Input review

> R1 · PRELIMINARY / EXPLORATORY. No blocking input or calibration error. I independently verified all row masses, full keys, medians, bands, pair eligibility, no reuse within tasks and equal mass signs inside every held band. Direct 16/18 pairs share 18 molecules (50 unique), indirect 62/66 share 96 (160 unique), reserved 10/2 share 1 (23 unique). Crucial disclosure: 22/23 used reserved FreeSolv keys were listed in I5H’s overlap_check diagnostic, though none were in I5H scored panels. Call these previously unpaired and previously screened. Bradley singleton measurements cover 27/50 direct, 60/160 indirect and 1/23 reserved, with no measured span crossing a band cut. Wording selection sees no molecular data. Its candidate tokens are explicitly calibrated, so evaluation tests new sentence contexts with selected scales, not wholly unseen words.

> A useful caution for framing. Among the 16 primary melting pairs, median absolute mass gap is 99.79 Da on agreements and 13.66 Da on reversals. For direct hydration it is 96.80 versus 41.25 Da. Sign balance is exact, but mass gap itself remains informative. A curved mass-only diagnostic and separate sign results are warranted. No model outcomes inspected.

### Measurement review

> R1 · PRELIMINARY / EXPLORATORY. No blocking leakage, matching or control-math errors found. Clarify protocol item 1 before lock. The code tests signed margin once across the whole task, then requires accuracy above 50% in each mass direction separately. The current sentence could imply two separate margin screens too. State the implemented interpretation explicitly. Gap matching enforces zero net sign in each held band × 25 Da bin, and geometry flips preserve the intended balance.

**PRELIMINARY / EXPLORATORY** · Clarified item 1 before locking. The implementation did not change.
