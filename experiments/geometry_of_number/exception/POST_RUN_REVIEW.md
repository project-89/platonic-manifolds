# Independent post-run reconstruction

We asked whether changing bonds could help find a missing example sooner. The result was mixed. When nearby examples tended to follow each other, the bonds preserved a useful record of opportunities missed, but simply adding the supplied probabilities did slightly better. Uniform sampling left no useful clue. The next test should ask whether the system can infer which sampling pattern applies before choosing where to look.

## Technical Details & Receipts

**R-X6 post-run audit · PRELIMINARY / EXPLORATORY.** Verified the reported verdicts. Uniform control and walk search passed. Added value of adaptation failed. No blocking scientific defects found.

- Independently regenerated all 960 histories from the protocol seeds in Python 3.11.2 without importing study code. Recovered the unique parity rule from the saved chain outputs and direct XOR. Multiplied successive draw probabilities under all 16 compatible explanations, then normalized over the 15 deletions. Maximum posterior discrepancy was `1.39e-16`.
- Rebuilt all 11 orders from oscillator outputs, transition weights and seeded permutations. All proposals, replies, decisions, stops, hit curves and abstentions matched. Every policy resolved every matched case by question 15 without false certification. Full-support cases were compatible alternatives at the same histories. Positive examples alone never certified completeness.
- Every uniform conditional rank was 8. Walk conditional means were 6.903306 live, 7.995999 frozen/common/random, 7.976309 scrambled, 6.907362 reversed, 6.936057 raw proximity, 6.899132 summed probabilities and 6.897516 optimal. The sampled live mean was 6.927083. Refinement and restoration changed no live orders. The supplied sampling model accounts for the useful clue. Correlated controls and alternative deletions give no independent replications.
- Recomputed external work and capital using independent 16-point quadrature. All gains met tolerance. Integrated both bonds and the center directly with SciPy DOP853 on histories 0, 239 and 479 in both arms, all candidates and four modes. Maximum discrepancy was `4.08e-7` or less.
- Lock `9d9e1872279775987e54306bfed30c9b28c22976`, raw `b294adc88156b88f48b1f784bb798e0ebbdaac0d`. All 51 checksums passed in `results/geometry_of_number/exception/run`. SHA-256 of `receipts.sha256` was `bedf41ab6ce788d95315bb1cef8beba0907c73ae74e140ba0f92a8abed138065`.
