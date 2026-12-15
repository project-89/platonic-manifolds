# Qwen GPU portability checks

## Independent R1 before inference

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY**

R1 PASS with no reachable scientific blocker. The 768 fit rows and 63 evaluated drugs share neither connectivity IDs nor names, and reversing held-out names and native states left all 15 molecular and randomized patches unchanged. CPU replay exactly reproduced I4’s Qwen state tables, paired cosines and all 64 all-role means. I verified donor and answer order at batch sizes 1, 4 and 21, and the code scores each answer token from the preceding position after replacing only the six subject slots. CUDA inference and cross-backend parity remain untested in this review.

## Independent recomputation from local scores

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY** — Local PyTorch MPS reproduced MLX’s live state and raw-name choices on all 63 donor turns across 21 triples, with 24 and 23 correct respectively. Gain over the unpatched baseline agreed on 60/63 choices, with one win and one loss cancelling and a third choice staying wrong, leaving both at 24/63. Independent NumPy recomputation matched `parity.json` across all arms, including correlations of 0.999749 for 17,028 token log probabilities and 0.999892 for 580,608 state values. The input manifest, original receipts, model revision and saved scores verified against `7a31726` and `run.json` — **PASS** for local portability only, with CUDA and scaling untested.
