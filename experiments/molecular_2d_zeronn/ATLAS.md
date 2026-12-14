# High-dimensional language inputs · PRELIMINARY / EXPLORATORY

Prepare the covariates separately from scoring. No molecular similarities,
outcomes or LLM representations enter the solve. Keep the available
**partial** count archive unchanged. Use its 9,200,205,696 tokens and
window-5 counts for the original shifted-PMI builder (shift 5).
Use randomized SVD rank 512, 16 extra directions, four power iterations
and seed 42. Store the entire vocabulary for reuse outside Git. Slice the
same 1,444 vocabulary rows as M2D-L1 into a separate small replay input.
Build both 768D and 1,024D views from that same decomposition, independently
normalizing the incoming and outgoing halves before concatenation.

Also freeze the actual 1B lag-two 1,024D and lag-one 2,048D directional
PMI rows. These encode co-occurrences at a single distance. Neither is
the 1B five-token-window representation benchmarked against LLMs.
Comparisons across corpus sizes change domain mix. In particular the
larger checkpoint lacks the final literature and reflective prose steps.
This is a separate, input-only reconstruction. No 10B completion claim.

## Independent input review

PASS — PRELIMINARY / EXPLORATORY. The shifted-PMI transformation, randomized SVD, normalization and packing match the reference builder’s 1,024D configuration. Both widths share one decomposition. The partial checkpoint and separate 1B lag views are accurately distinguished. Static review only, with no archive reads or launches.
