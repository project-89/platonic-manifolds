# M2D-01 · Numerical sensitivity addendum

**PRELIMINARY / EXPLORATORY** · Most initial solver diagnostics hit the
400-step cap. This check was specified after inspecting those diagnostics
and before inspecting prediction scores. It leaves the [original protocol](PROTOCOL.md),
all original summaries and the six control/readout comparisons intact.

Use `--long-corners` in the same driver to repeat the four endpoint cells
(N=128 or 768 crossed with D=16 or 256) with a 1,600-step cap. Use identical
seeds, initial coordinates, fold membership, labeled references, controls
and query dynamics. Retain the two complete raw sets. Compare each
live macro recall, each median relative gradient and the direction of
size and dimension contrasts averaged over the two opposing endpoints.
Use the original 400-step **corner** contrasts for this comparison.
The four cells cannot stand in for a second full sweep or guarantee solver
convergence. Report sensitivity if a marginal direction reverses and do
not replace the primary run with this one. No new claim of significance.
