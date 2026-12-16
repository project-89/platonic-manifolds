## Story Emerging from the Data

The map missed every case where pushing the middle atom sideways
encouraged it to move farther from the line. The more detailed
calculation had changed the size of the response substantially on
the original structures. Before interpreting the reversals we should
check all the compressed structures with that calculation too.

## Technical Details & Receipts

**M3D-11 supplementary basis sensitivity · PRELIMINARY / EXPLORATORY.**
This addendum follows the sealed primary result at `0744db4` and
[tension analysis](RESPONSE_DIAGNOSTIC.md) at `7331950`. It is
motivated by those outcomes. It leaves the preregistered primary run
and nominal-only basis check unchanged. The new compressed labels have
not been computed. No new forecasts, neighbor fitting, input replacement,
gate, molecule search or change to the test set.

Before interpreting negative signs, check all 10 compressed cases
(scale 0.92 and 0.96 on each species, including the positive examples)
with the same LP096 RHF solver and 6-31+G(d,p). Use the identical
mass-preserving transverse direction and sign convention. Repeat the
two primary probe sizes (0.004 and 0.002 bohr). Keep SCF, net force,
torque, energy and step-halving checks unchanged. Use the same analytic
0.002 estimate. No cold energy solves in this diagnostic. Preserve all
50 solves including any failures and compare only after fixing the
entire list. Recheck label signs, signed tension and residual, counting
|k| ≤ 0.0001 as unresolved. Record sign changes explicitly and limit
all earlier directional statements to their actual electronic model.
Both calculations share a Hamiltonian approximation and code.
No evidence of a physical instability in a freely moving molecule
follows from a curvature on a prescribed slice.

Use the prior source and basis locks, manifest checks, clean addendum
commit, one CPU worker, one BLAS thread, separate raw and summary receipts,
and reverse case order for byte-exact replay.
