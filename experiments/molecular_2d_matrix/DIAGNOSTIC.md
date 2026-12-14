# Follow-up on the 100,000 × 2,048 drop

**PRELIMINARY / EXPLORATORY · Post hoc.** The largest cell lost systematic
name hits despite high anchor PR. Before this diagnostic we saw the
smallest insertion penalty eigenvalue near 0.091, far below the next at
0.272. This suggests that the unit-length constraint may put a large part
of a new query on one cheap direction unrelated to its structure.

At the 12-step solution compare the full local solve with restricting
both reference and query insertion to the complement of the smallest
penalty axis. Remove the median axis separately as an equal-width control.
Keep anchor projections, coupling operator, γ and the original covariance
spectrum on retained axes unchanged. Do not rescale projected anchor rows.
Run the same fixed and live query paths, refitting the map for all 100,000
paired systematic names at the same 512D alignment. Record the mean
squared component on the cheapest retained axis and the geometry, with
no interpretation as an independent gain.

Also rerun the original **unrestricted** fit from its initialization with
24 allowed steps. Check that the objective and force traces agree through
step 12 and evaluate exactly this same interface. This is a local
sensitivity test under an explicit protocol chosen after viewing a drop.
It changes no result in the main grid. No optimizer convergence or
selection of a new width is implied.
