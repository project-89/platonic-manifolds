## Story Emerging from the Data

The study asks whether the stronger push sends arrivals toward misleading neighbors before their connections change. The design passes review for that narrow question. Holding the map still lets us compare the initial placements, then swap the final connections to see how much their history matters. Run the locked comparison and report whether the pattern holds on each path.

## Technical Details & Receipts

**R1 verdict — GO.** No reachable P0 or P1 finding. Plan `07bf711`. **HYPOTHESIS**, with a **PRELIMINARY / EXPLORATORY** ceiling because the family and endpoint errors were already exposed.

- `insertion_trace.py` preserves the joint R3/R6 holdout, reference-only scaling, independent placements and label-free votes. The reconstructed field, local cost, incident-link updates and crossed placements match the predecessor equations.
- `insertion_summary.py` correctly normalizes each path before equal averaging. The pair decomposition, signed donor accounting and crossed split are **ALGEBRAIC IDENTITY**. The primary gate enforces both path signs and checks caps across every traced budget.
- `insertion_run.py` checks locked inputs, archived endpoints, reconstruction and reversed-order replay. All 7 synthetic tests passed under optimized Python. No real rows or scores were inspected.

**P2 clarification.** `insertion_trace.py` checks inverse gain permutation separately, then repeats the original readout using untouched edges. Describe these as separate checks. The code does not test readout recovery from numerically reconstructed edges.
