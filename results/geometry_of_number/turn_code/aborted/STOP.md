# The long delay needed a finer time step

The check stopped this attempt before it produced a verdict. All the trajectory files are preserved. The later attempt keeps the decision criteria fixed.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · Numerical stop.** Original lock 95ebe0a517db201644ff1827cbb11a068735c5c0. At `score.py` line 156 the run stopped with `ValueError: refinement`. Final K differed by 1.2520965251283656e−6 between live and fine at w=192. The maximum normalized transverse discrepancy there was 4.874837869480389e−7. Every other final K and velocity comparison was below the specified 1e−6. The runner reports timing only after a successful score. No timing summary or scientific verdict was written for this attempt. The source and 31 NPZ inputs and measurements remain here via the source lock and raw files. No change to the error floor, labels, outcomes, cases, calibration or decision logic.
