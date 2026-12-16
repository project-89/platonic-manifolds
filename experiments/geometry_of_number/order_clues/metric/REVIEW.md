# Independent review

The test checks whether we can detect a change of distance that leaves every product correct. Its results will tell us whether the measuring instrument works.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Pre-run review, verbatim.

> The control separates keeping every product correct from keeping distances intact. Matching points are held out from fitting, and the projection test measures how much distortion is unavoidable when distinct prime directions have too little room. The constructed charts test the measurement method. They do not establish a preferred geometry.
>
> ## Technical Details & Receipts
>
> PRELIMINARY / EXPLORATORY · R1 read-only review of metric/PROTOCOL.md, study.py and test_study.py found no blocking defect. The disjoint index sets, full-rank checks, through-origin fits, pair scoring, decision thresholds and equal averaging agree with the protocol. ALGEBRAIC IDENTITY · Centering gives J(D−T)J = J−2G and tr G = (n−1)/2. The rank bound gives RMS squared-distance error ≥ √((n−1−d)/(nd)). It does not directly bound mean ordinary-distance error. The support and width sweeps reuse frames and are descriptive. No benchmark, tests or edits performed.

**PRELIMINARY / EXPLORATORY** · Post-run independent numerical review, verbatim.

> The checks passed. Maps can agree on every product and still disagree about distance. A uniform resizing cannot undo a sideways shear, and making a crowded set of points equally spaced takes room. Future alignment claims should test spacing separately on unseen pairs.
>
> ## Technical Details & Receipts
> PRELIMINARY / EXPLORATORY, no blockers. Independent SciPy polar, pivoted QR and pairwise-distance calculations on all 8 NPZs from 36bcebb reproduced all 1,590 reported scalars to ≤4.45e−16 and all 288 fit matrices to ≤1.15e−14 Frobenius error. Checked disjoint full-rank splits, all 168,328 supported ordered products per target, and 511,096 held-out pairs per target/fit. Maximum closure residual 3.55e−15. Mean shear errors 14.6585% orthogonal, 22.3822% similarity and ~0 full linear. ALGEBRAIC IDENTITY confirmed √((n−1−d)/(nd)) applies to RMS squared-distance error with unit mean square separation. At (128,4) bound 0.4901371, minimum observed 0.63475311. PROVEN (Lean 4) scope matches order_clues/lean/README.md for all six statements. Nonuniqueness assumes an independent additive direction and finite strict inequalities. No Lean claim on numerical results or rank bound. Verified SHA-256 pre 4cd0b8f2f02e1aed66b2b3ff03ae7501ebd14363ba9e9872961acfd73feebd47, lock 4c91787bb7471dfc29b007f844ea9e3e32f53603244dbe1b6d89d00349ed0e12, report f076c677798ed9f2335dedcfcbfbc392290ebfab7084e781f8f8f17213c6f44b. No production imports or edits.
