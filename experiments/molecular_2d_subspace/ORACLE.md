# Can a different rotation rescue the 32D subspaces?

**PRELIMINARY / EXPLORATORY** · Secondary diagnostic specified after
the scoring lock and before inspecting scores. Preserve the primary
decision unchanged. Give an oracle all 256 answers in each test half.
Keep both training-derived 32D subspaces and every projected direction
fixed. Optimize just one orthogonal map, allowing reflections. Report
the best possible paired cosine and the smallest RMS error for these
rows. This deliberately optimistic in-sample calculation is unsuitable
as a predictive score. A low ceiling excludes every choice of rotation
of these particular directions. Other projections remain open.

**ALGEBRAIC IDENTITY** · If X and Y have unit rows and XᵀY=UΣVᵀ,
the total agreement at Q is tr(QᵀXᵀY). It is the sum of the singular
values times the diagonal of UᵀQV. An orthogonal matrix has every
diagonal entry at most one. Setting Q=UVᵀ attains that bound. Divide
the sum of singular values by the number of queries for the optimum
mean cosine c. The minimum RMS error is √(2−2c). [Code](oracle.py)
checks this against the actual transformed rows. Only the row identity
and Gram obstructions are [machine-checked](lean/README.md).
