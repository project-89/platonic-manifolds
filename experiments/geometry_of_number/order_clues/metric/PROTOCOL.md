# Can different maps agree on every product?

If we draw numbers as points and make multiplication act like adding coordinates, we can still stretch the picture sideways. This control checks whether distances between held-out points reveal the stretch even when every product survives. A second control measures the cost of giving many interchangeable primes too little room. Both are deliberately constructed mathematical examples. They establish what a future comparison must rule out.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY** · Static analytic controls, independent of the order probes. We explicitly supply exponent coordinates, transforms and matches. No oscillator dynamics, capital change, hidden-rule discovery, language atlas or empirical prime weights enter. A pass is a numerical consistency check. There is no population inference.

### Product-preserving changes of coordinates

Use NumPy default_rng seeded by [seed, axes, cap] for seeds 892601…892608. Use complete exponent boxes with (axes, cap) in (3,4), (4,2), (4,3), (5,2), excluding the zero row. The (4,3) shape repeats R-A with fresh labels and masks. Permute rows and independently shuffle indices. Reserve the first 3 × axes indices as matched anchors. All remaining identities form one disjoint test set per mask, shared by all arms.

Map rows X to XQ, 2XQ and XSQ where Q is the orthogonal QR factor of a square Gaussian matrix with positive diagonal of R. S adds the first coordinate to the second. All three maps fix the origin, preserving every supported sum. Fit through the origin on the anchors alone. With XᵀY = UΣVᵀ on those rows, use UVᵀ, then UVᵀ scaled by tr(Σ)/‖X‖²_F, then the full least-squares map. Require full rank for the anchor rows, the test differences, and all fitted maps.

Score each unordered pair of test points by |fitted distance / target distance − 1|. Record the mean and maximum, and also relative Frobenius error on held-out positions. Aggregate means equally across boxes and seeds and report the largest pair error across all. An orthogonal fit preserves distances exactly in its own metric. The anchor fit also tests orientation via position error. Archive every row and split, target map and fitted map to replay every distance.

### Room for the primes

Use a standard Gaussian array of size 128 × 127 per seed with stream [seed,0]. For each (n,d), take its leading n × d block, subtract the column means, orthonormalize by QR, then multiply by √((n−1)/(2d)). The rows are an orthogonally projected unit-edge regular simplex, globally rescaled so the mean squared distance is one. Vary support n in 8,16,32,64,128 at d=4, and dimensions d in 2,4,8,16,32,64,127 at n=128. Projections are nested in dimension for fixed support. Changing support re-centers and re-orthonormalizes the frame. The projection is random. We make no optimal packing claim.

Record every point, mean and worst absolute distance error from one, and root mean square error of **squared** distances from one. Across seeds report the average mean error and the single worst pair. No monotonicity of finite random projections is required.

**ALGEBRAIC IDENTITY** · For n centered rows in d dimensions with mean squared separation one, write G for their Gram matrix, J for the centering projector, D for squared distances and T for the matrix of unit off-diagonal distances with zero diagonal. Then tr G = (n−1)/2 and J(D−T)J = J−2G. Orthogonal projection contracts the Frobenius norm. Cauchy–Schwarz gives tr(G²) ≥ (tr G)²/d. Thus

$$
\frac{\lVert D-T\rVert_F^2}{n(n-1)}
\ge \frac{4\operatorname{tr}(G^2)-(n-1)}{n(n-1)}
\ge \frac{n-1-d}{nd}.
$$

The square root bounds the root mean square **squared-distance** error from below. It does not directly bound the mean absolute ordinary-distance error.

### Decision and replay

**PRELIMINARY / EXPLORATORY** · Require maximum absolute coordinate error for all supported products below 1e−10. In every mask require both position and worst relative distance errors below 1e−10 for all fits on Q, the scaled and linear fits on 2Q, and the linear fit on SQ. Require worst distance error above 1e−3 for each remaining fit in every mask. Require simplex mean squared distances within 1e−10 of one, the RMS bound respected to 1e−10 and worst ordinary distance error below 1e−10 at d=127, n=128. Otherwise fail. Preserve all results.

Run from a clean checkout, with the parent single-threaded BLAS settings and a fresh external directory.

```sh
m=experiments.geometry_of_number.order_clues.metric
python -B -m unittest "$m.test_study"
work=$(mktemp -d)
python -B -m "$m.study" "$work/first" > "$work/first-timing.json"
python -B -O -m "$m.study" "$work/second" > "$work/second-timing.json"
diff -qr "$work/first" "$work/second"
python -B -m "$m.study" --check "$work/first"
```
