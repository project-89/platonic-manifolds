# M2D-06A · Scoring lock

**PRELIMINARY / EXPLORATORY** · Freeze before viewing any language
scores. [Structural protocol](PROTOCOL.md). This is a development grid
on single draws. No hypotheses are counted as statistically confirmed.

1. Reinsert self-excluded references and inductive external rows by
   minimizing the local quadratic Capital energy at unit length. Use
   the span of the frozen anchor rows (eigenvalue > 1e−12 of the largest)
   and diagonalize their covariance. For pull b, spectrum λ scaled by
   γ/N, the solution has components bⱼ/(λⱼ+μ) with unit length and
   μ above the negative minimum eigenvalue. Solve the secular equation
   by 43 bisections and require squared norm error under 2e−6. Fail on
   a hard case. For each query only, perform eight CLR updates using the
   current query direction, fixed support and U(1) response I₁/I₀ as
   in M2D-01. Preserve the frozen query control and relative edge motion.
2. **Language target.** Use the 1,024D ZeroNN window-5 atlas from the
   partial 9,200,205,696-token archive. Reuse the GPT-2 vocabulary, a
   leading space, and SIF weights 1e−4/(1e−4+p). Normalize each incoming
   and outgoing half and pool to unit length. No LLM enters the procedure.
3. **Retrieval.** Use orthogonal Procrustes after training-only centering,
   PCA and row normalization, allowing reflections. Fit separate maps for
   each task. Cross nested paired counts 128, 768, 4,096, 16,384 and all
   available rows where feasible with map widths 64, 128, 256, 512, 1,024
   bounded by molecular width, paired count minus one and effective ranks.
   Keep directions above 1e−12 of the leading covariance eigenvalue.
   Rank each unit prediction against all fully centered and normalized
   text candidates in its task, keeping projection loss. Use fractional
   Top-1 and Top-10 credit on ties within 1e−10. Report paired cosine.
4. **Primary comparisons.** Top-10 at M=768, R=128 isolates adding
   unpaired structures or molecular width. At M=768, D=256, R=128 compare
   the five sizes. At N=100,000, M=768, R=128 compare the five widths.
   At each size also compare all available pairs with M=768 at R=128 and
   vary R at fixed M,D. Show the full feasible matrix. At R=128 and the
   largest eligible R at every M, refit shuffled pairs, independent
   Gaussian source rows and a random token dictionary preserving token
   reuse and SIF weights. Also chain a second rotation from that dictionary
   back to the common real atlas. One control seed per method, shared
   across conditions. Compare live and fixed for every M,R. An improvement
   against shuffle alone cannot establish a contribution specific to the
   distributional corpus or the coupling updates.
5. **Without a fitted map.** On held-out queries compute U-centered linear
   CKA against real and random-token targets. Project both centered Grams
   off the common span of weighted one-hot token overlap and raw character
   trigram cosine Grams. Retain residual inner products on the original
   scale. This descriptive control can leave other forms of spelling,
   systematic terminology and class overlap. Record RMS and maximum
   absolute off-diagonal cosine discrepancies on original unit directions
   and the [isometry lower bound](lean/README.md). When dimensions differ
   compare after conceptual zero-padding to a common space. This tests
   preservation of these angles, not general nonlinear equivalence.
6. **Numerical sensitivity.** All first 19 completed fits reached their
   step cap before this scoring lock. Repeat the 1,280 and 10,000 graphs
   at 256D and 1,024D with 64 allowed steps. Compare the same readouts.
   This does not validate convergence in other cells.
