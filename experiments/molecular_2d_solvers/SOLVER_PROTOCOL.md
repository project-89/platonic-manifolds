# M2D-03B · Which solver preserves a neighborhood?

**PRELIMINARY / EXPLORATORY** · 14 December 2026. Pre-run protocol for
a static graph diagnostic on the reused development cohort. M2D-05 owns
adaptation. No new families, arm selection, tuning, model promotion or
inference of transfer. No solver is selected for confirmation here.
Selection would require the separate inner scaffold folds in the roadmap.

## Questions and decisions

**HYPOTHESIS** · At D=128, a preconditioned solver can lower the final
projected force without improving retrieval. For E7c with 128 labels,
Capital p=½ and the 400-step cap, report the median relative residual,
tolerance count and paired angular recall change for L-BFGS minus gradient.
A lower median with more hits on tolerance supports better stationarity
on these graphs. Equal-time and cost results qualify any efficiency claim.
For recall, require a positive paired range versus both gradient and direct
before calling the gain clear on development rows. Otherwise report the
unresolved or negative finding. A low force cannot establish global optimality.

**HYPOTHESIS** · Joint radius and angle can recover different neighbors.
On the same Capital p=½ L-BFGS charts compare joint minus angular and
joint minus direct. Require a positive range on both for a clear gain.
Report both inputs, both label counts and the full panel for every arm.
Show p=1 versus p=½, long versus short caps, solver contrasts and spectral
comparisons as exploratory sensitivities. No p-values or best-of-panel
claims. No result in A determines these choices.

## Common rows and equal controls

Reuse A's ordered splits, kernels, direct control, denominators, votes
and component resampling in [the first protocol](PROFILE_PROTOCOL.md).
Require direct predictions to match M2D-02 exactly. No external targets,
3D information or change of label budget. Reuse M2D-02's top-25 training
graph and degree scaling, including the original argpartition tie behavior.
The first study checks sparse-vote sensitivity only. It does not certify
solver robustness to alternative graph tie resolutions.

Train K uses the symmetric union of directed edges. Each readout uses
the same directed top-25 self-excluded references and held-out rows Q,
scaled with the same training degrees as M2D-02. Never fit a basis to
the test rows. For every basis B apply X=QB on both sides, without
additional insertion or settling. The solver comparison therefore
concerns a common linear extension. References participate in fitting
the basis and omit their own edge in the subsequent pull.

## Solvers

For every input, fold and draw use D=128 and a common nested Gaussian
initialization (first 128 columns of the M2D-01 seed's 256 columns).
All iterative arms normalize initial rows to unit length.

- Maximize Capital I·PR^p at p=½ and p=1, or nematic Lohe
  I/2 − γ‖ZᵀZ‖²/(4N) at γ=10 and γ=sum of the full positive
  eigenvalues of K. I=tr(ZᵀKZ) and PR=N²/‖ZᵀZ‖². No extra mean
  term. Raw Capital handles nonpositive starting I without a warm-up.
  The [synthetic checks](../../tests/test_molecular_iterative.py)
  compare directional derivatives and the same-state self-tuned force.
- For each objective use [gradient and preconditioned Riemannian
  L-BFGS](iterative.py), both with Armijo ascent, row retraction and the
  same normalized force tolerance 10⁻⁶. L-BFGS uses five curvature pairs,
  rowwise parallel transport and diagonal scaling. Record rank, PR,
  objective, raw and relative gradients, termination, evaluations and
  backtracks at 100 and 400 accepted steps on one path. Retain early
  stops at both checkpoints. For Lohe log the upper objective bound
  from the full PSD trace relaxation minus attained objective. A positive
  gap can include the effects of rank and unit-row constraints.
- Four [frozen spectral extensions](spectral.py) share one training
  eigensystem and include the leading stationary mode. Use the leading
  positive modes, maximum 128, zero padding below numerical rank and a
  single Frobenius rescaling to √N per basis. Diffusion uses half time
  and a 10⁻⁶ floor. Ridge whitening uses h=1/(λ+0.05). Resolvent
  uses h/√(λmax+1−λ). Burg uses h√(3/(τ−λ)), with τ solving
  Σ 3/(τ−λ)=N on all modes before truncation. These are fixed spectral
  controls. Log numerical rank and any tie at the width boundary.
- Save all pull lengths. Read with cosine, radius agreement
  2rs/(r²+s²) or their product. A zero vector gives zero similarity
  on all three. Keep ties and every prediction. Weighted voting is
  secondary. Compute A's gain-one training recovery bound on every X.
- Log wall time, peak process RSS and elapsed seconds per checkpoint.
  Counterbalance method order by seed plus objective index parity. For
  each objective and graph compare objective and relative force at the
  last completed iteration within the shorter total 400-cap wall time.
  If no joint clock point exists, report missing pairs. Include setup
  and line searches, exclude voting, feature construction and shared
  eigensolver from these iterative times. Time the four spectral filters
  together. Clock summaries are descriptive and sensitive to other load.
- Use clean source lock, single-thread workers and fresh external run
  directories. Replay all deterministic raw predictions and diagnostics
  under optimized Python and compare byte for byte. Emit clocks
  separately from these comparisons. Keep all raw receipts.
