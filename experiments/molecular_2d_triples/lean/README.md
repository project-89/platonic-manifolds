# M2D-I4 · What does holding the donor fixed isolate?

## Story Emerging from the Data

**PROVEN (Lean 4)** · When a single donor patch faces two different
rivals, the score of the donor's own answer drops out of the change in
margin. A larger margin against the distant name can therefore arise
solely because that rival scores lower. If each rival supplies a second
patch, the two rival patches can also contribute to the change.

## Fixed and changing rows

**PROVEN (Lean 4)** · In [Rivals.lean](Rivals.lean) let $d$ denote
the donor's answer, $c$ the closer spelling and $f$ the more distant
spelling. For any real margin $M(x)$ against rival $x$, define
$\Delta M=M(f)-M(c)$. Let $S$ score the answers under a single fixed patch.

- `rivalDelta_fixed` gives $\Delta M=S(c)-S(f)$ when
  $M(x)=S(d)-S(x)$. A constant offset added to every score cancels.
- `rivalDelta_host` subtracts the same host's answer margin in each
  comparison. The result is $(S(c)-H(c))-(S(f)-H(f))$ for host scores $H$.
- `rivalDelta_pair` uses the [symmetric assignment](../../molecular_2d_names/lean/README.md)
  with a separate score row $R_x$ for each rival's patch. The result is
  $S(c)-S(f)+(R_f(f)-R_f(d))-(R_c(c)-R_c(d))$.
- `rivalDelta_scaled` gives
  $\Delta(wM)=w(f)\Delta M+(w(f)-w(c))M(c)$.
  A normalization that depends on the rival can affect the contrast.
  The fixed-row cancellation alone does not cover a cosine between
  two normalized state differences.

## Matching chemical distance

**PROVEN (Lean 4)** · Suppose a measured margin has the additive form
$T(x)=M(x)+b+N(z(x))$ where $b$ is constant within the triple and
$z(x)$ measures chemical distance from the donor. By `rivalDelta_distance`,
$\Delta T-\Delta M=N(z(f))-N(z(c))$. Exact distance matching removes
this term (`rivalDelta_exact`). For a caliper $|z(f)-z(c)|\le\varepsilon$
and an $L$-Lipschitz nuisance $N$, `rivalDelta_caliper` bounds the
absolute error by $L\varepsilon$. The distance criterion supplies no
estimate of $L$. Other structural features, interactions and the effect
of thresholding a margin into a win remain outside this bound.

## Verification

From the Platonic Manifolds root run
`python3 -B experiments/molecular_2d_triples/lean/check.py`.
The [checker](check.py) runs Lean and compares the source digest and
transitive axiom dependencies with the [receipt](receipt.json). Supply
`--foundation` for a prebuilt checkout at the pinned revision.
