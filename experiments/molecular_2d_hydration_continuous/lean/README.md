# I5O · Which distance relationships are automatic?

## Story Emerging from the Data

**PROVEN (Lean 4)** · Pick any two distinct vectors, including arbitrary codes. Place each measurement on the line through them by affine interpolation. The resulting relative squared distances will match the scalar measurements exactly. The construction itself guarantees that match. To ask whether language carries the distances, measure the geometry of the independently encoded descriptions.

## Scope

**PROVEN (Lean 4)** · [DistanceControls.lean](DistanceControls.lean) verifies five statements.

- `unit_gap` and `unit_gap_order` show that applying the same conversion $x ↦ ax+b$ with $a>0$ to every measurement multiplies every absolute gap by $a$ and preserves the strict ordering of gaps. These identities concern exact values before rounding or tokenization.
- `scalar_gap_direction` gives $+1$, $-1$ or $0$ after dividing a scalar gap by its absolute value. At a tie, Lean's real division convention gives zero. A numerical implementation needs an explicit tie convention. The normalized value cannot distinguish two positive gaps of different sizes.
- `chord_squared_gap` shows that $L(t)=p+t(q-p)$ gives $‖L(x)-L(y)‖²=‖q-p‖²(x-y)²$ in a real normed vector space. The parameter can also lie outside the unit interval.
- `chord_normalized_gap` divides each squared gap by the sum of squared gaps over a finite family of pairs. If the scalar total is positive and the endpoints are distinct, each resulting share equals the corresponding scalar share, irrespective of the endpoints.

These results do not cover renormalizing each interpolated vector separately, nonlinear encodings or empirical atlas performance. The final theorem uses total squared gap as its denominator. It does not establish a particular centered-kernel score.

## Replay

Run `python3 -B experiments/molecular_2d_hydration_continuous/lean/check.py` from the Platonic Manifolds root. The [checker](check.py) uses the sibling Foundation checkout's prebuilt mathlib. Pass `--foundation` for another checkout with the same toolchain and pinned mathlib revision. The [receipt](receipt.json) records the source digest and transitive axiom dependencies.
