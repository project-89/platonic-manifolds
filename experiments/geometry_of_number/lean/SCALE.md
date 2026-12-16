# Which scale can preserve multiplication and order?

## Story Emerging from the Data

The question was whether ordinary order supplies enough information to pin down a numerical scale when multiplication acts like addition. It does, provided those rules hold exactly across the positive integers. Apart from a choice of units, the only nonconstant answer is a logarithm.

The reason is that repeated multiplication amplifies even a tiny error in spacing. Compare powers of a number with consecutive powers of a fixed reference. The reference traps the growing discrepancy inside a fixed interval. That cannot continue indefinitely unless the original spacing was right.

For a finite experiment we can ask which comparisons were actually available and use those alone to bound the allowable error. If the experiment supplies order and enforces the product rule, finding logarithmic spacing is expected. The interesting test is whether a system recovers the missing rule or predicts comparisons it never received.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [ScaleRigidity.lean](ScaleRigidity.lean) contains the following results in the namespace `GeometryOfNumber`.

**Finite bound** · `power_sandwich_bound` accepts positive integers $a$ and $b$ with $b>1$, natural exponents $k,m$, and real scores $x,y$ with $y\ge0$. Assume

$$
b^m\le a^k\le b^{m+1},\qquad my\le kx\le(m+1)y.
$$

Then

$$
k\left|x-\frac{y}{\log b}\log a\right|\le y.
$$

This uses only the stated comparisons. For example, $2^{19}\le 3^{12}\le 2^{20}$. If doubling contributes unit score and the corresponding score inequalities hold, the score for tripling lies in $[19/12,20/12]$. The bound is vacuous at $k=0$. Larger exponents can narrow the interval only when the requisite comparisons are available.

**Global rigidity** · `ordered_product_scale` assumes a real score $f$ with $f(ab)=f(a)+f(b)$ on all positive integers and $f(a)\le f(b)$ whenever $0<a\le b$. Then $f(a)=c\log a$ for every $a>0$, for some $c\ge0$. The proof calibrates at $b=2$ and uses the finite bound with arbitrarily large $k$. The value at zero is unconstrained. Weak order allows the constant zero score. A positive reference score excludes that case.

These statements concern a scalar score. They do not determine the dimension or metric of an ambient manifold, establish how a physical system acquires the score, or imply that a finite or noisy dataset satisfies the global assumptions. No claim about the zeta zeros follows from these bounds.

Both theorems use only `propext`, `Classical.choice` and `Quot.sound` under the pinned Lean and mathlib toolchain.
