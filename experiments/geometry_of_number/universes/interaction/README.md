# Reading a product from two equal pulses

Can simultaneous pulses reveal a product even when a pairwise summary loses it? The instantaneous response does isolate the product away from the pulsed sites. Subtracting each pulse’s separate effect cancels the rows where a pulsed site serves as the result. Both orders of the pulsed inputs then contribute at the same output. The next question is how long that signal lasts as the phases and connections change.

## Technical Details & Receipts

**PROVEN (Lean 4) · Local corollary.** [Interaction.lean](Interaction.lean) uses Foundation’s `Rows` and `productGrad`. Let $v(x)=-\mathrm{productGrad}(T,x,\mathbf 1)$ at the initial instant, with one unit of strength per ordered row. The strengths may evolve afterward. For pairwise distinct $a,b,j$ and any real $u$, `Platonic.Interaction.exactInteraction` proves

$$
v_j(u(e_a+e_b))-v_j(ue_a)-v_j(ue_b)=
\begin{cases}
2(\sin(2u)-2\sin u) & j = a * b,\\
0 & j \ne a * b.
\end{cases}
$$

Each ordered operand pair occurs exactly once and each row records its product. Only $a*b=b*a$ is required of the operation. Repeated roles in other rows are allowed. If the result equals an input, every eligible observation is zero. The formula can also vanish at special pulse sizes. This identity concerns initial velocity only. It gives no guarantee about later motion, adaptive memory, associativity or numerical implementation.

### Replay

From the Platonic Manifolds root, set `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711` with its pinned toolchain.

```sh
python3 -B experiments/geometry_of_number/universes/interaction/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) verifies the upstream revision and tracked sources, runs Lean against prebuilt imports, checks the printed axiom lists against `propext`, `Classical.choice` and `Quot.sound`, and compares the [receipt](receipt.json).

- `Interaction.lean` SHA-256 `2fbc17803edf2acc59c42b58695c0982650232bb17ec6aebf476ed960c748890`
- `receipt.json` SHA-256 `7d3de668f029652f274cb68cf3f60c55acd98eb52a24a3fc2a9cce77a3de0560`
