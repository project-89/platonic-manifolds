# How much softening must accompany a change in pull?

At the instant a fresh spring is stretched, there are two things we can ask. How much extra force would a tiny further stretch produce? And how quickly is the spring itself starting to change? In the living rule, one answer tightly constrains the other. In our synthetic material, the answers are further apart.

The difference survives a change of angle units. If we match the immediate stiffness at a nonzero stretch in the range below, the living rule starts writing too much softening per recovery time. Slowing its clock can reduce that initial rate in ordinary time, but then also slows recovery. A useful next experiment would measure both responses separately. The finding alone says nothing about which predictor wins on a whole wave.

## Technical Details & Receipts

**PROVEN (Lean 4) · supplemental analytic result.** [ResponseConstraint.lean](ResponseConstraint.lean) · [kernel log](constraint_lean.log) · [audit digests](constraint.sha256). Derived during pre-run review, after practice and before calibration. This is outside the decision family and has no effect on selection or scoring.

### Two observables at a pristine edge

**ALGEBRAIC IDENTITY.** Write $M$ for the tangent of tension with respect to strain, holding the internal state fixed, divided by its unstrained value. Write $S$ for the instantaneous fractional softening rate multiplied by that law's own small-perturbation recovery time. Use pristine internal state at the instant of measurement. This is a constitutive comparison. It does not require a particular trajectory to visit that state.

For the source, $q=\sqrt{1+\alpha d^2}$, the normalized force is $d/q$, relative stiffness is $e^{-z}$, and the zero-strain relaxation is $\dot z=-z/\tau$. Thus at $z=0$,

$$
M_{\rm source}=q^{-3},\qquad
S_{\rm source}=\tau\,\frac{d}{dt}(1-e^{-z})=\frac{k(q-1)}{c\alpha}.
$$

For the living ring, let $x=ad$ with nonzero angle conversion $a$. At the equilibrium strength $K$, define $R=I_1/I_0$, $\ell=R(K)/K$ and $g=\ell-R'(K)$. The calibrated law uses $\eta=1/(\tau g)$. The normalized force is $\sin(ad)/a$ and $\dot K$ denotes the instantaneous drift at that strength. Hence

$$
M_{\rm live}=\cos(ad),\qquad
S_{\rm live}=-\tau\dot K/K=\frac{\ell}{g}(1-M_{\rm live}).
$$

**PROVEN (Lean 4).** The file checks both fixed-state derivatives, the rate formula with the actual CLR drift, the source rate conditional on its update, and the derivative of the rest drift used by the calibration. For $0<K\le 11/10$, the Bessel ratio satisfies
$(2+233K^2/1000)R(K)\le K$.
The proof rules out a positive maximum of the excess using the left slopes and the Bessel derivative. This gives $g>0$ and $\ell/g>4$ without a floating-point estimate.

For $0<|d|\le 11/10$, $0<k\le 11/10$, $7/10\le\alpha\le 11/10$ and $c\ge 8/25$, a separate bound gives $S_{\rm source}<4(1-M_{\rm source})$. The final theorem combines the results. If the normalized tangent moduli agree then $S_{\rm live}>S_{\rm source}$. This includes all nominal living strengths and all true material parameters in this study, subject to the stated instantaneous strain and pristine-state restrictions.

### Limits

**HYPOTHESIS.** This constraint might help explain a tradeoff between writing quickly and forgetting promptly. A finite pulse passes through many coupled, already modified states. The theorem provides no lower bound on integrated forecast error, no observation or estimator result, no implication that a selected clock must be slow, and no impossibility claim about other living laws. In particular, a different recovery time can match an instantaneous rate in laboratory time. The theorem compares rates in recovery units.
