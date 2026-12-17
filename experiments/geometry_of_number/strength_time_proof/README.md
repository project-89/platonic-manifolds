# What survives when every connection shifts together?

Suppose we raise or lower every connection equally just before we question the clocks. The direction in which the clocks turn stays the same. The strength with which a clock pulls back changes by exactly the amount we added. How much stronger its pull is than the average stays unchanged.

This lets us give different histories the same average strength and ask which differences remain visible. The common level we choose cannot change whether two noisy answers could coincide. A reader that uses an old cutoff can still change its verdict as we move that level.

There is also a test for moving our second measurement to another site. If the two sites give close answers and the original decision has enough room for that change, the distant measurement preserves the decision. We still need the experiment to tell us how often this happens.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-U9 companion.** [StrengthTime.lean](StrengthTime.lean) imports the [ordered triangle calculation](../orientation_proof/README.md) and the [two-reading error model](../second_probe_proof/README.md). All claims describe an instantaneous reset snapshot or a decision rule. Changing strengths **before** the writing or waiting stages can change the whole history. The proofs do not equate such trajectories, establish a time law, or prescribe a physical intervention on the living lattice.

### The two measurements

**PROVEN (Lean 4).** The finite ordered strength matrix K includes diagonal entries. The directional reading y on a triangle (a,b,c) is

    (K_ab − K_ba) + (K_bc − K_cb) + (K_ca − K_ac).

For a probe p with nonnegative fixed sensitivities W and strictly positive total gain, define

    z_p(K) = Σ W_ij K_ij / Σ W_ij.

The global mean μ(K) uses W_ij = 1 for all n² ordered slots with n > 0. The [experiment’s local probe](../second_probe/PROTOCOL.md) uses h sin(hθ) for W, where h counts input appearances minus output appearances at the measured site. The proof requires the stated weight and gain hypotheses. It leaves the response formula, measured gain and numerical implementation of that probe to separate checks.

- `mean_eq` identifies the uniform reading with the arithmetic mean. `restore_mono` and `restore_bound` give monotonicity and a bound by the maximum pointwise strength change.
- `circulation_shift` and `velocity_shift` prove invariance under K ↦ K + δ. The second theorem applies the existing quaternion velocity identity for a commutative table with a closed triangle and distinct inputs. It holds before dividing by sin²θ.
- `restore_shift` gives z_p(K + δ) = z_p(K) + δ. Thus `difference_shift` preserves the local minus remote reading for any probes p,q.
- `mean_matched`, `residual_matched` and `matched_gap` apply the history-specific choice δ = t − μ(K). The mean becomes t and every reading becomes t + r_p(K), where r_p(K) = z_p(K) − μ(K).

These identities hold for real entries. Any use as actual positive couplings must separately ensure the shifted strengths remain positive.

### A limit for any reader

**PROVEN (Lean 4).** Suppose the same cue, measurement conventions and public side information apply across two histories K,J. Errors may range over the full closed rectangle of radii e,f. After matching the two means to a common target, `matched_overlap_iff` characterizes exactly when the histories can give an identical observed pair.

    |y(K) − y(J)| ≤ 2e   and   |r_p(K) − r_p(J)| ≤ 2f

The target cancels. For different labels a common observed pair prevents a guaranteed deterministic answer. If the two residuals are within f of a common center, `small_residual_iff` reduces this condition to the first inequality alone. Across an entire set of histories the same reduction applies if all residuals fit a single interval of width 2f, even if that interval is far from zero. A common target shift can change the decisions of a particular fixed reader while preserving every such pairwise ambiguity.

### A sufficient margin for moving the second probe

**PROVEN (Lean 4).** For the [R-U8 reader](../second_probe/README.md), the sign of the observed y predicts the earlier turn. Its magnitude above the cutoff T predicts agreement and below predicts opposition. Zero or equality fails. Write v for y oriented by the true earlier sign. `safe_iff` says that for e ≥ 0, every allowed observation is correct exactly when at each u within f of z we have v > e and the corresponding strict inequality below.

| True relation | Requirement |
|---|---|
| Agreement | T(u) < v − e |
| Opposition | v + e < T(u) |

Assume |T(a) − T(b)| ≤ L |a − b| everywhere for L ≥ 0. Let d = |w − z|. Theorem `transfer` gives

    safe(y,z,e + Ld,f)  ⇒  safe(y,w,e,f).

The first response and the label are unchanged. Every allowed remote reading has a corresponding local reading at distance d. The extra Ld of first-coordinate margin covers the largest possible cutoff change. This sufficient condition can fail even when both sites work. For clean decisions use e = f = 0. For a piecewise affine cutoff, the earlier `piecewise_iff` theorem gives an endpoint test for the premise.

**PROVEN (Lean 4).** By `matched_transfer`, the local-to-remote distance before matching also sets this budget after matching. The premise must hold for the shifted local reading. The result does not assert that an old cutoff necessarily transfers across the mean change itself. These statements use exact real numbers. Any numerical guard, estimated slope or rounding tolerance needs separate accounting.

### Replay

Use a prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711` as `FOUNDATION`. From the Platonic Manifolds root run

```sh
python3 -B experiments/geometry_of_number/strength_time_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/strength_time_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) compiles both local dependencies into a temporary directory, verifies the pinned sources and compares the full [receipt](receipt.json) for all 15 declarations. Permitted axioms are `propext`, `Classical.choice` and `Quot.sound`. No simulation runs or Foundation edits are required.
