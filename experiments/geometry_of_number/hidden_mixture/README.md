# When does hiding the guide cost extra questions?

We asked whether knowing how the guide chose each step could shorten the search for a missing destination. It helps exactly when possible guides disagree about which of two destinations deserves to be checked first. Then any shared order must put a less likely destination first for some guide. If the guides differ only in how strongly they favor the same choices, combining their evidence gives an order that works for all of them. To judge the practical cost, look at how likely the disagreeing guides still are after the walk.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X7 · Conditional search benchmark.** [HiddenMixture.lean](HiddenMixture.lean) treats a fixed observed path and conditions on one deletion. In the [protocol](../hidden_source/PROTOCOL.md), take the sources to be near, far and uniform, and the candidates to be the 15 compatible deletion sites. For source s and site d use joint mass

    a(s,d) = prior(s) × prior(d | s) × likelihood(path | s,d).
    M(s) = ∑d a(s,d)      W(d) = ∑s a(s,d)      Z = ∑s M(s) = ∑d W(d).

With equal source priors and a uniform deletion among the original 32 sites, the common prior factor can be dropped. Incompatible sites contribute zero. Keep the complete path likelihood from each source. The [fixed-source ratio](../exception_likelihood/README.md) alone drops a factor that can differ across sources.

A permutation p sends a zero-based question index to a candidate. Its cost counts the successful question. Define

    C(w,p) = ∑i (i+1) w(p(i)).
    C(W,p)/Z = ∑s [M(s)/Z] [C(a(s,·),p)/M(s)].
    I/Z = ∑s [M(s)/Z] [min_q C(a(s,·),q)/M(s)].

- `marginal_total`, `marginal_cost`, `posterior_average`, `candidate`, `average` and `informed_average` give the marginal probabilities and both cost identities. Equal prior odds need not remain equal after observing a path.
- `minimum` and `equality` characterize every optimal plan by descending weight with ties allowed. `lower_bound` gives I ≤ C(W,p) for every plan. By `matches_iff`, equality holds exactly when each source's weights decrease weakly along p.
- `strict_loss`, `common_order` and `price_iff` prove that the minimum of C(W,p)/Z exceeds I/Z exactly when two sources rank some pair in strictly opposite orders. A uniform source is indifferent. Even a very unlikely source can make the gap positive without making it large.

The normalized comparison assumes finite nonempty sets and positive joint masses on compatible pairs. The theorem takes those masses as inputs. It leaves the sampler, physical reader, numerical precision and size of any measured gap to the experiment.

### Replay

From Platonic Manifolds, set `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The Mode B [checker](check.py) verifies the pins, compiles the proof on standard input and compares theorem dependencies and hashes with [receipt.json](receipt.json).

```sh
python3 -B experiments/geometry_of_number/hidden_mixture/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/hidden_mixture/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `de03af11199673fc28b2d8c35766dfa3e14fa0afa4b038df6394b7913b1620ca`
- Receipt SHA-256 `0250444e932627bbffea134d71f425f78d1fab20be06e2f16e604806d79ccc96`
