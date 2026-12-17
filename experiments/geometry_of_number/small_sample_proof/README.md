# Why a short sample can force a misleading rule

Suppose an observer looks for a group of answers whose yes count always has the same parity. If the observer has seen only a few sheets, it can be impossible to avoid finding such a pattern. This is true even when the source permits every answer sheet.

The first sheet sets a reference. Each additional sheet may contradict some of the candidate rules. The survivors have a useful symmetry. If a new sheet contradicts any of them, the contradicted rule pairs every survivor with another one that gives the opposite result on the new sheet. Exactly half survive that step.

There is a stronger warning. We can choose in advance which group of columns we want the observer to find. A small sample can make that group the only surviving explanation. Adding a single new sheet then removes every surviving explanation. A unique fit on the sample can still be an accident.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X5b · Post-run explanation.** [SmallSample.lean](SmallSample.lean) checks 15 theorems in `Platonic.SmallSample`. It imports the [blind parity reader](../blind_rules_proof/README.md). Each observation is a complete six-bit row. The sample is a finite set, so repeated rows contribute only once. All rows use the same column labels. A candidate is a nonempty set of columns whose XOR is constant, either even or odd. We count supports, not the possible choices of constant on empty data.

### The count of surviving supports

**PROVEN (Lean 4).** Take a reference row a. The function `kept` initially includes all 64 supports, including the empty one. Each further row v contributes a constraint that the parity of v XOR a on the support be zero. By `fits_via_reference`, removing the empty support at the end gives exactly the nonempty constant parities.

**PROVEN (Lean 4).** Theorem `bit_diff` says that testing the symmetric difference of two supports adds their two parity answers by XOR. By `closed`, this operation stays inside the surviving supports. Suppose a particular surviving support fails the next row. Taking symmetric difference with it pairs every passing support with a failing one. This switch is its own inverse. Thus `step` proves the population stays unchanged or halves exactly.

**PROVEN (Lean 4).** By `dimension`, `count` and `lower_bound`, for n distinct rows and F surviving nonempty supports,

    F + 1 = 2^d,    6 − max(0, n − 1) ≤ d ≤ 6.

Consequently `unavoidable` gives at least one nonempty constant parity on every sample of at most 6 distinct rows. At 4 distinct rows there are at least 7 such supports. No assumption about the source of those rows is used. These are deterministic counts. They do not predict how frequently a sample will have exactly one surviving support.

### Sharpness and a prescribed false lead

**PROVEN (Lean 4).** Choose a nonempty support S and a pivot p in S. Start with the all-no row. For each of the five other columns i, use the row with a yes at i and, if i belongs to S, also at p. These are six distinct sheets. A constant parity must be even because of the reference row. The other five rows force any nonempty fitted support to include p and to match S on all remaining positions.

**PROVEN (Lean 4).** By `probe_size`, `sample_fit`, `only_fit` and `sharp`, this construction leaves exactly S as a nonempty fit. One more row with a yes only at p contradicts S. Since no new support can become constant by adding a row, the seven-row sample has no fit. All these sheets are permitted by the free family. This gives an explicit counterexample to inferring the generating law from a unique short-sample fit.

### Replay

From Platonic Manifolds, set `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies the local source bindings, compiles the imports in a temporary directory and checks the [receipt](receipt.json) against the pinned dependencies and standard axiom allowlist.

```sh
python3 -B experiments/geometry_of_number/small_sample_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/small_sample_proof/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `7868830bd8842889c96ee54047e1f67f5a8109943d47da9c552cadc0363639b2`
- Receipt SHA-256 `eaa90fb6d1b09339d85924c1da92a030c096df7f0d3860e3b3818ca8158a92f5`
