# Which sign survives a noisy measurement?

Giving the reader the correct site changes how much noise it can tolerate. If the site is known, a disturbance only needs to weaken the correct reply. If the reader must also find the site, the same disturbance can weaken that reply and strengthen a rival at once. The latter test can fail even when the clean rival is completely silent.

There is a second trap. A response can look like the sum of two signals simply because mirroring both turns reverses its sign. Testing whether the memories combine independently calls for separate measurements with each turn written alone.

## Technical Details & Receipts

**PROVEN (Lean 4) · Conditional readout bounds.** [Directional.lean](Directional.lean) imports the [reset orientation result](../orientation_proof/README.md). Each measured channel may vary anywhere within its error bound. Every combination is allowed. No probability distribution is assumed. Use normalized transverse velocity, obtained by dividing by the squared sine of the probe angle. Let m denote the target response multiplied by its correct sign, r the largest absolute response among eligible rivals, e ≥ 0 the error budget per normalized output and f ≥ 0 the decision floor. Cues are excluded. Applying the abstract predicate to the reader requires that the target differ from both cues, as in all the selected triples. All inequalities are strict because a tie fails.

| Theorem | Necessary and sufficient condition for success under every allowed error |
|---|---|
| `known_iff` · supplied target | m > f + e |
| `blind_iff` · find the target and sign, with an attained rival maximum | m > r + f + 2e |
| `triangle_blind` · closed product case below | signed circulation > f + 2e |

The necessity proof in `blind_iff` weakens the signed target by e and pushes a maximizing rival outward by e. Equality allows a failing observation. Failure of a guarantee leaves performance at a particular random noise level open.

**PROVEN (Lean 4) · Structure of the probe.** In a commutative table satisfying (x ⋆ y) ⋆ y = x, distinct ordered cues a,b select c = a ⋆ b. At the identity reset with perpendicular probes, `silent` proves every other transverse reading vanishes for arbitrary ordered strengths. With nonzero sine and at least one eligible rival, `triangle_blind` combines this with the [triangle identity](../orientation_proof/Orientation.lean). Thus r = 0 even when the strengths contain traces from other writes. The guarantee still depends on the magnitude and sign of the circulation at c.

**PROVEN (Lean 4) · Interference.** At a fixed cue let s,t be the target and competing signs. If simultaneously reversing both negates the response, `mirror_expansion` forces y(s,t) = A s + B t with A the half-sum of y(+,+) and y(+,−) and B their half-difference. With the requested sign placed first, the theorem `separation` gives the exact condition A − |B| > p to clear threshold p for all four sign pairs. This does not prove the symmetry of a numerical trajectory or bound how writing changed either coefficient.

The results concern a snapshot with a supplied orientation frame. They do not establish memory formation, numerical conformance, protection against errors in the writes or bonds, or an advantage from adaptation.

### Replay

Use the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711` as `FOUNDATION`. From the Platonic Manifolds repository run

```sh
python3 -B experiments/geometry_of_number/directional_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) checks the Foundation and Mathlib pins, rebuilds the local orientation dependency in a temporary directory, and compares the Lean axiom output and source hashes with [the receipt](receipt.json). It permits only `propext`, `Classical.choice`, and `Quot.sound`.
