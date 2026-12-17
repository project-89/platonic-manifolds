# When can surrounding groups rule out a plausible answer?

The old rule cancels shared ingredients. It can suggest a partner even for mixtures that cannot combine. Can the surrounding groups reveal the problem before we accept the answer?

**Yes, provided we identify the landmarks correctly and the world follows the specified rule.** Each landmark singles out a point. We can follow a chain of groups that leaves a chosen comparison unchanged. This lets us tell whether a symbol puts a pair of points together or apart, even if we cannot inspect the ingredients directly.

Now consider red with blue and red with green. Red belongs to both mixtures. Blue belongs only to the first. Green belongs only to the second. A reference point outside the mixtures belongs to neither. Seeing all these possibilities rules out a group. The mixtures overlap, and neither contains the other.

There is also a way to justify accepting an answer. If we can read the whole pattern of a pair and it matches a genuine example, the old rule's proposed partner is valid. Missing examples can still hide valid patterns. The next test is whether enough of these comparisons can actually be read from incomplete groups and what happens when the world allows different combinations.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X2, local conditional statements.** [CutCertificate.lean](CutCertificate.lean) imports the [overcompletion proof](../overcompletion/README.md) and the [role-erasure argument](../role_blind_proof/README.md). The [receipt](receipt.json) records 23 checked declarations in the namespace `Platonic.CutCertificate`.

### What a path preserves

**PROVEN (Lean 4).** A cut divides a set of points I into two sides. A nonempty binary signature a with a(r) = 0 represents the side excluding a hidden root r. The landmark at k is the singleton cut at k. When k = r its representative is the complement of that singleton. The separation of i and j is a(i) XOR a(j). Exchanging the sides preserves this bit.

The `Sound` hypothesis requires only that each observed triple has even parity in every coordinate and each landmark mark names a genuine singleton cut. The marks may be partial. No direction, raw bit or product label is required by the inference rules.

- `landmark`, `apart` and `together` give the initial bit. For distinct i and j, either of their own landmarks separates them. Any other landmark keeps them together.
- `step` and `propagate` preserve the bit along a finite path. The third member of each traversed group must be a landmark for a point other than i and j. The argument still holds in worlds that add other even-parity triples.
- `Read` records derivations from the initial bits and paths. It also allows symmetry and chaining comparisons at the same site. `read_sound` and `no_conflict` cover every such derivation. A reader using just direct paths is a special case.
- `read_code` recovers the signature relative to any chosen reference s when every comparison with s is available. Its entry at s is zero. No inference of the original root or the role of product follows.

### When a profile settles the question

**PROVEN (Lean 4).** In the full Boolean disjoint-union family, take two distinct nonempty signatures a and b at the same root. A legal event allows any member to be the disjoint union of the other two. The only possible partner is their symmetric difference.

| Occupied cells of (a,b) | Consequence under the disjoint-union law |
|---|---|
| All of 00, 01, 10 and 11 | The pair overlaps without containment. No legal event exists. |
| At least one missing in the full signature | Disjointness or containment supplies the event. |

The root supplies 00 in the original orientation. Moving the reference can swap cell names, preserving whether all four occur. Theorems `four_iff` and `partner_iff` allow even independent changes of reference on the two sites. `certificate` requires only a witness to each pattern to reject a pair. `covered_iff` gives a two-sided test when every point has been read. An unknown bit must never be silently treated as zero.

**PROVEN (Lean 4).** The function `profile` sorts the four cell counts, retaining zeros. The point list must cover every landmark, including the reference. For actual populations, list each point once. The zero-cell proofs only require coverage. By `profile_test` and `legal_zero`, every genuine example has a zero. By `catalogue_match` a fully read candidate pair matching the sorted profile of a fully read genuine example admits a partner. By `matching_proposal`, any partner suggested by the earlier overlap witness on even rows must then be that legal partner.

**Scope.** If some legal profile type never occurs in the observed examples, a catalogue can miss genuine groups. If a world admits additional four-cell events, a four-cell observation can still rule out disjoint union, yet that group may be legal under the new law. No theorem here certifies landmark detection, path availability, catalogue coverage, oscillator dynamics, numerical code or measured error rates.

### Replay

Use Python 3.10+ from the Platonic Manifolds root. Set `FOUNDATION` to an existing prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) verifies both local source hashes against their receipts, recompiles the imports in a temporary directory and checks the new declarations against the recorded receipt. Only `propext`, `Classical.choice` and `Quot.sound` are permitted.

```sh
python3 -B experiments/geometry_of_number/cut_certificate/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/cut_certificate/check.py --foundation "$FOUNDATION"
```

- Lean source SHA-256 `4bdd638fccd444cfaa0a51601abddbf6c82a77f6fc3d7053e957d587206e5a56`
- Receipt SHA-256 `ac3c4e39231b5bab1c9c8a71c3cbfcdd533d6e6af137a5470e63b3d37a134f65`
