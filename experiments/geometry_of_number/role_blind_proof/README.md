# Which symbol belongs, and which symbol is the product?

Imagine seeing groups of symbols written together. You know that one member combines the ingredients of the others, but no one has marked which one. If someone hides a member of a genuine group, surrounding groups can sometimes tell you exactly which symbol is missing.

**Knowing who belongs together can still leave the product role completely open.** We found a change of perspective that preserves every group in a complete table while changing which member counts as the result. Each member can play that role.

There is also a trap. If the questioner gives us a pair without promising that it belongs together, the same clues can suggest a convincing answer even when the group does not exist. The next test should include such questions and allow the observer to decline.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [RoleBlind.lean](RoleBlind.lean) has 16 statements. The hidden model uses nonempty sets of ingredients. A product joins disjoint sets by union. The output role disappears from the visible events. This corresponds to a bounded exponent box with each exponent either 0 or 1 and the unit excluded.

### Completing a known event

**PROVEN (Lean 4)** · Let each anonymous symbol have a distinct Boolean signature F. The proof assumes that every true event has zero parity in each coordinate. The theorem `event_even` verifies this for disjoint union in any of the three output roles. No coordinates need to be given to a reader using only the following pattern.

    {a, x, y}     {b, x, z}     {c, y, z}

**PROVEN (Lean 4)** · Combining these parity equations cancels each of x, y and z twice. The remaining equality is F(a) XOR F(b) = F(c). If {a,b,d} is a true event, F(d) equals the same vector. Injectivity forces c = d. See `cancel`, `witness_forces` and `completion`. The proof neither requires nor ensures that a witness can be found.

**PROVEN (Lean 4)** · The theorem `invalid_pair` shows why the promise matters. Take three singleton sets x, y and z. Define a = x ∪ y, b = x ∪ z and c = y ∪ z. All six symbols are distinct and nonempty, and all three displayed events hold. Yet a and b overlap without either containing the other. There is no third member that completes them. Parity alone cannot certify membership.

### Changing the root

**PROVEN (Lean 4)** · Add a point r outside the ingredient set. Represent each symbol by a cut of this enlarged set, using the side that omits r. Every nonempty subset of the original ingredients gives one such representative. To omit another point s instead, complement exactly the representatives containing s. In coordinates this is

    move(s,A)(i) = A(i) XOR A(s).

Theorems `move_site`, `move_back` and `move_bijection` show this gives mutually inverse maps on all representatives. On a finite box of dimension d there are d+1 choices for the excluded point. The formal statements work on an arbitrary index type.

**PROVEN (Lean 4)** · Suppose A and B are disjoint and C = A ∪ B. The following table describes which representative becomes the union.

| Location of new root s | Union after the change |
|---|---|
| Outside C | C |
| In A | A |
| In B | B |

The entries denote the same visible labels in every row. For example, if s is in A, the representatives of A and C are complemented. Now B and the complement of C are disjoint and their union is the complement of A. The theorems `role_law`, `join_moves`, `event_moves`, `event_iff` and `same_view` establish this transformation and equality of the entire unordered relation on the original labels, including the absence of every non-event.

**PROVEN (Lean 4)** · By `unique_role` each world gives an unambiguous union for a true event. By `three_roles` every member can be that union in a world giving exactly the same visible table. Thus `no_universal_reader` rules out any deterministic reader that always names the product from that table and a fixed queried triple, even with the queried labels in a fixed order.

### Limits and replay

**HYPOTHESIS** · Role-specific sampling, a named generator, a known top element or responses that depend on the hidden orientation could break this ambiguity. Such extra information is outside the equal-view theorem. No average-case accuracy, response dynamics, learned geometry or simulation conformance follows from these statements.

From the Platonic Manifolds root, point `FOUNDATION` to a prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`.

```sh
python3 -B experiments/geometry_of_number/role_blind_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/role_blind_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) verifies pinned inputs, rechecks the standalone source and compares all transitive axiom lists with the [receipt](receipt.json). The proof uses Lean's prelude. It requires no simulation output. Only `propext`, `Classical.choice` and `Quot.sound` are permitted.
