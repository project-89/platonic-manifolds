# When every visible product agrees

Can checking every available multiplication fact tell us which symbols are basic ingredients? Sometimes the same clues support incompatible answers. In one inventory a symbol stands for a basic ingredient. In another it stands for a double portion of something else. Both inventories agree on every product the observer sees.

A useful extra clue would be whether a particular symbol multiplied by itself gives the disputed symbol. That single question separates these two possibilities. More accurate recordings of the same positive facts cannot settle it if the recordings depend only on those facts.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-P3 companion.** [Packed.lean](Packed.lean) formalizes the arithmetic behind the twin inventories. Coordinates count factors. Multiplication of symbols corresponds to ordinary addition of coordinates whenever the sum is still inside the box. We exclude the all-zero vector in both inventories. A generator means a present slot with no decomposition into two present slots in the **full** table. The visible evidence consists solely of positive products.

- `bit_round_trip` and `digit_round_trip` prove that mapping (a,b,c,d) to (a + 2b, c + 2d) bijects the nonzero binary quadruples and the nonzero pairs of digits below four. Quotients and remainders by two give the inverse. The fifteen labels can therefore index either complete inventory.
- `preserves_rows` proves that every product of the binary table is also a product of the packed table. There is no modular arithmetic. Packing is linear on each available sum.
- `high_is_generator`, `carry` and `high_is_composite` separate the slot (0,1,0,0). The binary table admits no decomposition. In the packed table its coordinates are (2,0), the sum of two copies of (1,0), each represented by (1,0,0,0).
- `indistinguishable` quantifies over every visible subset of the binary rows. The two complete tables are compatible with that view. Any deterministic observation of the view followed by a generator verdict for that slot must fail on at least one completion. An abstention can avoid a wrong commitment while leaving the question unresolved.

**Scope.** The common slot labels are canonical. An identical relabeling of both inventories supplies no extra clue. The proof permits arbitrary deterministic processing of the positive view. A known dimension, certified absence of a row or other information about the hidden completion changes that premise. It makes no prediction about measurement error, dynamics, implementation fidelity, benchmark frequencies or prime distribution.

### Replay

Set `FOUNDATION` to the prebuilt checkout at `e8c700f5854039655f18c672d0daee133d08f711`. From the Platonic Manifolds repository run

```sh
python3 -B experiments/geometry_of_number/packed_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/packed_proof/check.py --foundation "$FOUNDATION"
```

The [checker](check.py) uses the pinned Lean toolchain and verifies the local environment and [receipt](receipt.json). The proof imports Lean’s standard library only. The axiom allowlist contains `propext`, `Classical.choice` and `Quot.sound`.
