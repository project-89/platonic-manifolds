# Independent review of the two inventories

The proof and README pass the scope check. Every visible product fits both inventories, yet a basic ingredient in one is a doubled ingredient in the other. To distinguish them, ask whether the disputed square holds. Silence about that product leaves the question open.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-P3 scope review — PASS.** `worlds.py:20–44` selects 21 binary products and applies the same packing as `Packed.lean:22–24`. Unordered operands and shared relabeling preserve the argument. `indistinguishable` rules out a deterministic verdict guaranteed correct on both completions. It gives no error rate or guarantee that an anonymous observer can locate the separating square. Read-only source review, without replay.

---

**PRELIMINARY / EXPLORATORY · Provenance.** The text above is the verbatim independent review. The experiment source is `experiments/geometry_of_number/primes/rescue/worlds.py` on `research/euler-prime-geometry` at `76974b8`. The [Lean receipt](receipt.json) is local to this notebook.
