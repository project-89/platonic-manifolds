# Can multiplication alone give primes their places on the number line?

## Story Emerging from the Data

Suppose we erased the names of every number but kept every multiplication fact. Could we tell which prime was smaller? The answer is no. We could exchange any pair of primes and consistently rename every product involving them. All the multiplication facts would still agree. We could recognize a prime by the role it plays, yet its place on the number line would remain ambiguous.

This puts a precise limit on what a map of those relationships can show. If the map's distances respect every such exchange, all distinct primes are equally far apart. To recover their usual spacing, something else must distinguish their positions.

The next test should check how that extra information enters. Even deciding where to stop a list of numbers can give away part of their order. A useful comparison keeps whole families of products together under exchanges of prime names, then deliberately introduces order and asks what changes.

## Technical Details & Receipts

**PROVEN (Lean 4)** · [PrimeSymmetry.lean](PrimeSymmetry.lean) works on the full natural numbers. The maps fix the absorbing element zero and the unit one. A multiplicative bijection is an invertible renaming preserving every product. The underlying group of such renamings acts on the primes.

### Classification

**PROVEN (Lean 4)** · `multiplication_symmetries` states that restricting multiplicative bijections to primes gives a bijection onto the set of all permutations of the primes. The proof uses the following steps.

- `preserves_primality` shows that a multiplicative bijection preserves and reflects primality.
- `renameFactors_prime`, `renameFactors_inverse` and `liftPrimes_prime` extend any prime permutation to the natural numbers, by renaming the factors of each positive integer and multiplying them back together. Renaming by the inverse undoes this map.
- `determined_by_primes` proves uniqueness for multiplicative maps preserving zero and one.
- `swap_preserves_relations`, `swap_involutive` and `swap_breaks_order` show that exchanging distinct primes preserves both products and divisibility, undoes itself when repeated, and reverses the order of that pair.

### Consequences for geometry

**PROVEN (Lean 4)** · `invariant_constant_on_primes` makes every invariant single-input observable constant on primes. `invariant_prime_pairs` covers any two-input observable satisfying $K(f(m),f(n))=K(m,n)$ for every multiplicative bijection $f$. All **ordered pairs of distinct primes** have the same value. The proof maps any such pair to any other using at most two swaps. It needs neither a distance axiom nor symmetry of $K$.

The premise matters. If an embedding changes only by a common rigid motion under every such relabeling, its pairwise distances meet the premise even when the coordinates change. A randomly chosen orientation, externally supplied prime weights, a particular finite sample or a dynamical trajectory can break the symmetry. Whether a given implementation preserves it needs a separate check.

**PROVEN (Lean 4)** · `cutoff_breaks_swap` gives an explicit witness whenever $p^k \le N < q^k$. The number $p^k$ is in the sample through $N$ and its image $q^k$ is outside. For example, exchanging $2$ and $3$ sends $4$ to $9$, so the interval through $8$ does not respect this exchange. This witness alone gives no estimate of how much order a particular sample reveals.

**PROVEN (Lean 4)** · `order_rigid` shows that an increasing bijection of the natural numbers must be the identity. `successor_rigid` reaches the same conclusion when a multiplicative bijection respects the successor operation. Recovering the labels would still leave the choice of metric open. The proofs imply no specific distance law, oscillator frequencies, zeta spectrum, adaptive dynamics or empirical performance.

**HYPOTHESIS** · Compare a finite set with identical allowed exponent ranges for each included prime against a magnitude cutoff, an order-enriched version and a frozen control. Record which permutations preserve the sampled relations, boundary conditions and external inputs. In a fully symmetric setting, any repeatable preference for the *usual* ordering requires investigating how that ordering entered the system.
