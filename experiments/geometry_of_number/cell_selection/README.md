# Can a living lattice recover the Field Calculator’s waves?

We gave a scrambled network of corners random orientations. Each corner knew its neighbors. No corner received its location, an arithmetic rule or a wave to imitate. Could the network find the patterns that carry numbers in Lee Smart’s Field Calculator?

**Ordinary attraction mostly erased the shape.** Almost everyone pointed the same way. When we explicitly discouraged that outcome and let the connections strengthen together, the orientations recovered the shape of the original object. Even the angles between corners that had no direct connection came back. Holding every connection fixed worked nearly as well.

Giving each connection its own freedom made the result worse. Connections between neighbors that were already close grew strong. Many difficult connections became so weak that they contributed almost nothing. The strongly connected pairs agreed beautifully while the original shape suffered.

We also found a limit on the question itself. The wave family includes a smooth pattern and an opposing one. The kind of arrow we gave each corner has just enough room for either exact pattern on its own. An exact mixture needs more room.

**The graph can guide a reconstruction of its own geometry.** We supplied the rule that discouraged collapse. The system never had to choose a number to mean one, discover multiplication or make a prediction about primes. Those questions remain open.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · R-V1, 17 December 2026.** [Protocol](PROTOCOL.md) · [Pre-run review](REVIEW.md) · [Independent reconstruction](POST_RUN_REVIEW.md) · [Interactive results](../../../results/geometry_of_number/cell_selection/selection.html) · [Report](../../../results/geometry_of_number/cell_selection/run/report.json) · [Replay](REPLAY.md). Standalone Geometry of Number study. No change to the anonymous product tests.

### What came from the source

**ALGEBRAIC IDENTITY.** [Lee Smart’s post](https://x.com/VFD_org/status/2133229444873511047) prompted the question. The [calculator’s notes](https://github.com/vfd-org/vfd-field-calculator/blob/main/docs/SCIENCE.md) specify a wave family, arithmetic interpretation and [external clock](https://github.com/vfd-org/vfd-field-calculator/blob/main/src/engine/dynamics.ts). We constructed the graph independently. Let A be the adjacency of the 600-cell, T=A/6. The arithmetic family W is the kernel of T²−T−I. The [integer checks](../cell_reference/README.md) establish that its real extension has dimension 8. Four dimensions have gain φ and four gain 1−φ. These are the smoothest nonconstant and most opposing modes. Both must be checked. A single wave returning says nothing about coverage of the entire space.

**HYPOTHESIS.** The imposed graph has 120 vertices, 720 edges and degree 12. Spin dimension, adjacency and the interaction law are supplied. The [flow](flow.py) gets random unit quaternions, adjacency and the arm specification. Each local link follows the SU(2) CliffordCLR rule, or all links use a common moving strength, or the strength stays fixed as a baseline. The evaluator uses intact coordinates only after simulation. The external recurrence tests the resulting spin columns. The actual settling dynamics do not execute it. The intervention against uniformity adds a global mean penalty, so that arm has an extra collective interaction.

### Did the waves emerge?

**PRELIMINARY / EXPLORATORY · Primary failed.** At t=64 ordinary live attraction gave mean W mass 0.549%, compared with 0.019% on a degree-preserving rewiring. The geometry gap of 0.53 percentage points missed the required 25. No arm met the original approximate joint criterion or the separate ensemble requirement. The additional branch counts were written before running, after the exact width obstruction came to light.

| Intact graph · PRELIMINARY / EXPLORATORY | Update | Smooth power | Opposing power | Uniform power | Wave matches |
|---|---|---:|---:|---:|---:|
| Ordinary attraction | Local | 0.52% | 0.03% | 97.72% | 0/16 |
| Ordinary attraction | Shared | <0.01% | <0.01% | ≈100% | 0/16 |
| Ordinary attraction | Frozen control | <0.01% | <0.01% | ≈100% | 0/16 |
| Balanced attraction | Local | 55.11% | 0.75% | 0.20% | 0/16 |
| Balanced attraction | Shared | ≈100% | <0.01% | <0.01% | 16/16 |
| Balanced attraction | Frozen control | ≈100% | <0.01% | <0.01% | 16/16 |
| Opposition | Local | 0.53% | 7.34% | 0.10% | 0/16 |
| Opposition | Shared | 0.01% | 23.60% | <0.01% | 0/16 |
| Opposition | Frozen control | <0.01% | 87.93% | <0.01% | 4/16 |

**PRELIMINARY / EXPLORATORY.** A wave match requires ≥90% of raw power in W and relative return error ≤10%. Means use the same 16 starts, with no removal of the constant component. The remainder lies outside the three columns. No rewired arm matched. These are repeated starts on one shape with one rewiring. Doubling the time resolution for the first two live starts changed the checked final shares by at most 4.36×10⁻⁹. The experiments compare equal simulation time. Total integrated pull differs.

### What was actually reconstructed?

**PRELIMINARY / EXPLORATORY · Post hoc.** The [endpoint check](inspect_endpoints.py) compared QQᵀ directly with the unit-radius vertex Gram matrix. This uses no fitted alignment. Over all 16 balanced shared runs, the largest absolute pairwise error was 1.065×10⁻¹⁴, including all non-neighbors. The mean neighbor inner product was 0.80901699437494. With the calculator’s supplied scaling, the measured gain of T was 1.618033988749895. The frozen balanced control had a largest error of 0.001746. Rewiring eliminated this agreement. Non-neighbor relationships are implicit in the graph, so this checks geometric reconstruction, not independently sampled generalization. [All post hoc rows](../../../results/geometry_of_number/cell_selection/endpoints.json).

**ALGEBRAIC IDENTITY.** For a common positive strength K the spin part of the objective in the balanced case is

    ½ tr(Qᵀ [K A − β d P₀] Q),

where P₀ projects onto the uniform mode. With d=12, β=6 and 0<K≤6, its top eigenspace is precisely the smooth branch. Indeed the uniform eigenvalue d(K−β) is nonpositive while the smooth eigenvalue K(3+3√5) is positive. The unit-radius vertex coordinates attain the spectral upper bound with unit row norms. The [width argument](WIDTH.md) then makes any such maximizer an orthogonal copy of those coordinates. The common strength starts at 1 and cannot cross 6 in the continuous law since R(K)<1. With ordinary attraction and no penalty, a uniform field instead maximizes alignment for positive bonds on a connected graph. These are extremum statements, without a claim that every trajectory reaches the optimum.

**PRELIMINARY / EXPLORATORY · Post hoc.** In balanced local runs, signed neighbor alignment averaged 0.519 counting every original edge equally and 0.990 when weighted by its final strength. About 24.9% of gains ended below 0.001. Under local opposition these figures were 0.141, 0.999995 and 43.6%. These observations are consistent with selective weakening changing which constraints matter. They do not isolate that mechanism from other changes in the trajectory.

### What remains of the opposing pattern?

**PROVEN (Lean 4) under the unweighted mean bound.** The [opposition obstruction](../cell_bound/README.md) says a positive shared strength must decay under opposition at r=12. The graph limits the mean opposed alignment to (√5−1)/4 ≈ 0.309, below the maintenance threshold 1/3. At least one local gain must weaken when all are positive. The conclusion allows other edges to grow. The [clock lemmas](../cell_wave_proof/README.md) and [width bound](../cell_width/README.md) have separate premises. The finite certificates and [derivation of the Gram constraints](WIDTH.md) are outside Lean.

**PRELIMINARY / EXPLORATORY · Prespecified external diagnostic.** Concatenating balanced and opposed endpoints and fitting a rank-eight space to the first eight starts gave 99.29% projector overlap for the frozen controls. That fitted space retained 94.70% of the last eight starts’ power. Local adaptation gave 33.71% overlap and 22.60% retention. Overlap of shared-strength fits was 76.04%. These fits use two supplied interactions and an explicit output dimension. No individual live trajectory discovered a full arithmetic representation.

### A next test

**HYPOTHESIS.** Give the same graph enough room for an exact mixture and compare independent bonds with a shared strength at matched integrated pull. Test whether more room alone recruits the opposing branch before supplying a sign reversal. Preserve the raw coverage and clock checks, compare with a matched eight-dimensional control, and withhold any claim of a new mechanism if only the smooth family returns. A later arithmetic test would need distinct rules for a unit, composition and unseen operations.

### Local provenance

- Locked source `b75b7c1210cf04e6769cb85514cd8f57c759c4c7`, [source bundle](../../../results/geometry_of_number/cell_selection/run/lock.json) SHA-256 `9f33652798c4096a2602663c050faa5b2a39976061614791b6ac6126ef6455e0`.
- Saved trajectories `ec9482d317f71668dc07bae388c88ddfa09e06cd`. Independent ordinary and optimized runs agreed across 25 files. [Raw manifest](../../../results/geometry_of_number/cell_selection/run/receipts.sha256) SHA-256 `c4f01ce23422d589293b44fccfe5f8ffd98a485b6cd56154df9f42fb9faf6202`.
- [All results including post hoc checks](../../../results/geometry_of_number/cell_selection/SHA256SUMS) SHA-256 `b4c7ad272980c8795d37db94c523cc915b8ea6cb63594fde7fa0e9c1c5b358c9`.
