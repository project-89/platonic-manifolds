# Which question settles a different prediction?

Imagine several explanations that agree on everything we have seen. We want to know if a particular group is allowed. We can ask about a different kind of group first.

**A question can cut the possibilities neatly in half and still leave our prediction completely open.** The useful question separates every pair of explanations that disagree about the prediction. In this puzzle we can find it by looking for the group whose supporters are exactly the opponents of our target.

After hearing the answer we still cannot say which explanation governs the world. We can say what it predicts about the target. A pulse applied to the target gives us a clue about how to select the useful question. At the first instant the useful question is the one whose connections give it no acceleration. Whether that distinction lasts long enough to measure is an experimental question.

## Technical Details & Receipts

**PROVEN (Lean 4) · R-X3.** [Question.lean](Question.lean) checks 27 declarations under `Platonic.Question`. The [receipt](receipt.json) records the proof source digest and axiom dependencies. This packet concerns exact yes/no replies and a specified set of possible laws.

### The general criterion

**PROVEN (Lean 4).** Fix the prior set of histories compatible with the common observations. Let a(h) be the reply to a proposed question and g(h) the yes/no prediction sought. Theorem `forecast_iff` characterizes when a deterministic reader of the reply alone can always be correct on that set.

    For all compatible i,j, if g(i) ≠ g(j) then a(i) ≠ a(j).

Necessity follows because a reader gets the same input on a shared reply. For sufficiency, answer yes if some compatible history with that reply predicts yes. Separation excludes any conflicting history. The construction only establishes existence of a reader. Theorem `two_survivors` reduces this to unequal replies when exactly two histories remain and their forecasts differ. Theorem `must_abstain` requires a safe partial reader to decline any reply compatible with both forecasts.

### A worked example

**PROVEN (Lean 4).** The vertices A, B, C and D represent laws 0, 1, 2 and 3. Every edge gives one group type supported by its endpoints. An ordinary group receives a yes from every law. The target group has type AB. We exclude every query of that same type.

| Law | Forecast AB | Question CD | Question AC | Ordinary |
|---|---|---|---|---|
| A | Yes | No | Yes | Yes |
| B | Yes | No | No | Yes |
| C | No | Yes | Yes | Yes |
| D | No | Yes | No | Yes |

A yes to CD leaves C and D. Both predict no for AB. A no to CD leaves A and B, both predicting yes. By contrast, a yes to AC leaves A and C, which disagree. A no to AC leaves B and D, which also disagree. Each edge divides the laws equally. Only the first comparison determines the forecast.

### How to use the proofs

- **PROVEN (Lean 4).** `edge_inventory`, `laws_complete`, `common_yes` and `balanced` check the family. Edge slots 0–5 represent AB, AC, AD, BC, BD and CD. Query slot 6 represents any ordinary group. A different assignment of types to edge slots requires the same incidence pattern.
- **PROVEN (Lean 4).** `shared_counts`, `unique_opposite`, `solve_iff` and `disjoint_iff` show that zero shared positive neighbors is necessary and sufficient under the full four-law prior when the target type is excluded. Each positive neighbor is a law allowing both groups. By `minimum_solves`, minimizing that count works whenever the menu contains the complementary edge. Theorems `invert` and `remaining_pair` justify flipping its answer and exhibit the remaining ambiguity of world identity.
- **PROVEN (Lean 4).** `crossing` and `crossing_abstain` show that a safe partial reader must decline either answer from an overlapping edge. `ordinary_ambiguous` and `ordinary_abstain` cover the constant yes. By `guess_count`, forcing a total deterministic guess in those cases gets exactly 2 of 4 laws right, counting each law once.
- **PROVEN (Lean 4).** `menu` counts one disjoint and four overlapping edge types among the five eligible balanced types. Uniform sampling over types thus hits the resolving type once in five in expectation. Sampling individual groups can weight those types unequally.

### How a pulse can expose a good question

**PROVEN (Lean 4) · Conditional initial acceleration.** In the [clamped experiment](../ask_once/PROTOCOL.md) the target profile receives displacement a. Other profiles and all law nodes begin at zero. A profile is connected to each surviving law that allows it. Initially each present bond has unit strength. For a free question profile q with phase x and law phases y, its velocity is a sum of terms

    Kᵢ(s) sin(yᵢ(s) − x(s)).

At the initial instant, `pull_zero` and `velocity_zero` give zero velocity. The sole initial drive on any law comes from its link to the displaced target. We assume the corresponding law derivatives, namely sin(a) on laws that allow the target and zero otherwise. We also assume zero initial speed at the undisplaced question, and differentiability of the active bonds. The derivatives refer to the smooth clamped branch after preparation, excluding the displacement itself.

**PROVEN (Lean 4).** Each term in the derivative of the velocity contains a factor Kᵢ′(0) sin(0) = 0. Bond motion therefore makes no direct contribution at this instant. The remaining term is yᵢ′(0). Summing gives

    x″(0) = sin(a) × number of surviving laws allowing both the target and q.

Theorems `pull_deriv`, `acceleration_on` and `acceleration` differentiate the stated velocity sum. Interpreting this as angular acceleration requires that the sum governs the free profile’s velocity near zero. Supply each surviving law exactly once in `acceleration_on`. For the full family and a nonzero pulse sine, `silent_iff` equates vanishing of the formula with a guaranteed forecast. The proof leaves the sign and size of any later response open. Frozen and differentiable moving strengths obey the same initial formula.

**PROVEN (Lean 4) · Two survivors.** With opposite target statuses and a question allowed by at least one survivor, `pair_query` says exactly one must allow the question to guarantee the prediction. Zero overlap with the target suffices. A question supported only by the positive target survivor works as well. Questions denied by both survivors would be trivially silent and uninformative. The experiment excludes those.

**Scope.** With fewer surviving laws use the general criterion. The disjointness necessity is specific to the full menu of possible laws and the excluded target type. The proof assumes exact replies, including trustworthy negative replies. A positive record that merely omits a group cannot certify its absence. No theorem verifies empirical landmark recovery, oscillator selection, statistical calibration or spontaneous discovery of the candidate laws.

The [earlier second-probe theorem](../second_probe_proof/README.md) tests when bounded continuous measurements distinguish targets. The [adaptive square result](../adaptive_square_proof/README.md) concerns identifying entire multiplication tables by successive questions. Here a single exact reply may settle a separate forecast even with several worlds still possible.

### Replay

Run from Platonic Manifolds with `FOUNDATION` set to a prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) uses that environment, compares the local source with its receipt and checks axiom reports against the standard allowlist. The derivative proofs use Mathlib. The original [decision-only source](initial/Question.lean) and [superseded receipt](initial/receipt.json) are preserved as history. Their 20 statements are already included in the current inventory.

```sh
python3 -B experiments/geometry_of_number/question_proof/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/question_proof/check.py --foundation "$FOUNDATION"
```

- Lean SHA-256 `37eccc7aa9c38d7e3edc39398aacf36cd64408956ee37e0104fbcaaa729507f0`
- Receipt SHA-256 `3d5ac07b45a5f8d688507b81ddc23c65851ffbb6320b1d158f8a9196c4cc363a`
