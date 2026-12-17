# How strong must the first response be?

Imagine that the remaining explanations disagree about tomorrow. We can ask a different yes-or-no question today. If either answer will settle tomorrow’s prediction, there are only two ways to read it. Always copy the answer, or always reverse it.

This gives the first motion of the paired oscillators a precise interpretation. Each explanation pushes the difference between the hands in one direction if the answers agree and in the other if they disagree. A decisive question sends every push in the same direction. Even a strong response can fall short of that standard.

The result concerns the instant the pulse begins. Whether a measurement taken later still lets us recognize agreement is a separate question.

## Technical Details & Receipts

**PROVEN (Lean 4) · Post-run explanation for R-X4.** [Acceleration.lean](Acceleration.lean) checks 14 theorems in `Platonic.Acceleration`. It imports the [one-reply forecast definition](../question_proof/Question.lean). The [six-profile proof](../discover_proof/README.md) identifies decisive questions under a specific grammar. The new statements apply to any finite population with one unit vote per member.

### Information from a binary reply

**PROVEN (Lean 4).** Let N count compatible explanations. For each member i, write tᵢ for its binary prediction and qᵢ for its binary reply to a proposed question. Define

    S = Σᵢ (if qᵢ = tᵢ then +1 else −1).

By `full_iff_aligned`, |S| = N exactly when all replies copy the prediction or all invert it. With both target values present, `aligned_iff_forecast` and `full_iff_forecast` make this equivalent to the existence of a single reliable decoder on the entire population. A constant decoder cannot settle a disputed target. The hypothesis matters because an already settled target needs no reply.

**PROVEN (Lean 4).** By `nonseparator_gap`, every question failing the guarantee satisfies |S| + 2 ≤ N. There is at least one dissenting vote in each orientation. Replacing a +1 by a −1 costs two units. This counts all compatible explanations, including minority ones. It makes no sampling or noise assumption.

### From the count to motion

**PROVEN (Lean 4) · Conditional.** The [paired response experiment](../discover/PROTOCOL.md) has separate yes and no hands for each profile. Each explanation is connected to the hand matching its reply. Its link contributes Kᵢ sin(yᵢ − xᵦ) to that hand’s angular velocity. Here yᵢ is the explanation phase and xᵦ is the phase of the corresponding hand. The quantity `contrast` is the yes velocity minus the no velocity.

All free phases start at zero. The two hands start at rest. The explanation velocities at the start of the clamped pulse are assumed to be +sin(a) for a true target and −sin(a) for a false target. Each link starts at unit strength and is differentiable. By `initially_quiet`, `single_derivative` and `acceleration`, the derivative of that velocity difference at the start is

    A = S sin(a).

The coupling derivative multiplies sin(0), so the formula permits moving bonds and the fixed control. The derivative is taken on the clamped branch. The proof assumes the stated initial velocities and analyzes the torque sum. It does not establish existence of a trajectory or implementation equivalence.

**PROVEN (Lean 4).** For sin(a) ≠ 0 and a disputed target, `acceleration_iff` gives |A| = N |sin(a)| exactly for a guaranteed binary forecast. By `acceleration_gap` a nondecisive question falls short by at least 2 |sin(a)|. These inequalities give no bound on the later phase readings, no measured noise tolerance and no adaptive advantage.

### Replay

From Platonic Manifolds, set `FOUNDATION` to the prebuilt Foundation checkout at `e8c700f5854039655f18c672d0daee133d08f711`. The [checker](check.py) compiles the local import in a temporary directory and compares all declarations and axiom dependencies with the [receipt](receipt.json).

```sh
python3 -B experiments/geometry_of_number/discover_acceleration/check.py --foundation "$FOUNDATION"
python3 -B -O experiments/geometry_of_number/discover_acceleration/check.py --foundation "$FOUNDATION"
```

- Source SHA-256 `ba1b51e290b0cdbc6cd23113a5bbc825ae4b8a72000f046ce15c63e206e8249f`
- Receipt SHA-256 `560b388dbdd03afa86a66afd44436e52e0f03623ca32b7d9e5570092fbd1a496`
