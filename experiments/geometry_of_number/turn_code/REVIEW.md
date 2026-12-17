# Independent checks before locking the reader

The reviews separated a mistaken reading from an ambiguous one. One reviewer inspected the experiment and another checked its mathematical interpretation. Both cleared the design for measurement.

## Technical Details & Receipts

**HYPOTHESIS · R-U7.** Verbatim scientific review before lock.

> The study asks whether a single reply reveals both turns in order when the delay is hidden. The design passes pre-run review. The reader uses a fixed calibration, and the strength comparison starts from the same earlier history while preserving directional differences. Proceed to the locked run and report the timing and strength results separately.
>
> ## Technical Details & Receipts
>
> **R-U7 · R1 PASS · HYPOTHESIS.** No reachable P0/P1 defects. No R2 needed. No assessment trajectory was run.
>
> - Both R-U6 input digests matched the manifest at `b7889717c132baf418c67741d5d3a79f35364935`. Confirmed solitary jobs 36 and 48, disjoint cue sites and excluded waits. The cues are symmetry checks on one table.
> - Verified the inherited quaternion gradient, identity-wait reduction, matched forks, static controls, signal isolation, contrast signs, strict robustness margins and separate within/across-wait witnesses. The strength intervention also affects retention during the second event, as disclosed.
> - All 4 development tests passed in ordinary and optimized Python. An independent 1,001-point synthetic check matched the decision boundaries and margins.
> - The runner checks scoped archive bytes against the pinned commit. Use `python -B` or `PYTHONDONTWRITEBYTECODE=1` so imports leave the archive clean. Reviewed protocol SHA-256 `f18076b157aacabcfa6f1ce96e305ad5501e763289670e0962e4dd8dbf0a5872`.

### Mathematical scope

**HYPOTHESIS · R-U7.** Verbatim independent source review of the local companion.

> The question was whether a single reading can identify both turns in order when the delay is hidden. The proof and scoring rule agree under the stated conditions. A changed delay can push a reading across an old decision boundary even when the histories remain distinguishable. The next step is to score the held-out readings and check separately whether different histories could produce the same noisy observation.
>
> ## Technical Details & Receipts
>
> **PASS for mathematical scope.** No blocking findings in this read-only source review. I did not run Lean, tests or experiments.
>
> - `TurnCode.lean` gives the correct strict transfer criterion for \(A>B>0\), \(e\ge0\) and fresh responses \(as+bt\). All four labels survive every allowed error iff \(e<\min(a-b,b-|a-A|)\). Exact mirror symmetry suffices for this representation. The coefficients need not equal the solitary responses.
> - `score.py` checks the actual readings directly. Its winning-template radius agrees with the theorem’s margin on correct decisions. Clean decisions abstain at ties or within \(10^{-12}\) of a boundary. Robust credit requires the correct label and radius \(>0.001+10^{-12}\). On a wrong decision the reported radius belongs to the winning label.
> - The midpoint obstruction correctly uses the physical error budget alone, with separation \(\le 2e\) and identical side information. A fixed-reader miss alone cannot establish impossibility. The proof leaves numerical conformance, writing dynamics and empirical transfer open.

### Second round after the numerical stop

**PRELIMINARY / EXPLORATORY.** Verbatim review of the amendment.

> The amendment passes this review. Only the longest wait produced a disagreement large enough to stop the first attempt, and it was in connection strength. The change gives the later turn smaller time steps while keeping the same elapsed time, earlier dynamics and scoring rules. Rerun the full study and independent replay from the new lock before interpreting any outcome.
>
> ## Technical Details & Receipts
>
> **PRELIMINARY / EXPLORATORY · R2. No scientific blockers.** I verified all 33 entries in `results/geometry_of_number/turn_code/aborted/SHA256SUMS` and independently recomputed only the final K and normalized target velocity discrepancies for all 12 paired conditions. At `w=192`, maximum ΔK was `1.2520965251283656e-6` and maximum normalized Δv was `4.87483786948e-7`. Only ΔK exceeded the unchanged `1e-6` limit. No outcome rescore or assessment run was performed.
>
> Against `95ebe0a517db201644ff1827cbb11a068735c5c0`, the runner passes the wait into `finish`, which doubles the second-slot RK4 steps for every `w=192` live and fine history. All prefixes, shorter waits, controls, cases, calibration and decisions remain unchanged. `score.py` matches the original SHA-256 `56378e5fe5a3e09ffe446d2a136a252fbb0b578ccaa68382571a41b06f46249b`. The amendment calls for a complete rerun, optimized replay and comparison of the 29 unaffected NPZ files. Update the draft `REPLAY.md` pin to the amended commit before publishing.
