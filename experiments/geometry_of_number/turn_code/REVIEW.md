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
