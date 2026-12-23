### Conceptual Verdict

We reviewed this pre-run study to check whether it cleanly tests one core question: after a push fades on a ring of springs, can a self-adjusting wave predictor tell *which side* was softened using only partial, noisy motion readings—rather than guessing from the known push or mistaking leftover ripples for stored memory?

**The study is ready to run.** The physics, timing, controls, pairing, statistical gates, and separation of hidden measurements are all sound, with no blocking scientific flaws.

Mechanically, the design closes the main shortcuts that could fake local memory. Opposite halves of each ring share identical base stiffnesses and receive mirrored pushes with equal absorbed work, so materials that soften everywhere or spring back immediately show no spatial difference once brought to rest. Every predictor sees only past forces and noisy readings on half the ring, gets an equal tuning budget on separate development rings, and seals all test forecasts before the true ring advances past release. The test gates then require the living ring not just to beat silence and scrambled versions of itself, but also to use sensor data beyond the push alone, outperform simpler local rules and a structure-aware filter, and avoid inventing local memory on non-local twin materials.

Next step: commit the locked study cleanly and run the confirmation and replay suite.

---

### Technical Details & Receipts

- **Verdict:** **GO** (Round 1 of 2; **0 reachable P0**, **0 reachable P1**).
- **Receipts:**
  - `shasum -a 256 -c lock.sha256`: **14/14 OK**.
  - Practice-only test suite (`test_locality.py`, locked single-threaded env): **9/9 OK** (`4.085s`).
  - `ProbeBalance.lean` (`lean.log`): 6 continuous identities verified with standard axioms only (`[propext, Classical.choice, Quot.sound]`); `WaveBalance.lean` matches the inertial CLR ledger (`observers.py:172-178`).
- **Audit highlights:**
  - *Independent physics & balance:* `device.py` imports no CLR code; rationalized spring potential, local/shared/instant dissipation, and RK4 power quadrature (`device.py:77-120`) match `ProbeBalance.lean` and DOP853 checks (`test_locality.py:43-70`).
  - *Timing, pairing & separation:* Conditioning (120 ticks), zero post-release observations, sequential gaps (10, 40, 120 ticks), and probe readout (10-tick pulse, 40-tick window) align across `device.py` and `observers.py`. Half-turn stiffness symmetry and rotated noise enforce equal absorbed work (`diagnostics.py:13-17`) and zero reset contrast on `shared`, `instant`, and `uniform_rest` (`decision.py:74-75`). Practice/dev/test sites `(3, 1, 7)` are disjoint and symmetry-equivalent relative to visible sites `(0, 2, 4, 6)` (`run.py:62-74`). Forecasts seal before `d.measure` (`run.py:135-139`); transplants (`diagnostics.py:40-93`) are post-scoring and read-only.
  - *Estimators, controls & statistics:* All 10 policies get 45 dev configs; EKF Jacobian (`observers.py:79-97`), Joseph update (`observers.py:115-141`), and 12 matched interventions (`observers.py:233-288`) match `PROTOCOL.md`. Exact binomial tail with ties in the `n=128` denominator, 30-test Holm adjustment, and mean-effect screen (`decision.py:47-66, 103-137`) are sound.
- **Crucial qualifications (non-blocking):**
  - *Conservative refinement rule (`decision.py:148-151`):* `finalize()` returns `WITHHELD (step sensitivity)` if *any* of the 30 tests flips at 2x RK substeps—even a `reference` test or an already-failed `HONEST NULL`—while preserving `nominal_verdict`, `nominal_gates`, and `fine`.
  - *Scope:* Generalization is limited to half-turn paired rings with rotated noise and noiseless repeated probe readouts (`PROTOCOL.md:15, 35`).
  - *Pre-confirm commit:* The study directory is currently untracked and must be committed cleanly before `run.py confirm` (`run.py:170-171`).
