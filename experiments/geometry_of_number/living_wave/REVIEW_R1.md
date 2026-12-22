## Story Emerging from the Review

**What we are testing.** This study asks a clean, fair question: when a ring of springs is pushed and then left to ring down in silence, does allowing its connections to adapt slowly over time help it forecast the hidden motion of an unseen point better than fixed springs, a direct linear state tracker, or an instantaneous stretch-softening spring? Just as importantly, the design splits the causal story apart by cloning the exact state when the pushing stops—letting us see whether any gain comes from patterns written during the push, from continued adaptation during silence, or merely from a uniform shift in stiffness.

**Review verdict: Conditional NO-GO (one small pre-lock fix required).** The underlying physics, information boundaries, competitor fairness, causal interventions, and statistical tests are unusually clean and genuinely tough on the proposed living-connection rule. Because the simulated target ring softens instantaneously with no slow material memory of its own, nothing in the benchmark is rigged in favor of the living rule; it can easily lose or tie honestly. Every unit check passes, and the continuous energy balance matches the formal proof.

**What we caught.** One concrete mismatch sits between the written protocol and the runner script. The protocol promises that after the main test, the full run will be repeated with half-sized time steps, every changed decision will be reported, and a positive verdict will be withheld if any gate changes. In the current runner, however, the primary verdict file is already sealed before the half-step check runs, so a positive verdict would still be recorded even if a gate flipped on refinement, and the refinement report logs only a yes/no flag rather than naming any changed comparisons.

**What to do next.** Fix the runner so the half-step refinement check governs the final sealed verdict and lists any changed decisions, add a small unit test covering that withholding path, generate the source lockfile, and commit cleanly. Once that single fix is in place, the study is ready to lock and run.

---

## Technical Details & Receipts

### Verdict
- **Status:** **NO-GO as currently written (0 P0, 1 P1, 2 P2).**
- **Go condition:** Resolve **P1-1** in `run.py` (with verification coverage in `run.py` and `test_wave.py`), re-run `test_wave.py`, generate `lock.sha256`, commit to a clean leaf worktree, then proceed to `confirm` and `replay`.

### Audit Checklist

| Area | Status | Grounds (Files & Lines) |
|---|---|---|
| Reachable physics & Lean correspondence | **PASS** | `source.py:61-82` implements symmetric `O(h/2)-B(h/2)-A(h)-B(h/2)-O(h/2)` Strang splitting for strain-softening tension $T_i = k_i d_i/\sqrt{1+\alpha d_i^2}$ with zero-sum drive (`source.py:50-53`), verified against `DOP853` in `test_wave.py:38-52`. `predict.py:12,77-154,247-257` matches `WaveBalance.lean:14-103` and `flow.py:37-66` (incidence sign, Bessel ratio derivative, rest equilibrium, recovery-time calibration, tangent rational comparator, exact observation jump in $L$, and RK4 stage-matched work/damping/writing quadrature). `PROTOCOL.md:29` accurately separates the Lean-proven continuous balance from the open numerical bridge. |
| Information isolation & blinded timing | **PASS** | `Evidence` exposes only read-only `torque` and `observed` arrays (`source.py:21-25,97-98`); `Device` stays private. Disjoint practice (`510000–510023`, site 3), dev (`512000–512047`, site 1), and test (`513000–513127`, site 7) splits with symmetry-equivalent target sites (`source.py:10-14,40-54`; `run.py:64-76`). `run.py:158-166` seals `development.json` before `listen(TEST)` and seals `forecasts.npz` before `decay(device, TEST_SITE)`. Tick alignment (`0.1..12.0` pulse, `0.1..6.0` quiet) matches identically across `source.py`, `kalman`, and `assimilate`/`quiet`. Batch-reversal invariance is checked in `test_wave.py:106-107`. |
| Causal forks & controls | **PASS** | `predict.py:176-245` cleanly clones release state without parent mutation (`saved == release`), enforces bit-exact `restore == live`, isolates release-frozen force (`cut`, `stop`), erasure (`reset`), no-plasticity replay (`frozen_match`), spatial mean/derangement (`uniform`, `shuffle`, `cut_uniform`, `cut_shuffle`), RK4-stage-matched scalar trajectory (`mean_path`), and matched/tangent saturating rules (`rational_match`, `tangent`). `PERM` (`predict.py:17`) is a valid derangement with cycles `(0 3 6)` and `(1 5 7 4 2)`. |
| Equal tuning budgets & competitor fairness | **PASS** | All 6 families tune strictly 27 unique candidates (`predict.py:29-39`, `test_wave.py:90`) with deterministic tie-breaking (`run.py:86-90`). `frozen` and `kalman` receive finer stiffness resolution (`0.80..1.20` in `0.05` steps) to match the 27-point budget; `elastic`'s cubic softening $b/3 \in [0.167, 0.833]$ brackets the source's $\alpha/2 \in [0.35, 0.55]$. All families share identical `observer(k0, drag)` Kalman gains (`predict.py:42-59,157`). |
| Per-trial statistics & multiplicity | **PASS** | `score.py:16-45` uses the preregistered per-trial noise-floored relative MSE over all 60 quiet ticks, enforces the median RMS floor `> 4 * NOISE` (`score.py:51-53`), keeps all 128 trials (including ties) in the binomial denominator with conservative two-sided tail doubling (`score.py:25-32`), applies exact Holm step-down across all 19 planned comparisons (`score.py:8-13,35-45`), and applies the 2% mean-loss effect screen symmetrically in both directions. |
| Reproducibility & unit checks | **PARTIAL (P1-1)** | Clean worktree requirement, `lock.sha256` bundle verification, git-pin match, reverse-order deterministic replay, `-O` safety (no `assert`-based checks), and physics custody checks (`run.py:112-120`) are solid. Gap is the half-step refinement verdict gate (**P1-1**). |

### Findings

- **P1-1 (Reachable protocol-vs-code verdict gap — `PROTOCOL.md:75`, `run.py:172-197`, `run.py:200-233`):**
  - `PROTOCOL.md:75` mandates: *"Repeat the full test at half steps with the same settings, report every changed decision and withhold a positive verdict if any gate changes."*
  - In `run.py:172-173`, `summary.json` is sealed with `verdict["verdict"]` *before* half-step refinement executes (`run.py:175-186`). If any gate flips under half-step refinement (`checks["same_gates"] == False`), `summary.json` still records `"verdict": "PASS"` (and/or an unchanged positive `written_memory` gate) rather than withholding the positive verdict.
  - Additionally, `checks` (`run.py:180-184`) records only a boolean `same_decisions` rather than listing the changed comparison keys and before/after results, and `verify()` (`run.py:200-233`) does not verify the refinement gate against the final verdict.
  - **Recommended fix:** Compute refinement before finalizing the sealed verdict (withholding `"PASS"`—and flagging `written_memory` if it changes—whenever `not checks["same_gates"]`), include an explicit `changed_decisions` dictionary/list in `refinement.json`, verify consistency in `verify()`, and add a unit test in `test_wave.py` exercising the withholding branch.

- **P2-1 (Non-blocking hygiene — `run.py:179`):**
  - `fine_summary = summarize(target, fine, rows)` passes coarse `rows` instead of `fine_d.rows`. Currently identical in effect because `summarize` reads only `amplitude` and `site`, but passing `fine_d.rows` keeps coarse and fine data cleanly decoupled.

- **P2-2 (Non-blocking portability — `run.py:210-211`):**
  - `prefix = HERE.relative_to(ROOT)` is interpolated directly into `git show`. Using `HERE.relative_to(ROOT).as_posix()` avoids platform path-separator assumptions.

### Verification Receipt
- Executed allowed test command in `living_wave`:
  - `uv run --offline --no-project --python 3.11.7 --with numpy==2.4.6 --with scipy==1.17.1 python -I -B test_wave.py`
  - **Result:** `Ran 7 tests in 1.009s — OK` (exit code `0`).
- No files were modified; no development, test, confirm, or replay runs were executed.
