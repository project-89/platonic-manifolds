# Pre-Run Independent Adversarial Review — Experiment R-J15 (`spectral_backaction_scaling`)

## Review Record (Two-Round Pre-Run Audit)

- **Round 1 Adversarial Review (Astra, `codex / gpt-6.3-astra`, `reasoningEffort: high`):**
  [R-J15 Pre-Run Adversarial Review (Round 1, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A5f9824e1-e313-489e-b492-7d2e1f184121%3Adelegate-task%3Arj15-prerun-review-r1-astra)
  - **Disposition:** `REVISIONS REQUIRED` (`1 P0 / 7 P1 / 4 P2`)
  - **Core Catch:** Identified a genuine algebraic `1/96` initial Weyl interaction floor inside live `c_shift_t0` that made `Oct2 > 2 * Oct3` mathematically impossible on full live `c_shift_t0`, requested exact restoration of the `R-J14` `canonical_arithmetic_potential`, exact adaptive-bandwidth chain-rule gradient terms in `sff_dist_and_grad_phi`, step-matched + Frobenius-matched 1D ring updates, removal of `R-J13` `EXTRA_CLOCK_POOL` overlap from Octave 1, a matched initial-commutator control (`frozen_t0_drive`) in Gate 3, tighter Gate 1 spot checks, and sharper Lean receipt scope wording.
- **Round 2 Final Pre-Run Verification (Astra, `codex / gpt-6.3-astra`, `reasoningEffort: high`):**
  [R-J15 Pre-Run Final Verification (Round 2, Astra)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A7470611a-0aa6-4813-b4bb-5c99d945db3a%3Adelegate-task%3Arj15-prerun-review-r2-astra-final)
  - **Disposition:** **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 3 P2`, non-blocking reporting notes only; reviewed bundle pinned unchanged).

## Round 1 Closure Table

| Finding | Severity | Closure & Independent Verification |
|---|---|---|
| `P0-1` | `P0` | **Closed.** Gate 3 separates pure smooth-potential commutator `c_shift_h0_only_mean` (`O(1/q^2)` decay) from live initial `c_shift_t0_live_by_octave` (preserved alongside). |
| `P1-2` | `P1` | **Closed.** Bit-exact `R-J14` `canonical_arithmetic_potential(q)` (including `legendre_symbol`) restored; `np.testing.assert_array_equal` regression passes on DEV primes. |
| `P1-3` | `P1` | **Closed.** Exact adaptive-bandwidth `dS_spec/dtau` endpoint derivatives added to `sff_dist_and_grad_phi`; verified against adaptive-`tau` central finite differences (`<= 1e-7`). |
| `P1-4` | `P1` | **Closed.** Gate 4 1D ring executes all `38` matched updates with trajectory-matched interaction Frobenius norm and matched endpoint (`ring_fro_match_err <= 1e-12`). |
| `P1-5` | `P1` | **Closed.** Sealed Octave 1 updated to `(211, 223, 227, 229, 233, 239, 241, 257, 263, 269, 271, 277)` (means `245.0 / 435.5 / 839.0`); all `36` sealed primes have zero prior spectral-clock overlap across the repository. |
| `P1-6` | `P1` | **Closed.** Added matched per-amplitude `frozen_t0_drive` control (`g3_closed_loop_homeostasis_beats_frozen_t0_drive`) alongside explicit structural negative control `open_loop_static` (`49` total checks). |
| `P1-7` | `P1` | **Closed.** Enforced Gate 1 collapse-variance zero (`<= 1e-28`) & gap bound, scalar equilibrium residual (`<= 1e-12`), and separate `two_level_d1_err <= 1e-12` vs `two_level_d2_err <= 1e-6`. |
| `P1-8` | `P1` | **Closed.** Tightened `receipt.json` `scope` wording distinguishing conditional mathematical laws from empirical matrix dynamics; re-verified under `-B` and `-B -O`. |
| `P2-9` | `P2` | **Closed.** Midpoint margins (`>= 0.012` confirm / `> 0.0` smoke) and `tie_tol = 1e-12` aligned across `PROTOCOL.md` and `score.py`. |
| `P2-10` | `P2` | **Closed (with minor wording notes below).** Corrected DEV ceiling (`<= 173`), confirmatory octave means (`245.0 / 435.5 / 839.0`), and test comments. |
| `P2-11` | `P2` | **Closed.** Scoped `trs_break = ||H^T - H||_F` as computational-basis transpose breaking alongside gauge-invariant spectral diagnostics. |
| `P2-12` | `P2` | **Closed.** Added archive existence, `receipts.sha256` sidecar, and `pre_run_bundle_sha256` preflight before `--verify-replay`. |

## Non-Blocking Round 2 P2 Reporting Notes (Carried Into Final Reporting)

1. **`ring_fro_match_err` scope:** The 1D ring matches `||H_int_asc(t)||_F` at every one of its `38` updates; the archived `ring_fro_match_err` scalar records the endpoint matching error (`<= 1e-12`).
2. **`DEV` smoke wording:** `DEV` octave means give `160/77 ≈ 2.078x` (noted in docs rather than editing the pinned bundle), and the three scaling schedules coincide at the single anchor point `q = q_mid`.
3. **Virgin-prime scope:** Repository-wide virginity specifically refers to zero prior use as a spectral-clock dimension (`251` excluded conservatively).

## Pre-Run Verification & Locked Provenance

- **Lean 4 (`check.py` under `-B` and `-B -O`):** `VERIFIED 10 declarations, 0 sorry, standard axioms only` (`Foundation` HEAD `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`)
- **Unit Tests (`-B` and `-B -O`):** `7/7 OK`
- **DEV Smoke (`--smoke --workers 8`, `18` DEV primes `67..173`):** `48/49` checks (`3/4` gates; Gates 1, 3, and 4 pass `100%`; only `g2_canon_collapse_beats_linear` missed by `0.0006` on tiny 6-prime `DEV` bands — deliberately kept unchanged as genuine scientific uncertainty entering the sealed confirmatory run).
- **Locked `pre_run_bundle_sha256`:** `69d8bfb705b7f3908729c16501c50061fea666066650ff09a9c44fb9deff6278`
- **Lean Source SHA-256 (`SpectralBackactionScaling.lean`):** `da6d5c00dabd3f84792dd5c67d8102b9552af41cef353420029fcc83a9d328a4`
- **Lean Receipt SHA-256 (`receipt.json`):** `ee01652464c857b5b1f9776ed907ca3029f461cf19e4a4ff3d6707cb1f61663c`
