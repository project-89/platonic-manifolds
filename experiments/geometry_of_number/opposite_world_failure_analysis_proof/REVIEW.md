# Independent Lean 4 & Physical-Fidelity Audit — `opposite_world_failure_analysis_proof`

- **Independent Auditor:** Cold-start `Claude Opus 5.6` (`effort: high`)
- **Audit Verdict (R1):** **`CHANGES REQUESTED` (prose only — `0 P0`, `3 P1`, `7 P2`; zero proof changes needed; no second math review round required)**
- **Post-Edit Status:** All `3/3 P1` findings and `6/7 P2` prose/framing notes resolved directly in docstrings, `README.md`, and `check.py` `scope` (`P2-6` unused `_hW1` retained intentionally so zero theorem signatures/proofs changed); `receipt.json` regenerated and re-verified under both `python3 -B -O` and `python3 -B`.

## Independent Verification Summary (Opus 5.6)

- **Lean 4 kernel & axioms:** `VERIFIED 8 declarations, 0 sorry, standard axioms only` under both `python3 -B -O` and `python3 -B` against clean `Foundation` `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`; zero local home-directory path leaks.
- **Non-vacuity:** Independently confirmed via explicit scratch witnesses (a real `SO(2)` curve satisfying Theorem 1(2), a nonzero skew `E` satisfying Theorem 2, and `K* > 0` at `r = 5`).
- **Physical-constant fidelity against `R-J20` (`physics.py`, `worlds.py`, `run.py`, archived `4×` worlds):**
  - **Thm 1:** Exact; bit-exact replay of `g4_dc32_r4` confirmed both growing electrode wires satisfy Part (3) (`c = 0.885` and `0.864 > 0.80`, with `K/K* = 0.023` and `0.009`).
  - **Thm 2 scaling & sheet degrees:** Confirmed `physics.py` divides force by `D`, simulated `E‖E‖_F²` matches `d_c K_c²/D` within `0.5%`, and sheet degrees are identically `5` on `x ∈ {0, 7, 8, 15}` and `8` in bulk across every Gate 4 world.
  - **Thm 3:** Confirmed `G_hom = (48/15) K*` matches `run.py` and hop count `1 + (15 - x_dst) ≤ 8` is exact (`g4_dc32_r2` hits both `0→15` and `0→8`).
  - **Thms 4 & 7:** Sound and non-vacuous.

## Key Empirical Discovery from the Audit (Rim-vs-Bulk & Polar-vs-Frobenius)

Rebuilding all 30 archived Gate 4 worlds (`2×`–`6×`) and running a 4,000-draw Haar Monte Carlo established why Theorem 2 is a **relative vulnerability handicap (`64/25 = 2.56×`)** rather than a sharp dynamical pass/fail cutoff:

| Clutter | Static Rim Frobenius SNR (floor `16/9 = 1.78`) | Archived Rim Detached | Static Bulk SNR | Archived Bulk Detached |
|---|---:|---:|---:|---:|
| `2×` | `1.56` (static cutoff predicts failure) | **`0/384` (`0.0%`)** | `4.00` | `0/1152` (`0.0%`) |
| `3×` | `1.04` (static cutoff predicts failure) | **`0/384` (`0.0%`)** | `2.67` | `0/1152` (`0.0%`) |
| `4×` | `0.78` (static cutoff predicts failure) | **`13/384` (`3.4%`)** | `2.00` | `0/1152` (`0.0%`) |
| `5×` | `0.63` | `58/384` (`15.1%`) | `1.60` | `13/1152` (`1.1%`) |
| `6×` | `0.52` | `99/384` (`25.8%`) | `1.33` | `46/1152` (`4.0%`) |

- **Nonlinear `O(D)` polar projection beats linear Frobenius cosine on non-skew Haar clutter:** in 4,000-draw Monte Carlo, true polar alignment was **`0.843`** vs Frobenius **`0.782`** at Rim `2×` (falling on opposite sides of the `4/r = 0.80` survival floor!) and **`0.884`** vs **`0.818`** at Bulk `4×`, because polar projection discards symmetric radial noise and only responds to rotational torque.
- **Dynamical clutter evaporation & multi-site cluster capture:** living `CLR` shrinks `K_c(t) < K_s(t)` during settling, protecting the rim completely at `2×–3×`, while at `4×` rare local spikes (`d_c ∈ [18, 51]`) can pull off not just isolated vertices but small multi-site clusters (in `g4_dc32_r4`, clusters across columns `{0, 0, 1}` and `{0, 0}` detached together, including an interior site, and the strongest growing electrode wire sat on a vertex still retaining one full-strength sheet bond).

## Resolution of All `P1` and `P2` Findings

| ID | Finding | Resolution |
|---|---|---|
| `P1-1` | Theorem 2 prose claimed to "explain" the `13/13 vs 0/13` split as a pass/fail threshold, contradicted by `0/384` rim detachments at `2×`/`3×` and polar-vs-Frobenius gap (`0.843` vs `0.782`). | Reworded `.lean` header/docstring, `README.md`, and `check.py` `scope` to frame Theorem 2 strictly as a static frozen-snapshot (`K_s = K_c`, pre-aligned) mean-field relative-handicap law consistent with rim-first ordering, explicitly disclosing the `2×/3×` archive results and polar-vs-Frobenius gap. |
| `P1-2` | Theorem 7 prose claimed to formalize a `dt`-sensitive separatrix near `SNR = 16/9`, which is absent from the continuous-time ODE theorem. | Removed all separatrix, `dt`, and `SNR` claims from Theorem 7's header, docstring, `README.md`, and `check.py` `scope`. |
| `P1-3` | Theorem 6 prose claimed to prove/explain why one-pass triangle holonomy scored `1.000` on `R-J20`'s noise-free `NN+NNN` sheet. | Scoped Theorem 6 prose strictly to characterizing failure/degradation regimes (bipartite blindness, noisy small-angle `3×` variance amplification, Frobenius bound). |
| `P2-1` | Note omission of the other `d_c - 1` dead clutter wires in Thm 1(1). | Added explicit note (maintenance costs cancel identically up to `O(ε d_c)` alignment terms). |
| `P2-2` | `36` and `225/16` were in Thm 2 docstring but not in the Lean statement. | Removed unstated numerical cutoffs from Thm 2 docstring/header. |
| `P2-3` | Seam columns `x ∈ {7, 8}` carry 3 frustrated seam wires; clutter degree varies `18–51` around `32`. | Disclosed explicitly in Thm 2 header, docstring, and `README.md`. |
| `P2-4` | Thm 5 does not separately prove closure, `det = 1`, or subgroup order `4^k`, and takes `1/D²` as input. | Updated Thm 5 header, docstring, `README.md`, and `check.py` `scope` accordingly. |
| `P2-5` | Thm 6(2) `3×` law is a small-angle scalar noise model for `SO(D)`. | Stated explicitly in Thm 6 header, docstring, `README.md`, and `check.py` `scope`. |
| `P2-6` | `_hW1` hypothesis in Thm 6(3) is unused. | Documented here; retained intentionally so zero theorem signatures/proofs changed after audit. |
| `P2-7` | Thm 8 is a bundle of separate Foundation invocations whose ascent clause is `U(1)` rather than `SO(8)`. | Reworded as a direct `Foundation` anchor noting `U(1)` `JointCoherenceAscent` explicitly. |

## Design Implications for `R-J21` (Directly from Lean + Audit Forensics)

1. Use `64/25` strictly as a **relative vulnerability ranking** (never set clutter budgets from `16/9`); measure capture rates directly across larger `n`.
2. Raising boundary degree (e.g., periodic torus or interior measurement ports) should substantially reduce low-degree rim capture, but interior bulk sites also begin detaching at `5×` (`13/1152`) — so boundary protection alone does not eliminate capture indefinitely.
3. Track **multi-site detached clusters** (not only single fully detached sites), since `g4_dc32_r4` proved that small boundary+interior clusters can detach together while still retaining partial sheet bonds.
4. By Theorem 3, even a single surviving full-strength bridging wire forces `G_eff / G_hom ≥ 5/128 ≈ 0.039` (`39×` above `10⁻³`), so **preventing capture** matters far more than running longer; by Theorem 1(2), escaping an already-formed dead-bond trap requires a genuinely new mechanism (e.g., a nonzero bond floor, regrowth, or thermal noise, each paired with matched controls).
5. Theorem 7's positive-invariance shield activates only *after* sheet bonds clear `4/r`, so `R-J21` should pre-register the frame-to-bond timescale ratio (`η_U / η_K`) and an explicit time-step convergence check.
