# M3D-20 Independent Post-Run Audit (`PAULI_REVIEW_POST.md`)

**Reviewer:** Astra (`codex` / `gpt-6.3-astra`, `reasoningEffort: xhigh`, cold-start read-only)  
**Thread Link:** `[Astra Independent Post-Run Audit of M3D-20 (pauli01)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A2e96691a-4f6b-4a1d-b74a-ae866a72cdc6%3Adelegate-task%3Am3d20-astra-postrun-audit-001)`  
**Audit Verdict:** `PASS FOR ARCHIVAL · 0 P0 · 0 P1 · 3 P2`  
**Scientific Outcome:** `0 / 4 PASS · 4 / 4 HONEST NULL` (under preregistered Holm–Bonferroni `m = 4`, `α = 0.05`)  
**Evidence Tier:** `MEASURED (Audited)` for locked confirmatory cohorts `C1`, `C2`, `C3`; `PRELIMINARY / EXPLORATORY` for historical bridge `Part A`; `PROVEN (Lean 4)` for the eight kernel-checked theorems in `lean/PauliScreenedLattice.lean`.

---

## 1. Independent Custody & Replay Receipts

- **Direct Git ancestry verified:** Preregistration `f3306a6754026d730da01fee5570d58ec64ee846` → reviewed R2 lock `4f42ccd02486d5a3a5c6dd78ab5afdce2aaed827` → surgical Part-A tie-break lock `b449d7255dbffa84cee461fe2aeb85b8fe35e3cb`.
- **Receipts & inputs:** `29/29` SHA-256 digests in `results/molecular_3d_reconstructed/pauli01/receipts.sha256` verified; `115/115` recursive inputs and `10 + 26` study/dependency files verified; `pre_run_bundle_sha256 = 7c457a6945a00aa47186ecc6ec4852ce3c12bf5d593183b21878654eab254ccb` reconstructed identically.
- **Aborted archive verification:** `results/molecular_3d_reconstructed/pauli01_aborted_f4d1/` contains `13` completed Part-A splits, zero `summary.json`, and all `11/11` confirmatory `C1/C2/C3` files are **byte-identical** to `pauli01/` after substituting `pre_run_bundle_sha256` (`b4145c1dfe958d20...` → `7c457a6945a00aa4...`), proving the floating-point Part-A tie-break repair altered zero confirmatory outputs.
- **Independent optimized reverse replay:** Executed `-B -O --verify --reverse` independently across all `26/26` splits and `29/29` receipts (`935.0s`), reproducing every file byte-for-byte (`summary.json` = `81,550` bytes).
- **Unit tests & Lean 4:** `7/7 PASS` (`-B`), `7/7 PASS` (`-B -O`), `0` workstation path leaks across `30` files, `PauliScreenedLattice.lean` compiled with `-DwarningAsError=true` against `foundation` `1e82b23b6cea07b101ab90cfcb72ad7429e31b70` (`8/8` theorems strictly on `[propext, Classical.choice, Quot.sound]`).

## 2. Independent Statistical & Physics Reconstruction

- **Exact rational / integer sign-flip audit:** All `17` primary and `21` secondary contrasts reproduced their archived probabilities with **zero discrepancies** against exact common-denominator integer arithmetic over the `10,000` locked sign-flip streams:
  - `H1`: exact exceedance counts `93, 216, 1661` (`p_raw = 0.166183`, `p_holm4 = 0.498550` → `HONEST NULL`).
  - `H2`: exact exceedance counts `2857, 4, 214` (`p_raw = 0.285771`, `p_holm4 = 0.571543` → `HONEST NULL`).
  - `H3`: exact exceedance counts `167, 64, 25, 130, 206, 0` (`p_raw = 207/10001 = 0.020698`, `p_holm4 = 0.082792` → `HONEST NULL`).
  - `H4`: exact exceedance counts `7969, 6979, 8892, 9997, 9815` (`p_raw = 0.999700`, `p_holm4 = 0.999700` → `HONEST NULL`).
- **Cohort & historical parity:** `C1` (`338 -> 234`, `62` components, `74` distant), `C2` (`228` parents / `13` classes / `172` components + clean `178`-parent / `10`-class sensitivity with `0` withdrawn train or test refs), `C3` (`430` rows / `231` components / `0` cross-fold stems / target rank `343` / sparse source ranks `157–160` excluded cleanly at `256`-D), and `Part A` (`15/15` exact archived `sparse_live_2d` parity) all verified independently.
- **Living Pauli-CLR physics:** `26/26` live & subkernel splits certified with `0` bisections, `dF ∈ [+6.259, +53.734]`, `min_D_lower ≥ +0.1305`, `min x_final = 0.8247 > floor 0.1303`, `max |G*_0,ij| = 0.3045 < 0.5`, live–shadow edge-rank correlation `0.999980–0.999994`, independent C1 quadrature agreement `5.55e-13` (capital) and `9.06e-14` (H4 predictions).

## 3. Non-Blocking `P2` Notes Incorporated into `PAULI_RESULTS.md`

- **P2-1:** Described Commit 2b accurately as a floating-point tie-break repair (`1.11e-16`, spanning two local ULPs at the affected similarity on Part A `f4d1` test molecule `613`, also restoring one archived `f4d0` fixed-sparse tie-break).
- **P2-2:** Explicitly noted that all `26/26` `full_centered_equilibrium` baseline runs ended at `stop_reason = max_steps` (`400` steps, `converged = false`), framing comparisons strictly against that locked 400-step baseline rather than a fully converged optimum.
- **P2-3:** Recorded exact wall-clock runtimes (`687.8s` forward `-B`, `625.5s` reverse `-B -O`, `935.0s` Astra independent reverse replay) directly in `PAULI_RESULTS.md` because runtime telemetry is excluded from deterministic sealed JSON receipts.
