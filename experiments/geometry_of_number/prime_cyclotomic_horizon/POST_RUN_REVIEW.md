# Experiment R-X15 Independent Cold Post-Run Audit Log

**Auditor:** Independent cold-start referee (`codex / gpt-6.3-astra`, `reasoningEffort: xhigh`, read-only)  
**Final Disposition:** **`VERIFIED FOR ARCHIVAL & PUBLICATION` (`0 P0 / 0 P1 / 1 minor P2`)**  
**Evidence Tier:** `PROVEN (Lean 4)` (`14` declarations) + `MEASURED (Audited)` (honest mixed outcome: `overall_pass = False`, `2/5` gates `PASS`, `80/83` checks `PASS`)

---

## 1. Audited Provenance & Verification Matrix

| Audit Item | Independently Verified | Result |
|---|---|---|
| Git custody | `ARCHIVE = 39c85bf0364bc52d214b334c57c0382d99bdc8ef`, `PIN = 4435d60b6f8c67fee9025fee5e4a3657152f1fb5` (`ARCHIVE^ == PIN`), clean tree | **PASS** |
| Archive delta | Exactly `7` added result files in `ARCHIVE` | **PASS** |
| Source integrity | `12/12` `BUNDLE_FILES` unchanged from `PIN` to `ARCHIVE`, individually SHA-256 verified | **PASS** |
| Bundle digest | `pre_run_bundle_sha256 = cb0c0785a38d946c62946c8d6e8fb4e01ca1a9a2fa27a97fa490cc69c3304301` | **PASS** |
| SHA-256 sidecar | `shasum -a 256 -c receipts.sha256` (`5/5 OK`) | **PASS** |
| Workstation path hygiene | `0` absolute home-directory path leaks across `20` tracked files and `25` decompressed `.npy` entries (including headers) | **PASS** |
| Lean 4 (`-B` and `-B -O`) | `14` declarations (`11` theorems + `3` lemmas), `0 sorry`, axioms $\subseteq$ `[propext, Classical.choice, Quot.sound]` against Foundation `18f6765b378fb3f6eda61cf53f9e10a4984bac7b` | **PASS** |
| Clean-room statistical reconstruction | `83` checks, `26` confirmatory Holm tests (`7/6/6/7`), `19` exploratory tests, `45` bootstrap CIs, `119` summary metrics — byte-identical to archived `verdict.json` & `summary.json` | **PASS** |
| Seed & split custody | `85` distinct production seeds (`800001..800085`), `682` distinct IDs across R-X11–R-X15, `132` graph instances / `5,000` held edges with `0` observed/held overlap | **PASS** |
| Targeted `-B -O` replay | `7` workers (`800001, 800004, 800007, 800010, 800034, 800054, 800070`) in `291.03s`: `8/8` JSON rows exact, `25/25` arrays & complete `489,022`-byte `raw_arrays.npz` byte-identical | **PASS** |
| Full 85-world `-B -O` replay (author-reported) | `REPLAY PASS (100% BIT-EXACT across all artifacts)` in `2516.1s` | **RECORDED** |
| Unit regression suite | `pytest -q` — `6 passed` | **PASS** |

---

## 2. Verified SHA-256 Receipts

| Artifact | Verified SHA-256 |
|---|---|
| `pre_run_bundle_sha256` (`12` files) | `cb0c0785a38d946c62946c8d6e8fb4e01ca1a9a2fa27a97fa490cc69c3304301` |
| `PrimeCyclotomicHorizon.lean` | `1947eeadbd761247da01a08d6c3fd7afe5f1138275f36ba52ec1aabcfe7b9bab` |
| `prime_cyclotomic_horizon_proof/receipt.json` | `591363b601020441945a6c61b178f14b4c8379b65bfe1f792d207c55f27bb9ed` |
| `raw_results.json` | `c0ec6ee01ef35a7c374b2c121db2882d05999873c9967551ef294cdef24ef6c2` |
| `verdict.json` | `ea848cdf48163b85dccf03cdb7edb8ad58c212110306445670175ad870c30649` |
| `summary.json` | `cf51c09ba576433bf74c256d11d42cff7a83d39ee5ba3edaf7ca8c731bf1eb6c` |
| `raw_arrays.npz` (`489,022` bytes) | `2d38b487fa9040b688ee607c461f834ccf30981c91bf24db17c01dce44c70c83` |
| `manifest.json` | `b1139ff9b292e3e4a609b7eea10f33a08d14d299e7f4afe3aea7b9a0846308c4` |
| `receipts.sha256` | `40d759f952a24459fa1cfb687cdbf3a2df63ac63ef27da38a0542734cd68ec29` |

---

## 3. Exact Three Failed Pre-Registered Checks (`80 / 83` Passed)

| Check | Gate | Wins / Losses / Ties | Mean Diff | 95% Bootstrap CI | Holm `p` | Pre-Registered Bar |
|---|---|---|---:|---|---:|---|
| `so32_held_vs_fixed` | Gate 2 | `4 / 0 / 20` | `+0.1155` | `[+0.0226, +0.2286]` | `0.0625` | `p < 0.05, >= 0.08, CI_lo > 0` |
| `trigger_full_gt_small` | Gate 3 | `16 / 3 / 1` | `+0.3000` | `[+0.1625, +0.4375]` | `0.00221` | `p < 0.001, >= 0.25, CI_lo > 0` |
| `z210_so48_held_vs_fixed` | Gate 5 | `3 / 0 / 13` | `+0.1188` | `[0.0000, +0.2564]` | `0.1250` | `p < 0.05, >= 0.15, CI_lo > 0` |

In all three cases `p_raw == p_holm` (multiple-testing correction did not cause any miss).

---

## 4. Auditor Publication Guardrails (Incorporated Across All Docs)

1. **Preserve the mixed verdict:** Lead with `overall_pass = False`, `2/5` strict gates `PASS`, and `80/83` checks `PASS`, naming all three failed contrasts and their exact failure conditions.
2. **Separate formal witnesses from measured trajectories:** `PROVEN (Lean 4)` covers the tensor Gram construction, crowding ceilings, orientation theorem, composite witness, horizon inequalities, orbit closure, zero-padded isometric lift, and conditional ideal-witness dominance/ascent — not unrestricted solver convergence to any particular analytic witness.
3. **Preserve conditional mathematical assumptions:** Working `alpha = 0.25` lies below all stated worst-case formal sufficient bounds; empirical success does not prove unconditional global dominance or population collapse exclusion.
4. **Qualify the Galois obstruction & controls:** The `24D` orbit lower bound constrains supports containing high-order (`24` primitive order-`70` + `24` order-`35`) characters; lower-order faithful realizations (e.g., `order-10 + order-14` in `10D`) remain mathematically possible. Unrestricted `SO(14)` matches the direct-sum dimension without imposing direct-sum Fourier support. Keep Fourier divisor-spectrum diagnostics `PRELIMINARY / EXPLORATORY`.
5. **Account explicitly for discontinuous Gate 3 intervention work:** Distinguish Gate 1's exact zero-work zero-padded lift (`Delta F = 0, Delta G = 0`) from Gate 3's discontinuous step-1200 intervention (`jump_dF_spawn_reaw = -146.13`, `jump_dF_kick_reaw = -146.43`, `jump_dG_spawn = 0.698`, `jump_dG_kick = 0.999`, `min_dK = 0.0`, averaged across 20 worlds including untriggered seed `800049` with exact zeros), followed by autonomous zero-work evolution.
6. **Describe Gate 3 as a conditional policy & guard NPZ seed `800034`:** Report `+18.0 pp` vs matched kick+re-awaken and `+12.0 pp` vs expansion without re-awakening while preserving the missed trigger-specificity cutoff (`p = 0.00221 >= 0.001`). Note explicitly that on archived NPZ seed `800034`, the winning `g3_spawn_reaw_Q` state is `12D` and byte-identical to `stay` because an untriggered replicate achieved the highest capital; do not present that saved array as an expanded `32D` trajectory.
7. **Respect control boundaries:** `fixed_gd05` (`gamma_d = 0.50`) varies repulsion magnitude as well as degree scaling; `frozen_k_eq` tied discrete selected held accuracy (`100%`) in Gates 2, 4, and 5 while trailing significantly on continuous held cosine (confirming living CLR improves geometric margin, without establishing necessity for discrete held accuracy alone); `0/76` selected primary collapses across Gates 2–5 does not establish zero population collapse risk.
8. **Maintain the number-theory boundary:** Zero claim toward PNT, RH, nontrivial zeta zeros, or a global adelic product formula; Gap 4 (`R-G6`) remains strictly deferred.
9. **Minor P2 precision note:** The exact `Z_70` Ramanujan horizon is `5.6454753...`, rounding to `5.645` (listed as `5.646` in `PROTOCOL.md`; corrected in all new prose while preserving the locked protocol immutable).
