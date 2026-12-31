# Experiment `R-J21` Independent Post-Run Review & Provenance Record

- **Experiment:** `R-J21` (`opposite_world_trap_escape` + `opposite_world_trap_escape_proof`)
- **Evidence Tier:** `PROVEN (Lean 4)` + `MEASURED (Audited)`
- **Pre-Registered Verdict:** **`PASS`** — **`4/4` gates, `34/34` checks, `5/5` structural invariants**
- **Cold-Start Independent Post-Run Audit (Claude Opus 5.6, `effort: high`):** **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 6 P2`)

---

## 1. Plain-English Summary of the Audit

1. **What was tested?** Whether one brief, blind uniform pulse to every connection frees sheet sites that got captured by random expander clutter, letting a single living `SO(8)` coupled-oscillator law recover buried 2D and bipartite 3D crystals and expose the hidden cracks running through them — while a permanent bond floor re-cloaks the crack.
2. **Did it pass?** Yes. Every pre-registered gate (`4/4`), check (`34/34`), and invariant (`5/5`) passed on the first sealed confirmatory run, and independent clean-room recomputation from raw arrays agreed everywhere.
3. **What the causal controls actually showed:** Without the pulse at `5×` and `6×` clutter, sheet sites get trapped in detached clusters held by random clutter wires. One blind pulse lets their true sheet neighbors pull most of them back (`21 → 2` detached vertices at `5×`, `219 → 17` at `6×`), lifting edge recovery (`F1`) causally and lifting rim uncloaking (`7/10 → 10/10` at `5×`, `0/8 → 6/8` at `6×`). The pulse also has an honest physical cost: at `T_2 = 180` after the pulse, it leaves a faint decaying clutter background (`~10⁻⁵`) that is larger than the `~10⁻⁸` floor reached by unkicked worlds that uncloaked cleanly on their own — and on *interior* ports, no-pulse already uncloaks `10/10` at `5×` and `7/8` at `6×`.
4. **What next?** Add matched slow-`K` no-pulse controls at `4×` and in 3D, run longer post-pulse settling horizons to check whether the `~10⁻⁵` residual tail decays cleanly to `10⁻⁸`, and investigate the 3D `4×` heavy-clutter breakdown where higher-rank spectral projectors overtake the living lattice.

---

## 2. Cryptographic Chain of Custody & Independent Audits

| Provenance Item | Verified Value |
|---|---|
| Repository Branch | `research/faithful-gauge-coherence-capital` |
| Upstream `Foundation` Pin (`OppositeWorldTrapEscape.lean`) | `6d86e6164ef358d3e4145f704f972f19e81f1d16` (`10/10` upstream hashes verified; canonical checkout later moved 2 commits to `9e200297` with relevant files unchanged) |
| Lean 4 Proof (`6/6` decls, `0 sorry`, `-DwarningAsError=true`, standard axioms only) | `OppositeWorldTrapEscape.lean` SHA-256 `71bbccdcffa2e5d369713f699331a14fe7a6c6e13e06293c6e87d9843993bc85` |
| Pre-Run Audit Round 1 (Cold-Start Opus 5.6) | `CHANGES REQUESTED` (`0 P0 / 7 P1`, all 7 fixed before Round 2) |
| Pre-Run Audit Round 2 (Cold-Start Opus 5.6) | **`APPROVED FOR PIN`** (`0 P0 / 0 P1 / 6 P2`; full 22-world `DEV` replay bit-exact) |
| Locked 11-File `pre_run_bundle_sha256` | `293660918f7837f830a0b17a2d7b7d5b4fdf912be62f51ce219082cef28b3702` |
| Clean `PIN` Commit | `4befca4880899bd1857e7f9cc24e7ae91cd0a679` |
| Immutable `ARCHIVE` Commit (`HEAD~1 == PIN`, 4 archive files only) | `751868af8d3ae769ad16c487d69c6be89bb1d487` |
| `per_world.jsonl` SHA-256 (`78` rows, `75` distinct seeds) | `36cb5dc224e7646e979b096ecb242f2dcdc2b271a0596be9f713030a0f2c78c5` |
| `raw_arrays.npz` SHA-256 (`111` arrays, `4,320,140` bytes) | `35f6bb16631aa41fe996a9f8c13254ffb240a7b8254d536b307a4dc76739a210` |
| `summary.json` SHA-256 | `b728b9dcc8ab252a425c0030e3ca3fa7e6551d228e198edf5ee75aa4257524b6` |
| Author Full 78-World Cross-Flag Replay (`-B` vs `-B -O`, from `PIN`) | **`REPLAY_VERIFY_OK: 4/4 archive files bit-exact`** (`1328.6s`) |
| Cold Post-Run Audit (Opus 5.6) | **`CERTIFIED PASS`** (`0 P0 / 0 P1 / 6 P2`) |

### Clean-Room Verification Summary (Opus 5.6 Post-Run Audit)
- **Git & receipts:** `HEAD = 751868af`, single parent `4befca48` (`PIN`), `PIN → ARCHIVE` diff contains strictly the 4 archive files, `receipts.sha256` `3/3 OK`, `git_bundle_clean = true`, live `--print-bundle-sha` matches `293660918f7837f830a0b17a2d7b7d5b4fdf912be62f51ce219082cef28b3702`, zero absolute workstation paths in archive text files, Lean kernel re-check exit code `0` with `-DwarningAsError=true` and standard axioms only.
- **Raw-array parity:** `111/111` expected arrays present (`0` missing, `0` extra). Independent clean-room rewrite of conductance, topology, F1, `fixed_f1`, AUROC, `p`-values, Holm-Bonferroni, and all 34 checks matched with:
  - Conductance max abs diff `1.7e-13` (`rim_g`), `6.0e-14` (`int_g`), max rel diff `4.8e-14`.
  - Exact `0` diff on all other metrics (including `fixed_f1`), all `21/21` raw and `21/21` Holm `p`-values (sign-flip tests also confirmed in exact rational arithmetic), all `34/34` checks, and all `5/5` invariants.
- **Spot-check replay:** `10/10` sealed worlds (`g1_foundations`, `g2_4x_r4`, `g2_5x_r0`, `g2_6x_r5`, `g2_6x_r6`, `g2_pure_exp_r0`, `g3_3d_clean_r0`, `g3_3d_noisy_r4`, `g4_nnn_noisy_r3`, `g4_3d_break_4x_r0`) replayed byte-identically (`0` diff on JSONL rows and NPZ arrays).

---

## 3. Non-Blocking P2 Findings & Mandatory Honest Reporting Guardrails

All 6 P2 notes from the independent post-run audit and all required reporting caveats are preserved permanently here and reflected verbatim in `README.md` and the roadmap:

1. **Interior uncloaking at `5×` and `6×` is NOT a pulse win (P2-1):** Matched `slow_k_no_pulse` already uncloaks `10/10` interior ports at `5×` (median `1.8e-8` vs pulse `5.5e-5`) and `7/8` interior ports at `6×` (median `3.0e-8` vs pulse `3.2e-5`). The pulse's causal win is edge recovery (`F1`, `p_holm = 0.0273` at both `5×` and `6×`), massive detached-vertex reduction (`21 → 2` at `5×`, `219 → 17` at `6×`), and rim uncloaking (`7/10 → 10/10` at `5×` [post-hoc McNemar `p = 0.125`, pre-registered non-inferior], `0/8 → 6/8` at `6×` [post-hoc McNemar `p = 0.0156`]).
2. **Post-pulse residual leak & actual leaf-shield scope (P2-2):** In `49/50` primary pulse worlds, `int_g / rim_g` equals the pure normalization ratio (`0.6` in 2D, `5/7` in 3D), meaning raw conductance is identical at both port sets. Only `1` pulse world (`g2_6x_r6`: `rim_g = 0.658 → int_g = 4.26e-5`) exhibited genuine leaf shielding; `g2_6x_r5` (`rim_g = 1.26e-3 → int_g = 7.53e-4`) crossed `1e-3` solely via the `0.6` normalization factor, with its single detached site not on a rim pin and one slowly decaying clutter bond at `K/K* = 3.9e-3`. Across all `36` `5× + 6×` runs, `13` leaked at the rim and `10` kept interior ports attached (`8` no-pulse + `2` pulse); Theorem 6 proves the exact single unpinned degree-1 leaf case, whereas the empirical check also encompasses multi-wire and multi-site rim clusters.
3. **Careful framing of `4×` vs. `R-J20` (P2-3):** At `4×`, the only living comparators are `constant_floor` (`8/8` re-cloaked, `min rim_g = 29.35`) and `legacy_rj20_no_pulse` (which differs in `η_K`, `dt`, and pulse, and ran to `T = 300` rather than `R-J20`'s `T = 110`). Here `legacy` uncloaked `6/8` worlds (`median = 4.9e-10`, `2` leaking at `0.220, 0.271`, `11` detached clusters) vs `pulse` `8/8` (`0` detached clusters, `F1 = 1.000`, post-hoc `F1 p = 0.0625`, uncloaking `p = 0.25`). No isolated `4×` pulse effect is claimed without a `4× slow_k_no_pulse` arm.
4. **6× and noisy-2D rim counts:** At `6×`, `6/8` pulse rims are `<= 1e-3` (`r5 = 1.26e-3`, `r6 = 0.658` which is higher than its own no-pulse run `0.404`). In noisy 2D (`σ = 0.35`), `7/8` pulse rims are `<= 1e-3` (`r0 = 1.03e-3`, within the gate's `<= 5e-3` max check). Across all `50` primary seam worlds, `47/50` rims and `50/50` interiors are `<= 1e-3`.
5. **Stronger static baselines — exact F1 vs AUROC split:**
   - **2D `NN+NNN` (`34` worlds):** One-pass `triangle_holonomy` scores `1.000` on every world (`0W/26T/8L` for `pulse`); living `SO(8)`'s advantage on 2D sheets is over spectral projectors, not triangle holonomy.
   - **3D bipartite `NN` (`16` clean+noisy worlds):** `living_pulse` beats `triangle_holonomy` (`F1 = 0.473, AUROC = 0.46–0.47`) AND `proj_32`, `proj_64`, `proj_128` unanimously **`16/16` on BOTH F1 and AUROC**. Note that Gate 3 tests the unified `living_pulse` law as a whole without a separate 3D no-pulse ablation.
   - **Higher-rank spectral AUROC on 2D:** Across all `50` primary seam worlds, `living_pulse` beats `proj_32` (`50/0/0` F1 & AUROC), beats `proj_64` on F1 (`50/0/0`) while losing `5` AUROC worlds (`45/0/5`: `1` at `5×`, `4` at `6×`), and beats/ties `proj_128` on F1 (`49/1/0`, tie in noisy 2D) while losing `7` AUROC worlds (`42/1/7`: `1` at `5×`, `6` at `6×`; at `6×`, mean AUROC is `0.9972` for `proj_64` and `0.9995` for `proj_128` vs `0.9957` for `pulse`).
6. **Honest `3D 4×` breakdown (`n = 6`):** Genuine failure (`F1 = 0.453, median G = 2.13, 256/256` detached) where `proj_16 (0.507)`, `proj_32 (0.577)`, `proj_64 (0.629)`, and `proj_128 (0.649)` all beat `living_pulse` `6/6` on F1 & AUROC — even though Theorem 2's static local single-captor inequality is algebraically satisfied there (confirming Theorem 2 is a local design heuristic, not a global capacity law).
7. **Pure-expander conductance caveat:** Pure expanders (`n = 6`) prune to `0` active triangles and `0` active cycles (`β_1 = 0`, pure spanning forests of `243.2` edges), yet still conduct at `mean rim_g = 1.372`, so conductance alone never proves a buried sheet exists.
8. **Oracle vs. fixed-threshold F1 & intact-sheet edge loss:** Primary `F1` is oracle-best over exact sorted cutpoints (giving static baselines maximal threshold credit); non-oracle fixed-threshold (`K/K* > 0.5`) means are `1.0000` (`4×`, clean 3D), `0.9984` (`5×`), `0.9920` (`6×`), `0.9995` (noisy 3D), and `0.9969` (noisy 2D). One intact 2D sheet (`g2_intact_4x_r2`) lost `16/976` edges at fixed `0.5` (`fixed_f1 = 0.9917, rim_g = 0.9539`).
9. **Row/seed counts & scale scope (P2-4, P2-5, P2-6):** `78` archive rows = `75` distinct seeds (`1` Gate 1 foundations task + `74` distinct Gate 2–4 worlds + `3` fine-`dt` rows reusing `g2_5x_r0..r2` by design). Synthetic `N = 256` worlds, `6–10` worlds/arm (`8/10` Gate 2 Holm `p`-values sit at `0.0273`). `inv5` skipped `fixed_f1` and Gate 3.6 checked `triangle_holonomy` on F1 only; independent audit confirmed both `fixed_f1` exact parity and `8/8` noisy-3D triangle AUROC wins. Zero claims regarding integer factorization, cryptography, or the Riemann Hypothesis.
