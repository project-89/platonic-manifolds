# Experiment `R-J23` Independent Post-Run Review & Provenance Record

- **Experiment:** `R-J23` (`dynamic_so_uncloaking` + `dynamic_so_uncloaking_proof`)
- **Evidence Tier:** `PROVEN (Lean 4)` + `MEASURED (Audited)`
- **Pre-Registered Verdict:** **`PASS`** — **`4/4` gates, `32/32` checks, `5/5` structural invariants** (`88` sealed worlds)
- **Cold-Start Independent Post-Run Audit (Claude Opus 5.6, `effort: high`):** **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 7 non-blocking P2 notes`)

---

## 1. Plain-English Summary of the Audit

1. **What was tested?** We hid crystals inside dense tangles of random false connections — stripping away every coordinate and edge label — and tested whether a network of coupled rotating frames can uncover the crystal by settling, resetting every bond strength once to the same neutral resting equilibrium (without tuning any reset-amplitude knob), and settling again. We also tested this living network on symplectic geometries built so that checking triangles, squares, and hexagons gives zero information, on heavily noisy three-dimensional crystals where stricter coordination melts real crystal bonds, and on a moving crystal where one crack heals while a brand-new crack opens mid-run.
2. **Did it pass?** Yes — all `32/32` pre-registered checks across `4/4` gates and `5/5` structural invariants passed on the first sealed confirmatory run. An independent cold-start auditor recomputed every metric directly from the raw bond arrays (`1,702` comparisons, zero mismatches) and replayed seven representative worlds across Gates 1–4 from scratch under a freshly compiled kernel, matching every JSON line and array byte for byte (`AUDIT PASSED WITH GUARDRAILS`).
3. **Why did it work?**
   - **Equal footing rescues stray surface atoms:** In `R-J22`, every residual detached site on large crystals was a single atom dangling off one strong clutter wire; lifting broken crystal bonds only to a low floor left the rogue clutter wire with a head start. Resetting all bonds uniformly to the same resting strength puts the honest crystal neighbors and the lone rogue wire on equal footing so the crystal majority immediately outvotes the rogue bond.
   - **Healed cracks escape the dead-bond trap:** Once a crack decays to near zero, unpulsed bonds regrow far too slowly to reconnect after the physical crack heals. A single blind uniform reset wakes all bonds up at once so healed cracks snap back together while newly opened cracks dissolve immediately.
4. **What limits and next steps matter?** No full 88-world replay was completed (protocol replay deviation explicitly disclosed below). The reset amplitude is knob-free, while timing and coordination parameters remain chosen; Gate 4 was told *when* the crack moved without a cold-restart control; only static one-pass baselines were tested; and rare `2.5–4%` single-bond re-bridging tails seen in DEV testing remain a real physical mechanism even though `0/32` sealed high-noise/dynamic worlds tripped them. Natural next steps are self-triggered resets, cold-restart controls, and iterative synchronization baselines.

---

## 2. Cryptographic Chain of Custody & Independent Audits

| Provenance Item | Verified Value |
|---|---|
| Repository Branch | `research/faithful-gauge-coherence-capital` |
| Upstream `Foundation` Pin (`DynamicSOUncloaking.lean`) | Ancestor `73607b2f2ac580a25e2201ce3f4fbbdd2562142a` (`10/10` upstream imported file SHA-256 hashes verified) |
| Lean 4 Proof (`6/6` decls, `0 sorry`, `-DwarningAsError=true`, standard axioms only) | `DynamicSOUncloaking.lean` SHA-256 `a7006cf3e0a72e30cc85c70abef9abcc69815e7453466dc9e9aefab2dba31c53` |
| Pre-Run Audit Round 1 (Cold-Start Opus 5.6) | [R-J23 Pre-Run R1 Scientific Audit (Opus 5.6)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A77682bdb-9bc1-49d6-88a0-6db779548a18%3Adelegate-task%3Arj23-prerun-r1-opus56) — `REVISIONS REQUIRED` (`0 P0 / 3 P1 / 11 P2`: added `proj_16` to `spec_best_f1`, scoped high-noise wording vs `sq4`, replaced brittle `100%` conductance rules on tail arms with `median + >= 7/8` + `100%` `g4` `kA_mean`/`kB_mean`, expanded `inv5` NPZ parity) |
| Pre-Run Audit Round 2 (Cold-Start Opus 5.6) | [R-J23 Pre-Run R2 Verification Audit (Opus 5.6)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A4dba4f0e-651d-41bd-94ce-d6fd4b7a35b7%3Adelegate-task%3Arj23-prerun-r2-opus56) — `0 P0 / 1 P1 / 5 P2` (`APPROVED FOR PIN` without R3 once `PROTOCOL.md` tail disclosure was corrected while keeping all `11` executable/proof/test files bit-identical; `PROTOCOL.md`-only edit applied prior to `PIN`) |
| Locked 12-File `pre_run_bundle_sha256` | `15cc74bb5f67d6fcf8881a72c6281ab9d7c5bfd01e1c4b71bb7776b75e15aa59` |
| Clean `PIN` Commit | `ec0ecf8b0b915b513724646ccdb4b14ba2bf5aeb` |
| Immutable `ARCHIVE` Commit (`HEAD~1 == PIN`, 4 archive files only) | `761edee038a35036986c9ab0b03cfd1d6dbfc746` |
| `per_world.jsonl` SHA-256 (`88` rows, `88` unique sealed seeds in `[1_250_100, 1_253_203]`) | `0ac2dcffc47191809129cc7788f9b4f9917ad0a7b1e2ff46369dd506daeefde7` |
| `raw_arrays.npz` SHA-256 (`195` arrays) | `0821ee8a053aadfe2f4a927b390dfe2fa99fc6e905566ebb2b4492a403665f88` |
| `summary.json` SHA-256 | `e7e3a59f032c5273db818912e2532a2b5985153101bac4e9848d283c19a5dce0` |
| `receipts.sha256` SHA-256 | `1c44368c16d66e9c65af2a012d4dd99dc378d91b825505d56ed47723f66dc753` |
| Author Primary `--confirm` (`-B -O`, `workers=6`) | `OVERALL=PASS`, `4/4` gates, `32/32` checks, `5/5` invariants (`12763.6s`) |
| Replay Status (**Protocol Deviation Disclosed**) | **No full 88-world replay was completed.** An attempted full replay reached `45/88` worlds before a server restart interrupted it under heavy shared host load (`~70`) and never reached its comparison step, so it provides no bit-exactness evidence. By user decision to close efficiently without re-running another multi-hour full duplicate replay, **7 worlds across Gates 1–4** were independently replayed bit-exactly under `-B` (`3` author + `7` auditor, freshly compiled kernel, all JSON lines & `13` NPZ arrays byte-identical). No `4k` or `8k` world was replayed; those rest on raw-array recomputation. |
| Cold Post-Run Certification Audit (Opus 5.6) | [R-J23 Cold-Start Post-Run Certification Audit (Opus 5.6)](t3-thread://v2/ca1e0d6c-caa5-40a8-bc9c-c907a214af4f/thread:delegated-task:command%3Amcp%3A7db570a0-78aa-4336-8dca-437fd7cc3c93%3Adelegate-task%3Arj23-postrun-cert-opus56) — **`AUDIT PASSED WITH GUARDRAILS`** (`0 P0 / 0 P1 / 7 P2`) |

### Clean-Room Verification Summary (Opus 5.6 Post-Run Audit)
- **Git & SHA-256 custody:** `761edee0^ == ec0ecf8b` (`PIN`), `PIN → ARCHIVE` diff contains strictly the `4` added files in `results/`, `receipts.sha256` `3/3 OK`, all `12/12` file digests match across `PIN` Git blobs, working tree, and `summary.json` (`pre_run_bundle_sha256 = 15cc74bb…aa59`), and zero `/Users/` paths exist in the `12` pinned files, text receipts, or NPZ contents. (As expected in a cold post-run check, the auditor could not independently inspect prior R2 hashes, interpreter `-O` flags not stored in receipts, or pre-PIN seed history, and found nothing contradicting them.)
- **Lean 4 & pytest:** `check.py --foundation <clean-foundation-path>` verified `6/6` declarations, `0 sorry`, standard axioms only, stored receipt match, and `10/10` upstream hashes; `pytest` passed `5/5` under both `-B` and `-B -O`.
- **Independent clean-room statistical & raw-array recomputation:** Without importing `score.py` or metric helpers (using locked `worlds.py` solely for labels, topology, and ports): `1,702/1,702` raw-array metric comparisons matched with `0` mismatches (`worst error = 6.7e-16`), `195/195` NPZ arrays exact key set, `32/32` checks and `4/4` gates matched `summary.json`, all raw and Holm-adjusted `p`-values matched exactly (`Gate 2 max p_holm = 0.0078125`, `Gate 3 max = 0.0390625`, `Gate 4 max = 0.0234375`), `88` unique seeds in `[1_250_100, 1_253_203]`, pooled reset vs floor `21` wins / `0` losses / `7` ties (`0` vs `165` detached vertices), worst orthogonality error `3.9e-12`, smallest Stage-2 free-capital gain `+1.4e-4`, and all `5/5` structural invariants verified.
- **Cross-flag `-B` bit-exact spot replay (`7/7` worlds):** Freshly compiled kernel reproduced every JSON line and all `13` NPZ arrays byte-identically for `g1_foundations`, `g2_dia111_heavy_r0`, `g2_dia111_noisy_r0`, `g3_girth8_w4_cracked_r0`, `g3_girth8_w5_intact_r0`, `g3_3d_high_noise_r0`, and `g4_nonstationary_3d_d8_r0`.

---

## 3. Non-Blocking P2 Findings & Ten Mandatory Guardrails

### Seven Non-Blocking P2 Notes (Verbatim Scope)
1. **P2-1 (Partial replay wording):** `verify_replay` checks hashes only after all 88 worlds finish, so the interrupted `45/88` partial replay provides no bit-exactness evidence (only crash-free progress).
2. **P2-2 (Orphan process lifecycle):** An orphaned replay process persisted briefly after the restart until ~00:22 before exiting with no output; audit files were untouched.
3. **P2-3 (Lean CLI flag):** `check.py` requires `--foundation <path>` as documented in `dynamic_so_uncloaking_proof/README.md`.
4. **P2-4 (Stationary reset leakage bump):** On `g4_stationary_control`, resetting slightly increased port leakage `ga` above both Epoch-1 and no-pulse values in `4/4` worlds (`med 0.00078`, `max 0.0047` against the `0.001` median / `0.01` individual bars), while direct crack-plane bonds stayed dead (`kA_mean <= 5.3e-7`).
5. **P2-5 (Frozen `gb` test interpretation):** The two `reset vs frozen gb` tests compare `ep2_reset_gb` against `ep1_gb` (true by construction for frozen bonds), confirming that reset opens Crack B rather than outperforming an independent adaptive competitor.
6. **P2-6 (Exploratory `hex6`/`tri3` on high-noise 3D):** Not logged in the sealed schema; post-hoc auditor check across all `8` sealed `g3_3d_high_noise` worlds gave `hex6 F1 = 0.827–0.862` and `tri3 F1 = 0.638`, both below `sq4` (`0.987–0.995`) — strictly exploratory and outside the sealed verdict.
7. **P2-7 (`smoke_results/` preservation):** Untracked `smoke_results/` (with git-ignored `.npz`) remains preserved on disk under the never-delete rule.

### Ten Mandatory Reporting Guardrails (Carried into `README.md` & `PRIME_MANIFOLD_ROADMAP.md` §37)
1. **Replay (Protocol Deviation):** No full 88-world replay was completed. An attempted replay reached 45/88 worlds but never got to its comparison step, so it provides no bit-exactness evidence. Seven worlds across Gates 1–4 were independently replayed bit-exactly under `-B`. No `4k`/`8k` world was replayed; those rest on raw-array recomputation. This is recorded explicitly as a deviation from `PROTOCOL.md`'s full-replay rule following the user's decision to close efficiently under shared host load.
2. **"Zero-knob" scope:** Applies strictly to the reset amplitude (`K ← K*`). Reset timing, `T1`, `T2`, `η_K`, `η_U`, and `r_eff` are still chosen, and `r_eff = 7` was chosen knowing the high-noise level.
3. **Crack tracking scope:** The uniform reset is blind to crack location and edge identity, but it was triggered at the known epoch transition time. No cold-restart control was run, so no advantage from retained frame orientations is claimed over starting fresh at Epoch 2.
4. **High-noise 3D scope:** The edge over `sq4` is modest (`0.005–0.013` F1). At `r_eff = 7`, non-oracle fixed-threshold F1 is `~0.968` (`0.963–0.973`), not `1.0`. At `r_eff = 5`, crystal bonds evaporate (`K_sig/K* = 0.109`, fixed F1 `0.605`), yet oracle ranking on the decaying residual still scores `>= 0.9957`.
5. **Girth-8 scope:** Lean Theorem 2 proves girth `>= 8` over every field `F`; exact equality `girth == 8` is verified numerically in Gate 1. Exact girth `8` applies to cracked `2 × W(4)` and `W(5)`; the matched intact `2 × W(4)` control has girth `6` across its bridges.
6. **Baselines scope:** Only static, one-pass baselines (`tri3`, `sq4`, `hex6`, `polar_D`, `proj_16..256`) were tested — no iterative or robust synchronization competitors. On `W(5)`, the best static spectral method (`proj_16`) is close (`0.984–0.993` vs `1.000`).
7. **Statistics scope:** Gate 3 (`m = 10`, `p_holm = 0.0391`) and Gate 4 (`m = 6`, `p_holm = 0.0234`) sit at the smallest attainable p-values for `n = 8`, demonstrating consistent direction rather than large effect-size precision.
8. **Large-scale scope:** Evidence comprises `4` worlds at `4k` and `3` worlds at `8k`; the `8k` arm has no paired floor-pulse comparison, and fixed-threshold F1 at `8k` is `0.991–0.997`.
9. **Rare single-bond re-bridging tail:** Retain the disclosed `2.5–4%` DEV tail where a lone spanning bond can lock onto the free relative slab frame and grow to `~1.0 K*`. Although `0/32` sealed high-noise/dynamic worlds exceeded `0.01` leakage, the sample size does not rule that tail out.
10. **Lean 4 scope:** The `6` kernel-checked theorems formalize idealized continuous/algebraic equations under stated assumptions and do not prove finite-size convergence from random initializations. Zero claims are made regarding integer factorization complexity, cryptography, or the Riemann Hypothesis.
