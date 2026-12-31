# M3D-27 (`joint3d01`) — Pre-Run Independent Scientific Audit Log (Astra R1 & R2)

- **Reviewer:** `codex / gpt-6.3-astra` (`reasoningEffort: "xhigh"`), read-only bounded scientific audit.
- **Normalization note:** Absolute workstation path prefixes replaced with repo-relative paths; zero edits to analytical content.

---

## Round 1 (R1) — Audit of Commit-2a (`da3e19adbeb79d185cc999fbe65e563c25c70519`)

### Story / Conceptual Verdict

The audit came back mixed. The adaptive physics behaves consistently, the mathematical proofs compile, and the primary molecular predictions are isolated from the held-out answers.

However, the proposed replication changes how molecular similarity is calculated. I reproduced the original experiment’s inputs from its archived molecules and found that the new calculation changes every prediction vector. Restoring the historical formula alone reproduces the original inputs exactly.

There is also a mistake in how the final analysis checks one of its mandatory controls. Both issues should be corrected before the real-molecule evaluation begins. The existing molecule-blind failures should remain recorded unchanged.

### Technical Details & Receipts

**R1 verdict: `BLOCKED`**

**P0: 0 · P1: 2 · P2: 5**

Audit target `da3e19adbeb79d185cc999fbe65e563c25c70519`. Read-only throughout. No real-molecule GPU execution or held-out performance evaluation.

#### P1 blockers

**1. Track B changes the historical replication kernel.**

`experiments/molecular_3d_reconstructed/joint3d_physics.py:661–674` implements a different Gaussian similarity from `experiments/molecular_3d_reconstructed/probe_2d3d_prep.py:59–69` and its imported similarity function `experiments/molecular_2d_compositional_atlas/prepare.py:589`.

| Calculation | Historical | Locked Commit-2a |
|---|---|---|
| Global and ring-spectral RBF | $\exp(-d^2/s)$ | $\exp(-d^2/(2s^2))$ |
| Fingerprint count transform | Fourth root | Fourth root |

I independently replayed the **archived reconnaissance panel only**, using its original 300 calibration pairs and 360 molecular input vectors.

| Verification | Result |
|---|---:|
| Historical reconstruction vs archived vectors | Bit-exact |
| Locked vectors changed by more than $10^{-5}$ | 360/360 |
| Median vector displacement | 0.071176976 |
| Maximum vector displacement | 0.5727741 |
| Historical RBF substituted in memory into locked implementation | Bit-exact |

Archived input SHA-256 `c72de621491b2df5d08ac8f4af79c575200c4837b4f5d3f725a1885f936bec2d`.

**Required fix:** Restore the historical RBF denominator for Track B. Regenerate the Track B doses from the existing sealed features and calibration labels, preserve the original artifacts, and update the affected pins. The Track A/C kernel should remain unchanged.

**2. J2 checks the wrong unpatched-consistency counter.**

`experiments/molecular_3d_reconstructed/joint3d_analyze.py:568–572` read `tile_mismatch_unpatched` from `eq_hist_tare_live`.

The decoder `experiments/molecular_3d_reconstructed/joint3d_engine.py:991–1003` calculates this counter exclusively during an unpatched invocation. Every patched invocation returns its initialized zero.

Consequently, J2 ignores the actual unpatched measurement on every execution. J3 contains the equivalent mistake at line 605.

**Required fix:** Read `tb_olmo["unpatched"]["tile_mismatch_unpatched"]` and its Qwen equivalent. Require the actual recorded counter to equal zero.

#### Non-blocking P2 findings

1. **Incorrect source digest.** `experiments/molecular_3d_reconstructed/joint3d_sources.json:14` contains `f5bb160e…`. The actual screen-script digest is `f5bb610e80b8615224e6f1ee6f6c922f814fab30723a3d030960a156d6864e71`. Both Git revisions contain identical source bytes.
2. **OLMo-2 preflight requires precise disclosure.** The receipt explicitly records `zero_parity_passed=false`. The cross-width discrepancy exceeds the original screen threshold. Production scoring avoids that baseline offset through matched-width subtraction. The separate claimed exact B=1 cached-versus-uncached measurement is absent from the sealed receipt.
3. **GPU replay equivalence is reported without enforcement.** `experiments/molecular_3d_reconstructed/joint3d_analyze.py:449–491` compute replay error but omit it from deterministic gate requirements. J1 is already deterministically failed by Qwen’s synthetic screen. Preserve that failure and enforce replay equivalence for the reported control audit.
4. **Lean documentation overstates one result.** `experiments/molecular_3d_reconstructed/lean/Joint3DClosure.lean:24–28` mention `lowdin_inv_sqrt_unique`, which is undeclared. The actual permutation theorem proves equivariance using the transported eigenbasis. Its stated algebra is valid.
5. **Prompt overlap qualification.** The generic continuation-clause verifier passes. Both held-out chemistry families share the discriminative phrase “nitrogen or oxygen” with the positive calibration instruction. Narrow the lexical-independence claim accordingly. Preserve the locked prompts.

#### Formal verification — PROVEN (Lean 4)

Executed from `foundation/` at `36afff400ce929cda658c86b19389b1cd113ab7e`.

```sh
lake env lean -DwarningAsError=true \
  ../platonic-manifolds/experiments/molecular_3d_reconstructed/lean/Joint3DClosure.lean
```

Exit code `0`. No warnings, proof holes, or custom axioms. All eleven `#print axioms` outputs reported exclusively `[propext, Classical.choice, Quot.sound]`.

#### CPU verification, Calibration-only Living CLR, Leakage & Exclusions, and SHA-256 Receipts

- `13 passed in 5.27s`; independent PRESS residual discrepancy `8.49e-14`, PRESS loss discrepancy `2.89e-15`, analytic-gradient discrepancy `4.07e-10`; Holm-4 across all 24 orderings PASS; independent binomial-tail PASS.
- All 24/24 calibration-only Living CLR mechanism conditions passed across Polarity (`8/8`, rise `0.093606`, motion `0.074316`, deletion RMS `0.131616`), Chemistry (`8/8`, rise `0.707832`, motion `0.833925`, deletion RMS `0.025068`), and Stereo (`8/8`, rise `0.143131`, motion `0.253400`, deletion RMS `0.020486`).
- Exclusion coverage verified: `40,648` historical fingerprint references, `900/900` L16 pairs (`1,800/1,800` identities), `600/600` M3D-26 identities, `1,493,240` historical multiring scaffolds, `0` historical or cross-track scaffold overlaps, Track A max ECFP4 `0.396552` historical / `0.391304` cal-vs-test / `0.362319` within-cal / `0.345455` within-test.
- **R2 recommendation:** Restrict verification to the historical-kernel restoration, regenerated sealed doses, corrected mandatory control wiring and associated pin updates. No prompt retuning, cohort reselection or additional exploratory sweep is warranted.

---

## R1 → Commit-2b Resolution Summary

All 2 P1 blockers and all 5 P2 notes fixed in Commit-2b:
- **P1-1 FIXED:** Restored exact historical RBF denominator `exp(-d^2 / sc)` in `joint3d_physics.py:_std_rbf_2d`, verified bit-exact (`0.00e+00`) reproduction of archived `frontiers_probe/probe_inputs.npz` (`c72de621...`), preserved Commit-2a `doses_bundle.npz` as `doses_bundle_commit2a_superseded.npz`, regenerated ONLY Track B arrays inside `doses_bundle.npz` from the unchanged sealed `cohort_bundle.npz` (`c494df3d...`), preserving all Track A/C arrays bit-exact.
- **P1-2 FIXED:** Updated `joint3d_analyze.py` J2 & J3 deterministic gates to enforce `tb_olmo["unpatched"]["tile_mismatch_unpatched"] == 0` and `tb_qwen["unpatched"]["tile_mismatch_unpatched"] == 0` (removing `.get(..., 0)` defaults).
- **P2-1 FIXED:** Regenerated `joint3d_sources.json` programmatically via SHA-256 (`joint3d_screen.py` exact digest `f5bb610e80b8615224e6f1ee6f6c922f814fab30723a3d030960a156d6864e71`) and pinned updated `doses_bundle.npz`, `cohort_lock.json`, and `Joint3DClosure.lean`.
- **P2-2 FIXED:** Updated `JOINT3D_PROTOCOL.md` to explicitly disclose `zero_parity_passed = false` on OLMo-2 (`full_b1_tail_lp_diff = 7.45e-03 > 1e-3`, while `B=60` self-parity is `0.00e+00`, and removed the unarchived `B=1` claim).
- **P2-3 FIXED:** Enforced `gpu_replay_equiv_ok` (`replay_equiv_max_err <= 1e-4` across all 4 `reassign_0..3` runs) inside `joint3d_analyze.py` `det_ok_m`.
- **P2-4 FIXED:** Updated `lean/Joint3DClosure.lean` doc header to match the exact 11 declared theorems (recompiled with `-DwarningAsError=true`, `0 sorry`, standard axioms only).
- **P2-5 FIXED:** Narrowed lexical-independence wording in `JOINT3D_PROTOCOL.md` to accurately distinguish continuation-clause verifier guarantees from the shared `"nitrogen or oxygen"` phrase in the chemistry positive instruction prompt, and explicitly noted the contrast-conditioned secondary diagnostic `B_test__u_cal_swap` inside `doses_bundle.npz`.

---

## Round 2 (R2) — Verification of Commit-2b (`dcb21a701a40916532e4d7e090841ec81140b841`)

### Story / Conceptual Verdict

The repairs passed verification. The study now reproduces the historical molecular similarity calculation exactly, and the analysis checks the actual unmodified baseline for inconsistencies.

The corrected inputs preserve the original molecule selection and leave the other experimental tracks untouched. The earlier screening failures remain recorded, and no held-out outcomes were examined.

The locked real-molecule evaluation can proceed without further changes.

### Technical Details & Receipts

**R2 verdict — `APPROVE FOR GPU RUN`**

**P0 — 0 · P1 — 0 · All seven R1 findings resolved**

- Base commit `da3e19adbeb79d185cc999fbe65e563c25c70519`
- Verified target `dcb21a701a40916532e4d7e090841ec81140b841`
- Foundation `36afff400ce929cda658c86b19389b1cd113ab7e`
- Read-only audit completed against the exact committed files. Clean Git status and `git diff --check` passed.

| Finding | Verdict | Independent verification |
|---|---|---|
| P1-1 Historical RBF | PASS | Restored `exp(-d²/sc)`. Historical live and swap vectors reproduced bit-exactly (`0.000e+00`). Regenerated sealed doses byte-for-byte in memory. |
| P1-2 Unpatched consistency | PASS | J2 and J3 read the actual unpatched counters. Synthetic mismatch and missing-counter checks behaved correctly. |
| P2-1 Source digests | PASS | All 11 manifest SHA-256 entries match committed and working-tree bytes. |
| P2-2 OLMo-2 disclosure | PASS | Receipt confirms `zero_parity_passed=false`, cross-width error `0.0074467659`, matched-width error `0`, and zero KV-cache mismatches. |
| P2-3 GPU replay enforcement | PASS | All four reassignment replays enter the deterministic gate. All 64 synthetic checks passed. |
| P2-4 Lean documentation | PASS | Undeclared uniqueness reference removed. Transported-eigenbasis equivariance accurately described. |
| P2-5 Prompt and diagnostic disclosure | PASS | Shared chemistry phrase explicitly disclosed. Primary doses remain invariant under contrast reassignment. Calibration-swap diagnostic excluded from gate adjudication. |

- Lean 4 (`experiments/molecular_3d_reconstructed/lean/Joint3DClosure.lean`, `-DwarningAsError=true`): exit code `0`, zero proof holes, all 11 `#print axioms` strictly `[propext, Classical.choice, Quot.sound]`.
- Pytest suite: **15/15 passed in 4.21 seconds**.
- **R2 closed: approved for locked MPS evaluation at `dcb21a70`.**
