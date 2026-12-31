# M3D-27 (`joint3d01`) — Post-Run Independent Scientific Audit (Verbatim Normalized Record)

- **Reviewer:** `codex / gpt-6.3-astra` (`reasoningEffort: "xhigh"`), read-only post-run audit of execution lock `dcb21a701a40916532e4d7e090841ec81140b841` and immutable raw results.
- **Normalization note:** Absolute workstation path prefixes replaced with repo-relative paths; zero edits to analytical content.

---

## Story Emerging from the Data

The study asked whether molecular geometry could reliably guide language, and whether an adaptive physical system could improve that communication as its task changed.

The result is mixed, and the independent audit confirms it. The strongest finding is that the established calibration reliably communicates molecular arrangement on unfamiliar molecules. Exchanging the molecular inputs also exchanged the answers, providing especially convincing evidence that the molecular information matters.

The broader communication experiment remained unreliable across models. The adaptive system genuinely reorganized itself, but that reorganization did not consistently improve predictions or downstream answers. The evidence supports the adaptation mechanism while leaving its functional advantage unresolved.

The next step is to investigate what prevents the improved physical predictions from translating into better answers, while preserving the successful replication and all negative results.

## Technical Details & Receipts

**Post-run scientific audit verdict — PASS**

**P0 — 0 · P1 — 0 · P2 — reporting corrections below**

The locked evaluation, raw outputs, independent calculations and confirmatory decisions agree. No rerun or change to the preregistered analysis is warranted.

### 1. Custody and reproducibility

| Verification | Result |
|---|---|
| Execution lock | `dcb21a701a40916532e4d7e090841ec81140b841` |
| `results/molecular_3d_reconstructed/joint3d01/receipts.sha256` | 10/10 PASS |
| Source and sealed-input pins | 11/11 PASS |
| GPU metadata input and output digests | 6/6 PASS |
| Screen and execution model revisions, cuts and prompt inventory | PASS |
| Historical L16 scaffold overlap | 0/900 |
| Absolute workstation paths in audited artifacts | 0 |
| Deterministic analyzer replay | PASS |

```text
[VERIFY PASS] Exact bit-identical recomputation of summary.json confirmed!
```

- GPU metadata SHA-256 `934ad5213403c9eb8842266259504e4a76dd09f37111e0e0007c8e9e58511b2f`
- Summary SHA-256 `8fb725a489e82af88973ed1987b7f6f370fcfa12838c85d5e9d79882c8988888`

### 2. Independent confirmatory recomputation

I independently reconstructed the component scores, statistical tests, permutations, adaptive trajectories and Holm correction using in-memory calculations separate from the production analyzer.

| Gate | Raw p | Holm-4 p | Verified verdict |
|---|---:|---:|---|
| J1 | 1.0000 | 1.0000 | FAIL |
| J2 | 0.0001 | 0.0004 | **PASS** |
| J3 | 1.0000 | 1.0000 | FAIL_UNQUALIFIED |
| J4 | 1.0000 | 1.0000 | FAIL |

**J1 — All primary and secondary family metrics reproduced.**

| Recipient | Family | Joint8 | Both correct | Polarity | Chemistry | Stereo |
|---|---|---:|---:|---:|---:|---:|
| OLMo-2 | A | .8151 | .7760 | .8151 | 1.0000 | 1.0000 |
| OLMo-2 | B | .8281 | .7656 | .8281 | 1.0000 | 1.0000 |
| Qwen | A | .4609 | .1667 | .7552 | 1.0000 | .6224 |
| Qwen | B | .2292 | .0312 | .4323 | .5885 | .8854 |

All four surgical matrices, counterfactual accuracies and continuous score-shift matrices match. All eight GPU reassignment replays reproduce exactly, with maximum error `0`. Both permutation tests yield `0.0001`. OLMo-2 polarity yields `p = 0.313759186884366`.

**J2 — Exact replication confirmed.**

- Correct molecules `355/360`, correct pairs `175/180`.
- Class recalls `117/120`, `120/120`, `118/120`.
- Literal exchange `3/360` correct against original labels and `175/180` reversed pairs correct. Every exchanged token sequence exactly matches its original partner.
- Untared controls `121/360` and `234/360`. Tare-only `120/360`.
- All eleven constituent p-values reproduced. Permutation null mean `0.5484406774`.
- All three recorded mismatch counters equal zero.

Both primary and conventional diagnostic dose arrays independently regenerated bit-exactly from sealed features. The GPU driver retains aggregate mismatch counters, so the underlying reversal and constant-tile token streams cannot be independently reconstructed from the saved receipts.

**J3 — Qualification failure confirmed.** Qwen emitted zero `meta` answers across every saved arm. The affine screen contains `0/289` meta grid points. All reported arm metrics match.

**J4 — Mechanism passes, functional advantage fails.** Independent integration reproduced all 24 mechanism checks and all 27 held-out prediction arrays, with maximum numerical discrepancy `2.08e-13`.

All six-decimal MSEs, retention measurements, bootstrap intervals and component comparisons match.

| Comparator | Phase 1 wins/losses | Phase 2 | Phase 3 |
|---|---:|---:|---:|
| Previous frozen | 49/47 | 87/9 | 40/56 |
| Static uniform | 49/47 | 84/12 | 68/28 |
| KTA static | 45/51 | 53/43 | 40/56 |
| Shuffled CLR | 55/41 | 82/14 | 45/51 |

Downstream comparisons reproduce OLMo-2 `2/0/94` against both mandatory controls and Qwen `5/3/88` and `6/3/87`. The compound speech endpoint is `p = 0.36328125`.

### 3. Reporting corrections applied before Commit-3

All six non-blocking P2 reporting recommendations from Astra were applied to `experiments/molecular_3d_reconstructed/JOINT3D_RESULTS.md` prior to Commit-3:
1. Replaced causal saturation/inertia phrasing with observed limited downstream shifts, framing Phase-2 carryover and margin saturation strictly as candidate hypotheses.
2. Explicitly separated `J2` live-vs-exchange exact3 `p = 5.22e-54` from reversed-pair threshold `p = 1.12e-15`.
3. Reported combined (`OLMo-2 +0.6094..+0.8125`, `Qwen +0.2500..+0.3906`) and primary-only (`OLMo-2 +0.5938..+0.8125`, `Qwen +0.1562..+0.5625`) clause-order ranges separately.
4. Scoped `OLMo-2` 5/5 deterministic checks to `fam_a` (disclosing `fam_b` stereo-to-polarity flip `0.1589`) and framed GPU replay as zero observed interference across the tested reassignments.
5. Used `≈` for rounded maximum replay p-values, explicitly labeled living-arm win/loss counts, and noted that negative mean improvement forces gate `p = 1.0`.
6. Preserved `OLMo-2` cross-width preflight disclosure (`zero_parity_passed = false`, `0.0074467659`) alongside matched-width `0.00e+00` self-parity and identified `J4c` explicitly as forced-choice steering-induced preference.

**Disposition — Approved for Commit-3.**
