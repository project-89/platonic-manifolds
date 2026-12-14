# Track A (`v16`) Pre-Run Audit — R2 Verbatim (`codex / gpt-6.3-astra`, `reasoningEffort: high`)

- **Audit Round:** R2 (Bounded Verification Review — Final Pre-Run Round)
- **Referee Model:** `codex / gpt-6.3-astra` (`reasoningEffort: high`)
- **Date (UTC):** 2026-12-14
- **Dry-Run Receipt Audited:** `experiments/active_geometric_reader_v16/receipts/active_geometric_reader_v16_dry_run_20261214T084438Z_9d5d127eeb91.json` (`sha256: 3fe15bb66627d4d80bb0bc0b573bee396290cc1079c175875bb649275f9531d6`)
- **Path-Hygiene Note:** Local workstation path prefixes in Markdown links were normalized to repository-relative paths to maintain zero local-path leaks; all technical findings, tables, metrics, and dispositions below are verbatim.

---

## Story Emerging from the Data

**R2 disposition — GO for Commit #1 lock and subsequent `--confirmatory` execution from a clean HEAD.**

The reader now distinguishes sensory information from permission to retrieve. The static control can still carry recognizable information, but its closed `Mgate` prevents selection. The physical-history permutation controls now test temporal order independently for active and hybrid retrieval. All eight R1 findings are resolved.

**Epistemic tier — PRELIMINARY / EXPLORATORY.**

## R2 verification

**0 P0 · 0 P1 · 0 outstanding R1 P2**

| R1 finding | Disposition | Verification |
|---|---|---|
| P1-1 — `Mgate` selectivity | **CLOSED** | Configuration controls retrieval. Clean prose static ungated retrieval scored 4/8, while gated retrieval abstained 8/8. All six Family C cold/OOV/static cases abstained with `MGATE_CLOSED`. |
| P1-2 — Causal probe banks | **CLOSED** | Custom banks require explicit precommitment and full rank for prior eligibility. Both `[q,-q]` banks and both post-onset cue branches were independently rejected. Pre-onset features and masks were bit-exact across branches. |
| P1-3 — Noise cancellation | **CLOSED** | One advancing RNG per read. On world `860300`, default σ = 0.001 changed recovered coordinates by up to `0.32008244`, exactly matching an explicit seed-zero generator. |
| P1-4 — Permutation controls | **CLOSED** | Physical token shuffling preserves unigram multisets, lengths and bridges. H1/H4 use matched active controls and H3 uses the matched hybrid control. Label derangement remains diagnostic. |
| P1-5 — Passive abstention | **CLOSED** | Reproduced the original 11/24-valid-site case. The exported packet now abstains with `INSUFFICIENT_VALID_SITES`. |
| P2-1 — Dry Holm reporting | **CLOSED** | All 17 skipped checks and H1–H5 report `NOT_EVALUATED`. |
| P2-2 — Continuity and recomputation | **CLOSED** | Both continuity bound-satisfaction flags are required. Family C summaries are recomputed from per-world rows. |
| P2-3 — Calibration and costs | **CLOSED** | Family C uses the clean prototype norm and corresponding history, with maximum norm discrepancy `5.55×10⁻¹⁷`. A/B median calibration and conservative cached-step charging are documented. |

## Reproduction and custody

- **8/8 tests passed** normally and **8/8 under `python3 -O`**.
- All six dry worlds, summaries and statistical contrasts reproduced bit-exactly in both modes, excluding elapsed time.
- Receipt sidecar, all five source hashes and bundle digest verified.
- All 535 eligible anchor-stability pairs satisfied the bound with zero maximum violation.

| Receipt | SHA-256 |
|---|---|
| [Post-R1 dry run](experiments/active_geometric_reader_v16/receipts/active_geometric_reader_v16_dry_run_20261214T084438Z_9d5d127eeb91.json) | `3fe15bb66627d4d80bb0bc0b573bee396290cc1079c175875bb649275f9531d6` |
| Pre-run bundle | `9d5d127eeb91906aa9ed6e53c4e7f3efe37f4128a5f03fef546d84f2b0fadf6a` |

**Non-blocking observations.** The [H6 driver](experiments/active_geometric_reader_v16/exp_active_geometric_reader_v16.py) explicitly submits only the familiar post-onset branch to the rejection guard. Independent R2 execution verified rejection on both branches. H4 evaluates gate selectivity on clean observations, while noisy matched-unigram active accuracy remains an honest negative at **4/8**, below the registered 70% threshold. Noisy living `Mgate` opening was also zero in these dry worlds.

**Final recommendation — GO.** Lock the reviewed bundle, verify clean Git HEAD, and proceed under the existing preregistration without further pre-run review or retuning.

Read-only audit completed. No files edited, no confirmatory execution, and no Lean rebuild performed.
