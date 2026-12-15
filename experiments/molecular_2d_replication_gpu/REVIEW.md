# M2D-I5 · Independent scientific checks

## R1 cohort

**Story Emerging from the Data · PRELIMINARY / EXPLORATORY · R1 PASS, 0 P0 / 0 P1.** The proposed I5 triples test fresh molecular identities under matched Qwen lengths and recorded ChEMBL labels. I rebuilt the preview exactly from all 17 pinned pages and historical inputs, with no decoder outcomes entering selection. All 903 names, answer token sequences, connectivity keys and structural groups are distinct, with zero identity matches to 109,196 historical keys including the 100,000 anchors. The 274 primary triples span 100 recorded USAN stem labels, and the 27 supporting triples span 16 three-character ATC groups.

**Scope note.** Maximum ECFP4 Tanimoto was 0.39806 within I5 and 0.39759 against 1,618 historical named rows including the 768 references. No nonempty two-or-more-ring Murcko scaffold crossed either boundary. Anchor exclusion is by identity only. Of 903 compounds, 536 have an anchor at similarity ≥0.40, and 165 share a qualifying scaffold with an anchor. Some names also occur incidentally in older prose. No corresponding pathway to fitted name labels or outcome leakage was evident. Describe the primary matching as equality of the ChEMBL `usan_stem` field, which can contain composite labels, and limit structural novelty claims to the named comparison set.

Preview SHA-256 `4c0cfaa0027d72d908a0c0d6582245199d01dc3e7822672863583543de3a50d5`. No further panel review needed.

## R1 assay

### Story Emerging from the Data

**PRELIMINARY / EXPLORATORY · M2D-I5 independent pre-run R1.** The assay cleanly separates molecular predictions from the held-out names used to judge them. The 7B direct comparison can test the contribution of adaptive coupling. At 14B the comparison with fixed edges changes the projection route too, so a win could come entirely from the bridge. The separate Gaussian and direct-live comparisons do test whether the chosen atlas helps on live inputs.

**0 P0, 1 P1.** `stats.py:49` and `PROTOCOL.md` decision rules label a two-leg live→ZeroNN win over direct fixed and ECFP4 as living-specific. This gate can pass even if fixed inputs would work equally well through ZeroNN. Rename it to indicate combined-route superiority over direct baselines and explicitly limit the living-specific claim to 7B. This preserves all 12 tests and requires no new GPU arm.

**Checks passed.** Single-threaded I4 replay reproduced 13 pilot tables exactly and preserved all 22 molecular arms under held-out name/state reversal. All 903 answer sequences matched their prompt slots. Four distinct training derangements, cross-triple donor assignments within strata, and the eight Gaussian bridges checked out. Independent calculations reproduced the cyclic wrong-donor identity with ties, cluster SEs and Holm adjustment. All three stats tests passed. No fresh recipient outcomes were computed.

**P2.** Inference is approximate and conditional on the fixed controls. The two largest stem fields supply 60 of 274 triples, and some multi-stem fields overlap individual labels. Describe clustering as by exact USAN field and avoid interpreting 100 fields as independent biological families. Default threaded BLAS changed pilot coordinates by up to \(9.1\times10^{-14}\). Use I4’s single-thread settings for exact replay.

## R2 assay fix

**Story Emerging from the Data — M2D-I5 R2 PASS, 0 P0 / 0 P1.** The revised protocol limits living-specific attribution to 7B. At 14B, `combined_beats_direct_baselines_14` accurately describes what the comparison measures. The code and tests agree, and all three focused tests passed. The sole R1 finding is closed.
