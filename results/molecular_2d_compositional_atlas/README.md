# `results/molecular_2d_compositional_atlas/` — M2D-L20 Archive (7B Pair)

Locked archival receipts for `M2D-L20` (**Compositional Multi-Axis Molecular Atlas**, `OLMo-2-1124-7B-Instruct` & `Qwen2.5-7B-Instruct`) executed cleanly from locked commit `329e1c7e4f3a38c86b2eb22e22da94f83ee6f92e` on an NVIDIA L4 cloud GPU (`execution_dirty: false`). The matched `13B/14B` pair is locked at the same commit and will be archived alongside once executed.

## Contents

- `RESULTS.md` — Audit-verified results summary (incorporating all P0/P1 findings from `AUDIT_ASTRA.md`: baseline-subtracted vs. raw forced-choice rankings, individual choice-flip rates and per-stratum decomposition, `fg_comp_open` parser artifacts, template polarity inversions, and Block 0 `G_CLR` failure).
- `AUDIT_ASTRA.md` — Verbatim independent post-run audit report by Astra (`gpt-6.3-astra`).
- `summary.json` — Confirmatory `analyze.py` output (`SHA-256: a9c4d2037621e65d3a2e4eccb851f92e0eae1423237164ec3893af9482289848`, byte-identical across independent confirmatory replays).
- `bundle_lock.json` & `bundle_manifest.json` — Pre-run cohort lock, 5-fold molecular CV & cross-talk tables, and SHA-256 pre-run provenance digests (`300` fresh cal pairs, `300` fresh test pairs, `0` overlap with `135,552` historical keys / `116,804` scaffolds).
- `raw/free_gen.json` — Full verbatim greedy free-generation transcripts (`8,736` decoded outputs across `fg_comp_direct` and `fg_comp_open` for both models; tracked in git).
- `raw/run_meta.json` — Exact execution metadata, pinned Hugging Face revisions, norm-match maxima (`1.627e-7` Qwen, `1.192e-7` OLMo-2), and parity check counts.
- `raw/part_compositional.npz` — Raw `(4, 600, 12)` forced-choice mean-token log-probability tensors across all 20 arms for both 7B models (local raw score array; verified by `receipts.sha256` and `papers/drafts/molecular_geometry/reproduce.py`).
- `receipts.sha256` — SHA-256 integrity manifest covering all 6 archival receipts (`shasum -a 256 -c receipts.sha256`).

## Verification

```bash
cd results/molecular_2d_compositional_atlas
shasum -a 256 -c receipts.sha256
```

Formal Lean 4 invariants live in `experiments/molecular_2d_compositional_atlas/lean/` (`6/6` theorems verified, `0 sorry`).
