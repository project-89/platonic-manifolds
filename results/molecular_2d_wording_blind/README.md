# M2D-L17 Results Archive — Wording-Blind Full-Sentence Steering & End-to-End Living-vs-Static Anchors

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Verdict:** **`1/6` preregistered gates PASS (`W4` PASS `13/13`; `W2` FAIL `12/13`, breadth only; `W1`, `W3`, `W5`, `W6` FAIL)**  
**Locked execution commit:** `aa4308d51da5c4d1cc8f2e185d5b40cb3b5d62c5` (`dirty: false`)

## Contents

- `RESULTS.md` — Narrative synthesis, complete `W1`–`W6` gate table, wording-blind arm & batch-60 oracle comparisons, per-set `a1..b4` breakdown, and directly measured `colon -> field` geometric alignment table across `Qwen/Qwen2.5-7B` and `allenai/OLMo-2-1124-7B`.
- `summary.json` — Deterministic offline analysis output (`SEED = 20261221`, `N_BOOT = 9999`, byte-identical across repeated runs of `experiments/molecular_2d_wording_blind/analyze.py`).
- `bundle_lock.json` & `bundle_manifest.json` — Sealed pre-run bundle metadata, checkpoint SHA-256 pins, 8 strictly disjoint generic calibration clauses (`0` 2-gram / `0` 3-gram overlap with `M2D-L9` prompts), and end-to-end static spectral `Z0` anchor diagnostics (`anchor_gram_rel_diff = 0.3773`, static spectral capital `6.832` vs. settled living spectral capital `7.246`).
- `raw/part_wording_blind.npz` & `raw/run_meta.json` — Complete raw log-probability arrays from BF16 inference stored as `float32` (`168` finite arrays, exact `batch_size = 60`, `max_tile_copy_spread = 0.0`) and execution metadata.
- `receipts.sha256` — SHA-256 verification sidecar covering the five core data artifacts (`bundle_lock.json`, `bundle_manifest.json`, `raw/part_wording_blind.npz`, `raw/run_meta.json`, `summary.json`).

## Offline Replay

```bash
(cd results/molecular_2d_wording_blind && shasum -a 256 -c receipts.sha256)
python3 -B experiments/molecular_2d_wording_blind/analyze.py \
  results/molecular_2d_wording_blind/raw \
  <path/to/molecular_l17.npz> \
  m2d_l17_replay.json
diff -u results/molecular_2d_wording_blind/summary.json m2d_l17_replay.json
```
