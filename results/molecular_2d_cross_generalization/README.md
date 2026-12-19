# M2D-L16 Results Archive — Fresh Unseen Panel & Cross-Family (`OLMo-2-7B`) Causal Steering

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Verdict:** **`6/6` preregistered gates PASS (`G1`, `G2`, `G3`, `G4`, `G5`, `G6`)**  
**Locked execution commit:** `42d702c414a33dcb5b18b803d02aa6790b27a3aa` (`dirty: false`)

## Contents

- `RESULTS.md` — Narrative synthesis, complete `G1`–`G6` gate table, Block 1 decay & `2 × 2` factorial, per-set `a1..b4` full-sentence breakdown across `Qwen2.5-7B` (`cut21`) and `OLMo-2-1124-7B` (`cut24`, `cut20`), and directly measured 2D inter-plane principal angles.
- `summary.json` — Deterministic offline analysis output (`SEED = 20261220`, `N_BOOT = 9999`, byte-identical across repeated runs of `experiments/molecular_2d_cross_generalization/analyze.py`).
- `fresh_pairs.json` — All 900 brand-new unseen disubstituted-benzene isomer pairs (`1,800` molecules, `100` per `{2-3, 2-4, 3-4} × {Br, Cl, F}` cell, `0/0` overlap with `125,652` historical keys and `78,068` Bemis–Murcko scaffolds across `M2D-L1..L9`).
- `bundle_lock.json` & `bundle_manifest.json` — Sealed pre-run bundle metadata, checkpoint SHA-256 pins (`Qwen/Qwen2.5-7B` & `allenai/OLMo-2-1124-7B`), and frozen-`L8` inductive embedding self-check receipts (`anchor_drift = 0.0`, `L9` topological max error `2.98e-08`, descriptor max error `7.91e-05`).
- `raw/part_cross_gen.npz` & `raw/run_meta.json` — Complete raw log-probability arrays from BF16 inference stored as `float32` (`192` finite arrays, exact `batch_size = 60`, `max_tile_copy_spread = 0.0`) and execution metadata.
- `receipts.sha256` — SHA-256 verification sidecar covering the six core data artifacts (`bundle_lock.json`, `bundle_manifest.json`, `fresh_pairs.json`, `raw/part_cross_gen.npz`, `raw/run_meta.json`, `summary.json`).

## Offline Replay

```bash
(cd results/molecular_2d_cross_generalization && shasum -a 256 -c receipts.sha256)
python3 -B experiments/molecular_2d_cross_generalization/analyze.py \
  results/molecular_2d_cross_generalization/raw \
  <path/to/molecular_l16.npz> \
  m2d_l16_replay.json
diff -u results/molecular_2d_cross_generalization/summary.json m2d_l16_replay.json
```
