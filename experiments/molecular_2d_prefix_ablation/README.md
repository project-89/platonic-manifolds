# M2D-L15 — Prefix-Length & Persistent-Stream Causal Steering Ablation

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Verdict:** **4/6 preregistered gates PASS (`P1`, `P2`, `P3`, `P5`), 2/6 FAIL (`P4`, `P6`)**

## Quick Summary

- **Why `M2D-L14` Format B failed:** Single-token molecular steering at `cut21` (`Qwen/Qwen2.5-7B` BF16, batch-matched `bs = 60`, `LAM_DIFF = 0.05`) exhibits **sharp attenuation toward chance after one intervening token** (`K = 0: 79.11%` -> `K = 1: 51.37% [50.19, 52.57]` -> `K = 10: 47.20%`, Spearman `rho = -0.90`, `P1` & `P2` PASS), reproduced identically when holding the `K = 0` vector fixed (`79.11% -> 52.94% [51.78, 54.15] -> 50.55%`), combined with failure of cross-position transfer (`cal K = 10` at `K = 0`: `51.17%`, oracle `50.0%`; candidate explanation: token-role subspace rotation/scaling).
- **Persistent stream steering (`h[:, patch_pos:, :] += Delta_h`):** Rescued `K = 10` on the shared-frame panel (`47.20% -> 62.93%` ind / `71.93%` ass, `P3` PASS, though `d_prim` reversed to `40.33%` while `d_alt` reached `70.94%` and `d_num` reached `77.50%`; `K = 0` stream reached `88.17% / 94.74%`), but fell short wording-blind on heterogeneous full-sentence `Format B` (`51.76% -> 53.30%`, `P4` FAIL; matched text-only oracle `50.00%`).
- **Branch placement + position-matched recalibration rescues locked `M2D-L9` (`a1..b4`):** Moving `patch_pos` to each `M2D-L9` set's exact three-way longest common opening stem and recalibrating there — changing zero characters of `a1..b4` — lifted `cut21` topological steering to **`70.94%` ind / `81.19%` ass** (`swap 31.13% / 22.18%`, matching the batch-60 text-only oracle `70.83% / 75.00%`), with a **`+18.72 pp`** gain on the strictly matched `full_mean_lp` window and **6/8 sets** clearing `ind > 55%` & `swap < 45%` (`P5` PASS, 13/13 checks; passing: `b3 = 94.7%`, `a1 = 86.4%`, `b2 = 79.2%`, `b1 = 70.7%`, `a3 = 69.4%`, `b4 = 62.2%`; misses: `a2 = 53.7%` with `K = 2` residual `" share a"` on `2-3`, `a4 = 51.1%` with `3-4` reversal; `familiar = 95.1%`).
- **Honest boundaries:** Historical `cut14` failed (`P6`: `53.04%` / `53.25%`), `topo_static_full` matched `topo_live` descriptively across all passing gates (`79.69%`, `62.61%`, `70.46%`; both share frozen `L8` anchors while calibration-partner and evaluation-query rows differ), and all runs reuse the locked 900-pair `L9` panel.

## Files & Reproduction

- [PROTOCOL.md](PROTOCOL.md) — Preregistered design, tokenization contract, and 6 decision gates (`P1–P6`).
- [RESULTS.md](RESULTS.md) — Full tables, `2 × 2` factorial, per-set `a1..b4` breakdown, and SHA-256 receipts.
- [prepare.py](prepare.py) — Deterministic bundle sealer from sealed `M2D-L14` `molecular.npz`.
- [run_gpu.py](run_gpu.py) — Exact `0.0`-parity BF16 GPU runner (single-token + persistent-stream, batch-60 matched baselines/oracles).
- [analyze.py](analyze.py) — Offline deterministic analyzer (9,999 stratified whole-pair bootstrap draws, `SEED = 20261219`).
- [test_m2d_l15.py](test_m2d_l15.py) — 7 CPU + end-to-end mock PyTorch unit tests.
- [summary.json](../../results/molecular_2d_prefix_ablation/summary.json) & [receipts.sha256](../../results/molecular_2d_prefix_ablation/receipts.sha256) — Archived results and checksums.

```bash
# Offline deterministic replay (raw/part_prefix_ablation.npz is .gitignored and archived externally
# alongside the sealed molecular.npz binary; raw/run_meta.json is tracked in git and pinned in receipts.sha256):
python3 experiments/molecular_2d_prefix_ablation/analyze.py \
  results/molecular_2d_prefix_ablation/raw \
  <path-to-sealed-molecular.npz> \
  /tmp/m2d_l15_replay.json
cmp -s results/molecular_2d_prefix_ablation/summary.json /tmp/m2d_l15_replay.json
```
