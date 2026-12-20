# M2D-L19A Results Archive — Instruction-Tuned Wording-Blind Closed-Loop Free Generation

**Evidence tier:** `PRELIMINARY / EXPLORATORY` *(reuses archived `L16_FRESH` for apples-to-apples base-vs-Instruct comparison against `M2D-L18`)*  
**Locked execution commit:** `3fd6a60dab68c549dab509a8320289dc1e118c07` (`dirty: false`)  
**Two-Tier Verdict (`6` gates at primary $\alpha = 0.75$):**
- **Tier 1 (`CAUSAL SIGNAL CONFIRMED`): `4/6` PASS** (`FG1`, `FG3`, `FC1`, `FC2`)
- **Tier 2 (`FULL MASTERY CLEARED`): `1/6` PASS** (`FC1` `12/12`; `FC2` `11/12`, `4/8` breadth)
- **`NO_SIGNAL` at primary $\alpha = 0.75$:** `FG2`, `FG4` *(non-gating `alpha = 1.0` sensitivity diagnostics improved observed scores across both models — `Qwen gen_term_direct 75.00% / 66.67%`, `OLMo-2 gen_term_direct 72.78% / 63.33%`, `OLMo-2 gen_spatial_open 58.61%` — suggesting a greedy decoding-threshold effect on direct completion while `FG2` remains partly confounded by locked-parser coverage)*

## Contents

- `RESULTS.md` — Narrative synthesis, complete `FG1`–`FG4` & `FC1`–`FC2` two-tier gate table, non-gating `alpha = 1.0` sensitivity & per-isomer breakdown, and CUDA BF16 KV-cache parity receipts.
- `summary.json` — Deterministic offline analysis output (`SEED = 20261223`, `N_BOOT = 9999`, byte-identical across repeated runs of `experiments/molecular_2d_free_gen/analyze.py`).
- `bundle_lock.json` & `bundle_manifest.json` — Sealed pre-run bundle provenance, pinned HuggingFace Instruct checkpoint file SHA-256 digests (`Qwen/Qwen2.5-7B-Instruct` `a09a35458c702b33eeacc393d103063234e8bc28`; `allenai/OLMo-2-1124-7B-Instruct` `470b1fba1ae01581f270116362ee4aa1b97f4c84`), and verified `L16_FRESH` source seals.
- `raw/part_m2d_l19a.npz` *(gitignored binary, retained in external archive custody)*, `raw/free_gen.json`, & `raw/run_meta.json` — Complete raw forced-choice log-probability arrays (`float32`), verbatim decoded closed-loop free-generation strings and token IDs across both prompts and depths, and exact `0.0` layer + CUDA BF16 KV-cached parity logs.
- `receipts.sha256` — SHA-256 verification sidecar covering all five tracked JSON files plus the gitignored raw binary `raw/part_m2d_l19a.npz`.

## External Binary Custody & Offline Replay

Repository `.gitignore` excludes `*.npz` binaries, so a fresh Git checkout tracks 5 of the 6 receipted files while `raw/part_m2d_l19a.npz` (`13 MB`) and the sealed bundle `molecular_l19a.npz` (`14 MB`, SHA-256 `6cf226dc40a555a625ea1b683d88c759e1debfbfbc4f0a58c70318c11daa263f`) remain in external binary archive custody (and locally on disk when present).

Verify the 5 tracked receipts on any fresh Git clone:

```bash
(cd results/molecular_2d_free_gen && grep -v '\.npz$' receipts.sha256 | shasum -a 256 -c)
```

Verify all 6 receipts and perform bit-exact offline replay once `raw/part_m2d_l19a.npz` and `molecular_l19a.npz` are retrieved from external binary custody:

```bash
(cd results/molecular_2d_free_gen && shasum -a 256 -c receipts.sha256)
python3 -B experiments/molecular_2d_free_gen/analyze.py \
  results/molecular_2d_free_gen/raw \
  <path/to/molecular_l19a.npz> \
  m2d_l19a_replay.json
diff -u results/molecular_2d_free_gen/summary.json m2d_l19a_replay.json
```
