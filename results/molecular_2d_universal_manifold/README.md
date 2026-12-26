# M2D-L21 Results Archive — One 50,000-Molecule Universal ZeroNN Manifold

- **Study ID:** `M2D-L21` (`molecular_2d_universal_manifold`)
- **Evidence Tier:** `PRELIMINARY / EXPLORATORY`
- **Sealed Bundle Lock Commit:** `d9a0c1be3455ea7c262fe2ac7e44187beab63c28` (`dirty: false`, Astra R2 `CLEAR TO LOCK`)
- **GPU Execution Provenance (Exported-Bundle Mode):**
  - `olmo7` (`allenai/OLMo-2-1124-7B-Instruct`, `cut24`): executed from `d9a0c1be3455ea7c262fe2ac7e44187beab63c28` (runner SHA-256 `be9d3375d315a08e04540866ab357c78fadda28608715289bd1e799cf0d95fa1`, `max_norm_err = 7.90e-9`, passed original `<= 2%` FG preflight).
  - `qwen7` (`Qwen/Qwen2.5-7B-Instruct`, `cut21`): executed from `80774ee7237130e0d53e254a1b119535617a79a9` (runner SHA-256 `aff5072d4371dc993d0f7f8c15aa8648b1b0a4dfdae66adff0b571e0dcb335fa`; `meta_qwen7.json` records bundle lock commit `d9a0c1be` and inherits bundle `dirty: false`; `max_norm_err = 1.66e-8`, GPU-native batch displacement matching NumPy to `<= 1.014e-6`, exact `0.0` tail-vs-full error; surgical FG `B3_fg*` ran under the L20-inspired amended preflight after `42/480 = 8.75%` cached-vs-uncached token diffs at `step1_err = 0.50 == unhooked 0.50 <= 1.25`) against the **exact byte-identical sealed bundle** (`bundle_manifest.json`).

## Files

- [`RESULTS.md`](RESULTS.md) — Plain-English story, complete dual-model tables, factorized living-vs-static results (`PARITY` = no resolved difference), and honest negative/partial diagnostics.
- [`AUDIT_ASTRA.md`](AUDIT_ASTRA.md) — Independent cold-start post-run audit by Astra (`gpt-6.3-astra`: `0 P0`, all 76 FC arrays, 6,720 transcripts, 13/13 archive receipts, and byte-for-byte analyzer replay verified PASS; all P1/P2 reporting & amendment disclosures incorporated).
- [`summary.json`](summary.json) — Complete deterministic offline recomputation from `raw/fc_*.npz` and `raw/fg_*.json` (`N_BOOT = 9999`, seed `20261226`).
- [`bundle_lock.json`](bundle_lock.json) / [`bundle_manifest.json`](bundle_manifest.json) — Sealed 50,000-anchor bundle provenance, calibration-only 5-fold CV, 512-mode Rayleigh residuals, and SHA-256 digests.
- [`flagship_50k_frames.json`](flagship_50k_frames.json) — 12-frame random-init 50,000-molecule settling trajectory (`D = 32`, stratified `2,400`-dot viewport + unseen broad and identical-formula twin drops; visualization only).
- [`raw/`](raw/) — Immutable raw GPU arrays (`fc_olmo7.npz`, `fc_qwen7.npz`), raw greedy option-naming direct-generation transcripts (`fg_olmo7.json`, `fg_qwen7.json`), per-model metadata (`meta_olmo7.json`, `meta_qwen7.json`), and merged [`raw/run_meta.json`](raw/run_meta.json).
- [`receipts.sha256`](receipts.sha256) — SHA-256 manifest of archived results and raw GPU artifacts.

## Offline Reproduction

```bash
uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
  --with rdkit==2025.9.1 --with pyarrow==19.0.1 \
  python -B experiments/molecular_2d_universal_manifold/analyze.py \
    <sealed_bundle_dir> results/molecular_2d_universal_manifold/raw \
    results/molecular_2d_universal_manifold/summary.json --models olmo7 qwen7
```
