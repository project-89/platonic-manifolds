# M2D-L19B Results Archive — Pure-Physics Ring-Spectral Zero-Halogen Geometry, Concrete Site-Neutral Calibration, & Fresh Confirmatory Broader-Scaffold Transfer

**Evidence tier:** `PRELIMINARY / EXPLORATORY` *(strictly fresh confirmatory `L19_BROADER_FRESH` panel + exploratory apples-to-apples 2×2 replay on archived `L18_BROADER`)*  
**Locked execution commit:** `eff3a9430851700db9b26ee78354a99f8cb93d6b` (`dirty: false`, `provenance_mode: exported_bundle_sha_verified`)  
**Overall Two-Tier Verdict:** **`TIER_2_FULL_MASTERY_BOTH`** (`T1_Qwen 9/9 PASS`, `T1_OLMo2 9/9 PASS`, `T2_Qwen 14/14 PASS`, `T2_OLMo2 14/14 PASS`; independent routing gates `R1_Qwen 3/4 FAIL`, `R2_OLMo2 2/4 FAIL`)

## Contents

- `RESULTS.md` — Narrative synthesis, complete `T1`/`T2`/`R1`/`R2` gate table on `L19_BROADER_FRESH`, ring-free `K_topo_count_glob` ablation, per-family (`methyl`, `methoxy`, `pyridyl`) & 2×2 molecular-vs-wording synergy breakdown, living-vs-static diagnostics, and parity receipts.
- `summary.json` — Deterministic offline analysis output (`SEED = 20261224`, `N_BOOT = 9999`, byte-identical across repeated runs of `experiments/molecular_2d_broader_scaffolds/analyze.py`).
- `bundle_lock.json` & `bundle_manifest.json` — Sealed pre-run bundle provenance, sealed code SHA-256 digests (`code_sha256`), `L19_BROADER_FRESH` verification stats (`900` pairs, `cross_family_unique: True`, `max_mass_error_da = 5.68e-14`; zero overlap against the `133,752` historical keys and `115,905` excluded scaffolds verified during preparation and independent audit), archived `L18_BROADER` cross-family secondary-motif counts (`cal=49/900`, `test=60/900`), and living CLR / static spectral settlement diagnostics.
- `raw/part_broader_scaffolds.npz` *(gitignored binary, retained in external archive custody)* & `raw/run_meta.json` — Complete raw scoring log-probability arrays (`float32`), verified exported-bundle runtime digests, exact `0.0` preflight parity logs, zero gamma clipping logs, and float32 per-`(molecule, token)` norm-matching diagnostics (`<= 4.77e-7`).
- `receipts.sha256` — SHA-256 verification sidecar covering all four tracked JSON files plus the gitignored raw binary `raw/part_broader_scaffolds.npz`.

## External Binary Custody & Offline Replay

Repository `.gitignore` excludes `*.npz` binaries, so a fresh Git checkout tracks 4 of the 5 receipted files while `raw/part_broader_scaffolds.npz` (`29 MB`) and the sealed molecular bundle `molecular_l19b.npz` (SHA-256 `0a37fff751ac8f4feafd507f9d6a37e955f5bcb6a0a343a35b13749987947dc8`) remain in external binary archive custody (and locally on disk when present).

Verify the 4 tracked receipts on any fresh Git clone:

```bash
(cd results/molecular_2d_broader_scaffolds && grep -v '\.npz$' receipts.sha256 | shasum -a 256 -c)
```

Verify all 5 receipts and perform bit-exact offline replay once `raw/part_broader_scaffolds.npz` and `molecular_l19b.npz` are retrieved from external binary custody:

```bash
(cd results/molecular_2d_broader_scaffolds && shasum -a 256 -c receipts.sha256)
python3 -B experiments/molecular_2d_broader_scaffolds/analyze.py \
  results/molecular_2d_broader_scaffolds/raw \
  <path/to/molecular_l19b.npz> \
  m2d_l19b_replay.json
diff -u results/molecular_2d_broader_scaffolds/summary.json m2d_l19b_replay.json
```
