# M2D-L18 Results Archive — Norm-Preserving Wording-Blind Frame Transport, Deconfounded Routing Factorial, Broader Zero-Halogen Scaffolds, & Free Generation

**Evidence tier:** `PRELIMINARY / EXPLORATORY`  
**Verdict:** **`4/8` preregistered gates PASS (`N1` PASS `13/13`, `N2` PASS `13/13`, `R1` PASS `4/4`, `R2` PASS `4/4`; `B1` FAIL `6/14`, `B2` FAIL `8/14`, `F1` FAIL `0/8`, `F2` FAIL `0/8`)**  
**Locked execution commit:** `c30af67665fe80eb818765059c863d70889beb73` (`dirty: false`)

## Contents

- `RESULTS.md` — Narrative synthesis, complete `N1`–`F2` preregistered gate table, exact norm- and coverage-matched routing factorial & pure colon-coverage breakdown, zero-halogen `L18_BROADER` (`methyl`, `methoxy`, `pyridyl`) analysis, free-generation failure diagnosis, and parity receipts.
- `summary.json` — Deterministic offline analysis output (`SEED = 20261222`, offsets `+1/+10/+11`, `N_BOOT = 9999`, byte-identical across repeated runs of `experiments/molecular_2d_wording_blind_v2/analyze.py`).
- `bundle_lock.json` & `bundle_manifest.json` — Sealed pre-run bundle provenance, pinned checkpoint SHA-256 digests, `L18_BROADER` verification stats (`2,700` anchors, `900` cal pairs, `900` test pairs; zero halogens, non-stereogenic attachment roots, unique target motif across positions `2, 3, 4`; zero overlap with `127,452` historical keys and `111,404` excluded scaffolds; spectral capital `5.564 -> 6.022`, `anchor_gram_rel_diff = 0.4110`).
- `raw/part_wording_blind_v2.npz` *(gitignored binary, retained in external archive custody)*, `raw/free_gen.json`, & `raw/run_meta.json` — Complete raw scoring log-probability arrays (`float32`), complete verbatim decoded free-generation strings and token IDs across all 3 prompts and arms, exact `0.0` preflight parity logs, and realized per-(molecule, token) float32 intervention norm-matching diagnostics (`<= 4.77e-7` before BF16 activation rounding).
- `receipts.sha256` — SHA-256 verification sidecar covering all five tracked JSON files plus the gitignored raw binary `raw/part_wording_blind_v2.npz`.

## External Binary Custody & Offline Replay

Repository `.gitignore` excludes `*.npz` binaries, so a fresh Git checkout tracks 5 of the 6 receipted files while `raw/part_wording_blind_v2.npz` (`49 MB`, SHA-256 `bba0699a4db1d2ee5b79535cd3cbde616eed658e2de2b3f2e8a761877e3a515f`) and the sealed bundle `molecular_l18.npz` (`19 MB`, SHA-256 `76b8b2bd0356ba9b176a56302cbab7432815db787593fd4c912e80e2a588784c`) remain in external binary archive custody (and locally on disk when present).

Verify the 5 tracked receipts on any fresh Git clone:

```bash
(cd results/molecular_2d_wording_blind_v2 && grep -v '\.npz$' receipts.sha256 | shasum -a 256 -c)
```

Verify all 6 receipts and perform bit-exact offline replay once `raw/part_wording_blind_v2.npz` and `molecular_l18.npz` are retrieved from external binary custody:

```bash
(cd results/molecular_2d_wording_blind_v2 && shasum -a 256 -c receipts.sha256)
python3 -B experiments/molecular_2d_wording_blind_v2/analyze.py \
  results/molecular_2d_wording_blind_v2/raw \
  <path/to/molecular_l18.npz> \
  m2d_l18_replay.json
diff -u results/molecular_2d_wording_blind_v2/summary.json m2d_l18_replay.json
```
