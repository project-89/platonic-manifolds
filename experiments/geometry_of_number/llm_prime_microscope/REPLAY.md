# Experiment R-J2 Deterministic Replay Guide

## 1. Verify Lean 4 Formal Proofs (`-B` and `-B -O`)

```bash
python3 -B experiments/geometry_of_number/llm_prime_microscope_proof/check.py
python3 -B -O experiments/geometry_of_number/llm_prime_microscope_proof/check.py
```

## 2. Run Offline Unit & Physics Regression Tests (`-B -O`)

```bash
python3 -B -O -m unittest discover -s experiments/geometry_of_number/llm_prime_microscope -p 'test_*.py'
```

## 3. Extract Sealed Confirmatory Hidden States (`201..999`, Zero-Padding Exact Batching)

All four models are pinned to exact HuggingFace snapshot revisions in `extract.py` (`CONFIRMATORY_MODELS`) and exhaustively checked for 100% tokenizer-class conformance on `201..999`:

```bash
uv run --with torch --with transformers --with accelerate python3 -u -B \
  experiments/geometry_of_number/llm_prime_microscope/extract.py \
  --device mps --local-only --hf-cache "$HF_HOME" --out-dir "$RJ2_ACT_CACHE"
```

## 4. Run Confirmatory Production (Clean `PIN` Commit Only)

```bash
python3 -u -B experiments/geometry_of_number/llm_prime_microscope/run.py \
  --mode production --act-cache "$RJ2_ACT_CACHE"
```

## 5. Run Bit-Exact Deterministic Replay (`-B -O`, Clean `ARCHIVE` or Descendant)

Bit-exact replay verifies all `6/6` deterministic artifacts (`raw_results.json`, `verdict.json`, `summary.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`) conditioned on the four SHA-256-verified `.npz` activation archives (`model_npz_sha256`), pinned model revisions, and scientific Python/NumPy/SciPy environment recorded in `manifest.json` (wall-clock extraction timestamps are excluded from deterministic `manifest.json`):

```bash
python3 -u -B -O experiments/geometry_of_number/llm_prime_microscope/run.py \
  --mode replay --act-cache "$RJ2_ACT_CACHE"
(cd results/geometry_of_number/llm_prime_microscope && shasum -a 256 -c receipts.sha256)
```
