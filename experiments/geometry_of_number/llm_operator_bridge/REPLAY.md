# Experiment R-J3 Replay & Verification Guide

All commands run cleanly under Python `-B` and `-B -O` with single-threaded BLAS pinned inside `run.py`.

## 1. Verify Offline Unit Tests & Lean 4 Proof Packet

```bash
python3 -B -m unittest experiments/geometry_of_number/llm_operator_bridge/test_llm_operator_bridge.py
python3 -B -O -m unittest experiments/geometry_of_number/llm_operator_bridge/test_llm_operator_bridge.py
python3 -B experiments/geometry_of_number/llm_operator_bridge_proof/check.py --foundation ../wt-foundation-faithful-capital
python3 -B -O experiments/geometry_of_number/llm_operator_bridge_proof/check.py --foundation ../wt-foundation-faithful-capital
```

## 2. Extract the 2 Unseen Replication Models & Build Unified 6-Model Cache (`201..999`)

Verifies the 4 locked R-J2 `.npz` archives against their exact `ARCHIVE` SHA-256 digests and extracts pinned `tiiuae/Falcon3-7B-Base` (`bf3d7ed586cb22a921520e2d681a9d3d7642cde8`) and `unsloth/gemma-2-9b` (`9145841c83add11c48155cd7bb87d8656703f997`) strictly in `eval()` / `torch.no_grad()` zero-padding mode:

```bash
uv run --no-project --with torch --with transformers --with accelerate --with sentencepiece --with protobuf \
  python3 -B -m experiments.geometry_of_number.llm_operator_bridge.extract_extra \
  --device mps --local-only --hf-cache "$HF_HOME" \
  --rj2-dir "$RJ2_CONFIRM_DIR" --out-dir "$RJ3_CONFIRM_DIR"
```

## 3. Confirmatory Production Run (Requires Clean Locked `PIN` Commit)

```bash
python3 -B experiments/geometry_of_number/llm_operator_bridge/run.py \
  --mode production --cache-dir "$RJ3_CONFIRM_DIR" --foundation ../wt-foundation-faithful-capital
```

Verify archive receipts:

```bash
(cd results/geometry_of_number/llm_operator_bridge && shasum -a 256 -c receipts.sha256)
```

## 4. Bit-Exact Deterministic Replay Verification (`-B -O`)

Recomputes all 4 gates from scratch into a temporary directory and checks byte-for-byte equality across all 6 archived files (`raw_results.json`, `summary.json`, `verdict.json`, `raw_arrays.npz`, `manifest.json`, `receipts.sha256`):

```bash
python3 -B -O experiments/geometry_of_number/llm_operator_bridge/run.py \
  --mode replay --cache-dir "$RJ3_CONFIRM_DIR" --foundation ../wt-foundation-faithful-capital
```
