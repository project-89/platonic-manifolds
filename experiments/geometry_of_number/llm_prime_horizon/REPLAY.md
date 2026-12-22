# Experiment R-J4 Reproduction & Bit-Exact Replay Guide (`REPLAY.md`)

All commands run from the `platonic-manifolds` repository root (with sibling clean Foundation worktree `../wt-foundation-faithful-capital` pinned to `18f6765b378fb3f6eda61cf53f9e10a4984bac7b`).

## 1. Verify Formal Lean 4 Proof Packet & Offline Unit Tests

```bash
python3 -B experiments/geometry_of_number/llm_prime_horizon_proof/check.py --foundation ../wt-foundation-faithful-capital
python3 -B -O experiments/geometry_of_number/llm_prime_horizon_proof/check.py --foundation ../wt-foundation-faithful-capital
python3 -B -m unittest experiments/geometry_of_number/llm_prime_horizon/test_llm_prime_horizon.py
python3 -B -O -m unittest experiments/geometry_of_number/llm_prime_horizon/test_llm_prime_horizon.py
```

## 2. Deterministic Zero-Padding Hidden-State & Logit Extraction (6 Pinned Models)

```bash
HF_HOME=/path/to/hf_cache HF_HUB_OFFLINE=1 uv run --no-project --with numpy --with scipy --with torch --with transformers --with accelerate \
  python3 -u -B experiments/geometry_of_number/llm_prime_horizon/extract.py \
  --device mps \
  --hf-cache /path/to/hf_cache \
  --out-dir /path/to/rj4_confirm_horizon \
  --local-only
```

## 3. Confirmatory Run (Requires Clean Git `PIN` Commit)

```bash
python3 -u -B experiments/geometry_of_number/llm_prime_horizon/run.py \
  --cache-dir /path/to/rj4_confirm_horizon \
  --out-dir results/geometry_of_number/llm_prime_horizon \
  --foundation ../wt-foundation-faithful-capital
```

## 4. Strict Bit-Exact `-B -O` Replay & SHA-256 Receipt Verification

```bash
(cd results/geometry_of_number/llm_prime_horizon && shasum -a 256 -c receipts.sha256)
python3 -u -B -O experiments/geometry_of_number/llm_prime_horizon/run.py \
  --cache-dir /path/to/rj4_confirm_horizon \
  --out-dir results/geometry_of_number/llm_prime_horizon \
  --foundation ../wt-foundation-faithful-capital \
  --verify-replay
```
