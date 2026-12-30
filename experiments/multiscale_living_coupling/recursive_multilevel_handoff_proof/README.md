# Lean 4 Formal Companion — Experiment MS-3 (`recursive_multilevel_handoff`)

Machine-checked analytical, variational, spectral, and living-`CliffordCLR` proofs (`12` declarations: `10` main theorems + `2` discrete variational helpers, `0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, `leanprover/lean4:v4.31.0-rc1 -DwarningAsError=true`) verified against Foundation commit `e62d4f1b58e6bcb5eed017b36a42bb85d20dd6e8`.

## Independent Verification
```bash
python3 -B -O experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/check.py \
  --foundation /path/to/foundation
python3 -B experiments/multiscale_living_coupling/recursive_multilevel_handoff_proof/check.py \
  --foundation /path/to/foundation
```
