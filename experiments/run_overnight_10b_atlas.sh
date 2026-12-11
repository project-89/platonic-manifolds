#!/usr/bin/env bash
set -euo pipefail

# Overnight 10B-Token Multi-Domain Platonic Manifold Atlas + Modular FoldCore Vault Builder
# Stores all large artifacts, checkpoints, and HF streaming caches on /Volumes/WOVEN (1.0 TiB free)
# and symlinks cleanly into platonic-manifolds/atlases/atlas_v2_10b_multidomain.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_VENV_PY="$REPO_ROOT/../../wayfaring/06_intelligence/coherence_lattice/.venv/bin/python"
if [ -n "${PLATONIC_PYTHON:-}" ]; then
  PY="$PLATONIC_PYTHON"
elif [ -x "$DEFAULT_VENV_PY" ]; then
  PY="$DEFAULT_VENV_PY"
else
  PY="$(command -v python3)"
fi

ATLAS_ID="atlas_v2_10b_multidomain"
WOVEN_BASE="/Volumes/WOVEN/platonic_atlases"
OUT_DIR="$WOVEN_BASE/$ATLAS_ID"
SYMLINK_PATH="$REPO_ROOT/atlases/$ATLAS_ID"
LOG_FILE="$OUT_DIR/build_10b.log"

mkdir -p "$OUT_DIR" "/Volumes/WOVEN/hf_cache" "/Volumes/WOVEN/tmp" "$REPO_ROOT/atlases"

if [ ! -e "$SYMLINK_PATH" ]; then
  ln -s "$OUT_DIR" "$SYMLINK_PATH"
fi

export HF_HOME="/Volumes/WOVEN/hf_cache"
export HF_DATASETS_CACHE="/Volumes/WOVEN/hf_cache/datasets"
export TMPDIR="/Volumes/WOVEN/tmp"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

RESUME_ARGS=()
if [ -f "$OUT_DIR/counts_checkpoint.npz" ]; then
  echo "[overnight] Found existing checkpoint at $OUT_DIR/counts_checkpoint.npz — resuming cleanly!" | tee -a "$LOG_FILE"
  RESUME_ARGS=(--resume-counts "$OUT_DIR/counts_checkpoint.npz")
fi

echo "================================================================================" | tee -a "$LOG_FILE"
echo "[overnight] START $(date '+%Y-%m-%d %H:%M:%S %Z') | atlas=$ATLAS_ID" | tee -a "$LOG_FILE"
echo "[overnight] OUT_DIR=$OUT_DIR | SYMLINK=$SYMLINK_PATH" | tee -a "$LOG_FILE"
echo "[overnight] HF_HOME=$HF_HOME | TMPDIR=$TMPDIR" | tee -a "$LOG_FILE"
echo "================================================================================" | tee -a "$LOG_FILE"

caffeinate -dims "$PY" "$REPO_ROOT/experiments/build_platonic_atlas_v2.py" \
  --atlas-id "$ATLAS_ID" \
  --out-dir "$OUT_DIR" \
  --preset multidomain_10b \
  --profile wave14a_full \
  --chunk-tokens 25000000 \
  --max-manifold-dim 1536 \
  --max-vault-episodes 250000 \
  --save-pillar-checkpoints \
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} 2>&1 | tee -a "$LOG_FILE"

echo "" | tee -a "$LOG_FILE"
echo "[overnight] BUILD COMPLETE $(date '+%Y-%m-%d %H:%M:%S %Z') — launching benchmark..." | tee -a "$LOG_FILE"

# Use default ~/.cache/huggingface so local_files_only=True finds cached GPT-2 cleanly (zero disk writes)
env -u HF_HOME -u HF_DATASETS_CACHE caffeinate -dims "$PY" "$REPO_ROOT/experiments/eval_atlas_v2_benchmark.py" \
  --atlas-id "$ATLAS_ID" \
  --atlas-dir "$OUT_DIR" 2>&1 | tee -a "$LOG_FILE"

echo "================================================================================" | tee -a "$LOG_FILE"
echo "[overnight] ALL DONE $(date '+%Y-%m-%d %H:%M:%S %Z')!" | tee -a "$LOG_FILE"
echo "================================================================================" | tee -a "$LOG_FILE"
