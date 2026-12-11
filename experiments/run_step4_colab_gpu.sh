#!/usr/bin/env bash
set -euo pipefail

# Self-healing GPU cycler & live-streaming runner for Step 4: Live 5-LLM Steering Scaling Sweep
#
# Usage:
#   bash run_step4_colab_gpu.sh                  # cycles G4 -> H100 -> A100 -> L4 until healthy
#   bash run_step4_colab_gpu.sh L4               # go straight to L4 (fast availability!)
#   bash run_step4_colab_gpu.sh G4 H100 A100     # custom priority list

if [[ "$#" -gt 0 ]]; then
  GPUS=("$@")
else
  GPUS=("G4" "H100" "A100" "L4")
fi

PROVISION_TIMEOUT="${PROVISION_TIMEOUT:-90}"
PROBE_TIMEOUT="${PROBE_TIMEOUT:-60}"
RETRY_SLEEP="${RETRY_SLEEP:-15}"
MAX_ROUNDS="${MAX_ROUNDS:-30}"

COLAB="${COLAB_BIN:-$(command -v colab || echo "$HOME/.local/bin/colab")}"
PM_ROOT="${PM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WAYFARING_CL="${WAYFARING_CL_ROOT:-$(cd "$PM_ROOT/../.." && pwd)/wayfaring/06_intelligence/coherence_lattice}"
E6_CACHE="${E6_V4_CACHE_DIR:-$WAYFARING_CL/experiments/zero_nn_platonic_plm/cache}"
OUT_LOCAL="${PM_ROOT}/results/results_zero_nn_scaling_steering_5llm.json"

TMP_DIR="$(mktemp -d)"
ACTIVE_SESS=""

run_with_timeout() {
  local secs="$1"
  shift
  python3 - "$secs" "$@" <<'PY'
import subprocess, sys
secs = float(sys.argv[1])
cmd = sys.argv[2:]
try:
    p = subprocess.run(cmd, timeout=secs)
    sys.exit(p.returncode)
except subprocess.TimeoutExpired:
    print(f"[timeout] Command exceeded {secs:.0f}s: {' '.join(cmd)}", flush=True)
    sys.exit(124)
PY
}

cleanup() {
  rm -rf "$TMP_DIR" || true
  if [[ -n "$ACTIVE_SESS" ]]; then
    echo ""
    echo "[cleanup] Stopping Colab session '${ACTIVE_SESS}'..."
    "$COLAB" --auth=adc stop -s "$ACTIVE_SESS" || true
    ACTIVE_SESS=""
  fi
  "$COLAB" --auth=adc sessions || true
  "$COLAB" --auth=adc usage || true
}
trap cleanup EXIT INT TERM

echo "=== 1/5 Watching & cycling Colab Ultra GPUs: ${GPUS[*]} ==="

CHOSEN_GPU=""
ROUND=0
while true; do
  ROUND=$((ROUND + 1))
  if [[ "$MAX_ROUNDS" -gt 0 && "$ROUND" -gt "$MAX_ROUNDS" ]]; then
    echo "[error] Reached MAX_ROUNDS=${MAX_ROUNDS} without acquiring a healthy GPU."
    exit 1
  fi
  echo ""
  echo "--- Round ${ROUND} ($(date '+%H:%M:%S')) ---"

  for GPU in "${GPUS[@]}"; do
    SESS="pm-scale-$(echo "$GPU" | tr '[:upper:]' '[:lower:]')"
    echo "[try] Requesting ${GPU} (session=${SESS})..."
    ACTIVE_SESS="$SESS"

    if ! run_with_timeout "$PROVISION_TIMEOUT" "$COLAB" --auth=adc new -s "$SESS" --gpu "$GPU"; then
      echo "[skip] ${GPU} unavailable or timed out (${PROVISION_TIMEOUT}s). Cleaning up..."
      "$COLAB" --auth=adc stop -s "$SESS" >/dev/null 2>&1 || true
      ACTIVE_SESS=""
      sleep 3
      continue
    fi

    # Ultra-fast 2s CUDA probe (no slow transformers import inside probe!)
    PROBE_FILE="${TMP_DIR}/probe.py"
    cat > "$PROBE_FILE" <<'PY'
import os, subprocess
os.makedirs("/content/scaling_gpu", exist_ok=True)
gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
).decode().strip()
df_info = subprocess.check_output(["df", "-h", "/content"]).decode().strip()
print(f"PROBE_OK {gpu_info}", flush=True)
print(df_info, flush=True)
PY

    echo "[probe] Verifying live CUDA kernel handshake on ${SESS}..."
    if run_with_timeout "$PROBE_TIMEOUT" "$COLAB" --auth=adc exec -s "$SESS" -f "$PROBE_FILE" --timeout 0; then
      CHOSEN_GPU="$GPU"
      echo "[locked] Acquired healthy ${CHOSEN_GPU} session '${ACTIVE_SESS}'!"
      break 2
    else
      echo "[skip] ${GPU} kernel probe failed/timed out. Stopping '${SESS}'..."
      "$COLAB" --auth=adc stop -s "$SESS" >/dev/null 2>&1 || true
      ACTIVE_SESS=""
      sleep 3
    fi
  done

  echo "[wait] No GPU locked in round ${ROUND}; sleeping ${RETRY_SLEEP}s..."
  sleep "$RETRY_SLEEP"
done

BATCH_SIZE=96
if [[ "$CHOSEN_GPU" == "L4" || "$CHOSEN_GPU" == "T4" ]]; then
  BATCH_SIZE=24
fi
echo "=== 2/5 Selected GPU=${CHOSEN_GPU} -> base batch_size=${BATCH_SIZE} (auto-caps Gemma-2-9B to 8 on L4) ==="

echo "=== 3/5 Uploading 5 verified files (~117 MB) to /content/scaling_gpu/ ==="
"$COLAB" --auth=adc upload -s "$ACTIVE_SESS" "${PM_ROOT}/experiments/platonic_centroid_causal/run_platonic_centroid_causal.py" /content/scaling_gpu/run_platonic_centroid_causal.py
"$COLAB" --auth=adc upload -s "$ACTIVE_SESS" "${PM_ROOT}/experiments/eval_zero_nn_scaling_steering_gpu.py" /content/scaling_gpu/eval_zero_nn_scaling_steering_gpu.py
"$COLAB" --auth=adc upload -s "$ACTIVE_SESS" "${E6_CACHE}/v4_unified_dataset.json" /content/scaling_gpu/v4_unified_dataset.json
"$COLAB" --auth=adc upload -s "$ACTIVE_SESS" "${E6_CACHE}/zero_nn_manifolds_v4_frozen.npz" /content/scaling_gpu/zero_nn_manifolds_v4_frozen.npz
"$COLAB" --auth=adc upload -s "$ACTIVE_SESS" "${PM_ROOT}/results/zero_nn_scaling_e6v4_gpu_bundle.npz" /content/scaling_gpu/zero_nn_scaling_e6v4_gpu_bundle.npz

echo "=== 4/5 Running Live 5-LLM Causal Steering Scaling Sweep (LIVE STREAMING OUTPUT!) ==="
RUN_WRAPPER="${TMP_DIR}/run_step4.py"
cat > "$RUN_WRAPPER" <<PY
import subprocess, sys
cmd = [
    sys.executable, "-u", "/content/scaling_gpu/eval_zero_nn_scaling_steering_gpu.py",
    "--work-dir", "/content/scaling_gpu",
    "--batch-size", "${BATCH_SIZE}",
]
print("[launch]", " ".join(cmd), flush=True)
proc = subprocess.Popen(
    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
PY
"$COLAB" --auth=adc exec -s "$ACTIVE_SESS" -f "$RUN_WRAPPER" --timeout 0

echo "=== 5/5 Downloading audited JSON receipt ==="
"$COLAB" --auth=adc download -s "$ACTIVE_SESS" /content/scaling_gpu/results_zero_nn_scaling_steering_5llm.json "$OUT_LOCAL"
ls -lh "$OUT_LOCAL"
shasum -a 256 "$OUT_LOCAL"
echo "=== STEP 4 COMPLETE ON ${CHOSEN_GPU}! ==="
