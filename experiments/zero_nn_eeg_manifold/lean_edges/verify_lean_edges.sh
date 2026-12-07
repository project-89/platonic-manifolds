#!/usr/bin/env bash
# Reproducible Lean 4 Build & Axiom Verifier for `lean_edges/FailureEdgeTheorems.lean`
# Invokes `foundation/`'s pinned Lake/Lean toolchain (zero edits to `foundation/`),
# records exact `foundation/` commit, `mathlib` commit from `lake-manifest.json`, command,
# compiler stderr/stdout, warnings, SHA256, and strict allowlist verification of every
# `#print axioms` check verbatim into `LEAN_BUILD_AXIOM_RECEIPT.txt`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_DIR/../../.." && pwd)"
FOUNDATION_DIR="$REPO_ROOT/foundation"
LEAN_REL="../platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/FailureEdgeTheorems.lean"
LEAN_ABS="$SCRIPT_DIR/FailureEdgeTheorems.lean"
RECEIPT="$SCRIPT_DIR/LEAN_BUILD_AXIOM_RECEIPT.txt"

LAKE_BIN="${LAKE_BIN:-$HOME/.elan/bin/lake}"
if ! command -v "$LAKE_BIN" >/dev/null 2>&1; then
  LAKE_BIN="lake"
fi

TMP_OUT="$(mktemp)"
trap 'rm -f "$TMP_OUT"' EXIT

cd "$FOUNDATION_DIR"
FOUND_SHA="$(git rev-parse HEAD)"
MATHLIB_SHA="$(python3 -c 'import json; pkgs=json.load(open("lake-manifest.json"))["packages"]; print(next(p["rev"] for p in pkgs if p["name"]=="mathlib"))')"
LEAN_VER="$("$LAKE_BIN" env lean --version)"
FILE_SHA="$(shasum -a 256 "$LEAN_ABS" | awk '{print $1}')"
N_THM="$(grep -c '^theorem ' "$LEAN_ABS")"
N_AX="$(grep -c '^#print axioms ' "$LEAN_ABS")"

set +e
"$LAKE_BIN" env lean "$LEAN_REL" >"$TMP_OUT" 2>&1
RC=$?
set -e

WARN_CNT="$(grep -c 'warning:' "$TMP_OUT" || true)"
ERR_CNT="$(grep -c 'error:' "$TMP_OUT" || true)"
SORRY_AX="$(grep -c 'sorryAx' "$TMP_OUT" || true)"

ALLOWED_ONLY="$(python3 - "$TMP_OUT" "$N_THM" <<'PY'
import re, sys
txt = open(sys.argv[1], encoding="utf-8").read()
n_thm = int(sys.argv[2])
allowed = {"propext", "Classical.choice", "Quot.sound"}
blocks = re.findall(r"depends on axioms:\s*\[([^\]]+)\]", txt, flags=re.S)
ok = (len(blocks) == n_thm) and all(
    {t.strip() for t in b.split(",") if t.strip()}.issubset(allowed) for b in blocks
)
print("true" if ok else "false")
PY
)"

{
  echo "=== LEAN 4 BUILD & AXIOM VERIFICATION RECEIPT ==="
  echo "Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Command: cd foundation && lake env lean ../platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/FailureEdgeTheorems.lean"
  echo "FoundationCommit: $FOUND_SHA"
  echo "MathlibCommit: $MATHLIB_SHA"
  echo "Toolchain: $LEAN_VER"
  echo "File: platonic-manifolds/experiments/zero_nn_eeg_manifold/lean_edges/FailureEdgeTheorems.lean"
  echo "SHA256: $FILE_SHA"
  echo "TheoremCount: $N_THM"
  echo "AxiomCheckCount: $N_AX"
  echo "WarningCount: $WARN_CNT"
  echo "ErrorCount: $ERR_CNT"
  echo "SorryAxInAxioms: $SORRY_AX"
  echo "AllowedAxiomsOnly: $ALLOWED_ONLY ([propext, Classical.choice, Quot.sound])"
  echo "--- VERBATIM COMPILER & AXIOM OUTPUT ---"
  cat "$TMP_OUT"
  echo "--- END OUTPUT ---"
  echo "EXIT_CODE=$RC"
} > "$RECEIPT"

echo "[verify_lean_edges] EXIT_CODE=$RC warnings=$WARN_CNT errors=$ERR_CNT sorryAx=$SORRY_AX allowedOnly=$ALLOWED_ONLY -> $RECEIPT"
exit "$RC"
