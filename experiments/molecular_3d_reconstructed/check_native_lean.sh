#!/bin/sh
# Run from platonic-manifolds with the local Foundation dependency cache.
set -eu
export ELAN_TOOLCHAIN="$(cat ../foundation/lean-toolchain)"
LEAN_PATH=$(printf '%s:' ../foundation/.lake/build/lib/lean ../foundation/.lake/packages/*/.lake/build/lib/lean)
export LEAN_PATH=${LEAN_PATH%:}
lean --version
lean -DwarningAsError=true experiments/molecular_3d_reconstructed/lean/NativeAtlas.lean
