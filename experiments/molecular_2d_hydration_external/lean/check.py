"""Kernel-check fixed molecular readout identities and their axiom dependencies."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "molecular_2d_geometry" / "lean"))
from check_local import ROOT, check, check_pin, require

MATHLIB = "d568c8c09630de097a046763c17b9ea99f95f950"
TOOLCHAIN = "leanprover/lean4:v4.31.0-rc1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", type=Path, default=ROOT.parent / "foundation")
    parser.add_argument("--out", type=Path, help="Write a new receipt instead of comparing")
    args = parser.parse_args()
    f = args.foundation.resolve()
    require((f / "lean-toolchain").read_text().strip() == TOOLCHAIN, "Lean toolchain changed")
    check_pin(f / ".lake/packages/mathlib", MATHLIB, ["lean-toolchain", "lake-manifest.json"])
    proofs = check(f, HERE / "ContrastPullback.lean")
    record = dict(tier="PROVEN (Lean 4)", mathlib=MATHLIB,
                  toolchain=TOOLCHAIN, proofs=proofs)
    text = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require((HERE / "receipt.json").read_text() == text, "ContrastPullback.lean receipt changed")
    print(f"PASS {len(proofs['dependencies'])} declarations in ContrastPullback.lean")


if __name__ == "__main__":
    main()
