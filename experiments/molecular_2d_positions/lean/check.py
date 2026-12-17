"""Verify the positional pair identities using installed Mathlib, without rebuilding."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "molecular_2d_geometry" / "lean"))
from check_local import ROOT, check, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", type=Path, default=ROOT.parent / "foundation")
    parser.add_argument("--out", type=Path, help="Write a new receipt instead of comparing")
    args = parser.parse_args()
    f = args.foundation.resolve()
    packages = json.loads((f / "lake-manifest.json").read_text())["packages"]
    mathlib = next(p["rev"] for p in packages if p["name"] == "mathlib")
    proofs = check(f, HERE / "Positions.lean")
    record = dict(tier="PROVEN (Lean 4)", mathlib_manifest_revision=mathlib,
                  toolchain=(f / "lean-toolchain").read_text().strip(), proofs=proofs)
    text = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require((HERE / "receipt.json").read_text() == text, "Positions.lean receipt changed")
    print(f"PASS {len(proofs['dependencies'])} declarations in Positions.lean")


if __name__ == "__main__":
    main()
