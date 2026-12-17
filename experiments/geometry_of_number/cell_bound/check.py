"""Check Opposition.lean with a prebuilt Foundation checkout and replay its receipt."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "molecular_2d_geometry/lean"))
from check_upstream import check_pin, lean, require, sha

PIN = "e8c700f5854039655f18c672d0daee133d08f711"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="record to a new file instead of comparing")
    args = parser.parse_args()
    f = args.foundation.resolve()
    source = HERE / "Opposition.lean"
    proof_hash = sha(source)
    body = source.read_text()
    names = {"GeometryOfNumber.CellBound." + n for n in re.findall(r"^theorem (\w+)", body, re.M)}
    inputs = ["lean-toolchain", "lake-manifest.json",
              "Foundation/Rung0_Substrate/CliffordMotherPrimitive.lean",
              "Foundation/Rung2_Matter_3D/UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds.lean"]
    check_pin(f, PIN, inputs)
    mathlib = next(pkg["rev"] for pkg in json.loads((f / "lake-manifest.json").read_text())["packages"]
                   if pkg["name"] == "mathlib")
    check_pin(f / ".lake/packages/mathlib", mathlib, ["Mathlib"])
    result = dict(tier="PROVEN (Lean 4)", scope="Conditional SU(2) shared drift bound and existence of a weakening local edge under an opposed mean bound",
                  required_foundation=PIN, mathlib=mathlib, upstream_sha256={path: sha(f / path) for path in inputs},
                  toolchain=(f / "lean-toolchain").read_text().strip(),
                  proof=source.name, sha256=proof_hash, dependencies=lean(f, f, body, names))
    require(sha(source) == proof_hash, "Proof changed during replay")
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require(text == (HERE / "receipt.json").read_text(), "Changed proof receipt")
    print("PASS", len(names), "declarations")


if __name__ == "__main__":
    main()
