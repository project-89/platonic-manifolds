"""Check FiniteResponse.lean with a prebuilt Foundation checkout and replay its receipt."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "molecular_2d_geometry/lean"))
from check_upstream import check_pin, lean, require, sha

MATHLIB = "d568c8c09630de097a046763c17b9ea99f95f950"
PIN = "e8c700f5854039655f18c672d0daee133d08f711"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="record to a new file instead of comparing")
    args = parser.parse_args()
    f = args.foundation.resolve()
    source = HERE / "FiniteResponse.lean"
    body = source.read_text()
    names = {"Platonic.FiniteResponse." + n for n in re.findall(r"^theorem (\w+)", body, re.M)}
    inputs = ["lean-toolchain", "lake-manifest.json"]
    check_pin(f, PIN, inputs)
    lib = f / ".lake/packages/mathlib"
    check_pin(lib, MATHLIB, ["Mathlib"])
    result = dict(tier="PROVEN (Lean 4)", scope="Row independence and impossibility of exact product relations for finite matrix exponential responses",
                  mathlib=MATHLIB,
                  required_foundation=PIN, upstream_sha256={path: sha(f / path) for path in inputs},
                  toolchain=(f / "lean-toolchain").read_text().strip(),
                  proof=source.name, sha256=sha(source), dependencies=lean(f, f, body, names))
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require(text == (HERE / "receipt.json").read_text(), "Changed proof receipt")
    print("PASS", len(names), "declarations")


if __name__ == "__main__":
    main()
