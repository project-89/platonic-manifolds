"""Run python3 -B check.py --foundation PATH with the prebuilt Foundation delivery."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2] / "molecular_2d_geometry/lean"))
from check_upstream import lean, require, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="save a new receipt instead of comparing")
    args = parser.parse_args()
    f = args.foundation.resolve()
    source = HERE / "FanPulse.lean"
    body = source.read_text()
    names = {"Platonic.FanPulse." + n for n in re.findall(r"^theorem (\w+)", body, re.M)}
    upstream = "Foundation/Rung0_Substrate/GeometryOfNumber/"
    inputs = ["lean-toolchain", "lake-manifest.json", upstream + "ProductFlow.lean",
              upstream + "ProductEnergy.lean"]
    result = dict(tier="PROVEN (Lean 4)", scope="Initial phase velocity only",
                  required_foundation="e8c700f5854039655f18c672d0daee133d08f711",
                  upstream_sha256={path: sha(f / path) for path in inputs},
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
