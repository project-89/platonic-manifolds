"""Check Choice.lean with the unchanged Triangle.lean in a single Lean input."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from experiments.geometry_of_number.clifford_cycle import check as base
from experiments.geometry_of_number.lean.check import lean, require, sha


def check(f):
    require((f/"lean-toolchain").read_text().strip() == base.TOOLCHAIN, "Wrong toolchain")
    base.check_pin(f, base.FOUNDATION, ["lean-toolchain","lake-manifest.json","Foundation"])
    base.check_pin(f/".lake/packages/mathlib", base.MATHLIB, ["lean-toolchain","lake-manifest.json"])

    parent = base.HERE/"receipt.json"
    prior = json.loads(parent.read_bytes())
    triangle = base.HERE/"Triangle.lean"
    old = prior["proofs"][triangle.name]
    require(prior["foundation"] == base.FOUNDATION and prior["mathlib"] == base.MATHLIB
            and prior["toolchain"] == base.TOOLCHAIN, "Changed base pins")
    require(old["sha256"] == sha(triangle), "Triangle source changed")
    require(prior["definitions"] == {s:sha(f/"Foundation"/s) for s in base.SOURCES},
            "Foundation definitions changed")

    source = HERE/"Choice.lean"
    new = ["GeometryOfNumber."+name for name in
           re.findall(r"^(?:theorem|lemma) (\w+)", source.read_text(), re.M)]
    require(bool(new), "No new declarations")
    names = list(old["dependencies"]) + new
    combined = triangle.read_text() + "\n" + source.read_text()
    commands = "".join(f"#print axioms {name}\n" for name in names)
    deps = lean(f, f, combined + "\n" + commands, set(names))
    require({k:deps[k] for k in old["dependencies"]} == old["dependencies"],
            "Triangle dependencies changed")
    record = dict(sha256=sha(source), dependencies={name:deps[name] for name in new})
    return dict(tier="PROVEN (Lean 4)", foundation=base.FOUNDATION, mathlib=base.MATHLIB,
                toolchain=base.TOOLCHAIN, triangle_sha256=sha(triangle),
                parent_receipt_sha256=sha(parent), proofs={source.name:record})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", type=Path, default=ROOT.parent/"foundation")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    record = check(args.foundation.resolve())
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as stream:
            stream.write(text)
    else:
        require((HERE/"receipt.json").read_text() == text, "Proof receipt changed")
    print("PASS", len(record["proofs"]["Choice.lean"]["dependencies"]), "new theorems")
