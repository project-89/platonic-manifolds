"""Compile local dependencies in a temporary directory and check the strength snapshot and transfer theorems."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "molecular_2d_geometry/lean"))
from check_upstream import check_pin, lean, require, sha

PIN = "e8c700f5854039655f18c672d0daee133d08f711"
IMPORTS = ("orientation_proof/Orientation.lean", "second_probe_proof/SecondProbe.lean")


def compile_inputs(f, work):
    shutil.copyfile(f / "lean-toolchain", work / "lean-toolchain")
    paths = [f / ".lake/build/lib/lean", *sorted(f.glob(".lake/packages/*/.lake/build/lib/lean"))]
    dest = work / "target/lean"
    dest.mkdir(parents=True)
    env = dict(os.environ, LEAN_PATH=os.pathsep.join(map(str, [dest, *paths])))
    local = {}
    for name in IMPORTS:
        src = HERE.parent / name
        seal = json.loads((src.parent / "receipt.json").read_text())
        require(sha(src) == seal["sha256"] and seal["required_foundation"] == PIN, name)
        local[name] = sha(src)
        out = subprocess.run(["lean", "--root", str(src.parent), "-o",
                              str(dest / (src.stem + ".olean")), str(src)],
                             cwd=f, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        require(out.returncode == 0 and "warning:" not in out.stdout, out.stdout)
    return local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="create a new receipt instead of comparing")
    args = parser.parse_args()
    f = args.foundation.resolve()
    source = HERE / "StrengthTime.lean"
    payload = source.read_bytes()
    body = payload.decode()
    names = {"Platonic.StrengthTime." + n for n in re.findall(r"^theorem (\w+)", body, re.M)}
    inputs = ["lean-toolchain", "lake-manifest.json",
              "Foundation/Rung0_Substrate/GeometryOfNumber/ProductFlow.lean"]
    check_pin(f, PIN, ["Foundation", *inputs[:2]])
    mathlib = next(pkg["rev"] for pkg in json.loads((f / "lake-manifest.json").read_text())["packages"]
                   if pkg["name"] == "mathlib")
    check_pin(f / ".lake/packages/mathlib", mathlib, ["Mathlib"])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        local = compile_inputs(f, work)
        checked = lean(work, f, body, names)
    proof_hash = hashlib.sha256(payload).hexdigest()
    require(sha(source) == proof_hash, "Proof changed during replay")
    result = dict(tier="PROVEN (Lean 4)", scope="Mean matching, directional invariance and bounded-error transfer between restoring probes",
                  required_foundation=PIN, mathlib=mathlib, upstream_sha256={path:sha(f / path) for path in inputs},
                  toolchain=(f / "lean-toolchain").read_text().strip(), local_sha256=local,
                  proof=source.name, sha256=proof_hash, dependencies=checked)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require(text == (HERE / "receipt.json").read_text(), "Changed proof receipt")
    print("PASS", len(names), "declarations")


if __name__ == "__main__":
    main()
