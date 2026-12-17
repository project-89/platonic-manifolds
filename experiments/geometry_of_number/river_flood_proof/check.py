"""Check RiverAscent.lean against a prebuilt Foundation checkout and verify its receipt."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "molecular_2d_geometry/lean"))
from check_upstream import check_pin, lean, require, sha

PIN = "bd996ab3879e9ecc0c87df4bdaac0313d886297e"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="record to a new file instead of comparing")
    args = parser.parse_args()
    f = args.foundation.resolve()
    source = HERE / "RiverAscent.lean"
    proof_hash = sha(source)
    body = source.read_text()
    names = {"Platonic.RiverAscent." + n for n in re.findall(r"^theorem (\w+)", body, re.M)}
    require(len(names) > 0, "No theorem declarations found")
    inputs = [
        "lean-toolchain",
        "lake-manifest.json",
        "Foundation/Rung0_Substrate/Bessel.lean",
        "Foundation/Rung0_Substrate/BesselFamily.lean",
        "Foundation/Rung0_Substrate/EntropySpectrum.lean",
        "Foundation/Rung0_Substrate/SettledLattice.lean",
    ]
    check_pin(f, PIN, inputs)
    mathlib = next(pkg["rev"] for pkg in json.loads((f / "lake-manifest.json").read_text())["packages"]
                   if pkg["name"] == "mathlib")
    check_pin(f / ".lake/packages/mathlib", mathlib, ["Mathlib"])
    result = dict(
        tier="PROVEN (Lean 4)",
        scope=(
            "Continuous-time spherical Nematic-Lohe + shifted-nucleation CliffordCLR joint free-capital "
            "ascent, coherence-gated nucleation/flood rejection at K=0, antipodal developmental phase "
            "boundary (A > 2 k_obs), and living posture oscillator ascent/work/symmetry."
        ),
        required_foundation=PIN,
        mathlib=mathlib,
        upstream_sha256={path: sha(f / path) for path in inputs},
        toolchain=(f / "lean-toolchain").read_text().strip(),
        proof=source.name,
        sha256=proof_hash,
        dependencies=lean(f, f, body, names),
    )
    require(sha(source) == proof_hash, "Proof changed during replay")
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        receipt = HERE / "receipt.json"
        require(receipt.read_text() == text, "Receipt mismatch")
    print(f"PASS {len(names)} Lean 4 declarations verified (0 sorry, standard axioms only)")


if __name__ == "__main__":
    main()
