"""Check the molecular lemmas against the same Mathlib pin as M2D-02."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[1] / "molecular_2d_geometry" / "lean"))
from check_local import FOUNDATION, ROOT, check, check_pin, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation", type=Path, default=ROOT.parent / "wt-foundation-rung23")
    parser.add_argument("--out", type=Path, help="Write a new receipt instead of comparing")
    parser.add_argument("--secular", action="store_true", help="Check the sphere solver instead")
    args = parser.parse_args()
    source, receipt = ("Secular.lean", "secular.json") if args.secular else ("Isometry.lean", "receipt.json")
    f = args.foundation.resolve()
    check_pin(f, FOUNDATION, ["lean-toolchain", "lake-manifest.json"])
    proofs = check(f, HERE / source)
    record = dict(tier="PROVEN (Lean 4)", foundation=FOUNDATION,
                  toolchain=(f / "lean-toolchain").read_text().strip(), proofs=proofs)
    text = json.dumps(record, sort_keys=True, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require((HERE / receipt).read_text() == text, f"{source} receipt changed")
    print(f"PASS {len(proofs['dependencies'])} declarations in {source}")


if __name__ == "__main__":
    main()
