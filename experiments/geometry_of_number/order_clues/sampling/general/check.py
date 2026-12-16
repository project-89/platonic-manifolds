"""Check the post hoc permutation counterexample independently of the pre-run proofs."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT))
from experiments.geometry_of_number.lean.check import MATHLIB,TOOLCHAIN,check_pin,require,verify

if __name__=="__main__":
    from argparse import ArgumentParser
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--foundation",type=Path,default=ROOT.parent/"foundation")
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    f = args.foundation.resolve()
    require((f/"lean-toolchain").read_text().strip()==TOOLCHAIN,"Wrong toolchain")
    check_pin(f/".lake/packages/mathlib",MATHLIB,["lean-toolchain","lake-manifest.json"])
    results = {p.name:verify(p,f) for p in sorted(HERE.glob("*.lean"))}
    record = dict(tier="PROVEN (Lean 4)",toolchain=TOOLCHAIN,mathlib=MATHLIB,proofs=results)
    text = json.dumps(record,indent=2,sort_keys=True)+"\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require((HERE/"receipt.json").read_text()==text,"Proof receipt changed")
    print("PASS",sum(len(x["dependencies"]) for x in results.values()),"theorems")
