"""Check the arithmetic triangle against prebuilt, pinned Foundation imports."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT))
from experiments.geometry_of_number.lean.check import MATHLIB, TOOLCHAIN, check_pin, require, verify, sha

FOUNDATION = "43dc27a4ed687ed907223b62d27a88b3590e06dd"
SOURCES = [
    "Rung0_Substrate/SpineTriad.lean",
    "Rung0_Substrate/CliffordMotherPrimitive.lean",
    "Rung0_Substrate/SpectralLoheNystromDuality.lean",
    "Rung0_Substrate/ZeroNNFrontierTheorems.lean",
    "Rung2_Matter_3D/UnifiedAlignmentCliffordCLRLivingSlabAndKirchhoffThresholds.lean",
]

if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--foundation",type=Path,default=ROOT.parent/"foundation")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    f = args.foundation.resolve()
    require((f/"lean-toolchain").read_text().strip()==TOOLCHAIN,"Wrong toolchain")
    check_pin(f,FOUNDATION,["lean-toolchain","lake-manifest.json","Foundation"])
    check_pin(f/".lake/packages/mathlib",MATHLIB,["lean-toolchain","lake-manifest.json"])
    proofs = {p.name:verify(p,f) for p in sorted(HERE.glob("*.lean"))}
    sources = {name:sha(f/"Foundation"/name) for name in SOURCES}
    record = dict(tier="PROVEN (Lean 4)",toolchain=TOOLCHAIN,mathlib=MATHLIB,
                  foundation=FOUNDATION,definitions=sources,proofs=proofs)
    text = json.dumps(record,indent=2,sort_keys=True)+"\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require((HERE/"receipt.json").read_text()==text,"Proof receipt changed")
    print("PASS",sum(len(x["dependencies"]) for x in proofs.values()),"theorems")
