"""Kernel-check the arithmetic instruments using local pinned Lean dependencies."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0,str(ROOT/"experiments/molecular_2d_geometry/lean"))
from check_upstream import check_pin, lean, require, sha

MATHLIB = "d568c8c09630de097a046763c17b9ea99f95f950"
TOOLCHAIN = "leanprover/lean4:v4.31.0-rc1"


def verify(source,f):
    body = source.read_text()
    names = ["GeometryOfNumber."+x for x in re.findall(r"^(?:theorem|lemma) (\w+)",body,re.M)]
    require(bool(names),source.name)
    commands = body+"\n"+"".join(f"#print axioms {n}\n" for n in names)
    return dict(sha256=sha(source),dependencies=lean(f,f,commands,set(names)))


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--foundation",type=Path,default=ROOT.parent/"foundation")
    ap.add_argument("--out",type=Path)
    f = (args:=ap.parse_args()).foundation.resolve()
    require((f/"lean-toolchain").read_text().strip()==TOOLCHAIN,"Wrong toolchain")
    check_pin(f/".lake/packages/mathlib",MATHLIB,["lean-toolchain","lake-manifest.json"])
    proofs = {p.name:verify(p,f) for p in sorted(HERE.glob("*.lean"))}
    result = dict(tier="PROVEN (Lean 4)",mathlib=MATHLIB,toolchain=TOOLCHAIN,proofs=proofs)
    text = json.dumps(result,indent=2,sort_keys=True)+"\n"
    if args.out:
        with args.out.open("x") as out:
            out.write(text)
    else:
        require(text==(HERE/"receipt.json").read_text(),"Changed proof receipt")
    print("PASS",sum(len(p['dependencies']) for p in proofs.values()),"declarations")
