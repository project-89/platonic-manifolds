"""Recheck square Procrustes directly from the original Foundation source."""
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"molecular_2d_geometry/lean"))
from check_upstream import FOUNDATION,check_pin,lean,sha

NAMES = ("trace_mul_svd_le_sum_sv","trace_mul_svd_eq_at_UVt","orthogonal_procrustes_optimal",
         "exists_real_svd","exists_orthogonal_procrustes_minimizer")


def main(f):
    src = Path("Foundation/Rung0_Substrate/PlatonicProcrustes.lean")
    check_pin(f,FOUNDATION,["lean-toolchain","lake-manifest.json",str(src)])
    names = ["Foundation.Rung0.PlatonicProcrustes."+s for s in NAMES]
    commands = (f/src).read_text()+"\n"+"".join(f"#print axioms {name}\n" for name in names)
    expected = set(re.findall(r"^#print axioms (\S+)",commands,re.M))
    results = lean(f,f,commands,expected)
    print(json.dumps(dict(tier="PROVEN (Lean 4)",foundation=FOUNDATION,source=str(src),
              sha256=sha(f/src),dependencies=results),indent=1,sort_keys=True))


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
