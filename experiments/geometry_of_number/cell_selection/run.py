"""Run from a locked source archive. Check reported conclusions against all saved snapshots."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
import scipy
from .flow import require, simulate, MODES
from . import study

BASE = Path(__file__).resolve().parents[3]
G = Path("experiments/geometry_of_number")
SCOPE = [str(G/"cell_selection"),str(G/"cell_reference")]


def encode(obj):
    return json.dumps(obj,allow_nan=False,sort_keys=True,indent=2)+"\n"


def lock(repo,pin):
    def git(*args):
        return subprocess.check_output(["git","-C",str(repo),*args])
    require(git("rev-parse",pin+"^{commit}").decode().strip()==pin, "full git id")
    names = git("ls-tree","-r","--name-only",pin,"--",*SCOPE).decode().splitlines()
    paths = [str(p.relative_to(BASE)) for d in SCOPE for p in (BASE/d).rglob("*") if p.is_file()]
    require(sorted(paths)==sorted(names),"run from archived source")
    files = {}
    for name in names:
        source = (BASE/name).read_bytes()
        require(source==git("show",pin+":"+name),"clean source")
        files[name] = sha256(source).hexdigest()
    return dict(pin=pin,files=files,pre_run_bundle_sha256=sha256(encode(files).encode()).hexdigest(),
                python=platform.python_version(),system=platform.system(),machine=platform.machine(),
                numpy=np.__version__,scipy=scipy.__version__)


def manifest(out):
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                   for p in sorted(out.iterdir()) if p.name!="receipts.sha256")


def save(out,tag,arrays):
    with (out/(tag+".npz")).open("xb") as f:
        np.savez_compressed(f,**arrays)


def rescore(out):
    def read(tag):
        with np.load(out/(tag+".npz")) as f:
            arrays = dict(f)
        require(all(np.isfinite(a).all() for a in arrays.values()),tag)
        return arrays
    return encode(study.summarize(read("inputs"),read))


def run(out,repo,pin):
    header = lock(repo,pin)
    out.mkdir(parents=True,exist_ok=False)
    (out/"lock.json").write_text(encode(header))
    data = study.inputs()
    save(out,"inputs",data)
    for graph,mode,arm in study.cases():
        save(out,study.name(graph,mode,arm),simulate(data[graph],data["q"],arm,mode))
    for mode in MODES:
        save(out,study.name("cell",mode,"live")+"_fine",
             simulate(data["cell"],data["q"][:2],"live",mode,steps=32))
    (out/"report.json").write_text(rescore(out))
    (out/"receipts.sha256").write_text(manifest(out))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--repo",type=Path)
    ap.add_argument("--pin")
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    start = time.perf_counter()
    if args.check:
        require((args.out/"receipts.sha256").read_text()==manifest(args.out),"digests")
        require((args.out/"report.json").read_text()==rescore(args.out),"summary")
    else:
        require(args.repo and args.pin,"missing lock")
        run(args.out,args.repo,args.pin)
    print(encode(dict(seconds=time.perf_counter()-start,checked=args.check,
                      tests=json.loads((args.out/"report.json").read_bytes())["tests"])),end="")
