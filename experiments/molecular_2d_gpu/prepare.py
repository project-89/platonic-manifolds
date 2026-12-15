"""Export I4 token IDs and frozen source coordinates, without weights or old scores."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from experiments.molecular_2d_intervention.maps import RANK, _chart
from experiments.molecular_2d_matrix.views import unit, rotate
from experiments.molecular_2d_names.maps import _reference, controls, _sources
from experiments.molecular_2d_sites.panel import inputs
from experiments.molecular_2d_triples.analysis import load_panel
from experiments.molecular_2d_triples.maps import geometry, spelling
from experiments.molecular_2d_triples.panel import ROOT, RESULTS, digest

HERE = Path(__file__).resolve().parent
I4 = "2082eb3452c6aa6c12bd19274ddd34d9903ed19d2078a1cd509ab1b7bddf2a5b"


def source_arrays():
    manifest = RESULTS/"receipts.sha256"
    if digest(manifest) != I4:
        raise ValueError("Expected locked I4")
    for line in manifest.read_text().splitlines():
        pin,file = line.split()
        if digest(RESULTS/file)!=pin:
            raise ValueError(file)
    panel = load_panel()
    tr = np.asarray(panel["train"])
    old = inputs()[0]
    rows = panel["rows"]
    refs = [old[i] for i in tr]
    if len(set(tr))!=768 or len(rows)!=63 or {r["ik14"] for r in refs} & {r["ik14"] for r in rows}:
        raise ValueError("Unexpected split")
    physical, words = _sources()
    f = dict(np.load(RESULTS/"features/features.npz"))
    data = controls(21,3)
    with np.load(RESULTS/"raw/controls.npz") as saved:
        for k,v in data.items():
            np.testing.assert_array_equal(v,saved[k])
    for k in ("live","fixed","fp"):
        x,center,axes = _chart(physical[k][tr])
        data[k+"_x"] = x
        data[k+"_q"] = unit((f[k]-center)@axes)
    for k,code in (("zeronn","atlas"),("random","gaussian0")):
        z,center,axes = _chart(words[code][tr])
        data[k+"_x"] = z
        data[k+"_q"] = data["live_q"] @ rotate(data["live_x"],z)[0]
        if k=="zeronn":
            data["name_q"] = unit((f[code]-center)@axes)
    codes = spelling([r["subject"] for r in refs+rows],len(refs))
    data["spelling_x"],center,axes = _chart(codes[:len(tr)])
    data["spelling_q"] = unit((codes[len(tr):]-center)@axes)
    # Use the common pinned tokenizer in the original fit order.
    return data, [r["subject"] for r in refs+rows]


def build(folder,tokenizer_path,commit):
    from experiments.molecular_2d_sites.panel import layout,tokenizer
    from . import ladder
    folder.mkdir()
    models = json.loads((HERE/"models.json").read_bytes())
    if not all(m["files"]["tokenizer.json"]==digest(tokenizer_path/"tokenizer.json") for m in models.values()):
        raise ValueError("Tokenizer mismatch")
    data,names = source_arrays()
    enc = tokenizer(tokenizer_path,"qwen")
    host,seqs,_,start = layout(enc,names,"name")
    with np.load(RESULTS/"raw/qwen_name.npz") as d:
        np.testing.assert_array_equal(seqs[768:],d["named"])
        np.testing.assert_array_equal(host,d["host"])
        if start!=int(d["start"]):
            raise ValueError("Changed subject span")
        data.update(prompts=np.asarray(seqs,dtype=np.int64),host=np.asarray(host,dtype=np.int64),
                    start=np.array(start),ids=d["ids"],lengths=d["lengths"])
    # An independent projection on the original reference states must recover
    # every I4 state score before the portable bundle can leave this checkout.
    with np.load(RESULTS/"raw/qwen_state.npz") as d:
        patches,mu = ladder.project(data,_reference("qwen",np.array(load_panel()["train"])),d["states"])
        reproduced = geometry(patches,mu)
        for k in ("arms","scores","cosines"):
            np.testing.assert_array_equal(reproduced[k],d[k])
    np.savez_compressed(folder/"inputs.npz",**data)
    # Package the actual locked numerical functions, preserving their source.
    math = "import numpy as np\nfrom scipy.linalg import eigh, svd\nRANK = %d\n\n"%RANK
    math += "\n\n".join(inspect.getsource(fn) for fn in (unit,rotate,_chart,geometry))
    (folder/"numerics.py").write_text(math)
    for name in ("ladder.py","models.json","report.py","PROTOCOL.md"):
        (folder/name).write_bytes((HERE/name).read_bytes())
    pins = {p.name:digest(p) for p in sorted(folder.iterdir())}
    lock = dict(commit=commit,i4_receipts=I4,files=pins,tier="PRELIMINARY / EXPLORATORY")
    (folder/"bundle.json").write_text(json.dumps(lock,indent=2,sort_keys=True)+"\n")
    archive = folder.with_suffix(".zip") if not folder.suffix else Path(str(folder)+".zip")
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as out:
        for p in sorted(folder.iterdir()):
            out.writestr(zipfile.ZipInfo(p.name),p.read_bytes())
    print(archive.name,digest(archive),"bundle",digest(folder/"bundle.json"))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("dest",type=Path)
    cli.add_argument("qwen_tokenizer_dir",type=Path)
    opt=cli.parse_args()
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    if git("status","--porcelain"):
        raise RuntimeError("Build in a clean checkout")
    build(opt.dest,opt.qwen_tokenizer_dir,git("rev-parse","HEAD"))
