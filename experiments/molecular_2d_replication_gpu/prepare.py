"""Make a self-contained two-checkpoint I5 assay using the pinned I4 forward pass."""
import inspect
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from experiments.molecular_2d_gpu import ladder
from experiments.molecular_2d_intervention.maps import RANK, _chart
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.views import rotate, unit
from experiments.molecular_2d_names.maps import controls, _sources
from experiments.molecular_2d_sites.panel import inputs
from experiments.molecular_2d_subspace.study import count_table, dictionaries, pool
from experiments.molecular_2d_triples.maps import spelling
from .panel import HERE, TIER, clean, completion, digest, layout, prompt, save, tokenizer

PANEL = "4c0cfaa0027d72d908a0c0d6582245199d01dc3e7822672863583543de3a50d5"


def permutations(panel):
    shuffles = [controls(2,3)["shuffle"]]
    for seed in range(891686,891689):
        rng = np.random.default_rng(seed)
        while True:
            ix = rng.permutation(768)
            if np.all(ix!=np.arange(768)):
                shuffles.append(ix)
                break
    strata = np.array([t["kind"] for t in panel["triples"]])
    donor = np.empty((len(strata),3),int)
    for k in np.unique(strata):
        ix = np.flatnonzero(strata==k)
        source = controls(len(ix),3)["donor"]
        donor[ix] = ix[source//3]*3+source%3
    return dict(shuffles=np.array(shuffles),donor=donor)


def source_arrays(base, panel, f):
    tr = np.asarray(panel["train"])
    old = inputs()[0]
    refs = [old[i] for i in tr]
    rows = panel["rows"]
    if len(set(tr))!=768 or {r["ik14"] for r in refs} & {r["ik14"] for r in rows}:
        raise ValueError("Reference split")
    physical, words = _sources()
    data = permutations(panel)
    for k in ("live","fixed","fp"):
        data[k+"_x"],center,axes = _chart(physical[k][tr])
        data[k+"_q"] = unit((f[k]-center)@axes)
    # Only original reference names enter the bridges, including the Gaussian dictionaries.
    old_names = [r["subject"] for r in old]
    counts,_,vocab,p,vectors = count_table(base,old_names)
    for code,dictionary in dictionaries(vocab,p,vectors):
        if code!="atlas" and not code.startswith("gaussian"):
            continue
        table = pool(counts[-len(old_names):],dictionary)
        if code in ("atlas","gaussian0"):
            np.testing.assert_array_equal(table,words[code])
        k = "zeronn" if code=="atlas" else code
        z,center,axes = _chart(table[tr])
        data[k+"_x"] = z
        data[k+"_q"] = data["live_q"] @ rotate(data["live_x"],z)[0]
        if code=="atlas":
            data["name_q"] = unit((f[code]-center)@axes)
    names = [r["subject"] for r in refs+rows]
    codes = spelling(names,768)
    data["spelling_x"],center,axes = _chart(codes[:768])
    data["spelling_q"] = unit((codes[768:]-center)@axes)
    return data,names


def prompts(enc,names):
    host,seqs,_,start = layout(enc,names,"name")
    answers = [completion(enc,prompt("unknown","name"),s) for s in names[768:]]
    lengths = np.array(list(map(len,answers))).reshape(-1,3)
    if np.any(lengths!=lengths[:,:1]) or len({tuple(v) for v in answers})!=len(answers):
        raise ValueError("Answer collision or token mismatch")
    ids = np.full((len(answers),lengths.max()),-1,dtype=np.int64)
    for i,v in enumerate(answers):
        ids[i,:len(v)] = v
    return dict(prompts=np.asarray(seqs,dtype=np.int64),host=np.asarray(host,dtype=np.int64),
                start=np.array(start),ids=ids.reshape(len(lengths),3,-1),lengths=lengths)


def build(dest,base,tok,panel_path,features,commit):
    if digest(panel_path)!=PANEL:
        raise ValueError("Wrong panel")
    panel = json.loads(panel_path.read_bytes())
    verify(features)
    if json.loads((features/"lock.json").read_bytes())["panel"]!=PANEL:
        raise ValueError("Feature mismatch")
    dest.mkdir()
    with np.load(features/"features.npz") as f:
        data,names = source_arrays(base,panel,f)
    data.update(prompts(tokenizer(tok,"qwen"),names))
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite inputs")
    np.savez_compressed(dest/"inputs.npz",**data)
    specs = json.loads((ladder.HERE/"models.json").read_bytes())
    save(dest/"models.json",{s:specs[s] for s in ("7","14")})
    math = "import numpy as np\nfrom scipy.linalg import eigh, svd\nRANK = %d\n\n"%RANK
    math += "\n\n".join(inspect.getsource(fn) for fn in (unit,rotate,_chart))
    (dest/"numerics.py").write_text(math)
    # Retain the pilot checkpoint, hook, full scoring loop, causality and runtime checks.
    source = inspect.getsource(ladder)
    source = source[:source.index("if __package__:")] + "from projection import geometry, project\n\n" + source[source.index("HERE = "):]
    source = source[:source.index("def project(")] + source[source.index("def checkpoint("):]
    if source.count('cosines=geo["cosines"]')!=1:
        raise ValueError("Changed pilot geometry field")
    (dest/"ladder.py").write_text(source.replace('cosines=geo["cosines"]','residual=geo["residual"]'))
    for name in ("projection.py","PROTOCOL.md"):
        (dest/name).write_bytes((HERE/name).read_bytes())
    pins = {p.name:digest(p) for p in sorted(dest.iterdir())}
    save(dest/"bundle.json",dict(commit=commit,tier=TIER,panel=PANEL,files=pins,
                                 features=digest(features/"manifest.json")))
    archive = dest.with_suffix(".zip")
    with ZipFile(archive,"x",ZIP_DEFLATED) as z:
        for p in sorted(dest.iterdir()):
            z.writestr(ZipInfo(p.name),p.read_bytes(),compress_type=ZIP_DEFLATED)
    print(archive.name,digest(archive))


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]),clean())
