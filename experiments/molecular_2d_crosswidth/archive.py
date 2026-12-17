"""Save non-prose provenance, all rank rows and compact article lists."""
import gzip
import json
from pathlib import Path
from shutil import copyfile, copytree
import sys

from experiments.molecular_2d_matrix.prepare import digest,save
from experiments.molecular_2d_matrix.graph import verify
from .screen import lines


def archive(work,out):
    out.mkdir()
    for name in ("panel","screen","selection","text","banks","wiki"):
        root = work/name
        dest = out/name
        dest.mkdir()
        verify(root)
        for p in sorted(root.glob("*.json")):
            target = dest/p.name
            if name=="text" and p.stem not in ("manifest","lock","setup"):
                with target.with_suffix(".json.gz").open("xb") as output:
                    with gzip.GzipFile(filename="",mode="wb",fileobj=output,mtime=0) as f:
                        f.write(p.read_bytes())
            else:
                copyfile(p,target)
        if name in ("panel","selection"):
            copyfile(root/"physical.npz",dest/"physical.npz")
    keys = ("role","key","pageid","page_title","revid","url","timestamp","author","license",
            "chebi_id","chebi_url","chebi_license","sha256","batch")
    save(out/"wiki/credits.json",[{k:r[k] for k in keys}
         for group in ("fit","multi") for r in lines(work/"wiki"/(group+".jsonl"))])
    for src,dst in (("scores","raw"),("scores_analysis","analysis"),("permutations","permutations")):
        verify(work/src)
        copytree(work/src,out/dst)
    copyfile(work/"permutations.json",out/"permutations.json")


def seal(out):
    with (out/"receipts.sha256").open("x") as f:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name!="receipts.sha256":
                print(digest(p),p.relative_to(out),sep="  ",file=f)


if __name__=="__main__":
    {"archive":archive,"seal":seal}[sys.argv[1]](*map(Path,sys.argv[2:]))
