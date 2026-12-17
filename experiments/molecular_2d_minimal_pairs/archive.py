"""Package the L7 runs with their locks. Exclude only local compiled helpers."""
from pathlib import Path
from shutil import copyfile,copytree
import sys

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest


def archive(work,out):
    out.mkdir()
    for source,target in (("panel","panel"),("raw","raw"),("raw_analysis","analysis"),
                          ("wording","wording")):
        verify(work/source)
        copytree(work/source,out/target,ignore=lambda _,files:[s for s in files if s.endswith(".so")])
    copyfile(work/"wording.json",out/"wording.json")


def seal(out):
    with (out/"receipts.sha256").open("x") as f:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name!="receipts.sha256":
                print(digest(p),p.relative_to(out),sep="  ",file=f)


if __name__=="__main__":
    {"archive":archive,"seal":seal}[sys.argv[1]](*map(Path,sys.argv[2:]))
