"""Make a standalone, self-contained browser for the prespecified L4 comparisons."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np


def report(src,dest):
    groups = defaultdict(list)
    with (src/"grid.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in ("live","text"):
                continue
            label,scale = row["domain"],row["scale"].rstrip("ab")
            mode = row["mask"]
            if mode=="permuted":
                label,mode = "reassigned","common"
            if scale=="control":
                scale="10"
            panel = row["panel"].rsplit("_",1)[0]
            groups[(panel,scale,row["dim"],mode,label)].append(row)
    data = {}
    for (panel,scale,dim,mode,label),rows in groups.items():
        vals = [round(float(np.mean([float(r[k]) for r in rows])),7) if rows[0].get(k) else None
                for k in ("top10","top1","win","local1","cka","masked_residual","coverage","cosine")]
        data.setdefault("/".join((panel,scale,dim,mode)),{})[label]=vals
    data["curves"] = json.loads((src.parent/"sensitivity.json").read_text())["english_curves"]
    contents = Path(__file__).with_name("comparison.html.in").read_text()
    with dest.open("x") as f:
        f.write(contents.replace("__DATA__",json.dumps(data,separators=(",",":"),allow_nan=False)))


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
