"""Render the fixed primary comparison and the two distinct scaling questions."""
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.graph import verify

METRICS = ("top10","top1","win","local1","cka","matched","cosine")
DOMAINS = ("chemistry","general","scrambled","counts")


def report(src,out):
    verify(src)
    groups = defaultdict(list)
    with (src/"grid.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["category"]!="literature" or row["arm"]!="live" or row["panel"].startswith("to_"):
                continue
            group = row["panel"].split("_")[0]
            key = "/".join((group,row["mask"],row["millions"],row["dim"]))
            groups[key,row["domain"]].append([float(row[k]) for k in METRICS])
    data = {}
    for (key,domain),rows in groups.items():
        data.setdefault(key,{})[domain] = np.mean(rows,axis=0).tolist()
    result = json.loads((src/"decision.json").read_text())
    for group,d in product(("fresh","english"),DOMAINS):
        expected = result["top10"]["fresh" if group=="fresh" else "prior"][d]
        np.testing.assert_allclose(data[group+"/common/100/1024"][d][0],expected,rtol=0,atol=1e-14)
    data["curves"] = json.loads((src/"cutoffs.json").read_text())["topk"]
    data["contrasts"] = result["fresh_contrasts"]
    data["wrong"] = result["top10"]["fresh"]["chemistry"]-result["secondary"]["wrong"]["gain"]
    page = Path(__file__).with_name("comparison.html.in").read_text()
    with out.open("x") as f:
        f.write(page.replace("__DATA__",json.dumps(data,allow_nan=False,separators=(",",":"))))


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
