"""Describe the same fixed choices beyond Top-10. No extra decision rule."""
import csv
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.prepare import digest,save
from .analyze import DOMAINS, FAMILIES, labels, TIER


def summarize(src,dest):
    verify(src)
    with (src/"grid.csv").open() as f:
        grid = [row for row in csv.DictReader(f) if row["arm"]=="live" and row["same"]=="False"]
    fields = ("top1","top10","win","cosine","directional_fit","directional_ceiling",
              "cka","count_alignment","residual")
    summary = {}
    for p in FAMILIES:
        summary[p] = {}
        for d in DOMAINS:
            these = [r for r in grid if r["family"]==p and r["domain"]==d]
            shift = {}
            for panel in (*labels(p),"pooled"):
                rows = [r for r in these if panel=="pooled" or r["panel"]==panel]
                widths = {int(r["dim"]) for r in rows}
                values = {}
                for dim in sorted(widths):
                    g = [r for r in rows if int(r["dim"])==dim]
                    assert len(g)==(1 if d=="counts" else 2)*(2 if panel=="pooled" else 1)
                    # A single ceiling was calculated for both English sets together.
                    values[dim] = {k:float(np.mean([float(r[k]) for r in g])) for k in fields
                        if not (k=="directional_ceiling" and p=="english" and panel!="pooled")}
                shift[panel] = values
            summary[p][d] = shift
    save(dest,dict(tier=TIER,input=digest(src/"manifest.json"),summary=summary))


if __name__=="__main__":
    summarize(*map(Path,sys.argv[1:]))
