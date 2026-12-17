"""Self-contained comparison of the prespecified scores and exact probe wording."""
import json
from pathlib import Path
import sys

from .panel import HERE, verify


def report(analysis, out):
    verify(analysis)
    data = json.loads((analysis/"decision.json").read_bytes())
    variants = json.loads((HERE/"prompts.json").read_bytes())
    stats = {key:{mode:row[mode] for mode in ("individual","assigned")}
             for key,row in data["per_wording"].items()}
    for key in ("unfamiliar","familiar","example"):
        row = data["results"][key]
        stats[key] = dict(individual=row["individual"],assigned=row["assigned"],
                          individual_ci=row["single"]["interval"],assigned_ci=row["assignment"]["interval"])
    controls = data["results"]["unfamiliar"]["controls"]
    content = dict(n=data["n"],variants=variants,stats=stats,controls=controls)
    page = (HERE/"comparison.html.in").read_text()
    with out.open("x") as f:
        f.write(page.replace("@DATA@",json.dumps(content,sort_keys=True)))


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
