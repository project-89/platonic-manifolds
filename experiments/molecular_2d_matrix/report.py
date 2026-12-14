"""Generate the interactive 25-cell grid and export all paired readouts."""
import argparse
import csv
import json
from pathlib import Path


def make(src):
    data = json.loads((src/"analysis/summary.json").read_bytes())
    refs = json.loads((src/"reference/summary.json").read_bytes())
    table = []
    display = {}
    for key, row in data["cells"].items():
        display[key] = {}
        for t, task in row["tasks"].items():
            scores = task["scores"]
            pairs = max(int(s.split("/")[0]) for s in scores)
            geom = task["geometry"]
            entry = dict(pr=row["pr"],m=pairs, gap=geom["real"]["gap"],
                         cka=geom["real"]["cka"],residual=geom["real"]["residual"],
                         token=geom["tokens"]["residual"])
            for label,m in (("all",pairs),("small",768)):
                full = max(int(s.split("/")[1]) for s in scores if s.startswith(str(m)+"/"))
                for tag,r in (("wide",full),("equal",128)):
                    prefix = f"{m}/{r}/"
                    vals = {k.split("/")[-1]:[v["top10"],v["top1"]] for k,v in scores.items()
                            if k.startswith(prefix)}
                    vote = refs[f"{t}/{m}"]
                    vals.update(vote=[vote["top10"],vote["top1"]],r=r,m=m)
                    entry[label+tag] = vals
            display[key][t] = entry
            for method,v in scores.items():
                m,r,control = method.split("/")
                table.append([row["n"],row["d"],t,int(m),int(r),control,data["rows"][t],
                              v["top1"],v["top10"],v["cosine"],data["tier"]])
    with (src/"grid.csv").open("x",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["structures","molecular_dimensions","target","paired","map_dimensions",
                    "arm","candidates","top1","top10","mean_cosine","tier"])
        w.writerows(sorted(table))
    html = Path(__file__).with_name("matrix.template.html").read_text()
    longer = json.loads((src/"more/full.json").read_bytes())["live"]["top10"]
    html = html.replace("__LONG__", f"{longer:.2%}")
    (src/"matrix.html").write_text(html.replace("__NUMBERS__",json.dumps(display,separators=(",",":"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    make(p.parse_args().results)
