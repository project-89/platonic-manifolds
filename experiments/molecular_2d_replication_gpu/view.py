"""Render the two prespecified questions from the checked report, without a server."""
import argparse
import json
from pathlib import Path


def build(source,inline=False):
    report = json.loads((source/"report.json").read_bytes())
    template = Path(__file__).with_name("view.html").read_text()
    if inline:
        template = template[:template.index("/* offline */")]+template[template.index("/* shared */"):]
    records = {}
    for kind,stratum in report["strata"].items():
        rows = []
        for v in stratum["contrasts"]:
            means = stratum["models"][v["size"]][v["endpoint"]]
            rows.append(dict(test=v["endpoint"],control=v["control"],delta=v["mean"],
                             lo=v["low"],hi=v["high"],p=v.get("p_holm"),
                             correct=means[v["arm"]]["mean"],other=means[v["control"]]["mean"]))
        full = "14" in report["switches"]
        switch = report["switches"]["14"][kind]["zeronn"] if full else report["switches"]["7"][kind]["live"]
        records[kind] = dict(rows=rows,n=stratum["n"],groups=stratum["groups"],
                             changes=switch,full=full)
    return template.replace("/* DATA */",json.dumps(records,separators=(",",":")))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--inline",action="store_true")
    args = cli.parse_args()
    args.out.write_text(build(args.source,args.inline))
