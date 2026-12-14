"""Render a self-contained comparison from the raw-score analysis."""
import argparse
import json
from pathlib import Path
from statistics import mean


def report(root,out):
    result={}
    for k,p in json.loads((root/"analysis/summary.json").read_bytes())["panels"].items():
        summary={"size":p["size"],"pairs":p["pairs"],"views":{}}
        for arm in ("atlas","counts","gaussian","permute","fixed","fingerprint"):
            members=[m for code,m in p["views"].items() if code.startswith(arm)]
            summary["views"][arm]={key:[mean(m[key][metric] for m in members)
                                        for metric in ("cka","matched")] for key in members[0]}
        result[k]=summary
    template=Path(__file__).with_name("report.template.html").read_text()
    with out.open("x") as f:
        f.write(template.replace("__DATA__",json.dumps(result,separators=(",",":"))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report(a.root,a.out)
