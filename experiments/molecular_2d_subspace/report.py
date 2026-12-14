"""Compact data for the local, network-free report."""
import argparse
import json
from pathlib import Path
from statistics import mean


def report(root, dest):
    summary=json.loads((root/"analysis/summary.json").read_bytes())
    oracle=json.loads((root/"oracle.json").read_bytes())["panels"]
    match=json.loads((root/"pairing.json").read_bytes())["panels"]
    records=[]
    for name,label in (("description","English"),("source","Source"),("iupac","Name")):
        for half in "AB":
            key=name+"_"+half
            row=summary["panels"][key]
            raw,proj=row["native"]["arms"],row["projection"]["arms"]
            record=dict(label=label+" "+half,ceiling=oracle[key]["atlas"]["best_cosine"])
            record["pairs"]=[match[key]["atlas"][k] for k in ("correct","mismatch","excess")]+[match[key]["counts"]["excess"]]
            for code in ("cka","original","extended"):
                record[code]=[raw["atlas"][code],raw["counts"][code]]+[
                    mean(v[code] for k,v in raw.items() if k.startswith(f))
                    for f in ("gaussian","permute")]
            record["widths"]={k:[v["cosine"],v["cka"],v["distortion"],
                                 proj["counts"][k]["cka"],proj["shuffled"][k]["cosine"]]
                             for k,v in proj["atlas"].items()}
            records.append(record)
    template=Path(__file__).with_name("report.template.html").read_text()
    with dest.open("x") as f:
        f.write(template.replace("__DATA__",json.dumps(records,separators=(",",":"))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    a=parser.parse_args()
    report(a.root,a.dest)
