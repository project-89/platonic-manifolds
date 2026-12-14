"""Generate the interactive comparison only from the archived result summary."""
import json
from pathlib import Path
import sys


def report(folder,out):
    s=json.loads((folder/"analysis/summary.json").read_bytes())
    compact={}
    for t in ("atlas","counts","fixed","fp"):
        a=s["direct"]["counts" if t=="counts" else "atlas"]["test"]["cka"]
        x=a["links"][t if t in ("fixed","fp") else "live"]
        table={}
        for rank,row in s["transfer"][t].items():
            test=row["test"]
            table[rank]=[[round(test[k+"_to_"+k][d]-test[j+"_to_"+k][d],7)
                          for d in ("chebi_to_ncit","ncit_to_chebi","mean")]
                         for k,j in (("s","f"),("f","s"))]
        compact[t]=dict(bars=[[round(x[c+i],7) for c in "cn"] for i in "sf"],
                        text=[round(a["text"][k],7) for k in ("cs_ns","cf_nf","cs_nf","cf_ns")],
                        gains=table)
    template=Path(__file__).with_name("report.template.html").read_text()
    with out.open("x") as h:
        h.write(template.replace("__DATA__",json.dumps(compact,separators=(",",":"))))


if __name__=="__main__":
    report(*map(Path,sys.argv[1:]))
