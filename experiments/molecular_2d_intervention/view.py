"""Build a standalone comparison and an optional pair-level receipt reader."""
import argparse
import json
import numpy as np

from .prepare import HERE, RESULTS, ORDER, TARGETS, inputs
from .measure import read


def build(inline=False):
    html=(HERE/"view.template.html").read_text()
    report=json.loads((RESULTS/"summary.json").read_text())
    if inline:
        html=html.split("<!-- reader -->")[0]+"</body></html>"
        a,b=html.index("/* standalone */"),html.index("/* inline */")
        html=html[:a]+html[b:]
    else:
        items,phrases=inputs()
        panel=json.loads((RESULTS/"panel/selection.json").read_text())
        pairs=[[[items[p[k]]["subject"],phrases[p[k]][0]] for k in ("i","j")]
               for p in panel["pairs"]]
        scores={}
        for tag in ORDER:
            scores[tag]={}
            for task in TARGETS:
                data=np.load(RESULTS/"raw"/tag/(task+".npz"))
                s=read(data)[0]
                scores[tag][task]={str(k):s[i].reshape(len(pairs),4).tolist()
                                   for i,k in enumerate(data["arms"])}
        html=html.replace("__PAIRS__",json.dumps(pairs).replace("<",r"\u003c"))
        html=html.replace("__SCORES__",json.dumps(scores,separators=(",",":")))
    return html.replace("__REPORT__",json.dumps(report["tasks"],separators=(",",":")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--inline",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    page=build(args.inline)
    if args.inline:
        print(page)
    elif args.write:
        with (RESULTS/"intervention.html").open("x") as f:
            f.write(page)
    elif page!=(RESULTS/"intervention.html").read_text():
        raise ValueError("Viewer changed")
    else:
        print("PASS exact viewer rebuild")
