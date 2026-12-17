"""Print figure for the follow-up note. Build entirely from the raw-rank replay tables."""
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from experiments.molecular_2d_matrix.graph import verify

INK,TEAL,RUST,MUTED,RULE = "#192B39","#006B63","#A24322","#435E6D","#D5E1E2"
SERIES = dict(chemistry=("Chemistry",TEAL,"o","-"),general=("Broader science",RUST,"s","--"),
              scrambled=("Shuffled chemistry",MUTED,"^",":"))


def main(src,dest):
    verify(src)
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    decision = json.loads((src/"decision.json").read_text())
    with (src/"grid.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["category"]=="literature" and
                r["arm"]=="live" and r["panel"].startswith("fresh")]

    def value(d,mask,n,k):
        values = [float(r["top10"]) for r in rows if r["domain"]==d and r["mask"]==mask
                  and int(r["millions"])==n and int(r["dim"])==k]
        assert len(values)==(2 if n==200 else 4)
        return 100*np.mean(values)

    plt.rcParams.update({"font.size":8.6,"font.family":"DejaVu Sans","text.color":INK,
        "axes.labelcolor":INK,"axes.edgecolor":RULE,"xtick.color":MUTED,"ytick.color":MUTED,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "xtick.major.size":0,"ytick.major.size":0,"pdf.fonttype":42})
    fig=plt.figure(figsize=(7.2,5.45))
    a,b,c = (fig.add_axes(rect) for rect in ((.09,.525,.395,.307),(.57,.525,.39,.307),(.30,.105,.66,.244)))
    legend = []
    for d,(label,color,marker,style) in SERIES.items():
        for ax in [a,b]:
            if ax is a:
                if d=="scrambled":
                    continue
                ys = [value(d,"ladder",n,1024) for n in [10,100,200]]
            else:
                ys = [value(d,"common",100,k) for k in [256,512,1024,2048]]
            ax.plot(range(len(ys)),ys,color=color,ls=style,lw=1.7,marker=marker,
                    markerfacecolor=color if d=="chemistry" else "white",markersize=4.5)
        legend.append(Line2D([],[],ls=style,color=color,marker=marker,lw=1.6,markersize=4.5,
                 markerfacecolor=color if d=="chemistry" else "white",label=label))
    for ax,xs,title in [(a,["10M","100M","200M*"],"A   More text at 1,024 dimensions"),
                        (b,["256","512","1,024","2,048"],"B   More dimensions at 100M tokens")]:
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.65,color=RULE)
        ax.set_ylim(10,20.2)
        ax.set_xlim(-.15,len(xs)-.85)
        ax.set_yticks([10,12,14,16,18,20])
        ax.set_xticks(range(len(xs)),xs)
        ax.set_title(title,loc="left",fontsize=9.3,fontweight="bold",pad=8)
    a.set_ylabel("Top-10 accuracy (%)",labelpad=5)
    a.set_xlabel("Tokens per map")
    b.set_xlabel("Language dimensions")
    base = decision["top10"]["fresh"]["counts"]*100
    b.axhline(base,ls=(0,(6,3)),lw=.9,color=INK)
    b.text(.975,base+.22,"Weighted counts",ha="right",va="bottom",fontsize=7.8,transform=b.get_yaxis_transform())
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.52,.995),ncol=3,frameon=False)
    fig.text(.09,.38,"C   Chemistry minus each comparison at 100M tokens and 1,024 dimensions",weight="bold",fontsize=9.3)
    labels = ["Broader science","Shuffled chemistry","Weighted counts","Shuffled reference pairs"]
    cases = [decision["fresh_contrasts"][d] for d in ("general","scrambled","counts")]+[decision["secondary"]["wrong"]]
    c.axvline(0,color=MUTED,lw=.8)
    c.grid(axis="x",color=RULE,lw=.65)
    c.set_axisbelow(True)
    for i,v in enumerate(cases):
        lo,hi = 100*np.array(v["interval"])
        mid = 100*v["gain"]
        c.errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt="o",color=TEAL,ms=4.6,capsize=2.5,lw=1.5)
    c.set_yticks(range(4),labels)
    c.set_xlim(-8,16)
    c.set_xticks(range(-8,17,4))
    c.set_ylim(3.55,-.55)
    c.set_xlabel("Difference in Top-10 accuracy (percentage points)")
    fig.text(.09,.007,"* Pooled samples. Intervals resample molecules, with article samples and candidates held fixed.",fontsize=7.8,color=MUTED)
    for ext in ("pdf","png"):
        with (dest/("scaling."+ext)).open("xb") as f:
            fig.savefig(f,format=ext,dpi=220)
    plt.close(fig)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
