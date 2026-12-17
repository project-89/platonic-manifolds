"""Generate the offline interactive exhibit and the paper figure from the same tables."""
import json
import math
import os
from pathlib import Path
import sys

from experiments.molecular_2d_matrix.graph import verify

PANELS = {"english":"English descriptions","ncit":"ChEBI ↔ NCIt","wiki":"ChEBI ↔ Wikipedia"}
WIDTHS = [512,1024,2048,3072,4096]
SERIES = {"chemistry":("Chemistry","#096866","o","-"),
          "general":("Broader science","#bd561e","s","--"),
          "scrambled":("Shuffled words","#63609b","^",":")}
TESTS = {"shuffled_fit":"Shuffled pairs","narrow":"2,048D","general":"Broader science",
         "scrambled":"Shuffled words","counts":"Weighted counts","fixed":"Fixed edges"}


def figure(data,dest):
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    import numpy as np
    ink,muted,rule = "#142f40","#4c6171","#dae1e5"
    plt.rcParams.update({"font.size":8.5,"text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":rule,
                         "xtick.color":muted,"ytick.color":muted,"xtick.major.size":0,"ytick.major.size":0,
                         "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"font.family":"DejaVu Sans"})
    fig = plt.figure(figsize=(8,5.55))
    axes = [fig.add_axes([.073+.321*i,.542,.263,.298]) for i in range(3)]
    fig.text(.025,.96,"A    Can a wider map find the right description?",fontsize=11,weight="bold")
    for i,(p,ax) in enumerate(zip(PANELS,axes)):
        panel = data["accuracy"][p]
        n = 256 if p=="english" else data["contrasts"][p]["narrow"]["n"]
        ax.set_title(PANELS[p]+"  ·  "+str(n)+" choices",loc="left",size=8.7,weight="bold",pad=6)
        for key,(label,color,mark,style) in SERIES.items():
            y = [100*panel[f"{key}_{w}"]["top10"] for w in WIDTHS]
            ax.plot(WIDTHS,y,marker=mark,color=color,linestyle=style,lw=1.45,ms=4,zorder=3,label=label)
        ax.axhline(100*panel["counts_0"]["top10"],color=ink,lw=1.1,ls="-.",label="Weighted counts")
        ax.axhline(1000/n,color="#778792",lw=1,label="Chance")
        ax.set_xticks(WIDTHS,["512","1k","2k","3k","4k"])
        ax.grid(axis="y",color=rule,lw=.55)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(mt.MaxNLocator(5,integer=True))
        if not i:
            ax.set_ylabel("Top-10 hits (%)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.012,.944),
               ncol=5,frameon=False,columnspacing=1.55,handlelength=2.5,handletextpad=.55,fontsize=8.25)
    fig.text(.523,.464,"Language dimensions  (1k = 1,024)",ha="center",color=muted,fontsize=8.3)
    fig.text(.025,.40,"B    What does chemistry at 4,096 dimensions add?",fontsize=11,weight="bold")
    plots = [fig.add_axes([.23+.393*i,.094,.335,.235]) for i in range(2)]
    limit = 5*math.ceil(max(abs(v)*100 for p in ("ncit","wiki")
                         for x in data["contrasts"][p].values() for v in x["interval"])/5)
    for i,(p,ax) in enumerate(zip(("ncit","wiki"),plots)):
        ax.set_title(PANELS[p],loc="left",size=9,weight="bold")
        ax.axvline(0,color=muted,lw=.9)
        for j,key in enumerate(TESTS):
            c = data["contrasts"][p][key]
            mid = 100*c["gain"]
            lo,hi = 100*np.array(c["interval"])
            ax.plot([lo,hi],[j,j],lw=1.4,color=ink)
            ax.scatter(mid,j,marker="o",color=SERIES["chemistry"][1],s=21,zorder=3)
        ax.set_yticks(list(range(6)),list(TESTS.values()) if i==0 else [])
        ax.set_ylim(5.6,-.6)
        ax.set_xlim(-limit,limit)
        ax.xaxis.set_major_locator(mt.MaxNLocator(5,symmetric=True,integer=True))
        ax.grid(axis="x",color=rule,lw=.55)
    fig.text(.587,.022,"Difference in Top-10 hits (percentage points)  ·  Paired 95% intervals",
             color=muted,ha="center",fontsize=8.3)
    for ext in ("pdf","png"):
        fig.savefig(dest/("transfer."+ext),dpi=200)
    plt.close(fig)


def main(src,dest):
    verify(src)
    data = json.loads((src/"decision.json").read_bytes())
    template = Path(__file__).with_name("comparison.html.in").read_text()
    obj = dict(results=data,labels=PANELS,dims=WIDTHS,tests=TESTS)
    (dest/"comparison.html").write_text(template.replace("__RESULTS__",json.dumps(obj,separators=(",",":"))))
    figure(data,dest)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
