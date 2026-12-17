"""Figures from saved score summaries. Keep the post hoc comparisons separate."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from experiments.molecular_2d_matrix.graph import verify

TITLES = {"9-17":"F / Cl","9-35":"F / Br","17-35":"Cl / Br","all":"All pairs"}
TYPES = {"chemistry":"Chemistry","general":"Broader science","scrambled":"Shuffled words","counts":"Word counts"}


def data(src):
    verify(src)
    result = json.loads((src/"decision.json").read_bytes())
    edits = json.loads((src.parent/"wording.json").read_bytes())
    with (src/"grid.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["reader"]=="role" and r["arm"]=="live"]
    def value(source,style,domain,g):
        arm = [r for r in rows if (r["origin"],r["style"],r["domain"],r["substitution"])==
               (source,style,domain,g)]
        assert len(arm)==(1 if domain=="counts" else 2)
        return {k:float(np.mean([float(r[k]) for r in arm])) for k in ("assignment","single","both")}
    views = {s+"_"+t:{g:{d:value(s,t,d,g) for d in TYPES} for g in TITLES}
             for s in ("prose","iupac") for t in ("names","symbols")}
    return dict(views=views,edits={k:edits["results"][k]["chemistry"] for k in
                  ("original","collapsed","targeted")},labels=TYPES,direct=result["direct"]["live"],
                primary=result["assignment"],pooled=result["pooled"]["assignment"])


def draw(d,out):
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    dark,teal,orange,muted,rule = "#152d3a","#006f68","#a14922","#526a7b","#d9e2e5"
    plt.rcParams.update({"font.size":8.7,"font.family":"DejaVu Sans","text.color":dark,
        "axes.labelcolor":dark,"axes.edgecolor":rule,"xtick.color":muted,"ytick.color":dark,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "xtick.major.size":0,"ytick.major.size":0,"pdf.fonttype":42})
    fig = plt.figure(figsize=(7.5,5.85))
    a = fig.add_axes([.30,.667,.605,.222])
    b = fig.add_axes([.30,.374,.605,.184])
    c = fig.add_axes([.30,.096,.605,.169])
    fig.text(.02,.953,"A    Pair assignment with identical words in both answers",size=11,weight="bold")
    fig.text(.02,.919,"Chance is 50%. Only the direct control sees labeled examples of these changes.",color=muted)
    fig.text(.02,.599,"B    Does the test depend on which atom changes?",size=11,weight="bold")
    fig.text(.02,.31,"C    Changing only the systematic reference names  ·  post hoc",size=11,weight="bold")
    for ax in (a,b,c):
        ax.set_xlim(0,100)
        ax.set_xticks(np.arange(0,101,10))
        ax.grid(axis="x",lw=.6,color=rule)
        ax.axvline(50,ls="--",lw=.9,color=muted)
        ax.tick_params(axis="y",pad=8)
    def strip(ax,labels,values,colors):
        ax.set_yticks(range(len(labels)),labels)
        ax.set_ylim(len(labels)-.52,-.48)
        for j,(v,color) in enumerate(zip(values,colors)):
            x = 100*v["mean"]
            lo,hi = 100*np.array(v["interval"])
            ax.plot([lo,hi],[j,j],lw=1.65,color=color,zorder=3)
            ax.scatter(x,j,s=32,color=color,clip_on=False,zorder=4)
            ax.text(103,j,f"{x:.1f}%",va="center",ha="left",color=color,weight="bold",size=8.5)
    strip(a,["Whole sentence, all ties","English, roles supplied","Systematic, roles supplied","Direct structural control"],
          [dict(mean=d["pooled"],interval=[.5,.5]),d["primary"],d["edits"]["original"],d["direct"]],
          [muted,teal,orange,dark])
    b.set_yticks([0,1,2],list(TITLES.values())[:3])
    b.set_ylim(2.55,-.55)
    for s,label,color,marker,dy in (("prose","English",teal,"o",-.095),("iupac","Systematic",orange,"s",.095)):
        x = [d["views"][s+"_names"][key]["chemistry"]["assignment"]*100 for key in list(TITLES)[:3]]
        b.scatter(x,np.arange(3)+dy,s=25,marker=marker,color=color,label=label,zorder=4)
    b.legend(loc="center right",bbox_to_anchor=(-.18,.5),frameon=False,borderaxespad=0,handletextpad=.3)
    strip(c,["Original spellings","One shared spelling","Swap the two spellings"],list(d["edits"].values()),
          [orange,muted,dark])
    c.set_xlabel("Correct assignments (%)  ·  Lines show conditional 95% intervals",labelpad=5)
    for ext in ("pdf","png"):
        fig.savefig(out/("assignment."+ext),dpi=180)
    plt.close(fig)


def main(src,out):
    d = data(src)
    html = Path(__file__).with_name("comparison.html.in").read_text()
    (out/"comparison.html").write_text(html.replace("__DATA__",json.dumps(d,separators=(",",":"))))
    draw(d,out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
