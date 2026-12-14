"""Render a portable stage comparison from the archived M2D-02 results."""

import json
from pathlib import Path

from .experiment import STAGES
from .representations import METHODS, POOLS, ROOT

RESULTS = ROOT / "results/molecular_2d_geometry"
LABELS = ("E7c mixture", "ECFP4", "MACCS", "Atom pairs", "Bond heat", "Equal mixture")


def render():
    summary = json.loads((RESULTS / "summary.json").read_bytes())
    table = {}
    for label, method in zip(LABELS, METHODS, strict=True):
        table[label] = {}
        for pool in POOLS:
            rows = summary["methods"][method][str(pool)]["scores"]
            table[label][pool] = [[round(rows[k][m] * 100, 7)
                                  for m in ("macro", "neighbor_retention")] for k in STAGES]
    return HTML.replace("STUDY_DATA", json.dumps(table, separators=(",", ":")))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>M2D-02 · Molecular geometry by stage</title>
<style>
:root{color-scheme:light dark;--fg:var(--foreground,CanvasText);--sub:var(--muted-foreground,light-dark(#546276,#bcc2ce));--tone:light-dark(#087b70,#50d7c6);--axis:var(--border,light-dark(#d3dbe5,#465062));--base:light-dark(#5559b2,#a9afff)}
body{margin:0;font:14px/1.4 var(--font-sans,system-ui,sans-serif);color:var(--fg);font-variant-numeric:tabular-nums}
main{max-width:780px;margin:auto}
small,footer,.legend,.top{color:var(--sub);font-size:12px}
header,nav,.legend{display:flex;gap:6px 12px;flex-wrap:wrap;justify-content:space-between;align-items:center}
h2{font-size:17px;font-weight:620;letter-spacing:-.3px;margin:0}
nav{margin:14px 0;justify-content:flex-start}
select,button{background:transparent;color:inherit;cursor:pointer;font:inherit;font-size:13px;padding:6px 9px;border:1px solid var(--axis);border-radius:6px}
option{color:CanvasText;background:Canvas}
button[aria-pressed=true]{color:var(--tone);border-color:var(--tone);background:color-mix(in srgb,var(--tone) 10%,transparent)}
.row,.top{display:grid;align-items:center;gap:10px;grid-template-columns:128px 1fr 58px 72px 58px}
.row{height:34px;font-size:13px}
.top{padding-bottom:6px;border-bottom:1px solid var(--axis)}
.row>span:not(:first-child),.top>span:not(:first-child){text-align:right}
.bar{height:12px;background:color-mix(in srgb,var(--axis) 35%,transparent);border-radius:3px;position:relative}
.fill{display:block;background:var(--tone);height:100%;border-radius:3px}
.mark{position:absolute;top:-4px;bottom:-4px;width:1px;background:var(--base)}
#rows .row:first-child .fill{background:var(--base)}
#rows .row:last-child{font-weight:640}
.legend{margin-top:10px;border-top:1px solid var(--axis);padding-top:9px;justify-content:flex-start}
footer{margin-top:6px}
@media(max-width:510px){.row,.top{grid-template-columns:83px 1fr 41px 40px 38px;gap:5px;font-size:11px}
.top,small,footer,.legend{font-size:11px}nav{gap:4px}select,button{font-size:11px;padding:5px}h2{font-size:15px}}
</style>
<main>
<header><h2>Which step changes the vote?</h2><small>2D molecules · Exploratory</small></header>
<small>1,011 molecules · 27 classes · 768 structures per training graph · 128 dimensions</small>
<nav aria-label="Comparison settings">
<select id="input" aria-label="Molecular representation"></select>
<button data-n="128">128 labels</button><button data-n="768">768 labels</button></nav>
<div class="top"><span>Step</span><span></span><span>Recall</span><span>Δ pp</span><span>Kept</span></div>
<div id="rows" aria-live="polite"></div>
<div class="legend">The vertical line marks direct recall. Δ is the change from the previous step in percentage points.</div>
<footer>Recall weights each class equally. Kept shows the share of the original ten neighbors that still vote. The same queries appear at every step. All 90 fits reached the iteration cap.</footer>
</main>
<script>
const data=STUDY_DATA;
const labels=['Direct 2D','Dense profile','Top 25','Degree scaled','Projection','Settled','Live CLR']
const input=document.getElementById('input')
for(const key of Object.keys(data))input.add(new Option(key,key))
let n='128'
function draw(){
 const vals=data[input.value][n], scale=n==='128'?14:26
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.n===n))
 document.getElementById('rows').innerHTML=vals.map(([score,kept],i)=>{
 const delta=i?score-vals[i-1][0]:0
 const change=i?(delta>0?'+':'')+delta.toFixed(2):'—'
 return '<div class="row"><span>'+labels[i]+'</span><div class="bar">'+
 '<i class="fill" style="width:'+100*score/scale+'%"></i>'+
 '<i class="mark" style="left:'+100*vals[0][0]/scale+'%"></i></div>'+
 '<span>'+score.toFixed(2)+'%</span><span>'+change+'</span><span>'+kept.toFixed(0)+'%</span></div>'
 }).join('')
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{n=b.dataset.n;draw()})
input.onchange=draw
draw()
</script></html>"""


if __name__ == "__main__":
    print(render())
