"""Render the two locked selector comparisons and resolve the molecular roster."""
import argparse
import csv
from io import StringIO
import json

from experiments.molecular_2d_anchors.bundle import ROOT
from experiments.molecular_2d_anchors.measure import HISTORY, checked, panel
from .prepare import HERE, design, digest


def roster():
    ref = json.loads(checked(ROOT/"experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json",
                             HISTORY))["items"]
    train = panel()["train"]
    _, sets = design()
    buf = StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["i5_reference_index","cohort_index","chembl_id","name","connectivity_key","also_individual"])
    for ix in sets[0]:
        j = train[ix]
        rec = ref[j]
        w.writerow([ix,j,rec["chembl_id"],rec["subject"],rec["ik14"],int(ix in sets[1])])
    return buf.getvalue()


def comparison():
    report = json.loads((HERE/"report.json").read_bytes())
    geo = report["geometry"]
    def point(label, means, interval=None):
        row = [label, means["individual"], means["local5"]]
        if interval:
            row.extend([interval["low"],interval["high"]])
        return row
    data = {}
    for tag in ("primary","similar"):
        x = report[tag]
        data[tag] = [
            point("Whole molecule", geo[tag+"_individual"]),
            point("Difference between candidates", geo[tag+"_contest"]),
            point("Qwen 2.5–7B", x["state"]["means"], x["state"]["vs_individual"]),
            point("ZeroNN", x["atlas"]["means"], x["atlas"]["vs_individual"])]
    return PAGE.replace("DATA_HERE",json.dumps(data,allow_nan=False))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Choosing 96 molecular anchors</title>
<style>
:root{--geo:var(--chart-2,#047d76);--ret:var(--chart-1,#2b66c4);--line:var(--border,#c7d0d5);--dim:var(--muted-foreground,#566272)}
*{box-sizing:border-box}
body{font:14px/1.38 var(--font-sans,system-ui,sans-serif);font-variant-numeric:tabular-nums;color:var(--foreground,#202a35);margin:0}
header,.legend,.buttons{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
header{justify-content:space-between;gap:8px}
b{font-size:15px}
button{border:1px solid var(--line);color:inherit;background:none;padding:5px 9px;border-radius:var(--radius,6px);font:inherit;font-size:12px;cursor:pointer}
button[aria-pressed=true]{background:var(--foreground,#1d2932);color:var(--background,#fff);border-color:transparent}
p,.legend{color:var(--dim);font-size:12px;margin:6px 0}
h3{font-size:12px;font-weight:600;margin:11px 0 1px}
.line{display:grid;grid-template-columns: minmax(145px,1.24fr) minmax(132px,1fr) minmax(148px,1.4fr) 70px;align-items:center;gap:7px}
.row{min-height:44px;border-bottom:1px solid var(--line)}
.track{height:39px;position:relative;background:linear-gradient(90deg,transparent calc(50% - .5px),var(--dim) calc(50% - .5px),var(--dim) calc(50% + .5px), transparent calc(50% + .5px))}
.tick{height:2px;position:absolute;top:19px;background:currentColor}
.dot{height:10px;width:10px;position:absolute;top:15px;transform:translateX(-50%);background:currentColor;border-radius:50%}
.range{height:10px;top:15px;border-inline:1.5px solid currentColor;background:linear-gradient(transparent 4px,currentColor 4px,currentColor 6px,transparent 6px)}
.axis{display:flex;justify-content:space-between;font-size:11px;color:var(--dim)}
.value{text-align:right;white-space:nowrap;font-size:13px}
.change{text-align:right;font-size:14px;font-weight:600}
.foot{margin-top:11px;max-width:75ch}
@media(max-width:565px){
.line{grid-template-columns:1fr 75px;gap:2px 7px}
.label{font-size:13px;grid-column:1}.value{grid-column:2;justify-self:end}
.row{padding:6px 0}.track{height:34px}
.legend{display:none}.axis{grid-column:1}.axisLabel{display:none}
.row .label{max-width:calc(100vw - 177px)}.row .value{align-self:center}
}
</style></head><body>
<header><b>Choosing 96 molecular anchors</b><div class="buttons">
<button data-tag="primary" aria-pressed="true">259 triples</button><button data-tag="similar" aria-pressed="false">130 close pairs</button>
</div></header>
<p id="caption"></p>
<div class="line legend"><span>Measure</span><span class="value">Individual → Local</span><span style="text-align:center">Change in points</span><span class="change"></span></div>
<div id="plot" aria-live="polite"></div>
<div class="line"><span class="axisLabel"></span><span class="axisLabel"></span><div class="axis"><span>−8</span><span>0</span><span>+8</span></div><span></span></div>
<p class="foot">Individual → Local compares anchors chosen for whole molecules with anchors chosen for five-neighbor differences. Lines through the retrieval estimates give paired 95% intervals across name stems. Values are in percentage points.</p>
<p>Preliminary / exploratory · Molecular queries matched to candidate name vectors.</p>
<script>
const data=DATA_HERE;
const pct=x=>(100*x).toFixed(2)+'%', pos=x=>50+625*x;
function draw(tag){
 document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.tag===tag));
 document.getElementById('caption').textContent=tag==='primary'?
 '777 molecules · Three names per query · Chance 33.33%':
 '260 different molecules · Two names per query · Chance 50%';
 let html='';
 data[tag].forEach(([label,before,after,lo,hi],i)=>{
  if(i===0)html+='<h3>Squared molecular length retained</h3>';
  if(i===2)html+='<h3>Correct name retrieved</h3>';
  const delta=after-before, color=i<2?'var(--geo)':'var(--ret)';
  const start=lo??Math.min(0,delta), stop=hi??Math.max(0,delta);
  const hint=i<2?'':'95% interval '+(lo*100).toFixed(2)+' to '+(hi*100).toFixed(2)+' points';
  html+='<div class="line row"><span class="label">'+label+'</span><span class="value">'+pct(before)+' → '+pct(after)+'</span>'+
  '<div class="track" title="'+hint+'" aria-label="'+hint+'" style="color:'+color+'"><i class="tick '+(i<2?'':'range')+'" style="left:'+pos(start)+'%;width:'+(pos(stop)-pos(start))+'%"></i>'+
  '<i class="dot" style="left:'+pos(delta)+'%"></i></div><span class="change" style="color:'+color+'">'+(delta<0?'−':'+')+(100*Math.abs(delta)).toFixed(2)+'</span></div>';
 });
 document.getElementById('plot').innerHTML=html;
}
document.querySelectorAll('button').forEach(b=>b.onclick=()=>draw(b.dataset.tag));
draw('primary');
</script></body></html>
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    for name, body in (("anchors_96.csv", roster()), ("comparison.html", comparison())):
        dest = HERE/name
        if args.write:
            with dest.open("x") as stream:
                stream.write(body)
        if dest.read_text() != body:
            raise ValueError(name)
        print(name, digest(dest))
