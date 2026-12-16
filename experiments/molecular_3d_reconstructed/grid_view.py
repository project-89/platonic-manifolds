"""Rebuild the self-contained neighborhood comparison without running any fits."""

from hashlib import sha256
import json
from pathlib import Path

FOLDER = Path("results/molecular_3d_reconstructed/grid01")
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Do the same neighbors return?</title>
<style>
:root{--blue:var(--chart-1,#1467ad);--amber:var(--chart-3,#b24e07);
--line:var(--border,#d7dae2);--text:var(--foreground,CanvasText);
--quiet:color-mix(in srgb,var(--text) 78%,transparent)}
body{margin:0;color:var(--text);font:14px/1.45 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
h1,h2{font-size:18px;margin:0 0 7px;letter-spacing:-.02em}h2,h3{margin-top:17px}
h3{font-size:15px;margin-bottom:3px}p{margin:0 0 8px}
small,footer,label{font-size:12px;color:var(--quiet)}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}
label{flex:1;min-width:130px}
select{display:block;width:100%;padding:6px 4px;color:var(--text);font:13px var(--font-sans,system-ui);
border:1px solid var(--line);border-radius:var(--radius,5px);background:var(--popover,Canvas)}
.chart{margin:10px 0;display:grid;gap:9px}
.item{display:grid;align-items:center;grid-template-columns:182px 1fr 50px;gap:10px;font-size:13px}
.item b{text-align:right;font-weight:550}
.track{height:11px;position:relative;background:color-mix(in srgb,var(--line) 55%,transparent)}
.bar{height:100%;background:var(--blue);border-radius:2px}
.alt{background:var(--amber)}
.marker{position:absolute;height:19px;top:-4px;width:2px;background:var(--text)}
table{width:100%;font-size:13px;border-collapse:collapse}
td,th{padding:5px 1px 5px 6px;border-bottom:1px solid var(--line);text-align:right}
th{font-weight:550}td:first-child,th:first-child{text-align:left;padding-left:0}
footer{overflow-wrap:anywhere;margin-top:10px}#detail{margin-top:10px}
@media(max-width:420px){.item{grid-template-columns:130px 1fr 45px;gap:6px;font-size:12px}
table{font-size:12px}select{font-size:12px}}
</style></head><body>
<h1>Story Emerging from the Data</h1>
<p>We asked whether the same reaction keeps its neighbors when we take observations farther apart.
Most of the neighborhood stayed together, especially when we measured motion over the same stretch of the path.
The neighbors still gave poor force forecasts. The next test should check whether molecules that respond similarly to a disturbance make better neighbors.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>M3D-10 · PRELIMINARY / EXPLORATORY · Stability passed · Force benefit failed</small>
<div class="controls"><label>Substitution<select id="path"><option value="family">Equal average</option><option value="R3">R3 · symmetric</option><option value="R6">R6 · asymmetric</option></select></label>
<label>Neighborhood<select id="method"><option value="live">Adaptive links</option><option value="fixed">Fixed links</option><option value="direct">Direct similarity</option></select></label></div>
<h3>How much of the vote stayed on the same references?</h3>
<small>100% means identical votes. The mark shows the 75% primary threshold. Each path was judged separately.</small>
<div class="chart" id="stability"></div>
<p id="detail"></p>
<small>Incoming intervals in bohr √u. The main test measures motion over the latest interval.
The fixed window always looks back 1.20. The original spacing control removes only the explicit interval field.</small>
<h3>Did the neighbors predict the next change in force strength?</h3>
<small>Normalized squared error over the next 0.60 bohr √u. Lower is better. The mark shows the error for a prediction of no change.</small>
<div class="chart" id="loss"></div>
<h3>Which reactions supplied the votes?</h3>
<small>Post hoc · Adaptive links only. Mean share of the vote by reference reaction.</small>
<table><thead><tr><th>Reference</th><th>0.60</th><th>1.20</th></tr></thead><tbody id="donors"></tbody></table>
<footer>These are reconstructions of saved observations. No new electronic calculations were made.
The 56 approaches come from 28 centers. Both primary maps reached the step limit before convergence.<br>
Source · grid01/summary.json · SHA-256 @@HASH@@</footer>
<script>
const {scores,pairs,donors} = @@DATA@@;
const $=id=>document.getElementById(id);
const pct=x=>(100*x).toFixed(1)+'%';
function draw(id,values,top,threshold,format){
  $(id).replaceChildren();
  for(const [label,x,alt,mark] of values){
    const item=document.createElement('div');item.className='item';
    const tick=mark?'<span class="marker" style="left:'+100*threshold/top+'%"></span>':'';
    item.innerHTML='<span>'+label+'</span><div class="track"><div class="bar '+(alt?'alt':'')+'" style="width:'+100*x/top+'%"></div>'+tick+'</div><b>'+format(x)+'</b>';
    $(id).append(item);
  }
}
function update(){
  const p=$('path').value, m=$('method').value;
  const comp=k=>pairs[k][m].retained[p];
  draw('stability',[
    ['0.60 → 1.20 · main',comp('primary'),false,m==='live'],
    ['Same doubling, fixed window',comp('window'),false,false],
    ['0.30 → 0.60',comp('fine'),false,false],
    ['0.30 → 1.20',comp('span'),false,false],
    ['Original spacing control',comp('native_slot'),true,false]
  ],1,.75,pct);
  const c=pairs.primary[m];
  $('detail').textContent='In the main comparison, the top-ranked reference changed for '+pct(c.top_change[p])+
    ' of approaches, while '+pct(c.top10[p])+' of the top ten remained.';
  const zero=scores.zero.force[p], score=k=>scores[k][m].force[p];
  const rows=[['No change',zero,true,false],['Original intervals',score('native'),false,true],
    ['0.30',score('h30'),false,true],['0.60',score('h60'),false,true],['1.20',score('h120'),false,true]];
  draw('loss',rows,Math.max(...rows.map(r=>r[1])),zero,x=>x.toFixed(3));
  $('donors').replaceChildren();
  for(const [id,name] of Object.entries({R1:'Hydrogen exchange',R2:'Proton transfer',R4:'Cycloaddition',R5:'Amide segment'})){
    const tr=$('donors').insertRow();tr.insertCell().textContent=id+' · '+name;
    for(const arm of ['h60','h120']){
      const a=k=>donors[k].forecasts[arm].mass[id];
      tr.insertCell().textContent=pct(p==='family'?(a('R3')+a('R6'))/2:a(p));
    }
  }
}
$('path').onchange=$('method').onchange=update;update();
</script></body></html>
"""


def render(folder):
    s = (folder / "summary.json").read_bytes()
    raw = json.loads(s)
    data = dict(scores=raw["scores"], pairs=raw["pairs"],
                donors=json.loads((folder / "donors.json").read_bytes())["paths"])
    return PAGE.replace("@@HASH@@", sha256(s).hexdigest()).replace(
        "@@DATA@@", json.dumps(data, allow_nan=False, separators=(",", ":"))).encode()


if __name__ == "__main__":
    path = FOLDER / "stability.html"
    page = render(FOLDER)
    if path.exists():
        if page != path.read_bytes():
            raise ValueError("Stored grid comparison differs")
    else:
        with path.open("xb") as fp:
            fp.write(page)
