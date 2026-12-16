"""Build or verify the self-contained M3D-09 comparison from stored results."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path("results/molecular_3d_reconstructed/origins01")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>What moves a substitution in the atlas?</title>
<style>
:root{--a:var(--chart-1,#2469ae);--b:var(--chart-3,#c16b14);--rule:var(--border,#ccc);
--dim:color-mix(in srgb,var(--foreground,CanvasText) 80%,transparent)}
body{margin:0;font:14px/1.45 var(--font-sans,system-ui);font-variant-numeric:tabular-nums}
h1,h2{font-size:18px;letter-spacing:-.02em;margin:0 0 6px}
h2,h3{margin-top:17px}h3{font-size:15px;margin-bottom:4px}p{margin:4px 0 9px}
small,footer,label{font-size:12px;color:var(--dim)}footer{margin-top:12px;overflow-wrap:anywhere}
.chart{display:grid;gap:7px;margin:10px 0;font-size:13px}
.row{display:grid;align-items:center;grid-template-columns:140px 1fr 60px;gap:9px}
.row strong{text-align:right;font-weight:550}
.track{height:10px;position:relative;background:color-mix(in srgb,var(--rule) 55%,transparent)}
.track i{height:100%;position:absolute;background:var(--a);border-radius:2px}
.track i.alt{background:var(--b)}
.track u{position:absolute;top:-4px;height:18px;width:2px;background:currentColor}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 0}
label{flex:1;min-width:120px}
select{display:block;width:100%;padding:5px;font:14px var(--font-sans,system-ui);
color:inherit;background:var(--popover,Canvas);border:1px solid var(--rule);border-radius:var(--radius,6px)}
table{width:100%;border-collapse:collapse;font-size:13px}
td,th{border-bottom:1px solid var(--rule);text-align:right;padding:5px 0 5px 6px}
td:first-child,th:first-child{text-align:left;padding-left:0}
th{font-weight:550}
@media(max-width:420px){.row{grid-template-columns:110px 1fr 46px;gap:6px}
table,.row{font-size:12px}th,td{padding-left:5px}}
</style></head><body>
<h1>Story Emerging from the Data</h1>
<p>We asked which examples the map relies on and whether they help. The spacing between saved snapshots had the largest influence on neighbor choice. How the atoms approached each other helped forecast force changes, but the specific connections that formed failed the comparison with shuffled ones. The next check is to record different reactions at the same spacing.</p>
<h2>Technical Details &amp; Receipts</h2>
<small>M3D-09 · PRELIMINARY / EXPLORATORY · Fixed 16D reference map, p = 1</small>
<h3>The substitutions were sampled farther apart</h3>
<small>Post hoc · Observed incoming path intervals in bohr √u. Bars span minimum to maximum. The tick and value mark the median.</small>
<div id="ranges" class="chart"></div>
<small>Blue bars are references. Orange bars are held-out substitutions. The spacing exceeded the reference maximum in 73 of 76 approaches.</small>
<div class="controls">
<label>Held-out path<select id="path"><option value="family">Equal average</option><option value="R3">R3 · symmetric</option><option value="R6">R6 · asymmetric</option></select></label>
<label>Placement<select id="rule"><option value="half">Gentler · q = ½</option><option value="one">Stronger · q = 1</option></select></label>
<label>Forecast change<select id="target"><option value="force">Force magnitude</option><option value="energy">Energy</option></select></label>
</div>
<h3>What changed when each input was removed?</h3>
<small>Bars show the share of voting weight reassigned after removing a group and matching initial link strength. This share is independent of the forecast target.</small>
<div id="moves" class="chart"></div>
<table><thead><tr><th>Input group</th><th>Initial pull</th><th>Benefit across<br>subsets</th><th>Benefit in<br>full map</th></tr></thead><tbody id="rows"></tbody></table>
<p><small>Initial pull is the mean length of the group’s contribution vector. Benefit across subsets averages error reductions over all orders of adding inputs. Full-map benefit is error after removal minus original error, holding initial link strength fixed. Positive values favor including the input. Effects depend on which other inputs are present.</small></p>
<h3>Which predictions held up at equal size?</h3>
<small>Normalized squared loss, lower is better. Forecasts are matched to the adaptive rule’s size within each path. Shuffled is the median across 32 permutations.</small>
<div class="chart" id="tests"></div>
<p id="wins" aria-live="polite"></p>
<footer>Primary test · Gentler rule, force. Both paths must beat fixed links and win at least 24/32 shuffles each. The other settings are descriptive.<br>
Source · origins01/summary.json · SHA-256 @@HASH@@</footer>
<script>
const data=@@DATA@@, byId=id=>document.getElementById(id);
const names={spacing:'Path spacing',approach:'Incoming motion',geometry:'Current shape',electronics:'Current electronic',previous:'Prior electronic',carried:'Carried coupling'};
function bar(name,left,width,value,alt=false,tick=null){
  const div=document.createElement('div');div.className='row';
  div.innerHTML='<span>'+name+'</span><div class="track"><i class="'+(alt?'alt':'')+'" style="left:'+left+'%;width:'+width+'%"></i>'+
    (tick===null?'':'<u style="left:'+tick+'%"></u>')+'</div><strong>'+value+'</strong>';
  return div;
}
for(const [id,name] of Object.entries({R1:'Exchange',R2:'Proton transfer',R4:'Cycloaddition',R5:'Amide',R3:'Symmetric',R6:'Asymmetric'})){
  const v=data.spacing[id];
  byId('ranges').append(bar(id+' · '+name,v.low/0.006,(v.high-v.low)/0.006,v.median.toFixed(3),['R3','R6'].includes(id),v.median/0.006));
}
const fmt=x=>(x>0?'+':'')+x.toFixed(3).replace('-','−');
function draw(){
  const path=byId('path').value, rule=byId('rule').value, target=byId('target').value;
  const f=data.features, m=data.arms[rule], rows=byId('rows');
  rows.replaceChildren();byId('moves').replaceChildren();
  for(const [key,name] of Object.entries(names)){
    const v=f.omissions[key][rule], pct=100*v.tv[path], b=f.blocks[key];
    byId('moves').append(bar(name,0,pct,pct.toFixed(1)+'%',key==='spacing'));
    const tr=rows.insertRow();
    for(const val of [name,b.pull_norm[path].toFixed(4),fmt(b[rule+'/live'][target][path]),fmt(v.benefit[target][path])])
      tr.insertCell().textContent=val;
  }
  const tests={'Adaptive':m.final[target][path],'Fixed links':m.matched.fixed[target][path],
               'Shuffled':m.matched.median[target][path]};
  byId('tests').replaceChildren();
  const top=Math.max(...Object.values(tests));
  for(const [k,v] of Object.entries(tests)) byId('tests').append(bar(k,0,v/top*100,v.toFixed(3),k==='Adaptive'));
  byId('wins').textContent='Adaptive beat '+m.matched.wins[target][path]+' of 32 matched shuffles for this selection.';
}
for(const k of ['path','rule','target']) byId(k).onchange=draw;
draw();
</script></body></html>
"""


def render():
    summary = (ROOT / "summary.json").read_bytes()
    m = json.loads(summary)["maps"]["d16_one"]
    data = dict(spacing=json.loads((ROOT / "spacing.json").read_bytes())["paths"],
                arms=m["arms"], features=m["features"])
    return PAGE.replace("@@DATA@@", json.dumps(data, separators=(",", ":"))).replace(
        "@@HASH@@", sha256(summary).hexdigest())


if __name__ == "__main__":
    page = ROOT / "origins.html"
    body = render().encode()
    if page.exists():
        if page.read_bytes() != body:
            raise ValueError("Display differs from archive")
    else:
        with page.open("xb") as out:
            out.write(body)
